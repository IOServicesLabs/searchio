"""Web forms through the browser tier: one call to see them, one call to fill them.

An agent that fills a form by clicking and typing through a browser pays a
round trip and a screenful of tokens per field: fifteen fields are fifteen
model turns before anything is submitted. This module moves the loop into
the page. :meth:`FormManager.inspect` runs one script that walks the
document (open shadow roots and same-origin frames included) and returns a
compact schema of what a person could fill in. :meth:`FormManager.fill`
matches the caller's ``{key: value}`` against that schema in Python, sets
every matched field with one more script, optionally submits, waits for the
page to settle, and reports what an agent needs to choose its next step:
what was set, what was not and why, what the page says is wrong.

Two ways to set a value, chosen by ``mode``:

* ``fast`` (default): one ``eval`` sets every field through the element's
  native value setter and fires the events a framework listens for
  (``input``, ``change``, ``blur``), so React, Vue and Angular controlled
  inputs take the value. A fifteen-field form is set in a few milliseconds
  of page time.
* ``human``: text-like fields go through the sidecar's ``fill`` verb (real
  keystrokes with human delays) and the submit through its ``click`` verb
  (a real mouse path). Selects, checkboxes, radios and pickers still use
  the script. Slow, for sites that score input behaviour.

The constraints that shape the code:

* **The browser is the patchright sidecar.** The Rust engine parses pages
  and has no input path, so every entry point checks ``backend_kind()``
  and refuses honestly on any other backend.
* **Nothing is sent unless asked.** ``submit`` defaults to False. A submit
  is refused while a field the caller named could not be set or a required
  field is still empty, because a half-filled record is worse than none.
* **Secrets never come back.** A password value is sent to the page and
  nowhere else: results show ``***``, the page script never returns it,
  and the page text, URL and error messages a result carries are scrubbed
  of it. Field values are not logged at any level.
* **A CAPTCHA is reported, never solved.** The site decides what a submit
  with an unsolved CAPTCHA is worth; the result says one was there.
* **The sidecar paces ``goto``.** Two navigations to one host are spaced
  8-12 s apart by the sidecar itself. :meth:`FormManager.fill_many`
  returns to the form from inside the page (``location.assign``) and only
  falls back to ``goto`` when that fails, so a batch does not pay the
  cooldown per record.
* **The sidecar reclaims idle tabs.** A tab untouched for 60 s is closed
  whenever the sidecar opens another one. A small keepalive task touches
  open form tabs so a wizard survives a slow caller; the same task closes
  tabs idle past ``idle_s``, which is what hands a warm session back.

Every public method returns a JSON-serializable dict and does not raise for
anything a site, a page or the browser does. ``asyncio.CancelledError``
propagates.

The seams are duck-typed so tests script them with fakes: ``client_for``
returns anything with ``call(verb, params, *, timeout)`` and
``backend_kind()``; ``pool`` is anything with ``acquire(host)`` and
``release(lease, outcome)``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from dataclasses import dataclass
from dataclasses import field as dc_field
from inspect import isawaitable
from typing import Any, Awaitable, Callable
from urllib.parse import quote, quote_plus, urlsplit

from .errors import SidecarUnavailable
from .net.ladder import _refused_target

log = logging.getLogger(__name__)

__all__ = ["FormManager", "match_fields", "normalize_fields", "MASK"]

#: What a result shows in place of a secret value.
MASK = "***"
#: The attribute the page scripts tag controls with (``f<N>`` fields,
#: ``s<N>`` submit controls). Numbers only grow on one tab, across page
#: loads too, so a ref from an earlier page never names a different field.
REF_ATTR = "data-sio-ref"

# What one page may put in an agent's context.
MAX_FIELDS = 80        # fields listed per page (or per form, when one is asked for)
MAX_OPTIONS = 40       # options listed per select / radio group
MAX_SUBMITS = 6        # submit controls listed per form
LABEL_CHARS = 120
VALUE_CHARS = 80       # a field's current value in the schema and in ``filled``
TEXT_CHARS = 1500      # page text in a submit result
MAX_ERRORS = 12        # validation messages read from a page
MAX_CANDIDATES = 6     # fields named for an ambiguous key
MAX_ROW_ERRORS = 5     # messages kept per fill_many row
MAX_SECRETS = 64       # secret values remembered per tab, for scrubbing later results

MAX_TABS = 8           # open form tabs; opening one more closes the least recently used
MAX_RECORDS = 500      # hard ceiling on one fill_many call, whatever ``limit`` says
MAX_WAIT_MS = 60_000
NAV_TIMEOUT_MS = 30_000
#: The call window for one ``goto``: the sidecar may first sit out its
#: same-host cooldown (8-12 s) and, on a wall, its own retries.
GOTO_TIMEOUT_S = 180.0
EVAL_TIMEOUT_S = 30.0
HUMAN_TIMEOUT_MS = 8_000

POLL_S = 0.1                  # settle poll interval
SETTLE_STABLE_S = 0.4         # an in-page change must hold this long
EXPECT_POLL_S = 0.25          # between reads while an expected text or URL has not shown up
BUSY_CHECK_S = 0.5            # between expectation checks while the page says it is working
SETTLE_NEW_DOC_S = 0.15       # a freshly loaded document must hold this long
NATIVE_BLOCK_WAIT_MS = 600    # the browser refused the submit: nothing will load
SCAN_RETRIES = 5              # a just-loaded page with no fields is read again
SCAN_RETRY_S = 0.3
OUTCOME_RETRIES = 3
SOFT_NAV_BUDGET_S = 10.0

_MODES = ("fast", "human")
#: Field types the sidecar can type into with real keystrokes.
_TYPED = frozenset(("text", "email", "password", "tel", "url", "search", "number", "textarea"))
_REF_RE = re.compile(r"^[fs]\d{1,9}$")
#: A key, name or label that says the value is a secret whatever the
#: control's type is (a "show password" toggle turns the type to text).
_SECRET_RE = re.compile(
    r"pass(word|wd|phrase|code)|^pass$|pwd|secret|cvv|cvc|security.?code|card.?number"
    r"|ssn|social.?security|api.?key|\bpin\b|\botp\b", re.I)
_TRUE = frozenset(("true", "yes", "on", "1", "checked", "y"))
_FALSE = frozenset(("false", "no", "off", "0", "unchecked", "n"))
#: Result keys whose strings are structure, not page content: never scrubbed.
_STRUCT_KEYS = frozenset(("ref", "tab", "type", "kind", "key", "form", "method"))
_BLANK = "blank"
_SHOT_EXT = (".png", ".jpg", ".jpeg")
#: Bot verdicts no page read can overrule.
_HARD_VERDICTS = ("domain_blocked", "browser_crash")
_WARM_HINT = "retry with warm=true to use a pre-warmed browser session"


# -- page scripts -------------------------------------------------------------
#
# Every script is one expression: a comment naming it, then an arrow function
# called on the spot. Its arguments are the JSON object on the line that
# starts with ``const ARGS = `` (one line, ASCII), so a test can read back
# exactly what a call sent. The scripts keep no state in the page except the
# ref attribute: patchright may run them in an isolated world, where a window
# global would not survive anyway.

_JS_LIB = r"""
const ATTR = 'data-sio-ref';
const CAPTCHA = 'iframe[src*="recaptcha"],iframe[src*="hcaptcha.com"],' +
  'iframe[src*="challenges.cloudflare.com"],iframe[src*="captcha-delivery.com"],' +
  'iframe[src*="arkoselabs.com"],iframe[src*="funcaptcha"],iframe[title*="captcha" i],' +
  '.g-recaptcha,.h-captcha,.cf-turnstile,#px-captcha,[name="g-recaptcha-response"],' +
  '[name="h-captcha-response"],[name="cf-turnstile-response"]';
const TEXTY = {text: 1, email: 1, password: 1, tel: 1, url: 1, search: 1, number: 1, textarea: 1};
const BTN_T = {submit: 1, button: 1, image: 1, reset: 1};
const LABEL_MAX = ARGS.label_max || 120;
const VALUE_MAX = ARGS.value_max || 80;
const OPT_MAX = ARGS.max_options || 40;
const ERR_MAX = ARGS.max_errors || 12;
let NF = ARGS.base_f || 0, NS = ARGS.base_s || 0;

const squash = (s) => String(s === null || s === undefined ? '' : s).replace(/\s+/g, ' ').trim();
const cut = (s, n) => { const t = squash(s); return t.length > n ? t.slice(0, n) : t; };
const winOf = (el) => (el.ownerDocument && el.ownerDocument.defaultView) || window;
const tick = () => new Promise((done) => {
  try {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => { ch.port1.close(); done(); };
    ch.port2.postMessage(0);
  } catch (e) { setTimeout(done, 0); }
});
const pause = (ms) => new Promise((done) => setTimeout(done, ms));

function shown(el) {
  if (!el || !el.isConnected) return false;
  const b = el.getBoundingClientRect();
  if (b.width <= 0 || b.height <= 0) return false;
  const w = winOf(el);
  let cs;
  try { cs = w.getComputedStyle(el); } catch (e) { return true; }
  if (cs.visibility !== 'visible') return false;
  // Parked at negative page coordinates: no scrolling brings it into view.
  if (b.right + w.scrollX < 0 || b.bottom + w.scrollY < 0) return false;
  return true;
}

function ftype(el) {
  const tag = el.localName;
  if (tag === 'select') return 'select';
  if (tag === 'textarea') return 'textarea';
  if (tag === 'input') return el.type || 'text';
  return 'richtext';
}

function usable(el, type) {
  if (el.disabled || el.getAttribute('aria-disabled') === 'true') return false;
  try { if (el.matches(':disabled')) return false; } catch (e) {}
  // A file input is routinely 0x0 behind a styled button.
  if (type === 'file') return true;
  if (shown(el)) {
    if (TEXTY[type]) {
      // A text box nobody can see is a trap for scripts, not a field.
      try { if (winOf(el).getComputedStyle(el).opacity === '0') return false; } catch (e) {}
    }
    return true;
  }
  if (type === 'checkbox' || type === 'radio') {
    // Custom-styled boxes hide the input and show its label.
    for (const l of (el.labels || [])) if (shown(l)) return true;
  }
  return false;
}

function ownText(node) {
  // Text of a label-like node without the text of controls nested in it.
  let s = '';
  const walk = (n) => {
    for (const c of n.childNodes) {
      if (c.nodeType === 3) s += c.nodeValue;
      else if (c.nodeType === 1) {
        const t = c.localName;
        if (t === 'select' || t === 'textarea' || t === 'input' || t === 'button' ||
            t === 'script' || t === 'style' || t === 'option') continue;
        walk(c);
        s += ' ';
      }
    }
  };
  walk(node);
  return squash(s);
}

function byId(el, id) {
  try {
    const r = el.getRootNode();
    return (r && r.getElementById ? r.getElementById(id) : null) || el.ownerDocument.getElementById(id);
  } catch (e) { return null; }
}

function refText(el, attr) {
  const ids = (el.getAttribute(attr) || '').split(/\s+/).filter(Boolean);
  const parts = [];
  for (const id of ids) { const n = byId(el, id); if (n) parts.push(ownText(n)); }
  return squash(parts.join(' '));
}

function hasCtl(n) {
  const t = n.localName;
  if (t === 'input' || t === 'select' || t === 'textarea' || t === 'button') return true;
  try { return !!n.querySelector('input,select,textarea,button'); } catch (e) { return false; }
}

function before(el) {
  // The nearest short text in front of a control: earlier siblings, then
  // the earlier siblings of up to two ancestors (table and grid layouts).
  let node = el;
  for (let up = 0; up < 3 && node; up++) {
    let p = node.previousSibling, hops = 0;
    while (p && hops < 4) {
      if (p.nodeType === 3) { const t = squash(p.nodeValue); if (t) return t; }
      else if (p.nodeType === 1) {
        if (hasCtl(p)) return '';
        const t = ownText(p);
        if (t) return t.length <= 160 ? t : '';
      }
      p = p.previousSibling;
      hops++;
    }
    node = node.parentElement;
    if (!node) break;
    const t = node.localName;
    if (t === 'form' || t === 'body' || t === 'fieldset') break;
  }
  return '';
}

function after(el) {
  let p = el.nextSibling, hops = 0;
  while (p && hops < 3) {
    if (p.nodeType === 3) { const t = squash(p.nodeValue); if (t) return t; }
    else if (p.nodeType === 1) {
      if (hasCtl(p)) return '';
      const t = ownText(p);
      if (t) return t.length <= 160 ? t : '';
    }
    p = p.nextSibling;
    hops++;
  }
  return '';
}

function legendOf(el) {
  const fs = el.closest ? el.closest('fieldset') : null;
  const lg = fs ? fs.querySelector(':scope > legend') : null;
  return lg ? ownText(lg) : '';
}

function labelOf(el, type) {
  let t = '';
  const ls = el.labels ? Array.from(el.labels) : [];
  for (const l of ls) { t = ownText(l); if (t) break; }
  if (!t && !ls.length && el.closest) { const wrap = el.closest('label'); if (wrap) t = ownText(wrap); }
  if (!t) t = refText(el, 'aria-labelledby');
  if (!t) t = squash(el.getAttribute('aria-label'));
  if (!t) t = squash(el.getAttribute('placeholder'));
  if (!t) t = squash(el.getAttribute('title'));
  if (!t && (type === 'checkbox' || type === 'radio')) t = after(el);
  if (!t) t = before(el);
  if (!t) t = legendOf(el);
  if (!t) t = el.getAttribute('name') || el.id || '';
  return cut(t, LABEL_MAX);
}

function optLabel(el) {
  let t = '';
  for (const l of (el.labels || [])) { t = ownText(l); if (t) break; }
  if (!t) t = squash(el.getAttribute('aria-label'));
  if (!t) t = after(el);
  if (!t) t = el.value || '';
  return cut(t, 60);
}

function groupLabel(els) {
  const first = els[0];
  let t = legendOf(first);
  if (!t && first.closest) {
    const rg = first.closest('[role="radiogroup"],[role="group"]');
    if (rg) t = refText(rg, 'aria-labelledby') || squash(rg.getAttribute('aria-label'));
  }
  if (!t) t = before((first.closest && first.closest('label')) || first);
  if (!t && els.length === 1) t = optLabel(first);
  if (!t) t = first.getAttribute('name') || first.id || '';
  return cut(t, LABEL_MAX);
}

function sweep() {
  // One pass in tree order over the document, every open shadow root and
  // every same-origin frame: controls, buttons, forms.
  const ctl = [], btn = [], forms = [], docs = [];
  let xo = 0, captcha = false, seq = 0;
  const visit = (root, frame) => {
    docs.push(root);
    try { if (root.querySelector(CAPTCHA)) captcha = true; } catch (e) {}
    let all;
    try { all = root.querySelectorAll('*'); } catch (e) { return; }
    for (const el of all) {
      const tag = el.localName;
      if (tag === 'form') forms.push(el);
      else if (tag === 'input') {
        const t = el.type;
        if (BTN_T[t]) btn.push({el: el, frame: frame, seq: seq++});
        else if (t !== 'hidden') ctl.push({el: el, frame: frame, seq: seq++});
      } else if (tag === 'select' || tag === 'textarea') ctl.push({el: el, frame: frame, seq: seq++});
      else if (tag === 'button') btn.push({el: el, frame: frame, seq: seq++});
      else if (tag === 'iframe' || tag === 'frame') {
        let doc = null;
        try { doc = el.contentDocument; } catch (e) { doc = null; }
        if (doc && doc.documentElement) { if (shown(el)) visit(doc, true); }
        else if (shown(el)) {
          let cap = false;
          try { cap = el.matches(CAPTCHA); } catch (e) {}
          const r = el.getBoundingClientRect();
          if (!cap && r.width >= 40 && r.height >= 20) xo++;
        }
      } else {
        const ce = el.getAttribute('contenteditable');
        if (ce !== null && ce !== 'false') {
          if (!(el.parentElement && el.parentElement.isContentEditable)) ctl.push({el: el, frame: frame, seq: seq++});
        } else if (el.getAttribute('role') === 'button') btn.push({el: el, frame: frame, seq: seq++});
      }
      if (el.shadowRoot) visit(el.shadowRoot, frame);
    }
  };
  visit(document, false);
  return {ctl: ctl, btn: btn, forms: forms, docs: docs, xo: xo, captcha: captcha};
}

function formOf(el) {
  return el.form || (el.closest ? el.closest('form') : null) || null;
}

function describe(e, idx, ref) {
  const el = e.els[0], type = e.type;
  const f = {ref: ref, form: idx, type: type};
  if (e.frame) f.frame = true;
  if (type === 'radio') {
    f.label = groupLabel(e.els);
    const nm = el.getAttribute('name') || '';
    if (nm) f.name = nm;
    const opts = [];
    let cur = '';
    for (const x of e.els) {
      const lab = optLabel(x);
      if (opts.length < OPT_MAX) { const o = [lab]; if (x.value !== lab) o.push(cut(x.value, 60)); opts.push(o); }
      if (x.checked) cur = lab || x.value;
    }
    f.options = opts;
    if (e.els.length > opts.length) f.more = e.els.length - opts.length;
    if (cur) f.value = cur; else f.empty = true;
    let req = e.els.some((x) => x.required || x.getAttribute('aria-required') === 'true');
    if (!req && el.closest) { const rg = el.closest('[role="radiogroup"]'); req = !!rg && rg.getAttribute('aria-required') === 'true'; }
    if (req) f.required = true;
    return f;
  }
  f.label = labelOf(el, type);
  const nm = el.getAttribute('name') || '';
  if (nm) f.name = nm;
  if (el.id) f.id = String(el.id);
  const ph = squash(el.getAttribute('placeholder'));
  if (ph && ph !== f.label) f.ph = cut(ph, LABEL_MAX);
  const al = squash(el.getAttribute('aria-label'));
  if (al && al !== f.label) f.aria = cut(al, LABEL_MAX);
  if (el.required || el.getAttribute('aria-required') === 'true') f.required = true;
  if (el.readOnly) f.readonly = true;
  const ac = (el.getAttribute('autocomplete') || '').toLowerCase();
  const secret = type === 'password' || /password|cc-number|cc-csc|one-time-code/.test(ac);
  if (secret) f.secret = true;
  if (type === 'select') {
    const opts = [];
    let n = 0;
    for (const x of el.options) {
      if (x.disabled || x.value === '') continue;
      n++;
      if (opts.length < OPT_MAX) {
        const lab = cut(x.label || x.text, 60);
        const o = [lab];
        if (x.value !== lab) o.push(cut(x.value, 60));
        opts.push(o);
      }
    }
    f.options = opts;
    if (n > opts.length) f.more = n - opts.length;
    if (el.multiple) {
      f.multiple = true;
      const sel = Array.from(el.selectedOptions).map((x) => cut(x.label || x.text, 60));
      if (sel.length) f.value = sel.slice(0, 10); else f.empty = true;
    } else {
      const x = el.selectedIndex >= 0 ? el.options[el.selectedIndex] : null;
      if (x && x.value !== '') f.value = cut(x.label || x.text, 60); else f.empty = true;
    }
  } else if (type === 'checkbox') {
    if (el.checked) f.checked = true; else f.empty = true;
    const v = el.getAttribute('value');
    if (v) f.opt = cut(v, 60);
    const g = legendOf(el);
    if (g) f.group = cut(g, LABEL_MAX);
  } else if (type === 'file') {
    if (!el.files || !el.files.length) f.empty = true;
  } else if (type === 'richtext') {
    const t = squash(el.innerText || el.textContent);
    if (t) f.value = t.length > VALUE_MAX ? t.slice(0, VALUE_MAX) : t; else f.empty = true;
  } else {
    const v = el.value || '';
    if (v === '') f.empty = true;
    else if (!secret) f.value = v.length > VALUE_MAX ? v.slice(0, VALUE_MAX) : v;
    if (el.getAttribute('role') === 'combobox' || el.getAttribute('aria-autocomplete') || el.getAttribute('list')) f.hint = 'autocomplete';
  }
  return f;
}

function scan(o) {
  const sw = sweep();
  const mark = (r) => {
    if (!r) return;
    const n = parseInt(r.slice(1), 10);
    if (isNaN(n)) return;
    if (r[0] === 'f') { if (n >= NF) NF = n + 1; } else if (r[0] === 's') { if (n >= NS) NS = n + 1; }
  };
  for (const c of sw.ctl) mark(c.el.getAttribute(ATTR));
  for (const b of sw.btn) mark(b.el.getAttribute(ATTR));

  const groups = new Map();
  const grp = (form) => {
    let g = groups.get(form);
    if (!g) { g = {fields: [], subs: [], btns: [], radio: new Map()}; groups.set(form, g); }
    return g;
  };
  let firstLoose = -1;
  for (const c of sw.ctl) {
    const el = c.el, type = ftype(el);
    if (!usable(el, type)) continue;
    const form = formOf(el);
    const g = grp(form);
    if (form === null && firstLoose < 0) firstLoose = c.seq;
    if (type === 'radio') {
      const nm = el.getAttribute('name') || '';
      if (nm) {
        const have = g.radio.get(nm);
        if (have) { have.els.push(el); continue; }
        const e = {els: [el], type: type, frame: c.frame};
        g.radio.set(nm, e);
        g.fields.push(e);
        continue;
      }
    }
    g.fields.push({els: [el], type: type, frame: c.frame});
  }
  for (const b of sw.btn) {
    const el = b.el, tag = el.localName;
    let kind = 'button';
    if (tag === 'input' || tag === 'button') {
      if (el.type === 'reset') continue;
      if (el.type === 'submit' || el.type === 'image') kind = 'submit';
    }
    if (!shown(el)) continue;
    const form = formOf(el);
    // Outside any form, only a button that follows a loose field can be its submit.
    if (form === null && (firstLoose < 0 || b.seq < firstLoose)) continue;
    const g = grp(form);
    (kind === 'submit' ? g.subs : g.btns).push({el: el, frame: b.frame, kind: kind, seq: b.seq});
  }

  const order = sw.forms.filter((f) => {
    const g = groups.get(f);
    return !!g && (g.fields.length || g.subs.length || g.btns.length);
  });
  let only = -1, missing = false;
  if (o.form !== null && o.form !== undefined && o.form !== '') {
    if (typeof o.form === 'number') only = o.form;
    else {
      const k = String(o.form), kl = k.toLowerCase();
      const at = (f, a) => f.getAttribute(a) || '';
      only = order.findIndex((f) => at(f, 'id') === k);
      if (only < 0) only = order.findIndex((f) => at(f, 'name') === k);
      if (only < 0) only = order.findIndex((f) => at(f, 'id').toLowerCase() === kl || at(f, 'name').toLowerCase() === kl);
      if (only < 0) { const m = /^(?:form)?\s*#?(\d+)$/i.exec(k); only = m ? parseInt(m[1], 10) : -2; }
    }
    if (only < 0 || only >= order.length) { missing = true; only = -1; }
  }

  const seen = new Set();
  let budget = o.max_fields || 80, truncated = false;
  const ref = (els, p) => {
    let r = els[0].getAttribute(ATTR);
    if (!r || r[0] !== p || seen.has(r)) r = p + (p === 'f' ? NF++ : NS++);
    seen.add(r);
    for (const e of els) if (e.getAttribute(ATTR) !== r) e.setAttribute(ATTR, r);
    return r;
  };
  const fieldsOf = (g, idx) => {
    const out = [];
    let more = 0;
    for (const e of g.fields) {
      if (budget <= 0) { more++; continue; }
      budget--;
      out.push(describe(e, idx, ref(e.els, 'f')));
    }
    if (more) truncated = true;
    return {fields: out, more: more};
  };
  const subsOf = (list, cap) => {
    const out = [];
    for (const b of list) {
      if (out.length >= cap) break;
      const el = b.el;
      const text = cut(el.innerText || el.value || el.getAttribute('aria-label') ||
                       el.getAttribute('title') || el.getAttribute('alt') ||
                       (b.kind === 'submit' ? 'Submit' : ''), 60);
      const e = {ref: ref([el], 's'), text: text};
      if (b.kind !== 'submit') e.kind = 'button';
      if (el.disabled || el.getAttribute('aria-disabled') === 'true') e.disabled = true;
      if (b.frame) e.frame = true;
      out.push(e);
    }
    return out;
  };

  const forms = [];
  order.forEach((f, i) => {
    const g = groups.get(f);
    const head = {form: i, id: f.getAttribute('id') || '', name: f.getAttribute('name') || '',
                  action: cut(f.getAttribute('action') || '', 200),
                  method: (f.getAttribute('method') || 'get').toLowerCase()};
    if (only >= 0 && only !== i) { head.stub = true; head.n = g.fields.length; forms.push(head); return; }
    const r = fieldsOf(g, i);
    head.fields = r.fields;
    if (r.more) head.more = r.more;
    // Real submit controls first; plain buttons only when the form has none.
    head.submits = subsOf(g.subs.length ? g.subs : g.btns, o.max_submits || 6);
    forms.push(head);
  });
  let loose = null;
  const lg = groups.get(null);
  if (lg && lg.fields.length && only < 0) {
    const r = fieldsOf(lg, -1);
    const both = lg.subs.concat(lg.btns).sort((a, b) => a.seq - b.seq);
    loose = {fields: r.fields, submits: subsOf(both, 8)};
    if (r.more) loose.more = r.more;
  }
  const schema = {url: location.href, title: cut(document.title, 200), forms: forms, loose: loose,
                  captcha: sw.captcha, xo: sw.xo, truncated: truncated, missing: missing,
                  hi_f: NF, hi_s: NS};
  return {schema: schema, sw: sw};
}

function errs(sw, withMissing) {
  // What the page says is wrong: invalid controls, then visible messages.
  const out = [], seen = new Set();
  const add = (o) => {
    const m = cut(o.message, 200);
    if (!m || out.length >= ERR_MAX) return;
    const k = (o.ref || '') + '|' + m.toLowerCase();
    if (seen.has(k)) return;
    seen.add(k);
    o.message = m;
    out.push(o);
  };
  for (const c of sw.ctl) {
    const el = c.el;
    let msg = '';
    try {
      // A form marked novalidate has opted out of the browser's checks: the
      // browser will not enforce them, so its message is not the page's.
      if (el.willValidate && el.validity && !el.validity.valid && !(el.form && el.form.noValidate)) {
        if (!el.validity.valueMissing || withMissing) msg = el.validationMessage || 'invalid value';
      }
    } catch (e) {}
    if (!msg && el.getAttribute('aria-invalid') === 'true') {
      msg = refText(el, 'aria-errormessage') || refText(el, 'aria-describedby') || 'marked invalid';
    }
    if (!msg) continue;
    const o = {message: msg};
    const r = el.getAttribute(ATTR);
    if (r) o.ref = r;
    const lab = labelOf(el, ftype(el));
    if (lab) o.label = lab;
    add(o);
  }
  const tokOk = (t) => /error|invalid|danger/i.test(t) && t.indexOf(':') < 0;
  const cands = [];
  for (const root of sw.docs) {
    let nodes;
    try { nodes = root.querySelectorAll('[role="alert"],[class*="error" i],[class*="invalid" i],[class*="danger" i]'); }
    catch (e) { continue; }
    let n = 0;
    for (const node of nodes) {
      if (++n > 300) break;
      const t = node.localName;
      if (t === 'input' || t === 'select' || t === 'textarea' || t === 'button' || t === 'a' ||
          t === 'option' || t === 'form' || t === 'body' || t === 'html') continue;
      try { if (node.closest('button,a,select,nav,[role="button"]')) continue; } catch (e) {}
      const cls = typeof node.className === 'string' ? node.className : (node.getAttribute('class') || '');
      const alert = node.getAttribute('role') === 'alert';
      if (!alert && !cls.split(/\s+/).some(tokOk)) continue;
      if (/success/i.test(cls)) continue;
      if (!shown(node)) continue;
      const text = squash(node.innerText || node.textContent);
      if (text.length < 3 || !/[A-Za-z\u00C0-\uFFFF]/.test(text)) continue;
      cands.push({node: node, text: text});
    }
  }
  for (const c of cands) {
    // The innermost message wins over the block that wraps it.
    if (cands.some((d) => d !== c && c.node.contains(d.node))) continue;
    add({message: c.text});
  }
  return out;
}

function deepText(sw, limit) {
  let out = '';
  for (const root of sw.docs) {
    let t = '';
    try {
      if (root.nodeType === 9) t = root.body ? root.body.innerText : '';
      else for (const c of root.children) {
        if (c.localName !== 'style' && c.localName !== 'script') t += (c.innerText || '') + '\n';
      }
    } catch (e) {}
    if (t) out += (out ? '\n' : '') + t;
    if (out.length > limit) break;
  }
  return out;
}

const tidy = (t) => t.replace(/[ \t\r\f\v\u00A0]+/g, ' ').replace(/ ?\n ?/g, '\n').replace(/\n{2,}/g, '\n').trim();
"""

_JS_PROBE_FN = r"""
function PROBE() {
  // Cheap page signature: where it is, whether it finished loading, and a
  // hash of what it shows (shadow roots, same-origin frames and typed-in
  // values counted, so a form that only clears itself still registers).
  // Uses O(1) getElementsByTagName('*').length + targeted selectors instead
  // of iterating every node via querySelectorAll('*') on 10k-node SPAs.
  let n = 0, tl = 0, vl = 0, fr = '', busy = 0, off = false;
  const stack = [document];
  while (stack.length) {
    const r = stack.pop();
    let all;
    try { all = r.getElementsByTagName ? r.getElementsByTagName('*') : r.querySelectorAll('*'); }
    catch (e) { continue; }
    const count = all.length;
    n += count;
    try { busy += r.querySelectorAll('[aria-busy="true"]').length; } catch (e) {}
    try {
      for (const e of r.querySelectorAll('[data-sio-go]')) {
        if (e.disabled || e.getAttribute('aria-disabled') === 'true') { off = true; break; }
      }
    } catch (e) {}
    try {
      for (const e of r.querySelectorAll('input,textarea')) {
        if (e.type !== 'hidden' && e.type !== 'password') vl += (e.value || '').length;
      }
    } catch (e) {}
    try {
      for (const e of r.querySelectorAll('iframe')) {
        try {
          const d = e.contentDocument;
          if (d && d.body) { stack.push(d); tl += d.body.innerText.length; fr += d.readyState[0] + d.URL.length; }
        } catch (x) {}
      }
    } catch (e) {}
    // Check shadow roots (fast on ordinary/form pages; cap scan on huge DOMs).
    const scanMax = Math.min(count, 2500);
    for (let i = 0; i < scanMax; i++) {
      const sr = all[i].shadowRoot;
      if (sr) { stack.push(sr); tl += (sr.textContent || '').length; }
    }
  }
  const t = document.body ? document.body.innerText : '';
  let h = 5381;
  const m = Math.min(t.length, 20000);
  for (let i = 0; i < m; i++) h = ((h << 5) + h + t.charCodeAt(i)) | 0;
  return {url: location.href, ready: document.readyState, t0: Math.round(performance.timeOrigin),
          sig: t.length + ':' + h + ':' + n + ':' + tl + ':' + vl + ':' + fr,
          busy: busy, off: off};
}
"""

_JS_SCAN = r"""
return scan(ARGS).schema;
"""

_JS_FILL = r"""
const sw0 = sweep();
const byRef = new Map();
for (const c of sw0.ctl) {
  const r = c.el.getAttribute(ATTR);
  if (!r) continue;
  let a = byRef.get(r);
  if (!a) { a = []; byRef.set(r, a); }
  a.push(c.el);
}
const norm = (s) => squash(s).toLowerCase();
const FORMAT = {date: 'YYYY-MM-DD', time: 'HH:MM', 'datetime-local': 'YYYY-MM-DDTHH:MM',
                month: 'YYYY-MM', week: 'YYYY-Www', color: '#rrggbb', number: 'a number', range: 'a number'};
let waitBudget = 1500;

const fire = (el, name, init) => {
  const w = winOf(el);
  let ev;
  try {
    if (name === 'input') ev = new (w.InputEvent || InputEvent)('input', Object.assign({bubbles: true, composed: true}, init || {}));
    else if (name === 'focus' || name === 'blur') ev = new (w.FocusEvent || FocusEvent)(name, {bubbles: false, composed: true});
    else if (name === 'focusin' || name === 'focusout') ev = new (w.FocusEvent || FocusEvent)(name, {bubbles: true, composed: true});
    else ev = new (w.Event || Event)(name, {bubbles: true});
  } catch (e) { ev = new Event(name, {bubbles: name !== 'focus' && name !== 'blur'}); }
  el.dispatchEvent(ev);
};
// Real focus moves when the window has it; when the browser stays silent the
// events are sent by hand, because validation-on-blur waits for them.
const enter = (el) => {
  let got = false;
  const h = () => { got = true; };
  el.addEventListener('focus', h, true);
  try { el.focus({preventScroll: true}); } catch (e) {}
  el.removeEventListener('focus', h, true);
  if (!got) { fire(el, 'focus'); fire(el, 'focusin'); }
};
const leave = (el) => {
  let got = false;
  const h = () => { got = true; };
  el.addEventListener('blur', h, true);
  try { el.blur(); } catch (e) {}
  el.removeEventListener('blur', h, true);
  if (!got) { fire(el, 'blur'); fire(el, 'focusout'); }
};
// The prototype's own setter: a framework that shadows `value` on the node
// to track it (React) then sees a change it did not make, and reports it.
const setNative = (el, v) => {
  const w = winOf(el);
  const C = el.localName === 'textarea' ? (w.HTMLTextAreaElement || HTMLTextAreaElement)
                                        : (w.HTMLInputElement || HTMLInputElement);
  try { Object.getOwnPropertyDescriptor(C.prototype, 'value').set.call(el, v); }
  catch (e) { el.value = v; }
};
const textOf = (it, el, type) => {
  let s = String(it.value === null || it.value === undefined ? '' : it.value);
  if (FORMAT[type]) s = s.trim();
  if (TEXTY[type] && el.maxLength > 0 && s.length > el.maxLength) s = s.slice(0, el.maxLength);
  return s;
};
const optList = (labels) => labels.slice(0, 12).join(' | ') + (labels.length > 12 ? ' | ...' : '');

async function apply(it) {
  const els = byRef.get(it.ref);
  if (!els || !els.length) return 'the field is gone from the page; inspect again';
  const el = els[0], type = ftype(el);
  if (type === 'file') return 'file inputs are not supported';
  if (type === 'checkbox') {
    it._want = !!it.value;
    if (el.checked !== it._want) el.click();
    return '';
  }
  if (type === 'radio') {
    let pick = null;
    if (it.value === true) {
      if (els.length !== 1) return 'name the option to choose';
      pick = els[0];
    } else {
      const n = norm(it.value);
      pick = els.find((x) => norm(optLabel(x)) === n) || els.find((x) => norm(x.value) === n) || null;
    }
    if (!pick) return 'no option "' + cut(it.value, 60) + '"; options: ' + optList(els.map((x) => optLabel(x) || x.value));
    it._pick = pick;
    if (!pick.checked) pick.click();
    return '';
  }
  if (type === 'select') {
    const find = (w) => {
      const n = norm(w);
      const o = Array.from(el.options);
      return o.find((x) => !x.disabled && norm(x.label || x.text) === n) || o.find((x) => !x.disabled && norm(x.value) === n) || null;
    };
    const wants = Array.isArray(it.value) ? it.value.map((x) => String(x)) : [String(it.value === null || it.value === undefined ? '' : it.value)];
    if (!el.multiple && wants.length > 1) return 'this select takes one value';
    let picks = [], miss = [];
    const resolve = () => {
      picks = []; miss = [];
      for (const w of wants) {
        const o = find(w);
        if (o) { picks.push(o); continue; }
        if (el.multiple && w.indexOf(',') >= 0) {
          // One string naming several options: split it when it is no option itself.
          const parts = w.split(',').map((p) => p.trim()).filter(Boolean);
          const got = parts.map(find);
          if (parts.length && got.some(Boolean)) {
            parts.forEach((p, i) => { if (got[i]) picks.push(got[i]); else miss.push(p); });
            continue;
          }
        }
        if (w === '') continue;
        miss.push(w);
      }
    };
    resolve();
    // A select another field feeds (country -> state) may still be loading.
    for (let i = 0; miss.length && i < 8 && waitBudget > 0; i++) { await pause(100); waitBudget -= 100; resolve(); }
    if (miss.length) {
      const labels = Array.from(el.options).filter((x) => !x.disabled && x.value !== '').map((x) => cut(x.label || x.text, 40));
      return 'no option ' + miss.map((m) => '"' + cut(m, 60) + '"').join(', ') + '; options: ' + (labels.length ? optList(labels) : '(none)');
    }
    enter(el);
    if (el.multiple) { const set = new Set(picks); for (const x of el.options) x.selected = set.has(x); }
    else if (picks.length) el.selectedIndex = picks[0].index;
    else { const blank = Array.from(el.options).find((x) => x.value === ''); el.selectedIndex = blank ? blank.index : -1; }
    it._picks = picks;
    fire(el, 'input');
    fire(el, 'change');
    leave(el);
    return '';
  }
  if (type === 'richtext') {
    const s = String(it.value === null || it.value === undefined ? '' : it.value);
    const w = winOf(el), d = el.ownerDocument;
    enter(el);
    let ok = false;
    try {
      const range = d.createRange();
      range.selectNodeContents(el);
      const sel = w.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      ok = s === '' ? d.execCommand('delete', false) : d.execCommand('insertText', false, s);
    } catch (e) { ok = false; }
    if (!ok || squash(el.innerText || el.textContent) !== squash(s)) {
      el.textContent = s;
      fire(el, 'input', {inputType: 'insertText', data: s});
    }
    leave(el);
    it._s = s;
    return '';
  }
  const s = textOf(it, el, type);
  it._s = s;
  enter(el);
  setNative(el, s);
  fire(el, 'input', {inputType: 'insertText', data: s});
  fire(el, 'change');
  leave(el);
  if (s !== '' && el.value === '') return 'the control rejected the value' + (FORMAT[type] ? ' (it takes ' + FORMAT[type] + ')' : '');
  if (type === 'color' && el.value.toLowerCase() !== s.toLowerCase()) return 'the control rejected the value (it takes #rrggbb)';
  return '';
}

function read(it) {
  const out = {ref: it.ref, ok: false};
  if (it.err) { out.error = it.err; return out; }
  const els = byRef.get(it.ref);
  if (!els || !els.length) { out.error = 'the field is gone from the page; inspect again'; return out; }
  const el = els[0], type = ftype(el);
  if (!el.isConnected) { out.error = 'the page replaced the field after it was set; inspect again to check it'; return out; }
  if (type === 'checkbox') {
    const want = it._want === undefined ? !!it.value : it._want;
    out.value = el.checked;
    if (el.checked === want) out.ok = true; else out.error = 'the checkbox did not change (the page reverted it)';
    return out;
  }
  if (type === 'radio') {
    const cur = els.find((x) => x.checked);
    out.value = cur ? (optLabel(cur) || cur.value) : '';
    if (it._pick ? it._pick.checked : !!cur) out.ok = true; else out.error = 'the option did not stay selected';
    return out;
  }
  if (type === 'select') {
    const sel = Array.from(el.selectedOptions);
    const labels = sel.filter((x) => x.value !== '').map((x) => cut(x.label || x.text, 60));
    out.value = el.multiple ? labels.slice(0, 10) : (labels[0] || '');
    const picks = it._picks || [];
    const same = picks.every((p) => p.selected) && (el.multiple ? sel.length === picks.length : true);
    if (same) out.ok = true; else out.error = 'the selection did not stay (the page changed it back)';
    return out;
  }
  let want = it._s;
  if (want === undefined) want = textOf(it, el, type);
  let now, match;
  if (type === 'richtext') { now = squash(el.innerText || el.textContent); match = now === squash(want); }
  else { now = el.value || ''; match = now.replace(/\r\n/g, '\n') === String(want).replace(/\r\n/g, '\n'); }
  if (!match && now === '' && want !== '') { out.error = 'the value did not stay (the page cleared it)'; return out; }
  out.ok = true;
  // "differs" is against what the caller asked for, so a value the control
  // cut short (maxlength) or rewrote is flagged, not passed off as set.
  const asked = String(it.value === null || it.value === undefined ? '' : it.value);
  let same = match;
  if (same && type !== 'richtext') {
    const a = asked.replace(/\r\n/g, '\n'), b = now.replace(/\r\n/g, '\n');
    same = type === 'color' ? a.toLowerCase() === b.toLowerCase() : a === b;
  }
  if (!same) out.differs = true;
  out.value = it.secret ? '***' : (now.length > VALUE_MAX ? now.slice(0, VALUE_MAX) : now);
  return out;
}

for (const it of ARGS.items) {
  if (it.verify) { it.err = ''; continue; }
  try { it.err = await apply(it); } catch (e) { it.err = 'script error: ' + cut(e && e.message, 120); }
}
// Let the page's own handlers finish (framework re-renders) before reading back.
await tick();
await tick();
const results = ARGS.items.map(read);
const sc = scan(ARGS);
return {results: results, schema: sc.schema, errors: errs(sc.sw, false)};
"""

_JS_SUBMIT = r"""
const sw = sweep();
const find = (r) => {
  for (const b of sw.btn) if (b.el.getAttribute(ATTR) === r) return b.el;
  for (const c of sw.ctl) if (c.el.getAttribute(ATTR) === r) return c.el;
  return null;
};
let el = null, form = null;
if (ARGS.click) {
  el = find(ARGS.click);
  if (!el) return {ok: false, error: 'gone'};
  form = formOf(el);
  const off = () => el.disabled || el.getAttribute('aria-disabled') === 'true';
  // A button that unlocks once the form validates may need a moment.
  for (let i = 0; i < 6 && off(); i++) await pause(100);
  if (off()) return {ok: false, error: 'disabled'};
} else {
  const a = find(ARGS.form_of);
  form = a ? formOf(a) : null;
  if (!form) return {ok: false, error: 'noform'};
}
let blocked = false;
try {
  const submits = !el || el.type === 'submit' || el.type === 'image';
  const nov = (form && form.noValidate) || (el && el.formNoValidate);
  if (form && submits && !nov && form.matches(':invalid')) blocked = true;
} catch (e) {}
const probe = PROBE();
// A mark for the probes that follow: the pressed control. A page that
// switches it off is still working on the submit.
for (const root of sw.docs) {
  try { for (const x of root.querySelectorAll('[data-sio-go]')) x.removeAttribute('data-sio-go'); } catch (e) {}
}
try { if (el) el.setAttribute('data-sio-go', '1'); } catch (e) {}
if (!ARGS.dry) {
  // After this script has answered: a click that navigates must not take
  // the answer down with the page.
  tick().then(() => {
    try {
      if (el) { el.click(); return; }
      const P = (winOf(form).HTMLFormElement || HTMLFormElement).prototype;
      if (P.requestSubmit) P.requestSubmit.call(form);
      else if (form.dispatchEvent(new Event('submit', {bubbles: true, cancelable: true}))) P.submit.call(form);
    } catch (e) {}
  });
}
return {ok: true, how: el ? 'click' : 'requestSubmit', blocked: blocked, probe: probe};
"""

_JS_OUTCOME = r"""
const sw = sweep();
const raw = deepText(sw, 200000);
const text = tidy(raw);
const low = squash(raw).toLowerCase();
const has = (ARGS.needles || []).map((n) => low.indexOf(squash(n).toLowerCase()) >= 0);
const out = {url: location.href, title: cut(document.title, 200), text: text.slice(0, ARGS.text_max),
             errors: errs(sw, !!ARGS.missing), has: has, captcha: sw.captcha};
if (text.length > ARGS.text_max) out.text_more = text.length - ARGS.text_max;
return out;
"""

_JS_PROBE = r"""
return PROBE();
"""

_JS_NAV = r"""
const u = ARGS.url;
if (location.href === u && u.indexOf('#') >= 0) return {ok: false};
// assign() is a fresh GET even when the current page came from a POST.
location.assign(u);
return {ok: true};
"""

_JS_PING = "1"


def _script(kind: str, args: dict, body: str, *, lib: bool = True, probe: bool = False,
            is_async: bool = False) -> str:
    """One page script: marker comment, then an arrow function called at once.

    ``args`` rides on its own line as ``const ARGS = <json>;`` -- ASCII
    (``json.dumps`` escapes the rest), so the script is safe to carry over
    any transport and a test can parse back what was sent.
    """
    return (
        f"/* sio:{kind} */\n(" + ("async " if is_async else "") + "() => {\n"
        "const ARGS = " + json.dumps(args, separators=(",", ":")) + ";\n"
        + (_JS_LIB if lib else "") + (_JS_PROBE_FN if probe else "") + body + "\n})()"
    )


# -- small helpers ------------------------------------------------------------

def _err(message: str, **extra: Any) -> dict:
    out: dict[str, Any] = {"ok": False, "error": message}
    out.update(extra)
    return out


def _s(value: Any, limit: int = 400) -> str:
    """A bounded string out of whatever a reply held."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= limit else text[:limit]


def _int(value: Any, default: int = 0, lo: int = 0, hi: int = 10**9) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    if value != value or value in (float("inf"), float("-inf")):  # NaN / inf
        return default
    return max(lo, min(hi, int(value)))


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _norm(text: Any) -> str:
    """A label as people compare it: case, spacing and the trailing ``*``/``:``
    a form decorates it with do not count."""
    t = " ".join(str(text or "").split()).casefold()
    return t.strip(" *:").strip()


def _ident(text: Any) -> str:
    """``First Name`` / ``first_name`` / ``firstName`` -> ``firstname``."""
    return re.sub(r"[^a-z0-9]+", "", str(text or "").casefold())


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().casefold()
        if v in _TRUE:
            return True
        if v in _FALSE:
            return False
    return None


def _text(value: Any) -> str | None:
    """A scalar as the text to type; None when it is not a scalar."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    return None


def _nav_error(message: str) -> bool:
    """An eval that died because the page moved under it, not because it is wrong."""
    m = (message or "").lower()
    return any(tok in m for tok in (
        "execution context was destroyed", "context was destroyed", "navigat",
        "frame was detached", "cannot find context", "target closed", "page closed"))


def _url_refusal(url: str, allow: list[str]) -> str | None:
    """Why form tools will not open ``url``, or None."""
    try:
        reason = _refused_target(url)
    except ValueError:
        reason = "unparseable"
    if reason:
        return f"refused url ({reason}): form tools open http and https pages only"
    host = _host(url)
    if not host:
        return "refused url (no host)"
    if allow and not any(host == d or host.endswith("." + d) for d in allow):
        return f"refused url: {host} is not one of the allowed form domains"
    return None


def normalize_fields(fields: Any) -> tuple[dict[str, Any], str]:
    """``fields`` as a ``{key: value}`` dict, plus an error message.

    Accepts the dict itself, or a list of pairs for callers whose schema
    cannot carry a free-form object: ``[{"field": "Email", "value": "a@b.c"}]``
    (``key`` is an alias of ``field``; a two-item list works too). A later
    duplicate key wins.
    """
    if isinstance(fields, dict):
        return {str(k): v for k, v in fields.items()}, ""
    if isinstance(fields, (list, tuple)):
        out: dict[str, Any] = {}
        for i, item in enumerate(fields):
            if isinstance(item, dict):
                key = item.get("field", item.get("key"))
                if key is None or "value" not in item:
                    return {}, f'fields[{i}] needs "field" and "value"'
                out[str(key)] = item["value"]
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                out[str(item[0])] = item[1]
            else:
                return {}, f'fields[{i}] is not a {{"field", "value"}} pair'
        return out, ""
    return {}, 'fields must be an object {field: value} or a list of {"field", "value"} pairs'


class _Scrubber:
    """Removes secret values from whatever a result is about to carry.

    A page can echo a password back (a debug page, a GET form's URL, a
    validation message). Long values are replaced wherever they appear;
    a value under four characters only where it stands alone, so a QA run
    that tests a too-short password still gets a readable page text.
    """

    def __init__(self, values: Any) -> None:
        pats: list[str] = []
        seen: set[str] = set()
        for v in sorted({str(v) for v in values if v not in (None, "")}, key=len, reverse=True):
            for form in (v, quote(v, safe=""), quote_plus(v)):
                if form in seen:
                    continue
                seen.add(form)
                if len(v) >= 4:
                    pats.append(re.escape(form))
                else:
                    pats.append(r"(?<![0-9A-Za-z])" + re.escape(form) + r"(?![0-9A-Za-z])")
        self._re = re.compile("|".join(pats)) if pats else None

    def text(self, s: str) -> str:
        return self._re.sub(MASK, s) if self._re is not None else s

    def walk(self, obj: Any, key: str = "") -> Any:
        if self._re is None:
            return obj
        if isinstance(obj, str):
            return obj if key in _STRUCT_KEYS else self._re.sub(MASK, obj)
        if isinstance(obj, dict):
            return {k: self.walk(v, k) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.walk(v, key) for v in obj]
        return obj


# -- schema: what the page script returned, made safe to trust ----------------

def _clean_options(raw: Any) -> list[list[str]]:
    out: list[list[str]] = []
    if not isinstance(raw, list):
        return out
    for o in raw[:MAX_OPTIONS]:
        if isinstance(o, str):
            out.append([_s(o, 80)])
        elif isinstance(o, list) and o and all(isinstance(x, str) for x in o[:2]):
            out.append([_s(x, 80) for x in o[:2]])
    return out


def _clean_field(raw: Any, form: int) -> dict | None:
    if not isinstance(raw, dict):
        return None
    ref = raw.get("ref")
    if not isinstance(ref, str) or not _REF_RE.match(ref) or ref[0] != "f":
        return None
    f: dict[str, Any] = {
        "ref": ref,
        "form": form,
        "label": _s(raw.get("label"), LABEL_CHARS),
        "type": _s(raw.get("type"), 24) or "text",
    }
    for k in ("name", "id", "ph", "aria", "hint", "opt", "group"):
        v = raw.get(k)
        if isinstance(v, str) and v:
            f[k] = _s(v, 200)
    for k in ("required", "readonly", "multiple", "secret", "frame", "empty", "checked"):
        if raw.get(k) is True:
            f[k] = True
    # A password is a secret whatever the script said, and so is a text box
    # that holds one by its name (a "show password" toggle changes the type).
    if f["type"] == "password" or (f["type"] in _TYPED and any(
            _SECRET_RE.search(str(f.get(k) or "")) for k in ("name", "id", "label"))):
        f["secret"] = True
    v = raw.get("value")
    if not f.get("secret"):
        if isinstance(v, str) and v:
            f["value"] = _s(v, VALUE_CHARS)
        elif isinstance(v, list):
            vals = [_s(x, VALUE_CHARS) for x in v[:10] if isinstance(x, str)]
            if vals:
                f["value"] = vals
    if f["type"] in ("select", "radio"):
        f["options"] = _clean_options(raw.get("options"))
        more = _int(raw.get("more"))
        if more:
            f["more"] = more
    return f


def _clean_submits(raw: Any) -> list[dict]:
    out: list[dict] = []
    if not isinstance(raw, list):
        return out
    for b in raw[:16]:
        if not isinstance(b, dict):
            continue
        ref = b.get("ref")
        if not isinstance(ref, str) or not _REF_RE.match(ref) or ref[0] != "s":
            continue
        e: dict[str, Any] = {"ref": ref, "text": _s(b.get("text"), 60)}
        if b.get("kind") == "button":
            e["kind"] = "button"
        for k in ("disabled", "frame"):
            if b.get(k) is True:
                e[k] = True
        out.append(e)
    return out


def _clean_fields(raw: Any, form: int) -> list[dict]:
    out: list[dict] = []
    if isinstance(raw, list):
        for item in raw[: MAX_FIELDS * 2]:
            f = _clean_field(item, form)
            if f is not None:
                out.append(f)
    return out


def _clean_schema(raw: Any) -> dict | None:
    """The scan script's reply as a structure the rest of the module can
    index without checking: anything malformed is dropped, not trusted."""
    if not isinstance(raw, dict):
        return None
    forms: list[dict] = []
    for i, fr in enumerate(raw.get("forms") if isinstance(raw.get("forms"), list) else []):
        if not isinstance(fr, dict):
            continue
        idx = _int(fr.get("form"), i)
        head: dict[str, Any] = {
            "form": idx,
            "id": _s(fr.get("id"), 80),
            "name": _s(fr.get("name"), 80),
            "action": _s(fr.get("action"), 200),
            "method": _s(fr.get("method"), 10) or "get",
            "fields": _clean_fields(fr.get("fields"), idx),
            "submits": _clean_submits(fr.get("submits")),
            "more": _int(fr.get("more")),
            "stub": fr.get("stub") is True,
            "n": _int(fr.get("n")),
        }
        forms.append(head)
    loose = raw.get("loose") if isinstance(raw.get("loose"), dict) else {}
    return {
        "url": _s(raw.get("url"), 2000),
        "title": _s(raw.get("title"), 200),
        "forms": forms,
        "loose_fields": _clean_fields(loose.get("fields"), -1),
        "loose_submits": _clean_submits(loose.get("submits")),
        "loose_more": _int(loose.get("more")),
        "captcha": raw.get("captcha") is True,
        "xo": _int(raw.get("xo")),
        "truncated": raw.get("truncated") is True,
        "missing": raw.get("missing") is True,
        "hi_f": _int(raw.get("hi_f")),
        "hi_s": _int(raw.get("hi_s")),
    }


def _clean_probe(raw: Any) -> dict | None:
    if not isinstance(raw, dict) or not isinstance(raw.get("url"), str):
        return None
    return {"url": raw["url"], "ready": _s(raw.get("ready"), 20),
            "t0": _s(raw.get("t0"), 40), "sig": _s(raw.get("sig"), 200),
            "busy": _int(raw.get("busy")), "off": raw.get("off") is True}


def _clean_errors(raw: Any) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    if not isinstance(raw, list):
        return out
    for e in raw:
        if len(out) >= MAX_ERRORS:
            break
        if not isinstance(e, dict):
            continue
        msg = _s(e.get("message"), 240).strip()
        if not msg:
            continue
        item: dict[str, Any] = {}
        ref = e.get("ref")
        if isinstance(ref, str) and _REF_RE.match(ref):
            item["ref"] = ref
        label = _s(e.get("label"), LABEL_CHARS)
        if label:
            item["label"] = label
        item["message"] = msg
        key = (item.get("ref", ""), msg.casefold())
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _groups(schema: dict) -> dict[int, list[dict]]:
    """Field lists by form index; the fields outside any form are ``-1``."""
    out: dict[int, list[dict]] = {}
    for fr in schema["forms"]:
        if not fr["stub"]:
            out[fr["form"]] = fr["fields"]
    if schema["loose_fields"]:
        out[-1] = schema["loose_fields"]
    return out


def _all_fields(schema: dict) -> list[dict]:
    return [f for fields in _groups(schema).values() for f in fields]


def _all_submits(schema: dict) -> list[tuple[int, dict]]:
    out = [(fr["form"], b) for fr in schema["forms"] for b in fr["submits"]]
    out.extend((-1, b) for b in schema["loose_submits"])
    return out


def _has_controls(schema: dict) -> bool:
    return bool(_all_fields(schema) or _all_submits(schema))


def _form_head(schema: dict, idx: int) -> dict | None:
    for fr in schema["forms"]:
        if fr["form"] == idx:
            return fr
    return None


def _forms_brief(schema: dict) -> str:
    parts = []
    for fr in schema["forms"]:
        tag = fr["id"] or fr["name"]
        parts.append(f"{fr['form']}" + (f" ({tag})" if tag else ""))
    if not parts:
        return "the page has no form"
    return "the page has " + ", ".join(parts)


def _field_label(f: dict) -> str:
    return f.get("label") or f.get("name") or f["ref"]


def _shape_field(f: dict) -> dict:
    """One field as an agent sees it: no false or empty keys."""
    out: dict[str, Any] = {"ref": f["ref"], "label": f.get("label", "")}
    name = f.get("name")
    if name and name != out["label"]:
        out["name"] = name
    out["type"] = f["type"]
    for k in ("multiple", "required", "readonly"):
        if f.get(k):
            out[k] = True
    if f.get("secret"):
        if not f.get("empty"):
            out["filled"] = True
    elif f.get("value"):
        out["value"] = f["value"]
    if f.get("checked"):
        out["checked"] = True
    if f["type"] in ("select", "radio"):
        out["options"] = [o[0] or (o[1] if len(o) > 1 else "") for o in f.get("options", [])]
        if f.get("more"):
            out["more"] = f["more"]
    if f.get("hint"):
        out["hint"] = f["hint"]
    return out


def _shape_submits(subs: list[dict]) -> list[dict]:
    out = []
    for b in subs:
        e: dict[str, Any] = {"ref": b["ref"], "text": b["text"]}
        if b.get("kind"):
            e["kind"] = b["kind"]
        if b.get("disabled"):
            e["disabled"] = True
        out.append(e)
    return out


def _shape_form(fr: dict) -> dict:
    out: dict[str, Any] = {"form": fr["form"]}
    if fr["id"]:
        out["id"] = fr["id"]
    if fr["name"]:
        out["name"] = fr["name"]
    out["action"] = fr["action"]
    out["method"] = fr["method"]
    out["fields"] = [_shape_field(f) for f in fr["fields"]]
    out["submits"] = _shape_submits(fr["submits"])
    if fr["more"]:
        out["more"] = fr["more"]
    return out


# -- matching: keys to fields, in Python so it is testable without a browser --

@dataclass
class _Assign:
    """One key resolved to one field. The value stays out of ``repr``."""

    key: str
    field: dict = dc_field(repr=False)
    value: Any = dc_field(repr=False, default=None)

    @property
    def ref(self) -> str:
        return self.field["ref"]


def _levels(key: str, fields: list[dict]) -> tuple[list[dict], str]:
    """The fields ``key`` names at the first level that names any.

    Order: ref, exact name, exact id, label (exact, then starts with, then
    contains; case and spacing ignored), placeholder / aria-label contains,
    and last the name or id compared as identifiers (``First Name`` finds
    ``first_name``).
    """
    k = key.strip()
    if not k:
        return [], ""
    if _REF_RE.match(k):
        hit = [f for f in fields if f["ref"] == k]
        if hit:
            return hit, "ref"
    hit = [f for f in fields if f.get("name") == k]
    if hit:
        return hit, "name"
    hit = [f for f in fields if f.get("id") == k]
    if hit:
        return hit, "id"
    nk = _norm(k)
    if nk:
        labels = [(_norm(f.get("label")), f) for f in fields]
        for level, test in (
            ("label", lambda lab: lab == nk),
            ("label_prefix", lambda lab: lab.startswith(nk)),
            ("label_contains", lambda lab: nk in lab),
        ):
            hit = [f for lab, f in labels if lab and test(lab)]
            if hit:
                return hit, level
        hit = [f for f in fields if nk in _norm(f.get("ph")) or nk in _norm(f.get("aria"))]
        if hit:
            return hit, "hint"
    ik = _ident(k)
    if ik:
        hit = [f for f in fields if ik in (_ident(f.get("name")), _ident(f.get("id")))]
        if hit:
            return hit, "ident"
    return [], ""


def _box_group(key: str, value: Any, fields: list[dict]) -> list[dict]:
    """The checkboxes ``key`` names as one group, when ``value`` lists the
    boxes to tick: they share a name, or a fieldset legend."""
    if not isinstance(value, (list, tuple)) and not (
            isinstance(value, str) and _as_bool(value) is None):
        return []
    k = key.strip()
    boxes = [f for f in fields if f["type"] == "checkbox"]
    hit = [f for f in boxes if f.get("name") == k]
    if len(hit) < 2:
        nk = _norm(k)
        hit = [f for f in boxes if nk and _norm(f.get("group")) == nk]
    if len(hit) < 2:
        ik = _ident(k)
        hit = [f for f in boxes if ik and _ident(f.get("name")) == ik]
    return hit if len(hit) >= 2 else []


def _candidates(fields: list[dict]) -> list[dict]:
    out = []
    for f in fields[:MAX_CANDIDATES]:
        c: dict[str, Any] = {"ref": f["ref"], "label": _field_label(f)}
        if f["form"] >= 0:
            c["form"] = f["form"]
        out.append(c)
    return out


def match_fields(fields: dict, schema_fields: list[dict]) -> tuple[list[_Assign], list[dict]]:
    """Resolve each key of ``fields`` to one field of the schema.

    Returns ``(assignments, skipped)``. A key that names no field, or names
    several at its best level, is skipped with the reason (and the
    candidates, so the caller can retry by ref). A list given to a group of
    same-named checkboxes becomes one assignment per box.
    """
    plan: list[_Assign] = []
    skipped: list[dict] = []
    taken: dict[str, str] = {}

    def take(key: str, f: dict, value: Any) -> None:
        prior = taken.get(f["ref"])
        if prior is not None:
            skipped.append({"key": key, "why": f"names the same field as {prior!r} ({f['ref']})"})
            return
        taken[f["ref"]] = key
        plan.append(_Assign(key=key, field=f, value=value))

    for key, value in fields.items():
        if not str(key).strip():
            skipped.append({"key": str(key), "why": "empty key"})
            continue
        boxes = _box_group(key, value, schema_fields)
        if boxes:
            wanted = list(value) if isinstance(value, (list, tuple)) else [
                p.strip() for p in str(value).split(",") if p.strip()]
            names = {_norm(w) for w in wanted if _text(w) is not None}
            found: set[str] = set()
            for f in boxes:
                mine = {_norm(f.get("label")), _norm(f.get("opt"))} - {""}
                hit = mine & names
                found |= hit
                take(key, f, bool(hit))
            lost = sorted(names - found)
            if lost:
                skipped.append({"key": key, "why": "no checkbox " + ", ".join(repr(x) for x in lost),
                                "candidates": _candidates(boxes)})
            continue
        hit, _level = _levels(key, schema_fields)
        if not hit:
            why = "no field matches"
            if _REF_RE.match(key.strip()):
                why = "unknown ref (the page changed since it was listed?): inspect again"
            skipped.append({"key": key, "why": why})
        elif len(hit) > 1:
            skipped.append({"key": key, "why": f"ambiguous: {len(hit)} fields match; use a ref",
                            "candidates": _candidates(hit)})
        else:
            take(key, hit[0], value)
    return plan, skipped


def _plan(fields: dict, schema: dict, scope: int | None) -> tuple[list[_Assign], list[dict], int | None]:
    """Match against one form when asked, else the whole page -- and when
    the page-wide match is ambiguous, against the form the keys fit best."""
    groups = _groups(schema)
    if scope is not None:
        plan, skipped = match_fields(fields, groups.get(scope, []))
        return plan, skipped, scope
    plan, skipped = match_fields(fields, _all_fields(schema))
    if len(groups) > 1 and any(s.get("candidates") for s in skipped):
        scored = {idx: match_fields(fields, flds) for idx, flds in groups.items()}
        best = max(len(p) for p, _ in scored.values())
        winners = [idx for idx, (p, _) in scored.items() if len(p) == best]
        if best > len(plan) and len(winners) == 1:
            p, s = scored[winners[0]]
            return p, s, winners[0]
    return plan, skipped, None


def _opt_match(options: list[list[str]], text: str) -> bool:
    n = _norm(text)
    return any(n == _norm(x) for o in options for x in o)


def _coerce(f: dict, value: Any) -> tuple[Any, str]:
    """``value`` as the page script wants it for this field, or why not.

    Values arrive as strings from callers with a strict schema, so a
    checkbox takes "true"/"no"/"1", a yes/no radio pair takes the same,
    and a multi-select takes "a, b" when that is not one option's name.
    """
    t = f["type"]
    if t == "file":
        return None, "file inputs are not supported"
    if f.get("readonly"):
        return None, "the field is read-only"
    if t == "checkbox":
        b = _as_bool(value)
        if b is None and isinstance(value, str) and _norm(value) and _norm(value) in (
                _norm(f.get("label")), _norm(f.get("opt"))):
            b = True
        if b is None:
            return None, "a checkbox takes true or false"
        return b, ""
    if t == "radio":
        options = f.get("options", [])
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                return None, "a radio group takes one option"
            value = value[0]
        s = _text(value)
        if s is None:
            return None, "a radio group takes the option's text"
        if not isinstance(value, bool) and _opt_match(options, s):
            return s, ""
        b = _as_bool(value)
        if b is not None:
            if len(options) == 1 and not f.get("more"):
                if b:
                    return True, ""
                return None, "a single radio button cannot be switched off"
            words = _TRUE if b else _FALSE
            for o in options:
                if any(_norm(x) in words for x in o):
                    return o[0] or o[-1], ""
        return s, ""
    if t == "select":
        options = f.get("options", [])
        if f.get("multiple"):
            items = list(value) if isinstance(value, (list, tuple)) else [value]
            out: list[str] = []
            for item in items:
                s = _text(item)
                if s is None:
                    return None, "a multi-select takes a list of option texts"
                if "," in s and not f.get("more") and not _opt_match(options, s):
                    parts = [p.strip() for p in s.split(",") if p.strip()]
                    if parts and all(_opt_match(options, p) for p in parts):
                        out.extend(parts)
                        continue
                if s != "" or len(items) > 1:
                    out.append(s)
            return out, ""
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                return None, "this select takes one option"
            value = value[0]
        s = _text(value)
        if s is None:
            return None, "a select takes the option's text"
        return s, ""
    s = _text(value)
    if s is None:
        return None, "the field takes text"
    return s, ""


def _emptied(value: Any) -> bool:
    """The caller set this field to nothing on purpose."""
    return value in ("", False) or value == []


# -- expect: QA assertions on the page after the action -----------------------

def _expect_list(value: Any) -> list[str] | None:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value):
        return list(value)
    return None


def _expect_needles(expect: Any) -> list[str]:
    out: list[str] = []
    if isinstance(expect, dict):
        for k in ("text", "text_contains", "text_absent"):
            for n in _expect_list(expect.get(k)) or []:
                if n not in out:
                    out.append(n)
    return out


def _expect_waits(expect: Any, *, url: str, has: dict[str, bool]) -> bool:
    """True while a positive check (a text, a URL part) is not met yet.

    Those are the checks time can still satisfy: a page that answers late
    shows the text late. A check that something is absent, or one that
    cannot be run, gains nothing from waiting.
    """
    if not isinstance(expect, dict):
        return False
    for key in ("text", "text_contains"):
        for n in _expect_list(expect.get(key)) or []:
            if not has.get(n, False):
                return True
    for n in _expect_list(expect.get("url_contains")) or []:
        if n.casefold() not in url.casefold():
            return True
    return False


def _expect_positive(expect: Any) -> bool:
    """True when ``expect`` names something that must appear."""
    return isinstance(expect, dict) and any(
        _expect_list(expect.get(k)) for k in ("text", "text_contains", "url_contains"))


def _check_expect(expect: Any, *, url: str, has: dict[str, bool], errors: list[dict]) -> tuple[bool, list[str]]:
    """Evaluate ``expect`` against what the page showed.

    ``text`` / ``text_contains`` (a string or a list: each must appear,
    case-insensitive), ``text_absent`` (none may appear), ``url_contains``
    (each must appear in the URL), ``no_errors`` (true: the page shows no
    validation error). An unknown key fails, so a typo cannot pass a check.
    """
    failed: list[str] = []
    if not isinstance(expect, dict):
        return False, ["expect must be an object"]
    for key, value in expect.items():
        if key in ("text", "text_contains", "text_absent"):
            needles = _expect_list(value)
            if needles is None:
                failed.append(f"{key}: takes a string or a list of strings")
                continue
            for n in needles:
                present = has.get(n, False)
                if key == "text_absent" and present:
                    failed.append(f"text_absent: {n!r} is on the page")
                elif key != "text_absent" and not present:
                    failed.append(f"{key}: {n!r} not found")
        elif key == "url_contains":
            needles = _expect_list(value)
            if needles is None:
                failed.append("url_contains: takes a string or a list of strings")
                continue
            for n in needles:
                if n.casefold() not in url.casefold():
                    failed.append(f"url_contains: {n!r} not in {_s(url, 200)}")
        elif key == "no_errors":
            if value is True and errors:
                failed.append(f"no_errors: the page shows {len(errors)} error(s)")
            elif not isinstance(value, bool):
                failed.append("no_errors: takes true")
        else:
            failed.append(f"unknown check {key!r}")
    return not failed, failed


# -- the manager --------------------------------------------------------------

@dataclass
class _Tab:
    """One open form tab: which browser it lives in, and what happened on it."""

    id: str
    client: Any = dc_field(repr=False)
    lease: Any = dc_field(repr=False, default=None)
    last_used: float = 0.0
    touched: float = 0.0     # last time any verb reached the sidecar for this tab
    fresh: bool = True       # no page read on it yet: a failure closes it
    dead: bool = False       # the browser lost it
    blocked: bool = False    # a navigation on it met a bot wall
    errored: bool = False    # the transport failed under it
    flagged: str = ""        # a bot verdict waiting for the page read to confirm it
    hi_f: int = 0            # ref high-water marks, so refs never repeat on a tab
    hi_s: int = 0
    owner: str = ""          # optional tenant/session owner for multi-tenant tab isolation
    #: Secret values typed on this tab. Kept (in memory only, out of repr)
    #: for the tab's life: a later page may show one back, and a later
    #: call's result must not carry it.
    secrets: list = dc_field(default_factory=list, repr=False)
    lock: asyncio.Lock = dc_field(default_factory=asyncio.Lock, repr=False)

    def scrubber(self) -> "_Scrubber":
        return _Scrubber(self.secrets)


class FormManager:
    """Inspect, fill and submit web forms on browser tabs that stay open.

    A call with ``url`` opens a new tab and returns its id as ``tab``; a
    call with ``tab`` continues on that tab without navigating, which is
    how a multi-step form is done (fill step one with ``submit=True``, then
    inspect or fill step two on the same tab). Passing both navigates that
    tab.
    """

    def __init__(self, *, client_for: Callable[[], Any], pool: Any = None, mode: str = "fast",
                 allow_domains: list[str] | None = None, idle_s: float = 600.0,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 keepalive_s: float = 20.0, screenshot_dir: str = "") -> None:
        m = (mode or "fast").strip().lower()
        if m not in _MODES:
            raise ValueError(f"mode must be fast or human, got {mode!r}")
        self._client_for = client_for
        self._pool = pool
        self._mode = m
        self._allow = [d.strip().lower().lstrip("*").lstrip(".")
                       for d in (allow_domains or []) if d and d.strip()]
        self._idle_s = float(idle_s)
        self._clock = clock
        self._sleep = sleep
        self._screenshot_dir = str(screenshot_dir or "").strip()
        #: Seconds between keepalive rounds; 0 turns the task off.
        self._keepalive_s = float(keepalive_s)
        self._keeper: asyncio.Task | None = None
        self._tabs: dict[str, _Tab] = {}
        #: Hosts where a bot verdict turned out to be a page with a form.
        self._form_hosts: set[str] = set()

    def __repr__(self) -> str:
        return f"FormManager(mode={self._mode!r}, tabs={len(self._tabs)})"

    # -- public API -----------------------------------------------------------

    async def inspect(self, url: str = "", *, tab: str = "", warm: bool = False,
                      form: int | str | None = None, owner: str = "") -> dict:
        """List the forms on a page and every field a person could fill in.

        Returns ``{"ok", "tab", "url", "title", "forms": [{"form", "id"?,
        "name"?, "action", "method", "fields": [...], "submits": [...]}],
        "loose_fields", "loose_submits"?, "captcha", "iframes_cross_origin",
        "truncated"?, "note"?}``. ``form`` (an index, an id or a name)
        returns only that form.
        """
        return await self._guard(self._inspect(url, tab, warm, form, owner=owner))

    async def fill(self, fields: Any, *, url: str = "", tab: str = "",
                   form: int | str | None = None, submit: bool = False, submit_ref: str = "",
                   mode: str = "", warm: bool = False, wait_ms: int = 5000,
                   expect: dict | None = None, screenshot: str = "", owner: str = "") -> dict:
        """Set many fields in one call, and submit only when asked.

        ``fields`` maps a key to a value, or is a list of
        ``{"field": key, "value": value}`` pairs. A key is a ref (``f3``), a
        name, an id, a label or a placeholder. Returns ``{"ok", "tab", "url",
        "filled", "skipped", "errors", "missing_required", "submitted",
        "result"?, "expect_ok"?, "expect_failed"?, "captcha"?, "note"?,
        "screenshot"?}``.

        After a submit the call waits (up to ``wait_ms``) for the next page,
        or for the page to change and hold still. ``expect`` checks what
        came back (``text`` / ``text_contains``, ``text_absent``,
        ``url_contains``, ``no_errors``), and a text or URL it names is also
        waited for, which is what a page that answers late needs.
        """
        return await self._guard(self._fill(
            fields, url, tab, form, submit, submit_ref, mode, warm, wait_ms, expect, screenshot,
            owner=owner))

    async def fill_many(self, url: str, records: list, *, form: int | str | None = None,
                        submit: bool = True, mode: str = "", warm: bool = False,
                        wait_ms: int = 5000, expect: dict | None = None,
                        stop_on_error: bool = True, limit: int = 50, owner: str = "") -> dict:
        """Data entry: one submission of the form at ``url`` per record.

        Returns ``{"ok", "total", "submitted", "failed", "rows": [{"index",
        "ok", "submitted", "url", "errors", "expect_ok"?}], "elapsed_s"}``.
        The tab is opened and closed inside the call.
        """
        return await self._guard(self._fill_many(
            url, records, form, submit, mode, warm, wait_ms, expect, stop_on_error, limit,
            owner=owner))

    async def close_tab(self, tab: str, *, owner: str = "") -> dict:
        """Close one form tab and hand back its warm session, if it had one."""
        return await self._guard(self._close_tab(tab, owner=owner))

    async def close(self) -> None:
        """Close every open tab and release every lease. Never raises."""
        keeper, self._keeper = self._keeper, None
        if keeper is not None and keeper is not asyncio.current_task():
            keeper.cancel()
            try:
                await keeper
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        for rec in list(self._tabs.values()):
            try:
                await self._close(rec)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 -- shutdown is best effort
                log.debug("forms: closing %s failed: %s", rec.id, type(exc).__name__)

    # -- guard ----------------------------------------------------------------

    async def _guard(self, coro: Awaitable[dict]) -> dict:
        """Run one public call; a failure becomes a result, never an exception."""
        try:
            return await coro
        except asyncio.CancelledError:
            raise
        except SidecarUnavailable as exc:
            await self._drop_errored()
            return _err(f"browser unavailable: {_s(exc, 300)}")
        except Exception as exc:  # noqa: BLE001 -- the contract is "returns a dict"
            # The type only: a message may quote a script, and a script carries values.
            log.debug("forms: call failed with %s", type(exc).__name__)
            await self._drop_errored()
            return _err(f"form tool failed: {type(exc).__name__}")

    async def _drop_errored(self) -> None:
        for rec in [r for r in self._tabs.values() if r.errored]:
            try:
                await self._close(rec, send=False)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                self._tabs.pop(rec.id, None)

    # -- tabs -----------------------------------------------------------------

    async def _base_client(self) -> Any:
        client = self._client_for()
        if isawaitable(client):
            client = await client
        return client

    async def _lease(self, host: str) -> Any:
        pool = self._pool
        if pool is None or getattr(pool, "enabled", True) is False:
            return None
        try:
            lease = await pool.acquire(host)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 -- a pool that fails is a pool with no session
            log.debug("forms: warm pool acquire failed: %s", type(exc).__name__)
            return None
        if lease is not None and getattr(lease, "client", None) is None:
            await self._release(lease, "error")
            return None
        return lease

    async def _release(self, lease: Any, outcome: str) -> None:
        if lease is None or self._pool is None:
            return
        try:
            await self._pool.release(lease, outcome)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.debug("forms: warm pool release failed: %s", type(exc).__name__)

    async def _close(self, rec: _Tab, *, send: bool = True) -> None:
        """Forget a tab, close it in the browser, and settle its lease with
        what the site said to it."""
        if self._tabs.get(rec.id) is rec:
            del self._tabs[rec.id]
        if send and not rec.errored:
            try:
                await rec.client.call("close_tab", {"tab_id": rec.id}, timeout=15.0)
            except asyncio.CancelledError:
                raise
            except SidecarUnavailable:
                rec.errored = True
            except Exception as exc:  # noqa: BLE001
                log.debug("forms: close_tab %s failed: %s", rec.id, type(exc).__name__)
        lease, rec.lease = rec.lease, None
        if lease is not None:
            outcome = "error" if rec.errored else ("block" if rec.blocked else "pass")
            await self._release(lease, outcome)

    async def _reap(self) -> None:
        """Close tabs nobody has used for ``idle_s``."""
        now = self._clock()
        for rec in list(self._tabs.values()):
            if now - rec.last_used > self._idle_s and not rec.lock.locked():
                log.debug("forms: closing idle tab %s", rec.id)
                await self._close(rec)

    async def _make_room(self) -> bool:
        while len(self._tabs) >= MAX_TABS:
            idle = [r for r in self._tabs.values() if not r.lock.locked()]
            if not idle:
                return False
            await self._close(min(idle, key=lambda r: r.last_used))
        return True

    def _ensure_keeper(self) -> None:
        if self._keepalive_s <= 0 or (self._keeper is not None and not self._keeper.done()):
            return
        try:
            self._keeper = asyncio.get_running_loop().create_task(self._keep())
        except RuntimeError:
            self._keeper = None

    async def _keep(self) -> None:
        """While tabs are open: close the ones idle past ``idle_s`` (a lease
        must not wait for some later call to come back), and touch the rest
        so the sidecar's own idle sweep leaves them alone."""
        try:
            while self._tabs:
                await asyncio.sleep(self._keepalive_s)
                await self._reap()
                now = self._clock()
                for rec in list(self._tabs.values()):
                    if rec.lock.locked() or now - rec.touched < self._keepalive_s:
                        continue
                    try:
                        async with rec.lock:
                            # Closed while this waited: a verb would re-create it blank.
                            if self._tabs.get(rec.id) is rec:
                                await self._call(rec, "eval", {"tab_id": rec.id, "js": _JS_PING},
                                                 timeout=15.0)
                    except SidecarUnavailable:
                        await self._close(rec, send=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 -- a keepalive never takes anything down
            log.debug("forms: keepalive stopped: %s", type(exc).__name__)

    async def _close_tab(self, tab: str, *, owner: str = "") -> dict:
        await self._reap()
        rec = self._tabs.get((tab or "").strip())
        if rec is None or (rec.owner and owner != rec.owner):
            return _err(f"unknown tab {_s(tab, 40)!r}: it is closed already")
        async with rec.lock:
            await self._close(rec)
        return {"ok": True, "tab": rec.id, "closed": True}

    async def _call(self, rec: _Tab, verb: str, params: dict, *, timeout: float | None = None) -> dict:
        """One sidecar verb on a tab. A transport failure marks the tab and
        propagates; anything else comes back as a dict."""
        try:
            reply = await rec.client.call(verb, params, timeout=timeout)
        except SidecarUnavailable:
            rec.errored = True
            raise
        rec.touched = self._clock()
        if not isinstance(reply, dict):
            return {"ok": False, "error": "malformed reply from the browser"}
        return reply

    async def _eval(self, rec: _Tab, js: str, *, timeout: float = EVAL_TIMEOUT_S) -> tuple[Any, str]:
        """Run a page script: ``(result, "")`` or ``(None, why)``."""
        reply = await self._call(rec, "eval", {"tab_id": rec.id, "js": js}, timeout=timeout)
        if reply.get("blank_page"):
            return None, _BLANK
        if reply.get("ok") is False:
            return None, _s(reply.get("error"), 300) or "the page script failed"
        return reply.get("result"), ""

    async def _probe(self, rec: _Tab) -> dict | None:
        res, err = await self._eval(rec, _script("probe", {}, _JS_PROBE, lib=False, probe=True))
        return None if err else _clean_probe(res)

    async def _enter(self, url: str, tab: str, warm: bool, *, owner: str = "") -> tuple[_Tab | None, dict]:
        """The tab a call works on: ``(tab, meta)``, or ``(None, error)``.

        Nothing is navigated here; a new tab only exists as a record until
        the caller, holding its lock, sends it somewhere.
        """
        await self._reap()
        if not url and not tab:
            return None, _err("pass url (open a page) or tab (continue on an open one)")
        if url:
            why = _url_refusal(url, self._allow)
            if why:
                return None, _err(why)
        meta: dict[str, Any] = {}
        if tab:
            rec = self._tabs.get(tab)
            if rec is None or (rec.owner and owner != rec.owner):
                return None, _err(f"unknown tab {_s(tab, 40)!r}: it was closed or it expired; "
                                  "pass url to open the page again")
            rec.last_used = self._clock()
            if warm:
                meta["warm"] = rec.lease is not None
                if rec.lease is None:
                    meta["warm_note"] = "this tab is not on a warm session; open a new one with url"
            return rec, meta

        lease = None
        if warm:
            lease = await self._lease(_host(url))
            meta["warm"] = lease is not None
            if lease is None:
                meta["warm_note"] = "no warm session available"
        try:
            client = lease.client if lease is not None else await self._base_client()
            kind = await client.backend_kind()
            if kind != "patchright":
                await self._release(lease, "pass" if kind else "error")
                return None, _err(
                    "form tools need the patchright browser backend "
                    f"(this one is {kind or 'not answering'}): the engine has no input path")
            if not await self._make_room():
                await self._release(lease, "pass")
                return None, _err(
                    f"all {MAX_TABS} browser tabs are busy; close an idle tab or retry shortly")
        except asyncio.CancelledError:
            if lease is not None:
                try:
                    await asyncio.shield(self._release(lease, "error"))
                except Exception:  # noqa: BLE001
                    pass
            raise
        except Exception as exc:  # noqa: BLE001
            await self._release(lease, "error")
            return None, _err(f"browser unavailable: {type(exc).__name__}: {_s(exc, 200)}")
        now = self._clock()
        rec = _Tab(id="form-" + secrets.token_hex(5), client=client, lease=lease,
                   last_used=now, touched=now, owner=owner)
        self._tabs[rec.id] = rec
        self._ensure_keeper()
        log.debug("forms: opened tab %s (warm=%s)", rec.id, lease is not None)
        return rec, meta

    def _blocked(self, rec: _Tab, reason: str) -> dict:
        out: dict[str, Any] = {"ok": False, "blocked": True, "reason": reason}
        if rec.lease is None:
            out["hint"] = _WARM_HINT
        else:
            out["hint"] = "the warm session was refused too: the site blocks automated browsers"
            sid = getattr(rec.lease, "session_id", "")
            if isinstance(sid, str) and sid:
                out["warm_session"] = sid
        return out

    async def _fail(self, rec: _Tab, result: dict) -> dict:
        """An error on a tab: a tab that never showed a page (or lost it) is
        closed; one that did stays open and the result names it."""
        if rec.fresh or rec.dead:
            await self._close(rec)
        else:
            result["tab"] = rec.id
        return result

    async def _navigate(self, rec: _Tab, url: str) -> dict | None:
        """``goto`` on the tab. None when the page is there to read."""
        reply = await self._call(rec, "goto", {"tab_id": rec.id, "url": url,
                                               "timeout_ms": NAV_TIMEOUT_MS}, timeout=GOTO_TIMEOUT_S)
        rec.flagged = ""
        if reply.get("bot_detected"):
            reason = _s(reply.get("bot_reason"), 120) or "bot_wall"
            if reason.startswith("domain_blocked") and _host(url) in self._form_hosts:
                # The sidecar stopped going there after a verdict this module
                # already read as a form page: load it from inside the tab.
                if await self._soft_nav(rec, url):
                    rec.flagged = reason
                    return None
            elif not reason.startswith(_HARD_VERDICTS):
                # A short page with a CAPTCHA widget or one of the detector's
                # words is a wall to a reader and may be a form to us. The
                # page read decides (see _arrive).
                rec.flagged = reason
                return None
            rec.blocked = True
            return self._blocked(rec, reason)
        if reply.get("ok") is False:
            return _err("navigation failed: " + (_s(reply.get("error"), 300) or "unknown error"))
        return None

    async def _soft_nav(self, rec: _Tab, url: str, budget_s: float = SOFT_NAV_BUDGET_S) -> bool:
        """Load ``url`` from inside the tab (no ``goto``, so no cooldown).
        True once a document is loaded there."""
        before = await self._probe(rec)
        res, err = await self._eval(rec, _script("nav", {"url": url}, _JS_NAV, lib=False))
        if not err and isinstance(res, dict) and res.get("ok") is False:
            return False
        start = self._clock()
        slept = 0.0
        while True:
            p = await self._probe(rec)
            if p is not None and p["ready"] == "complete" and not p["url"].startswith("about:"):
                if before is None or p["t0"] != before["t0"] or p["url"] != before["url"]:
                    return True
            if max(self._clock() - start, slept) >= budget_s:
                return False
            await self._sleep(POLL_S)
            slept += POLL_S

    async def _scan(self, rec: _Tab, form: int | str | None, *, wait: bool = False) -> tuple[dict | None, str]:
        """Read the page's forms: ``(schema, "")`` or ``(None, why)``.

        With ``wait`` (a page that was just loaded) a read that finds no
        control is repeated for a moment: a script-built form may not be
        there at the load event.
        """
        tries = SCAN_RETRIES if wait else 1
        schema: dict | None = None
        err = ""
        for attempt in range(tries + 1):
            args = {"form": form, "max_fields": MAX_FIELDS, "max_options": MAX_OPTIONS,
                    "max_submits": MAX_SUBMITS, "label_max": LABEL_CHARS,
                    "value_max": VALUE_CHARS, "base_f": rec.hi_f, "base_s": rec.hi_s}
            res, err = await self._eval(rec, _script("scan", args, _JS_SCAN))
            if err == _BLANK:
                rec.dead = True
                return None, ("the tab is blank: the browser lost it or the page never loaded; "
                              "pass url to open the page again")
            if not err:
                schema = _clean_schema(res)
                if schema is None:
                    err = "the page script returned no schema"
                else:
                    rec.hi_f = max(rec.hi_f, schema["hi_f"])
                    rec.hi_s = max(rec.hi_s, schema["hi_s"])
                    if not wait or _has_controls(schema):
                        return schema, ""
            if attempt < tries:
                await self._sleep(SCAN_RETRY_S)
        if schema is not None:
            return schema, ""
        return None, "could not read the page: " + err

    async def _arrive(self, rec: _Tab, url: str, form: int | str | None, meta: dict) -> tuple[dict | None, dict | None]:
        """Navigate when asked, read the page, and settle a pending bot
        verdict: ``(schema, None)`` or ``(None, error)``."""
        if url:
            bad = await self._navigate(rec, url)
            if bad is not None:
                return None, await self._fail(rec, bad)
        schema, err = await self._scan(rec, form, wait=bool(url))
        if schema is None:
            return None, await self._fail(rec, _err(err))
        why = _url_refusal(schema["url"], self._allow)
        if why:
            return None, await self._fail(rec, _err("the tab is on a page form tools do not work on: " + why))
        if rec.flagged:
            reason, rec.flagged = rec.flagged, ""
            if not _has_controls(schema):
                rec.blocked = True
                return None, await self._fail(rec, self._blocked(rec, reason))
            if len(self._form_hosts) < 256:
                self._form_hosts.add(_host(schema["url"]))
            meta["note"] = (f"the browser flagged this page as a possible bot wall ({reason}); "
                            "it has a form, so it was read as a page")
        rec.fresh = False
        return schema, None

    # -- inspect --------------------------------------------------------------

    async def _inspect(self, url: str, tab: str, warm: bool, form: Any, *, owner: str = "") -> dict:
        url, tab = (url or "").strip(), (tab or "").strip()
        sel, bad = _form_arg(form)
        if bad:
            return _err(bad)
        rec, meta = await self._enter(url, tab, warm, owner=owner)
        if rec is None:
            return meta
        async with rec.lock:
            schema, fail = await self._arrive(rec, url, sel, meta)
            if schema is None:
                return rec.scrubber().walk(
                    {**(fail or {}), **{k: v for k, v in meta.items() if k.startswith("warm")}})
            rec.last_used = self._clock()
            if schema["missing"]:
                return rec.scrubber().walk(
                    _err(f"no form {sel!r} on this page: {_forms_brief(schema)}", tab=rec.id))
            out: dict[str, Any] = {"ok": True, "tab": rec.id, "url": schema["url"], "title": schema["title"]}
            out["forms"] = [_shape_form(fr) for fr in schema["forms"] if not fr["stub"]]
            out["loose_fields"] = [_shape_field(f) for f in schema["loose_fields"]]
            if schema["loose_fields"] and schema["loose_submits"]:
                out["loose_submits"] = _shape_submits(schema["loose_submits"])
            out["captcha"] = bool(schema["captcha"])
            out["iframes_cross_origin"] = schema["xo"]
            if schema["truncated"]:
                out["truncated"] = True
            notes = [meta["note"]] if meta.get("note") else []
            if not _has_controls(schema):
                notes.append("no fillable field found" + (
                    "; fields inside cross-origin iframes cannot be reached" if schema["xo"] else ""))
            if schema["truncated"]:
                notes.append(f"more than {MAX_FIELDS} fields: pass form to list one form at a time")
            if notes:
                out["note"] = "; ".join(notes)
            for k in ("warm", "warm_note"):
                if k in meta:
                    out[k] = meta[k]
            return rec.scrubber().walk(out)

    # -- fill -----------------------------------------------------------------

    def _mode_arg(self, mode: str) -> tuple[str, str]:
        m = (mode or "").strip().lower() or self._mode
        if m not in _MODES:
            return "", f"mode must be fast or human, got {_s(mode, 20)!r}"
        return m, ""

    async def _fill(self, fields: Any, url: str, tab: str, form: Any, submit: bool, submit_ref: str,
                    mode: str, warm: bool, wait_ms: int, expect: Any, screenshot: str,
                    *, owner: str = "") -> dict:
        url, tab = (url or "").strip(), (tab or "").strip()
        data, bad = normalize_fields(fields)
        if bad:
            return _err(bad)
        m, bad = self._mode_arg(mode)
        if bad:
            return _err(bad)
        sel, bad = _form_arg(form)
        if bad:
            return _err(bad)
        rec, meta = await self._enter(url, tab, warm, owner=owner)
        if rec is None:
            return meta
        async with rec.lock:
            schema, fail = await self._arrive(rec, url, sel, meta)
            if schema is None:
                return rec.scrubber().walk(
                    {**(fail or {}), **{k: v for k, v in meta.items() if k.startswith("warm")}})
            out = await self._fill_on(
                rec, data, schema, sel, submit=bool(submit), submit_ref=(submit_ref or "").strip(),
                mode=m, wait_ms=wait_ms, expect=expect, screenshot=(screenshot or "").strip())
            rec.last_used = self._clock()
        if meta.get("note"):
            out["note"] = meta["note"] + ("; " + out["note"] if out.get("note") else "")
        for k in ("warm", "warm_note"):
            if k in meta:
                out[k] = meta[k]
        return out

    async def _fill_on(self, rec: _Tab, data: dict, schema: dict, sel: int | str | None, *,
                       submit: bool, submit_ref: str, mode: str, wait_ms: int, expect: Any,
                       screenshot: str) -> dict:
        """Fill (and maybe submit) on a tab whose page was just read."""
        if schema["missing"]:
            return rec.scrubber().walk(
                _err(f"no form {sel!r} on this page: {_forms_brief(schema)}", tab=rec.id))
        scope: int | None = None
        if sel is not None:
            scope = next((fr["form"] for fr in schema["forms"] if not fr["stub"]), None)
        plan, skipped, scope = _plan(data, schema, scope)

        # Values as the page script takes them; what cannot be set is skipped.
        items: list[dict] = []
        ready: list[_Assign] = []
        deliberate: set[str] = set()
        for a in plan:
            value, why = _coerce(a.field, a.value)
            secret = bool(a.field.get("secret")) or bool(_SECRET_RE.search(a.key))
            if secret and isinstance(a.value, (str, int, float)) and not isinstance(a.value, bool):
                text = str(a.value)
                if text and text not in rec.secrets:
                    rec.secrets.append(text)
                    del rec.secrets[:-MAX_SECRETS]
            if why:
                skipped.append({"key": a.key, "why": why})
                continue
            if _emptied(value):
                deliberate.add(a.ref)
            item: dict[str, Any] = {"ref": a.ref, "value": value}
            if secret:
                item["secret"] = True
            a.field["secret"] = secret or a.field.get("secret", False)
            items.append(item)
            ready.append(a)
        scrub = rec.scrubber()
        log.debug("forms: tab %s fill plan: %d field(s), %d skipped, mode=%s",
                  rec.id, len(items), len(skipped), mode)

        notes: list[str] = []
        filled: list[dict] = []
        fill_errors: list[dict] = []
        page_errors: list[dict] = []
        post = schema
        if items:
            if mode == "human":
                fell = await self._type_fields(rec, ready, items)
                if fell:
                    notes.append(f"{fell} field(s) could not be typed with real keystrokes; "
                                 "the script set them instead")
            args = {"items": items, "form": sel, "max_fields": MAX_FIELDS, "max_options": MAX_OPTIONS,
                    "max_submits": MAX_SUBMITS, "label_max": LABEL_CHARS, "value_max": VALUE_CHARS,
                    "max_errors": MAX_ERRORS, "base_f": rec.hi_f, "base_s": rec.hi_s}
            res, err = await self._eval(rec, _script("fill", args, _JS_FILL, is_async=True))
            if err:
                if err == _BLANK:
                    rec.dead = True
                    return await self._fail(rec, _err("the tab is blank: the browser lost it; "
                                                      "pass url to open the page again"))
                if _nav_error(err):
                    return _err("the page navigated while fields were being set (a field change "
                                "reloads it?): inspect again and set fewer fields per call", tab=rec.id)
                return _err("the fill script failed: " + scrub.text(err), tab=rec.id)
            res = res if isinstance(res, dict) else {}
            got = {r["ref"]: r for r in (res.get("results") if isinstance(res.get("results"), list) else [])
                   if isinstance(r, dict) and isinstance(r.get("ref"), str)}
            for a in ready:
                r = got.get(a.ref)
                label = _field_label(a.field)
                if r is None:
                    fill_errors.append({"ref": a.ref, "label": label,
                                        "message": "the page script did not report on this field"})
                elif r.get("ok") is True:
                    entry: dict[str, Any] = {"ref": a.ref, "label": label,
                                             "value": MASK if a.field.get("secret") else _json_value(r.get("value"))}
                    if r.get("differs") is True:
                        entry["differs"] = True
                    filled.append(entry)
                else:
                    fill_errors.append({"ref": a.ref, "label": label,
                                        "message": _s(r.get("error"), 240) or "the value was not set"})
            cleaned = _clean_schema(res.get("schema"))
            if cleaned is not None:
                post = cleaned
                rec.hi_f = max(rec.hi_f, post["hi_f"])
                rec.hi_s = max(rec.hi_s, post["hi_s"])
            page_errors = _clean_errors(res.get("errors"))

        # Which form this call is about: the one asked for, else the one touched.
        touched = sorted({a.field["form"] for a in ready})
        post_groups = _groups(post)
        if scope is None and len(touched) == 1:
            scope = touched[0]
        elif scope is None and not touched and len(post_groups) == 1:
            scope = next(iter(post_groups))
        watch = [scope] if scope is not None else (touched or list(post_groups))
        missing_fields = [f for idx in watch for f in post_groups.get(idx, [])
                          if f.get("required") and f.get("empty")]
        missing = [_field_label(f) for f in missing_fields]

        out: dict[str, Any] = {"ok": True, "tab": rec.id, "url": post["url"]}
        if scope is not None and scope >= 0:
            out["form"] = scope
        out["filled"] = filled
        out["skipped"] = skipped
        out["errors"] = fill_errors + [e for e in page_errors if e not in fill_errors]
        out["missing_required"] = missing
        out["submitted"] = False
        if post["captcha"]:
            out["captcha"] = True

        has: dict[str, bool] = {}
        outcome_errors: list[dict] | None = None
        final_url = post["url"]
        if submit:
            target, why = _submit_target(post, scope, touched, submit_ref)
            undone = [f for f in missing_fields if f["ref"] not in deliberate]
            if skipped or fill_errors:
                out["ok"] = False
                out["error"] = "fields_not_filled"
                notes.append("not submitted: every named field must be set first (see skipped and errors)")
            elif undone:
                out["ok"] = False
                out["error"] = "missing_required_fields"
                notes.append("not submitted: required fields are still empty: "
                             + ", ".join(_field_label(f) for f in undone[:10]))
            elif target is None:
                out["ok"] = False
                out["error"] = why
            else:
                sub = await self._submit(rec, target, mode, wait_ms, expect, post["url"])
                notes.extend(sub.get("notes", []))
                if sub.get("error"):
                    out["ok"] = False
                    out["error"] = sub["error"]
                out["submitted"] = bool(sub.get("submitted"))
                if sub.get("result") is not None:
                    out["result"] = sub["result"]
                    outcome_errors = sub["result"].get("errors", [])
                    final_url = sub["result"].get("url") or final_url
                    out["url"] = final_url
                has = sub.get("has", {})
                if out["submitted"]:
                    # What the page said before the submit is stale now.
                    out["errors"] = fill_errors
                    if sub.get("captcha") or post["captcha"]:
                        out["captcha"] = True
                        notes.append("the page has a CAPTCHA: it was not solved, "
                                     "so the site decides whether this submit counts")
                if missing_fields and not undone and out["submitted"]:
                    notes.append("submitted with required fields the call emptied on purpose")
        else:
            if missing:
                notes.append("not submitted (submit=false); required fields still empty: "
                             + ", ".join(missing[:10]))
            if post["captcha"]:
                notes.append("the page has a CAPTCHA: it is never solved here")

        if expect is not None:
            if "result" not in out:
                # Nothing was submitted: the checks run on the page as filled.
                read = await self._outcome(rec, _expect_needles(expect), False)
                if read is not None:
                    has = read["has"]
                    final_url = read["url"] or final_url
            errs_seen = outcome_errors if outcome_errors is not None else out["errors"]
            ok, failed = _check_expect(expect, url=final_url, has=has, errors=errs_seen)
            out["expect_ok"] = ok
            if failed:
                out["expect_failed"] = failed

        if screenshot:
            shot, why = await self._shoot(rec, screenshot)
            if shot:
                out["screenshot"] = shot
            else:
                notes.append("no screenshot: " + why)
        if notes:
            out["note"] = "; ".join(notes)
        return scrub.walk(out)

    async def _type_fields(self, rec: _Tab, ready: list[_Assign], items: list[dict]) -> int:
        """human mode: type the text-like fields with the sidecar's ``fill``
        verb and mark them verify-only for the script. Returns how many fell
        back to the script."""
        fell = 0
        for a, item in zip(ready, items):
            if a.field["type"] not in _TYPED or a.field.get("frame") or not isinstance(item["value"], str):
                continue
            value = item["value"]
            reply = await self._call(
                rec, "fill",
                {"tab_id": rec.id, "selector": f'[{REF_ATTR}="{a.ref}"]', "value": value,
                 "timeout_ms": HUMAN_TIMEOUT_MS},
                timeout=30.0 + 0.5 * len(value))
            if reply.get("ok") is False:
                fell += 1
            else:
                item["verify"] = True
        return fell

    async def _submit(self, rec: _Tab, target: dict, mode: str, wait_ms: int,
                      expect: Any, url_before: str) -> dict:
        """Press the submit control, wait for the page, read what it says."""
        notes: list[str] = []
        needles = _expect_needles(expect)
        ref = target.get("click", "")
        human = mode == "human" and bool(ref) and not target.get("frame")
        args = {"click": ref, "form_of": target.get("form_of", ""), "dry": human}
        res, err = await self._eval(rec, _script("submit", args, _JS_SUBMIT, probe=True, is_async=True))
        before: dict | None = None
        native_block = False
        if err:
            if err == _BLANK or not _nav_error(err):
                return {"submitted": False, "error": "submit failed: " + err, "notes": notes}
        else:
            res = res if isinstance(res, dict) else {}
            if res.get("ok") is not True:
                code = _s(res.get("error"), 40)
                return {"submitted": False, "notes": notes, "error": {
                    "gone": "the submit control is gone from the page; inspect again",
                    "disabled": "the submit control is disabled: the page does not accept the form yet",
                    "noform": "the form is gone from the page; inspect again",
                }.get(code, "submit failed")}
            before = _clean_probe(res.get("probe"))
            native_block = res.get("blocked") is True
        if human:
            reply = await self._call(
                rec, "click", {"tab_id": rec.id, "selector": f'[{REF_ATTR}="{ref}"]',
                               "timeout_ms": HUMAN_TIMEOUT_MS}, timeout=45.0)
            if reply.get("ok") is False and not _nav_error(_s(reply.get("error"))):
                args["dry"] = False
                _res, err = await self._eval(
                    rec, _script("submit", args, _JS_SUBMIT, probe=True, is_async=True))
                if err and not _nav_error(err):
                    return {"submitted": False, "error": "submit failed: " + err, "notes": notes}
                notes.append("the submit control could not be clicked with the mouse; "
                             "a scripted click was used")
        budget = _int(wait_ms, 5000, 0, MAX_WAIT_MS)
        if native_block:
            budget = min(budget, NATIVE_BLOCK_WAIT_MS)
        # What the caller expects to see is also something to wait for.
        waits = not native_block and _expect_positive(expect)

        async def met() -> bool:
            got = await self._outcome(rec, needles, native_block)
            return got is not None and not _expect_waits(expect, url=got["url"], has=got["has"])

        started = self._clock()
        used, working = await self._settle(rec, before, budget, met if waits else None)
        read = await self._outcome(rec, needles, native_block)
        if waits:
            # A page that answers late with nothing on screen to show it (a
            # slow request behind an unchanged form) is read again until the
            # expected text or URL is there, it shows an error, or time is up.
            limit = budget / 1000.0
            while (read is not None and not read["errors"] and used < limit
                   and _expect_waits(expect, url=read["url"], has=read["has"])):
                await self._sleep(EXPECT_POLL_S)
                used = max(used + EXPECT_POLL_S, self._clock() - started)
                read = await self._outcome(rec, needles, native_block)
        if working:
            notes.append("the page still looked busy when the wait ended: the result may be the page "
                         "before its answer (raise wait_ms, or read the tab again)")
        out: dict[str, Any] = {"submitted": not native_block, "notes": notes}
        if native_block:
            out["error"] = "blocked_by_validation"
            notes.append("the browser refused the submit: a field fails the form's own validation")
        if read is None:
            notes.append("the page could not be read after the submit")
            out["result"] = {"url": "", "title": "", "url_changed": False, "text": "", "errors": []}
            out["has"] = {}
            return out
        result: dict[str, Any] = {"url": read["url"], "title": read["title"],
                                  "url_changed": read["url"] != url_before,
                                  "text": read["text"], "errors": read["errors"]}
        if read["text_more"]:
            result["text_more"] = read["text_more"]
        out["result"] = result
        out["has"] = read["has"]
        out["captcha"] = read["captcha"]
        return out

    async def _settle(self, rec: _Tab, before: dict | None, wait_ms: int,
                      met: Any = None) -> tuple[float, bool]:
        """Wait for the page to finish reacting to a submit.

        Done when a new document finished loading, or the page changed in
        place and then held still for a moment, or ``wait_ms`` ran out. A
        probe that fails is a page in mid-navigation: it is asked again.
        Time is the later of the clock and the sleeps taken, so an injected
        no-op sleep still ends the loop.

        A page that holds still is not always done: "Saving..." holds still
        too. Two signs keep the wait going on the same document: the pressed
        control is switched off and nothing has changed since, or something
        turned ``aria-busy``. ``met`` (the caller's expectation, when it has
        one) ends such a hold early. (A submit the browser itself takes
        needs no sign: the browser holds every script until the next page
        is there, so the probe simply answers late, and the wait can then
        run past ``wait_ms``.)

        Returns the seconds used, and whether the page still looked busy
        when the time ran out.
        """
        budget = max(0.0, wait_ms / 1000.0)
        start = self._clock()
        slept = 0.0
        changed = False
        last_sig: str | None = None
        stable_at = 0.0
        off_sig: str | None = None
        check_at = 0.0
        base_busy = before["busy"] if before else 0
        while True:
            p = await self._probe(rec)
            now = max(self._clock() - start, slept)
            working = False
            if p is None:
                changed = True
                last_sig = None
            else:
                new_doc = before is None or p["t0"] != before["t0"]
                if new_doc or p["url"] != before["url"] or p["sig"] != before["sig"]:  # type: ignore[index]
                    changed = True
                if p["off"] and off_sig is None:
                    off_sig = p["sig"]
                working = not new_doc and (
                    p["busy"] > base_busy or (p["off"] and p["sig"] == off_sig))
                if changed and p["ready"] == "complete":
                    if p["sig"] != last_sig:
                        last_sig = p["sig"]
                        stable_at = now
                    if now - stable_at >= (SETTLE_NEW_DOC_S if new_doc else SETTLE_STABLE_S):
                        if not working:
                            return now, False
                        if met is not None and now >= check_at:
                            check_at = now + BUSY_CHECK_S
                            if await met():
                                return now, False
            if now >= budget:
                return now, working
            await self._sleep(POLL_S)
            slept += POLL_S

    async def _outcome(self, rec: _Tab, needles: list[str], with_missing: bool) -> dict | None:
        """Where the tab is now and what the page shows; None when it cannot be read."""
        args = {"needles": needles, "text_max": TEXT_CHARS, "missing": with_missing,
                "max_errors": MAX_ERRORS, "label_max": LABEL_CHARS}
        js = _script("outcome", args, _JS_OUTCOME)
        for attempt in range(OUTCOME_RETRIES + 1):
            res, err = await self._eval(rec, js)
            if not err and isinstance(res, dict):
                flags = res.get("has") if isinstance(res.get("has"), list) else []
                return {
                    "url": _s(res.get("url"), 2000),
                    "title": _s(res.get("title"), 200),
                    "text": _s(res.get("text"), TEXT_CHARS),
                    "text_more": _int(res.get("text_more")),
                    "errors": _clean_errors(res.get("errors")),
                    "captcha": res.get("captcha") is True,
                    "has": {n: (flags[i] is True) for i, n in enumerate(needles) if i < len(flags)},
                }
            if err == _BLANK:
                return None
            if attempt < OUTCOME_RETRIES:
                await self._sleep(0.25)
        return None

    async def _shoot(self, rec: _Tab, path: str) -> tuple[str, str]:
        if "\x00" in path or not path.lower().endswith(_SHOT_EXT):
            return "", "the path must end in .png, .jpg or .jpeg"
        parts = path.replace("\\", "/").split("/")
        if ".." in parts:
            return "", "screenshot path must not contain '..'"
        target = path
        root = self._screenshot_dir
        if root:
            from pathlib import Path
            base = Path(root).expanduser().resolve()
            cand = (base / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
            try:
                cand.relative_to(base)
            except ValueError:
                return "", "screenshot path must stay inside forms_screenshot_dir"
            target = str(cand)
        reply = await self._call(rec, "screenshot", {"tab_id": rec.id, "path": target, "full_page": True},
                                 timeout=60.0)
        if reply.get("ok") is False:
            return "", _s(reply.get("error"), 200) or "the browser could not take it"
        return _s(reply.get("path"), 500) or target, ""

    # -- fill_many ------------------------------------------------------------

    async def _fill_many(self, url: str, records: Any, form: Any, submit: bool, mode: str,
                         warm: bool, wait_ms: int, expect: Any, stop_on_error: bool, limit: int,
                         *, owner: str = "") -> dict:
        started = self._clock()
        url = (url or "").strip()

        def done(out: dict, rows: list[dict], total: int) -> dict:
            out.setdefault("total", total)
            out.setdefault("submitted", sum(1 for r in rows if r.get("submitted")))
            out.setdefault("failed", sum(1 for r in rows if not r.get("ok")))
            out.setdefault("rows", rows)
            out["elapsed_s"] = round(max(0.0, self._clock() - started), 2)
            return out

        if not isinstance(records, (list, tuple)):
            return done(_err("records must be a list of {field: value} objects"), [], 0)
        total = len(records)
        if not total:
            return done(_err("no records"), [], 0)
        if not url:
            return done(_err("fill_many needs the url of the form"), [], total)
        m, bad = self._mode_arg(mode)
        if bad:
            return done(_err(bad), [], total)
        sel, bad = _form_arg(form)
        if bad:
            return done(_err(bad), [], total)
        cap = _int(limit, 50, 1, MAX_RECORDS)
        todo = list(records[:cap])

        rec, meta = await self._enter(url, "", warm, owner=owner)
        if rec is None:
            return done(meta, [], total)
        rows: list[dict] = []
        stopped: int | None = None
        halt: dict | None = None
        async with rec.lock:
            try:
                schema, fail = await self._arrive(rec, url, sel, meta)
                if schema is None:
                    return done({**(fail or {}), **{k: v for k, v in meta.items() if k.startswith("warm")}},
                                [], total)
                dirty = False
                for i, raw in enumerate(todo):
                    data, bad = normalize_fields(raw)
                    if bad:
                        row: dict[str, Any] = {"index": i, "ok": False, "submitted": False,
                                               "url": "", "errors": [bad]}
                    else:
                        if dirty:
                            schema, halt = await self._return_to(rec, url, sel, meta)
                        if schema is None:
                            reason = (halt or {}).get("reason") or (halt or {}).get("error") or "the form is gone"
                            row = {"index": i, "ok": False, "submitted": False, "url": "",
                                   "errors": [("blocked: " if (halt or {}).get("blocked") else "") + _s(reason, 200)]}
                        else:
                            res = await self._fill_on(rec, data, schema, sel, submit=bool(submit),
                                                      submit_ref="", mode=m, wait_ms=wait_ms,
                                                      expect=expect, screenshot="")
                            dirty = True
                            row = _row(i, res, bool(submit))
                    rows.append(row)
                    rec.last_used = self._clock()
                    if not row["ok"] and (stop_on_error or halt is not None or rec.dead):
                        stopped = i
                        break
            finally:
                if self._tabs.get(rec.id) is rec:
                    await self._close(rec)
        failed = sum(1 for r in rows if not r["ok"])
        out: dict[str, Any] = {"ok": failed == 0 and len(rows) == len(todo), "total": total}
        notes: list[str] = [meta["note"]] if meta.get("note") else []
        if stopped is not None and len(rows) < len(todo):
            out["stopped_at"] = stopped
            notes.append(f"stopped at record {stopped}: {len(todo) - len(rows)} record(s) were not run")
        if total > len(todo):
            out["not_run"] = total - len(todo)
            notes.append(f"limit {cap}: the last {total - len(todo)} record(s) were not run")
        if halt is not None and halt.get("blocked"):
            out["blocked"] = True
        if notes:
            out["note"] = "; ".join(notes)
        for k in ("warm", "warm_note"):
            if k in meta:
                out[k] = meta[k]
        return done(out, rows, total)

    async def _return_to(self, rec: _Tab, url: str, sel: int | str | None, meta: dict) -> tuple[dict | None, dict | None]:
        """Back to a fresh copy of the form for the next record: from inside
        the page when that works, else by ``goto`` (which pays the
        sidecar's same-host cooldown)."""
        if await self._soft_nav(rec, url):
            schema, _err_text = await self._scan(rec, sel, wait=True)
            if schema is not None and _all_fields(schema) and not schema["missing"]:
                if not _url_refusal(schema["url"], self._allow):
                    return schema, None
        log.debug("forms: tab %s falls back to goto for the next record", rec.id)
        schema, fail = await self._arrive(rec, url, sel, meta)
        return schema, fail


def _form_arg(form: Any) -> tuple[int | str | None, str]:
    """``form`` as the scan script takes it: an index, an id/name, or None."""
    if form is None or form == "":
        return None, ""
    if isinstance(form, bool):
        return None, "form takes an index, an id or a name"
    if isinstance(form, int):
        return (form, "") if form >= 0 else (None, "form index must be 0 or more")
    if isinstance(form, str):
        s = form.strip()
        if not s:
            return None, ""
        if s.isdigit():
            return int(s), ""
        return _s(s, 80), ""
    return None, "form takes an index, an id or a name"


def _json_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _s(value, VALUE_CHARS)
    if isinstance(value, list):
        return [_s(v, VALUE_CHARS) for v in value[:10] if isinstance(v, str)]
    return ""


def _submit_target(schema: dict, scope: int | None, touched: list[int], submit_ref: str) -> tuple[dict | None, str]:
    """Which control submits: ``({"click": ref} | {"form_of": ref}, "")``
    or ``(None, why)``.

    A named ``submit_ref`` wins. Else the form's first enabled submit
    control; a form with none is submitted with ``requestSubmit()``. Fields
    outside any form have no implied submit unless exactly one candidate
    follows them.
    """
    subs = _all_submits(schema)
    if submit_ref:
        for _idx, b in subs:
            if b["ref"] == submit_ref:
                return {"click": b["ref"], "frame": bool(b.get("frame"))}, ""
        have = ", ".join(f"{b['ref']} {b['text']!r}" for _i, b in subs[:8]) or "none"
        return None, f"unknown submit_ref {_s(submit_ref, 20)!r}: the page has {have}"
    if scope is None:
        if len(touched) > 1:
            return None, ("the fields are in several forms (" + ", ".join(
                "outside any form" if i < 0 else str(i) for i in touched)
                + "): pass form or submit_ref to say which to submit")
        return None, "nothing to submit: pass form or submit_ref (" + _forms_brief(schema) + ")"
    if scope >= 0:
        head = _form_head(schema, scope)
        if head is None:
            return None, "the form is gone from the page; inspect again"
        real = [b for b in head["submits"] if b.get("kind") != "button"]
        live = [b for b in real if not b.get("disabled")] or real
        if live:
            return {"click": live[0]["ref"], "frame": bool(live[0].get("frame"))}, ""
        anchor = head["fields"][0]["ref"] if head["fields"] else (
            head["submits"][0]["ref"] if head["submits"] else "")
        if not anchor:
            return None, "the form has nothing to submit it with; pass submit_ref"
        return {"form_of": anchor}, ""
    loose = schema["loose_submits"]
    real = [b for b in loose if b.get("kind") != "button"]
    pick = loose if len(loose) == 1 else (real if len(real) == 1 else [])
    if pick:
        return {"click": pick[0]["ref"], "frame": bool(pick[0].get("frame"))}, ""
    if not loose:
        return None, "these fields are outside any form and no button follows them; pass submit_ref"
    have = ", ".join(f"{b['ref']} {b['text']!r}" for b in loose[:8])
    return None, f"these fields are outside any form; pass submit_ref to choose the button: {have}"


def _row(index: int, res: dict, want_submit: bool) -> dict:
    """One fill result as a fill_many row: outcome and messages, no page text."""
    msgs: list[str] = []
    if res.get("error"):
        text = _s(res["error"], 200)
        if res["error"] == "missing_required_fields" and res.get("missing_required"):
            text += ": " + ", ".join(_s(x, 60) for x in res["missing_required"][:6])
        msgs.append(text)
    for s in res.get("skipped") or []:
        msgs.append(f"{_s(s.get('key'), 60)}: {_s(s.get('why'), 120)}")
    result = res.get("result") if isinstance(res.get("result"), dict) else {}
    for e in list(res.get("errors") or []) + list(result.get("errors") or []):
        label = e.get("label") or e.get("ref") or ""
        msgs.append((f"{_s(label, 60)}: " if label else "") + _s(e.get("message"), 160))
    if res.get("expect_ok") is False:
        msgs.extend(_s(x, 160) for x in res.get("expect_failed") or [])
    submitted = bool(res.get("submitted"))
    row: dict[str, Any] = {
        "index": index,
        "ok": bool(res.get("ok")) and not msgs and (submitted or not want_submit),
        "submitted": submitted,
        "url": _s(result.get("url") or res.get("url"), 500),
        "errors": list(dict.fromkeys(msgs))[:MAX_ROW_ERRORS],
    }
    if "expect_ok" in res:
        row["expect_ok"] = bool(res["expect_ok"])
    return row
