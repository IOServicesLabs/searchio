"""Interactive recording: a person does a flow once, searchio keeps the steps.

``record`` opens a browser window a person can see, on its own sidecar and
its own throwaway profile. A page script listens to what the person does
and reports it; :class:`FlowBuilder` turns the events into the
steps of a flow file (see :mod:`searchio.flows`), which
:meth:`searchio.flows.FlowManager.run` replays later with other values.

The constraints that shape the code:

* **The window is the sidecar's browser.** searchio's own interpreter
  usually has no browser driver; the sidecar's has. Recording starts the
  same patchright browser the browser tier uses, on a sidecar of its own,
  with the window on screen and a DevTools port on loopback.
* **The page talks over DevTools, not over ``eval``.** The sidecar treats
  a script that a navigation interrupts as a browser crash and restarts
  the browser, which would end a recording at the first unlucky click. So
  the recorder attaches to the tab itself: the page script is registered
  with ``Page.addScriptToEvaluateOnNewDocument`` (every document, every
  frame, before the page's own scripts) in an isolated world, and reports
  each event at once through a binding only that world can see. Nothing
  is polled, nothing is lost when a click leaves the page, and the page
  cannot read or call any of it.
* **A secret never leaves the page.** The page script decides which field
  is a secret (the forms module's rules, plus one-time codes) and sends no
  value for it: the event says "typed" and which kind. The builder checks
  again by the field's name and label and drops a value that slipped
  through. The flow file gets ``{{password}}`` / ``{{totp}}``.
* **Only what the person did.** Events a script fired (``isTrusted`` is
  false) are ignored. Keystrokes into one field become one ``type`` step
  with the final text. A click the browser made for the person (the
  default button, on Enter) is not a step.

``record`` returns a dict and does not raise for anything the browser or
the site does. ``asyncio.CancelledError`` propagates.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import shutil
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Awaitable, Callable

from . import forms as _forms
from .errors import SidecarUnavailable
from .flows import (
    JS_LOC,
    FlowStore,
    _PARAM_RE,
    _PLACE_RE,
    _cut,
    _now_iso,
    headed_sidecar,
    normalize,
    parse_locator,
    url_pattern,
)

log = logging.getLogger(__name__)

__all__ = ["FlowBuilder", "record", "no_display"]

POLL_S = 0.1                  # how often the session looks at its stop conditions
CDP_TIMEOUT_S = 15.0
LOAD_BUDGET_S = 60.0          # the first page must be there by then
MAX_EVENTS = 5_000            # events one recording takes
MAX_PAYLOAD = 64_000          # bytes of one event from the page
MAX_TYPED = 2_000             # characters of typed text one step keeps
#: A submit right after a click or Enter is that click's doing, not a step.
SUBMIT_ECHO_MS = 1_500
DOUBLE_CLICK_MS = 400
#: A page that moves on by itself this soon after it arrived is a redirect.
REDIRECT_MS = 3_000

#: A field for a one-time code, by its name, id, label or placeholder.
_OTP_RE = re.compile(
    r"one.?time|\botp\b|totp|2fa|mfa|two.?(factor|step)|verif\w*.?code|auth\w*.?code"
    r"|security.?code|passcode|sms.?code|login.?code", re.I)
_PASSWORD_RE = re.compile(r"pass(word|wd|phrase)|pwd", re.I)
_CARD_RE = re.compile(r"cvv|cvc|card", re.I)
_USER_RE = re.compile(r"user|login|e-?mail|account|identifier|phone|member", re.I)
_LOGIN_PAGE_RE = re.compile(r"log.?in|sign.?in|auth|sso|session", re.I)
_SEARCH_NAMES = frozenset(("q", "query", "search", "s", "k", "keywords", "keyword", "term", "terms"))

# -- page scripts ---------------------------------------------------------------

#: The isolated world the page script lives in, and the binding it reports through.
WORLD = "sio_rec"
BINDING = "__sioRecSend"

_JS_REC = r"""
if (window.__sioRec) return;
window.__sioRec = 1;
const SECRET = new RegExp(ARGS.secret_re, 'i');
const OTP = new RegExp(ARGS.otp_re, 'i');
const PASSW = /pass(word|wd|phrase)|pwd/i;
const CARD = /cvv|cvc|card/i;
const T0 = Math.round(performance.timeOrigin);
const MAXV = ARGS.max_typed || 2000;
const TOP = window.top === window;
const TYPEY = {date: 1, time: 1, 'datetime-local': 1, month: 1, week: 1, color: 1, range: 1};
let seq = 0, lastAct = 0, lastEnter = 0, lastEnterEl = null;
let scY = 0, scGrew = false, scH = 0;
const keys = new WeakMap();
let nk = 0;
const born = new WeakMap();
const lastV = new WeakMap();
const described = new WeakMap();

// The binding exists in this world alone: the page's scripts cannot see it.
const send = (o) => { try { window[ARGS.binding](JSON.stringify(o)); } catch (e) {} };
const keyOf = (el) => { let k = keys.get(el); if (!k) { k = ++nk; keys.set(el, k); } return k; };
const topUrl = () => { try { return location.href; } catch (e) { return ''; } };
const tgt = (e) => {
  let el = (e.composedPath && e.composedPath()[0]) || e.target;
  if (el && el.nodeType !== 1) el = el.parentElement;
  return el && el.nodeType === 1 ? el : null;
};

function secretKind(el, type, label) {
  const ac = (el.getAttribute('autocomplete') || '').toLowerCase();
  const ident = [el.getAttribute('name') || '', el.id || '', label || '',
                 el.getAttribute('placeholder') || '', el.getAttribute('aria-label') || ''].join(' ');
  if (/cc-number|cc-csc/.test(ac)) return 'secret';
  if (ac.indexOf('one-time-code') >= 0) return 'totp';
  if (CARD.test(ident)) return (SECRET.test(ident) || type === 'password') ? 'secret' : '';
  if (OTP.test(ident)) return 'totp';
  if (type === 'password' || /password/.test(ac) || PASSW.test(ident)) return 'password';
  if (SECRET.test(ident)) return 'secret';
  return '';
}

function info(el) {
  const tag = el.localName, type = ctlType(el);
  const o = {tag: tag};
  if (type) o.type = type;
  const role = roleOf(el);
  if (role) o.role = role;
  const nm = nameOf(el);
  if (nm) o.name = nm;
  const at = (k, as) => { const v = el.getAttribute(k); if (v) o[as] = cut(v, 120); };
  at('name', 'nm'); at('autocomplete', 'ac'); at('placeholder', 'ph');
  if (el.id) o.id = cut(el.id, 120);
  if (type) {
    const lab = type === 'radio' || type === 'checkbox' ? (optLabel(el) || labelOf(el, type)) : labelOf(el, type);
    if (lab) o.label = lab;
    const form = formOf(el);
    try { if ((form || el.ownerDocument).querySelector('input[type=password]')) o.login = true; } catch (e) {}
    if (form) {
      const cls = typeof form.className === 'string' ? form.className : '';
      const act = [form.getAttribute('action') || '', form.getAttribute('role') || '', form.id || '',
                   form.getAttribute('name') || '', cls].join(' ');
      if (/search|query|find/i.test(act)) o.search = true;
      if (/log.?in|sign.?in|auth|session/i.test(act)) o.loginform = true;
    }
    const sk = secretKind(el, type, o.label);
    if (sk) o.sec = sk;
  }
  return o;
}

const stableId = (id) => !!id && id.length <= 40 && /^[A-Za-z][\w-]*$/.test(id) && !/\d{3,}/.test(id) &&
  !/^(ember|react|radix|mui|headlessui|__)/i.test(id);

function cssPath(el) {
  const parts = [];
  let n = el, depth = 0;
  while (n && n.nodeType === 1 && depth < 5) {
    const tag = n.localName;
    if (n !== el && stableId(n.id)) { parts.unshift('#' + n.id); break; }
    if (tag === 'body' || tag === 'html') break;
    let part = tag;
    if (tag === 'input' && n.getAttribute('type')) part += '[type=' + cssq(n.getAttribute('type')) + ']';
    const p = n.parentElement;
    if (p) {
      const same = Array.from(p.children).filter((c) => c.localName === tag);
      if (same.length > 1) part += ':nth-of-type(' + (same.indexOf(n) + 1) + ')';
    }
    parts.unshift(part);
    n = n.parentElement;
    depth++;
  }
  return parts.join(' > ');
}

const fmt = (l) => (l.by === 'role' ? 'role=' + l.role + '[' + l.value + ']' : l.by + '=' + l.value) +
  (typeof l.nth === 'number' ? ' >> nth=' + l.nth : '');

function locators(el) {
  // From the most robust to the least. A locator that names the element
  // alone goes before one that needs a position among several.
  ROOTS = sweep().docs;
  const uniq = [], multi = [];
  const add = (l) => {
    let m;
    try { m = resolve(l); } catch (e) { return; }
    const i = m.indexOf(el);
    if (i < 0) return;
    if (m.length > 1) { l.nth = i; multi.push(l); } else uniq.push(l);
  };
  const type = ctlType(el), tag = el.localName;
  const at = (k) => el.getAttribute(k) || '';
  const role = roleOf(el), nm = nameOf(el);
  if (role && nm) add({by: 'role', role: role, value: nm});
  if (type) { const lt = labelText(el); if (lt && lt.length <= 80) add({by: 'label', value: lt}); }
  if ((type === 'radio' || type === 'checkbox') && at('name') && at('value')) {
    add({by: 'css', value: 'input[name=' + cssq(at('name')) + '][value=' + cssq(at('value')) + ']'});
  }
  if (at('name')) add({by: 'name', value: at('name')});
  if (stableId(el.id)) add({by: 'id', value: el.id});
  for (const k of ['data-testid', 'data-test', 'data-test-id', 'data-qa', 'data-cy']) {
    if (at(k)) { add({by: 'testid', value: at(k)}); break; }
  }
  const ac = at('autocomplete').toLowerCase();
  if (type && ac && ac !== 'on' && ac !== 'off' && ac.indexOf(' ') < 0) add({by: 'autocomplete', value: ac});
  if (type && at('placeholder')) add({by: 'placeholder', value: at('placeholder')});
  const href = at('href');
  if ((tag === 'a' || tag === 'area') && href && href[0] !== '#' && href.length <= 200 && !/^javascript:/i.test(href)) {
    add({by: 'href', value: href});
  }
  if (!type || BTN_T[type]) {
    const t = tag === 'input' ? squash(el.value) : ((el.textContent || '').length <= 400 ? squash(el.innerText || el.textContent) : '');
    if (t && t.length <= 80) add({by: 'text', value: t});
  }
  const cp = cssPath(el);
  if (cp) add({by: 'css', value: cp});
  return uniq.concat(multi).slice(0, 8).map(fmt);
}

function push(t, el, extra) {
  const now = Date.now();
  const e = Object.assign({s: ++seq, ts: now, t: t, k: keyOf(el), doc: T0}, extra || {});
  if (TOP) e.url = topUrl(); else e.frame = true;
  let d = t === 'type' ? described.get(el) : null;
  if (!d) {
    d = {el: {tag: el.localName}, loc: []};
    try { d.el = info(el); } catch (x) {}
    try { d.loc = locators(el); } catch (x) {}
    if (t === 'type') described.set(el, d);
  }
  e.el = d.el;
  e.loc = d.loc;
  if (lastAct) {
    let a = el;
    while (a && a.nodeType === 1) {
      const b = born.get(a);
      if (b && b > lastAct) { e.born = true; break; }
      a = a.parentElement;
    }
  }
  if (scY > 0) { e.sc = [Math.round(scY), scGrew ? 1 : 0]; scY = 0; scGrew = false; }
  try { scH = document.documentElement.scrollHeight; } catch (x) {}
  lastAct = now;
  return e;
}

function typed(el, type) {
  const raw = type === 'richtext' ? squash(el.innerText || el.textContent) : String(el.value || '');
  // The same text again (the change event after Enter) is not typing.
  if (lastV.get(el) === raw) return;
  lastV.set(el, raw);
  const e = push('type', el, {});
  // A secret stays in the page: the event says that it was typed, not what.
  e.empty = raw.length === 0;
  if (!(e.el && e.el.sec)) e.v = raw.length > MAXV ? raw.slice(0, MAXV) : raw;
  send(e);
}

function onInput(e) {
  if (!e.isTrusted) return;
  const el = tgt(e);
  if (!el) return;
  let host = el, type = ctlType(el);
  if (!type) {
    const ce = el.closest ? el.closest('[contenteditable=""],[contenteditable="true"],[contenteditable="plaintext-only"]') : null;
    if (!ce) return;
    host = ce;
    type = 'richtext';
  }
  if (TEXTY[type] || type === 'richtext') typed(host, type);
}

function onChange(e) {
  if (!e.isTrusted) return;
  const el = tgt(e);
  if (!el) return;
  const type = ctlType(el);
  if (type === 'select') {
    const labs = Array.from(el.selectedOptions).map((x) => cut(x.label || x.text, 80));
    send(push('select', el, {v: el.multiple ? labs.join(', ') : (labs[0] || '')}));
  } else if (type === 'checkbox') send(push('check', el, {on: !!el.checked}));
  else if (type === 'radio') { if (el.checked) send(push('check', el, {on: true})); }
  else if (type === 'file') send(push('upload', el, {}));
  else if (TEXTY[type] || TYPEY[type]) typed(el, type);
}

function onClick(e) {
  if (!e.isTrusted) return;
  let el = tgt(e);
  if (!el || !el.closest) return;
  // A field, a select or an option says what happened through input/change.
  const ctl = el.closest('input,select,textarea,option,[contenteditable=""],[contenteditable="true"]');
  if (ctl) {
    const t = ctl.localName === 'input' ? (ctl.type || 'text') : ctl.localName;
    if (t === 'file') { send(push('upload', ctl, {})); return; }
    if (!BTN_T[t]) return;
    el = ctl;
  } else {
    const lab = el.closest('label');
    if (lab && (lab.control || lab.querySelector('input,select,textarea'))) return;
    el = el.closest('a,button,summary,[role="button"],[role="link"],[role="tab"],[role="menuitem"],' +
                    '[role="option"],[role="checkbox"],[role="radio"],[role="switch"],[role="treeitem"],' +
                    '[onclick]') || el;
  }
  // Enter in a field makes the browser click the form's default button.
  if (e.detail === 0 && lastEnterEl && el !== lastEnterEl && Date.now() - lastEnter < 700) return;
  send(push('click', el, {}));
}

function onKey(e) {
  if (!e.isTrusted || e.isComposing || e.key !== 'Enter') return;
  if (e.shiftKey || e.ctrlKey || e.altKey || e.metaKey) return;
  const el = tgt(e);
  if (!el) return;
  const type = ctlType(el);
  if (!type || !(TEXTY[type] || TYPEY[type]) || type === 'textarea') return;
  lastEnter = Date.now();
  lastEnterEl = el;
  send(push('press', el, {key: 'Enter'}));
}

function onSubmit(e) {
  if (!e.isTrusted) return;
  const f = tgt(e);
  if (f && f.localName === 'form') send(push('submit', f, {}));
}

function onScroll() {
  try {
    const y = window.scrollY || 0;
    if (y > scY) scY = y;
    const h = document.documentElement.scrollHeight;
    if (!scH) scH = h;
    else if (h > scH + 200) scGrew = true;
  } catch (e) {}
}

document.addEventListener('click', onClick, true);
document.addEventListener('input', onInput, true);
document.addEventListener('change', onChange, true);
document.addEventListener('keydown', onKey, true);
document.addEventListener('submit', onSubmit, true);
try { window.addEventListener('scroll', onScroll, {capture: true, passive: true}); } catch (e) {}
try {
  // The script runs before the document has an element: watch the document.
  new MutationObserver((list) => {
    const now = Date.now();
    for (const m of list) {
      if (m.type === 'childList') { for (const n of m.addedNodes) if (n.nodeType === 1) born.set(n, now); }
      else if (m.target && m.target.nodeType === 1) born.set(m.target, now);
    }
  }).observe(document, {childList: true, subtree: true, attributes: true,
                        attributeFilter: ['style', 'hidden', 'open', 'aria-hidden', 'aria-expanded']});
} catch (e) {}

if (TOP) {
  // Where the tab is: said once per document, and again when a script
  // moves the address without a new document.
  let href = topUrl();
  const here = () => send({t: 'page', url: href, doc: T0, ts: Date.now()});
  const moved = () => { const u = topUrl(); if (u !== href) { href = u; here(); } };
  here();
  window.addEventListener('popstate', moved, true);
  window.addEventListener('hashchange', moved, true);
  setInterval(moved, 250);
}
"""


def install_script() -> str:
    """The page script that records. Its arguments carry the secret rules,
    so the page decides alone which value never leaves it."""
    args = {"secret_re": _forms._SECRET_RE.pattern, "otp_re": _OTP_RE.pattern,
            "binding": BINDING, "max_typed": MAX_TYPED}
    return _forms._script("flow-rec", args, JS_LOC + _JS_REC)


# -- events -> steps --------------------------------------------------------------

def _num(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return 0.0
    return float(value)


def _slug(text: Any) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")[:30].strip("_")
    if s and s[0].isdigit():
        s = "f_" + s
    return s if _PARAM_RE.match(s or " ") else ""


def secret_kind(el: dict) -> str:
    """Which kind of secret a field holds, by what the page said about it
    and, again, by its type, name, id and label: ``password``, ``totp``,
    ``secret`` or ''."""
    said = str(el.get("sec") or "")
    if said in ("password", "totp", "secret"):
        return said
    ac = str(el.get("ac") or "").lower()
    ident = " ".join(str(el.get(k) or "") for k in ("nm", "id", "label", "ph", "name"))
    if "cc-number" in ac or "cc-csc" in ac:
        return "secret"
    if "one-time-code" in ac:
        return "totp"
    if _CARD_RE.search(ident):
        return "secret" if _forms._SECRET_RE.search(ident) or el.get("type") == "password" else ""
    if _OTP_RE.search(ident):
        return "totp"
    if el.get("type") == "password" or "password" in ac or _PASSWORD_RE.search(ident):
        return "password"
    if _forms._SECRET_RE.search(ident):
        return "secret"
    return ""


def _is_username(el: dict, page: str) -> bool:
    """A user name or an e-mail typed into a login-like form."""
    login = bool(el.get("login") or el.get("loginform")) or bool(_LOGIN_PAGE_RE.search(page or ""))
    if not login:
        return False
    ac = str(el.get("ac") or "").lower()
    if ac in ("username", "email", "tel"):
        return True
    if el.get("type") in ("email", "tel"):
        return True
    return bool(_USER_RE.search(" ".join(str(el.get(k) or "") for k in ("nm", "id", "label", "ph"))))


def _is_search(el: dict) -> bool:
    if el.get("search") or el.get("type") == "search" or el.get("role") == "searchbox":
        return True
    if str(el.get("nm") or "").lower() in _SEARCH_NAMES:
        return True
    return "search" in str(el.get("label") or el.get("ph") or "").lower()


def _field_label(el: dict) -> str:
    return _cut(el.get("label") or el.get("name") or el.get("ph") or el.get("nm") or el.get("id") or "", 120)


class FlowBuilder:
    """Turns what the page script reports into the steps of a flow.

    Pure: no browser, no clock. :meth:`feed` takes what the page said (the
    page's URL, its document id, its events); :meth:`finish` returns the
    flow, ready for :func:`searchio.flows.normalize`.
    """

    def __init__(self, name: str, start_url: str, *, keep_values: bool = False,
                 description: str = "") -> None:
        self.name = name
        self.start_url = start_url
        self.keep_values = keep_values
        self.description = description
        self._steps: list[dict] = [{"action": "goto", "url": start_url}]
        self._doc: str | None = None
        self._url = ""
        self._left: set[str] = set()
        self._arrived = 0.0
        self._last_ts = 0.0
        #: Index of the last step done on the page the browser is on.
        self._on_page: int | None = None
        #: Index of the step whose expected URL follows a redirect chain.
        self._nav_step: int | None = None
        self._commits = 0
        self._typed: dict[tuple[str, Any], dict] = {}
        self.events = 0
        self.skipped = 0

    @property
    def steps(self) -> int:
        """Steps so far, the opening ``goto`` not counted."""
        return len(self._steps) - 1

    # -- input ----------------------------------------------------------------

    def feed(self, url: str, doc: Any, events: Any, now: Any = None) -> None:
        """What the page said: its URL, its document id (the time the
        document started, in ms), its events, and the page's clock."""
        evs = [e for e in (events if isinstance(events, list) else []) if isinstance(e, dict)]
        evs.sort(key=lambda e: (_num(e.get("ts")), _num(e.get("s"))))
        for ev in evs:
            eurl, edoc = str(ev.get("url") or ""), str(ev.get("doc") or "")
            if edoc in self._left:
                # From a page the browser left long ago: there is no place for it.
                self.skipped += 1
                continue
            if eurl and (edoc != self._doc or eurl != self._url):
                self._arrive(eurl, edoc, _num(ev.get("ts")))
            self._event(ev)
        doc = str(doc or "")
        if isinstance(url, str) and url.startswith(("http://", "https://")) and (
                doc != self._doc or url != self._url):
            self._arrive(url, doc, _num(now) or self._last_ts)

    def _arrive(self, url: str, doc: str, ts: float) -> None:
        first = self._doc is None
        new_doc = doc != self._doc
        was = self._url
        if new_doc and doc.isdigit():
            ts = float(doc)  # a document's id is the time it started
        if new_doc and self._doc is not None:
            self._left.add(self._doc)
        self._doc, self._url = doc, url
        if first:
            self._arrived = ts
            return
        if not new_doc and was.split("#", 1)[0] == url.split("#", 1)[0]:
            return  # the fragment alone moved
        ts = ts or self._last_ts
        cause = self._on_page
        if (cause is not None and self._steps[cause]["action"] == "type"
                and ts - self._last_ts > REDIRECT_MS):
            # Typing does not open a page seconds later: the person went there by hand.
            cause = None
        if cause is not None:
            step = self._steps[cause]
            expect = step.setdefault("expect", {})
            expect.pop("appears", None)
            expect["url"] = url_pattern(url)
            took = ts - _num(step.get("_ts"))
            if took > 2500:
                expect["within_ms"] = int(min(max(3 * took + 3000, 8000), 30000))
            self._nav_step = cause
        elif ts - self._arrived <= REDIRECT_MS or not ts:
            # The page moved on by itself: a redirect.
            if self._nav_step is not None and "expect" in self._steps[self._nav_step]:
                self._steps[self._nav_step]["expect"]["url"] = url_pattern(url)
        else:
            # Nothing the person did on the page led here: the address bar, or Back.
            self._steps.append({"action": "goto", "url": url, "_ts": ts})
            self._nav_step = None
        self._on_page = None
        self._commits += 1
        self._arrived = ts

    def _event(self, ev: dict) -> None:
        self.events += 1
        kind = ev.get("t")
        el = ev.get("el") if isinstance(ev.get("el"), dict) else {}
        locs: list[str] = []
        for item in ev.get("loc") if isinstance(ev.get("loc"), list) else []:
            try:
                parse_locator(item)
            except ValueError:
                continue
            locs.append(item)
        if kind not in ("type", "select", "check", "click", "press", "submit", "upload") or not locs:
            self.skipped += 1
            return
        ts = _num(ev.get("ts"))
        key = (str(ev.get("doc") or ""), ev.get("k"))
        last = self._steps[-1]
        target: dict[str, Any] = {"locators": locs[:8]}
        label = _field_label(el)
        if label:
            target["label"] = label
        ttype = str(el.get("type") or el.get("role") or el.get("tag") or "")
        if ttype:
            target["type"] = _cut(ttype, 24)
        step: dict[str, Any] = {"action": kind, "target": target, "_ts": ts, "_key": key, "_el": el}

        if kind == "type":
            sec = secret_kind(el)
            raw = None if sec else (str(ev.get("v")) if ev.get("v") is not None else "")
            empty = ev.get("empty") is True if sec else raw == ""
            prev = self._typed.get(key)
            if prev is not None and prev["_commit"] == self._commits:
                prev["_raw"], prev["_empty"] = raw, empty
                self._last_ts = max(self._last_ts, _num(ev.get("ts2")) or ts)
                return
            if prev is not None and not sec and prev["_raw"] == raw:
                return
            step.update({"_raw": raw, "_sec": sec, "_empty": empty, "_commit": self._commits})
            self._typed[key] = step
        elif kind == "select":
            step["value"] = _cut(ev.get("v"), 200)
        elif kind == "check":
            step["value"] = ev.get("on") is True
            if last.get("action") == "check" and last.get("_key") == key:
                last["value"] = step["value"]  # toggled again: the last state counts
                last["_ts"] = ts
                self._last_ts = ts
                return
        elif kind == "click":
            if (last.get("action") == "click" and last.get("_key") == key
                    and ts - _num(last.get("_ts")) < DOUBLE_CLICK_MS):
                return
        elif kind == "press":
            step["key"] = "Enter"
        elif kind == "submit":
            if (last.get("action") in ("click", "press") and last.get("_key", (None,))[0] == key[0]
                    and ts - _num(last.get("_ts")) < SUBMIT_ECHO_MS):
                return
        elif kind == "upload":
            if last.get("action") == "upload" and last.get("_key") == key:
                return
            step["value"] = "{{file}}"
            step["note"] = "a file chooser: a recorded flow cannot choose a file"

        page = url_pattern(str(ev.get("url") or self._url))
        if page:
            step["page"] = page
        gap = ts - (max(self._last_ts, self._arrived) or ts)
        if gap >= 400:
            step["pause_ms"] = int(min(gap, 5000) // 50 * 50)
        sc = ev.get("sc")
        if isinstance(sc, list) and len(sc) == 2 and sc[1]:
            # The page grew while the person scrolled: the target may load on scroll.
            self._steps.append({"action": "scroll", "to": int(_num(sc[0]))})
        if ev.get("born") is True and self._on_page is not None:
            prev_step = self._steps[self._on_page]
            if "expect" not in prev_step and prev_step.get("_key") != key:
                prev_step["expect"] = {"appears": locs[:3]}
        self._steps.append(step)
        self._on_page = len(self._steps) - 1
        if kind != "type":
            self._commits += 1
        self._last_ts = max(ts, _num(ev.get("ts2")))

    # -- output ---------------------------------------------------------------

    def finish(self) -> dict:
        """The flow. Typed text becomes a placeholder or a literal here."""
        params: list[dict] = []
        names: dict[tuple, str] = {}
        used: set[str] = set()

        def name_for(base: str, ident: tuple) -> str:
            if ident in names:
                return names[ident]
            n, i = base, 1
            while n in used:
                i += 1
                n = f"{base}_{i}"
            used.add(n)
            names[ident] = n
            return n

        steps: list[dict] = []
        for raw_step in self._steps:
            step = {k: v for k, v in raw_step.items() if not k.startswith("_")}
            if raw_step["action"] == "type":
                if raw_step.get("_empty"):
                    continue  # typed and deleted again
                el = raw_step.get("_el") or {}
                sec = raw_step.get("_sec") or ""
                raw = raw_step.get("_raw")
                label = _field_label(el) or "a field"
                ident = (sec, el.get("nm"), el.get("id"), el.get("label"))
                if sec:
                    base = sec if sec in ("password", "totp") else (_slug(el.get("nm") or el.get("label")) or "secret")
                    pname = name_for(base, ident)
                    if not any(p["name"] == pname for p in params):
                        params.append({"name": pname, "secret": True,
                                       "description": f"Typed into {label}. Never stored: pass it with each run."})
                    step["value"] = "{{" + pname + "}}"
                elif _is_username(el, raw_step.get("page", "")) and not self.keep_values:
                    pname = name_for("username", ("username",) + ident[1:])
                    if not any(p["name"] == pname for p in params):
                        params.append({"name": pname,
                                       "description": f"Typed into {label} on a sign-in form. Not stored."})
                    step["value"] = "{{" + pname + "}}"
                elif self.keep_values and not _PLACE_RE.search(raw or ""):
                    step["value"] = raw or ""
                else:
                    base = "query" if _is_search(el) else (_slug(el.get("nm") or el.get("label") or el.get("id")) or "text")
                    pname = name_for(base, ("text",) + ident[1:])
                    if not any(p["name"] == pname for p in params):
                        params.append({"name": pname, "default": raw or "",
                                       "description": f"Typed into {label}."})
                    step["value"] = "{{" + pname + "}}"
            steps.append(step)
        flow: dict[str, Any] = {
            "schema": 1, "name": self.name, "created": _now_iso(), "start_url": self.start_url,
            "parameters": params, "steps": steps, "extract": {"mode": "auto"},
        }
        if self.description:
            flow["description"] = self.description
        return flow


# -- the session ----------------------------------------------------------------

def no_display(environ: Any = None, platform: str | None = None) -> str:
    """Why this machine cannot show a browser window, or ''."""
    plat = sys.platform if platform is None else platform
    if plat.startswith(("win", "darwin", "cygwin")):
        return ""
    env = os.environ if environ is None else environ
    if str(env.get("DISPLAY") or "").strip() or str(env.get("WAYLAND_DISPLAY") or "").strip():
        return ""
    return ("recording needs a display and this machine has none (DISPLAY and WAYLAND_DISPLAY are "
            "not set). Record on a desktop machine and copy the flow file here: replay needs no display.")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Cdp:
    """One DevTools connection to one tab: commands out, events in."""

    def __init__(self, ws: Any) -> None:
        self._ws = ws
        self._id = 0
        self._waiting: dict[int, asyncio.Future] = {}
        self.events: asyncio.Queue = asyncio.Queue()
        self.closed = asyncio.Event()
        self._reader = asyncio.ensure_future(self._read())

    async def _read(self) -> None:
        try:
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if not isinstance(msg, dict):
                    continue
                fut = self._waiting.pop(msg.get("id"), None) if "id" in msg else None
                if fut is not None:
                    if not fut.done():
                        fut.set_result(msg)
                elif "method" in msg:
                    self.events.put_nowait(msg)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 -- the tab or the browser went away
            pass
        finally:
            self.closed.set()
            for fut in self._waiting.values():
                if not fut.done():
                    fut.set_result({"error": {"message": "the tab closed"}})
            self._waiting.clear()

    async def send(self, method: str, params: dict | None = None, timeout: float = CDP_TIMEOUT_S) -> dict:
        if self.closed.is_set():
            return {"error": {"message": "the tab closed"}}
        self._id += 1
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._waiting[self._id] = fut
        try:
            await self._ws.send(json.dumps({"id": self._id, "method": method, "params": params or {}}))
            return await asyncio.wait_for(fut, timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._waiting.pop(self._id, None)
            return {"error": {"message": type(exc).__name__}}

    async def close(self) -> None:
        self._reader.cancel()
        try:
            await self._reader
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
        try:
            await self._ws.close()
        except Exception:  # noqa: BLE001
            pass


async def _attach(port: int, token: str) -> Any:
    """The DevTools connection to the tab whose title is ``token``."""
    import httpx
    import websockets

    target = None
    async with httpx.AsyncClient(trust_env=False, timeout=5.0) as http:
        for _ in range(20):
            try:
                pages = (await http.get(f"http://127.0.0.1:{port}/json")).json()
            except Exception:  # noqa: BLE001 -- the port is not up yet
                pages = []
            for item in pages if isinstance(pages, list) else []:
                if isinstance(item, dict) and item.get("type") == "page" and item.get("title") == token:
                    target = item
            if target is not None:
                break
            await asyncio.sleep(0.25)
    ws_url = str((target or {}).get("webSocketDebuggerUrl") or "")
    if not ws_url.startswith("ws://127.0.0.1:"):
        raise RuntimeError("the recording tab did not answer on its DevTools port")
    try:
        ws = await websockets.connect(ws_url, max_size=None, proxy=None)
    except TypeError:  # an older websockets has no proxy argument
        ws = await websockets.connect(ws_url, max_size=None)
    return _Cdp(ws)


def _fail(name: Any, error: str, **extra: Any) -> dict:
    out: dict[str, Any] = {"ok": False, "name": _cut(name, 80), "error": error}
    out.update(extra)
    return out


async def record(store: FlowStore, name: str, url: str, *, settings: Any = None,
                 keep_values: bool = False, overwrite: bool = False, description: str = "",
                 stop: asyncio.Event | None = None,
                 actor: Callable[[Any], Awaitable[Any]] | None = None,
                 timeout_s: float = 1800.0, debug_port: int = 0,
                 launcher: Callable[[str, int], Any] | None = None,
                 attach: Callable[[int, str], Awaitable[Any]] | None = None,
                 poll_s: float = POLL_S,
                 clock: Callable[[], float] = time.monotonic,
                 environ: Any = None, platform: str | None = None) -> dict:
    """Open a visible browser at ``url`` and record what the person does.

    Recording ends when the person closes the window, when ``stop`` is set
    (the CLI sets it on Enter and on Ctrl-C), when ``actor`` returns, or
    after ``timeout_s``. ``actor`` is a coroutine function that stands in
    for the person in a test: it gets the session (``client``, ``tab``,
    ``debug_port``) and drives the browser with real input. ``launcher``
    and ``attach`` replace the browser and its DevTools connection in a test.

    Returns ``{"ok", "name", "path", "steps", "parameters", "ended",
    "events"}``, or ``{"ok": False, "error"}``. Nothing is written when no
    step was recorded.
    """
    clean = store.clean_name(name)
    if not clean:
        return _fail(name, "a flow name is 1-64 of a-z, 0-9, dot, dash, underscore")
    url = (url or "").strip()
    why = _forms._url_refusal(url, [])
    if why:
        return _fail(clean, why.replace("form tools open", "a recording opens"))
    if not overwrite and store.path(clean).exists():
        return _fail(clean, f"a flow named {clean!r} exists already (record with overwrite to replace it)")
    why = no_display(environ, platform)
    if why:
        return _fail(clean, why, reason="no_display")

    profile = tempfile.mkdtemp(prefix="searchio-rec-")
    client = None
    cdp = None
    task: asyncio.Task | None = None
    builder = FlowBuilder(clean, url, keep_values=keep_values, description=description)
    tab = "rec-" + secrets.token_hex(4)
    token = "sio-" + secrets.token_hex(8)
    port = int(debug_port) or _free_port()
    ended = ""
    error = ""
    try:
        client = launcher(profile, port) if launcher is not None else headed_sidecar(
            settings, profile, debug_port=port)
        kind = await client.backend_kind()
        if kind != "patchright":
            reason = _cut(getattr(client, "_unavailable_reason", ""), 300)
            return _fail(clean, "the browser for recording did not start"
                         + (f": {reason}" if reason else f" (backend: {kind or 'not answering'})"),
                         reason="browser_unavailable")
        await client.call("new_tab", {"tab_id": tab}, timeout=60.0)
        # The sidecar opens the tab; a title on the blank page says which one it is.
        await client.call("eval", {"tab_id": tab, "js": "document.title = " + json.dumps(token)},
                          timeout=CDP_TIMEOUT_S)
        cdp = await (attach or _attach)(port, token)
        setup = [
            ("Page.enable", {}),
            ("Runtime.enable", {}),
            ("Runtime.addBinding", {"name": BINDING, "executionContextName": WORLD}),
            ("Page.addScriptToEvaluateOnNewDocument", {"source": install_script(), "worldName": WORLD}),
            ("Page.bringToFront", {}),
            # From the blank tab, so the person sees their page and nothing before it.
            ("Page.navigate", {"url": url}),
        ]
        for method, params in setup:
            reply = await cdp.send(method, params, timeout=LOAD_BUDGET_S if method == "Page.navigate" else CDP_TIMEOUT_S)
            bad = reply.get("error") or (reply.get("result") or {}).get("errorText")
            if bad and method != "Page.bringToFront":
                error = ("the page did not open in the recording window: "
                         + _cut(bad.get("message") if isinstance(bad, dict) else bad, 200))
                break
        session = SimpleNamespace(client=client, tab=tab, debug_port=port, url=url)
        if actor is not None and not error:
            task = asyncio.ensure_future(actor(session))
        started = clock()
        seen_page = False
        closing = 0
        while not error:
            if stop is not None and stop.is_set():
                ended = ended or "stopped"
            elif task is not None and task.done():
                ended = ended or "actor"
            elif clock() - started > timeout_s:
                ended = ended or "timeout"
            try:
                msg = await asyncio.wait_for(cdp.events.get(), poll_s)
            except asyncio.TimeoutError:
                msg = None
            if msg is not None:
                method = msg.get("method")
                params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                if method == "Runtime.bindingCalled" and params.get("name") == BINDING:
                    payload = params.get("payload")
                    ev = None
                    if isinstance(payload, str) and len(payload) <= MAX_PAYLOAD:
                        try:
                            ev = json.loads(payload)
                        except ValueError:
                            ev = None
                    if isinstance(ev, dict):
                        if ev.get("t") == "page":
                            seen_page = True
                            builder.feed(str(ev.get("url") or ""), ev.get("doc"), [], ev.get("ts"))
                        elif builder.events < MAX_EVENTS:
                            builder.feed("", None, [ev])
                elif method == "Inspector.detached" and params.get("reason") == "target_closed":
                    ended = ended or "closed"
                    break
                continue
            if cdp.closed.is_set():
                # The person closed the tab or the window.
                ended = ended or "closed"
                break
            if not seen_page and clock() - started > LOAD_BUDGET_S:
                error = "the page did not load in the recording window"
                break
            if ended:
                # A few quiet polls: the last events may still be on the way.
                closing += 1
                if closing > 2:
                    break
    except asyncio.CancelledError:
        raise
    except SidecarUnavailable as exc:
        # The whole browser went away: the person closed it, or it never came up.
        if builder.steps:
            ended = ended or "closed"
        else:
            error = f"the recording browser is not available: {_cut(exc, 300)}"
    except Exception as exc:  # noqa: BLE001 -- the contract is "returns a dict"
        log.debug("recorder: failed with %s", type(exc).__name__)
        error = f"recording failed: {type(exc).__name__}"
    finally:
        if task is not None:
            if not task.done():
                task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001 -- the stand-in's own failure
                error = error or f"the actor failed: {type(exc).__name__}: {_cut(exc, 200)}"
        if cdp is not None:
            try:
                await cdp.close()
            except Exception:  # noqa: BLE001 -- shutdown is best effort
                pass
        if client is not None:
            try:
                await client.close()
            except Exception as exc:  # noqa: BLE001 -- shutdown is best effort
                log.debug("recorder: closing the browser failed: %s", type(exc).__name__)
        await asyncio.to_thread(shutil.rmtree, profile, True)

    if error:
        return _fail(clean, error)
    if not builder.steps:
        return _fail(clean, "no step was recorded: nothing was typed or clicked before the recording ended",
                     ended=ended)
    flow, problems = normalize(builder.finish())
    if flow is None:
        return _fail(clean, "the recording did not make a valid flow: " + "; ".join(problems[:4]))
    err = store.save(flow, overwrite=overwrite)
    if err:
        return _fail(clean, err)
    out: dict[str, Any] = {
        "ok": True, "name": clean, "path": str(store.path(clean)), "steps": len(flow["steps"]),
        "parameters": [dict(p) for p in flow["parameters"]], "ended": ended or "stopped",
        "events": builder.events,
    }
    if builder.skipped:
        out["skipped"] = builder.skipped
    return out
