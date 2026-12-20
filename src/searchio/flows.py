"""Recorded flows: the file format, the store, and the replay.

A flow is a short list of steps a person did once in a browser (see
:mod:`searchio.recorder`): open a page, type into a field, press a button.
This module keeps flows on disk as readable JSON, checks them, and runs
them again on the browser tier with other values.

The constraints that shape the code:

* **A target has several locators.** Each step that touches an element
  carries its locators from the most robust to the least: role and
  accessible name, label text, ``name`` / ``id`` / test id / autocomplete,
  visible text, a short CSS path. Replay tries them in that order and says
  which one matched, so a redesign that renames ids does not break a flow.
* **A flow holds no secret.** A password or a one-time code is a named
  placeholder (``{{password}}``, ``{{totp}}``). Its value comes with the
  call, goes to the page, and is scrubbed from everything the call returns.
  A secret parameter with a stored default is refused at load.
* **Replay runs on form tabs.** Steps run on a :class:`searchio.forms.FormManager`
  tab: the sidecar's ``goto`` / ``click`` / ``fill`` verbs (real mouse path,
  real keystrokes, human delays), the forms page scripts for selects and
  for reading the page, the warm pool with ``warm=True``. The tab a run
  leaves open (``keep_tab``) is a form tab: ``form_inspect`` and
  ``form_fill`` continue on it.
* **A page that diverges stops the run.** A wall or a CAPTCHA page (the
  block classifier), an unexpected URL, a target no locator finds: the
  result names the step, what was expected, what the page shows, and the
  fields the page has now, which is what an agent needs to repair the flow
  with :meth:`FlowManager.patch`.

Every public method returns a JSON-serializable dict and does not raise for
anything a site, a page, a file or the browser does.
``asyncio.CancelledError`` propagates.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import secrets
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import parse_qsl, quote, urlsplit

from . import forms as _forms
from .errors import SidecarUnavailable

log = logging.getLogger(__name__)

__all__ = [
    "FlowManager", "FlowStore", "SCHEMA", "normalize", "parse_locator", "format_locator",
    "url_pattern", "url_matches", "placeholders", "headed_sidecar",
]

#: Version of the flow file format.
SCHEMA = 1

ACTIONS = ("goto", "click", "type", "select", "check", "press", "submit", "upload", "scroll", "wait")
#: Actions that act on an element.
TARGETED = frozenset(("click", "type", "select", "check", "press", "submit", "upload"))
#: Actions that carry a value.
VALUED = frozenset(("type", "select", "check", "upload"))
LOCATOR_KINDS = ("role", "label", "name", "id", "testid", "autocomplete", "placeholder", "href",
                 "text", "css")
EXTRACT_MODES = ("auto", "text", "rows", "none")

MAX_STEPS = 200
MAX_LOCATORS = 10
MAX_FLOW_BYTES = 512_000
DEFAULT_WAIT_MS = 8_000        # bounded wait for a target or an expected outcome
MAX_WAIT_MS = 60_000
POLL_S = 0.15
#: A locator that is not the first one must match on two reads this far apart
#: on a loaded page: a page that is still building may show a look-alike.
FALLBACK_HOLD_S = 0.45
URL_GRACE_MS = 3_000           # a page check waits this long for a pending navigation
FAIL_TEXT_CHARS = 600
FAIL_FIELDS = 12
FAIL_BUTTONS = 8
TEXT_CHARS = 6_000
MAX_ROWS = 30
HUMAN_TIMEOUT_MS = 8_000

#: The attribute the replay tags a located element with.
FLOW_ATTR = "data-sio-flow"

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_PARAM_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,39}$")
_PLACE_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]{0,39})\s*\}\}")
_NTH_RE = re.compile(r"^(.*?)\s*>>\s*nth=(\d{1,4})$", re.S)
_ROLE_RE = re.compile(r"^([a-z]{2,24})\[(.*)\]$", re.S)
#: A path segment that is an id, not a place: digits, a uuid, a long hex or token.
_ID_SEG_RE = re.compile(
    r"^(\d+|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{16,}"
    r"|(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]{20,})$", re.I)


# -- page scripts --------------------------------------------------------------
#
# Built with the forms module's ``_script`` (marker comment, ``ARGS`` on its
# own line) on top of its page library, so a control has one label, one type
# and one visibility rule in both modules.

#: Roles, accessible names and locator resolution. Shared by the recorder
#: (to write locators) and the replay (to resolve them).
JS_LOC = r"""
const FLOW = 'data-sio-flow';
let ROOTS = sweep().docs;
const nrm = (s) => squash(s).toLowerCase().replace(/^[*:\s]+|[*:\s]+$/g, '');
const cssq = (v) => JSON.stringify(String(v));
const qsa = (sel) => {
  const out = [];
  for (const r of ROOTS) {
    let l;
    try { l = r.querySelectorAll(sel); } catch (e) { continue; }
    for (const e of l) out.push(e);
  }
  return out;
};

function ctlType(el) {
  const t = el.localName;
  if (t === 'input' || t === 'select' || t === 'textarea') return ftype(el);
  const ce = el.getAttribute ? el.getAttribute('contenteditable') : null;
  return (ce !== null && ce !== 'false') ? 'richtext' : '';
}

function roleOf(el) {
  const r = squash(el.getAttribute('role')).toLowerCase();
  if (r) return r.split(' ')[0];
  const tag = el.localName;
  if (tag === 'a' || tag === 'area') return el.hasAttribute('href') ? 'link' : '';
  if (tag === 'button' || tag === 'summary') return 'button';
  if (tag === 'select') return (el.multiple || el.size > 1) ? 'listbox' : 'combobox';
  if (tag === 'textarea') return 'textbox';
  if (tag === 'img') return 'img';
  if (tag === 'option') return 'option';
  if (/^h[1-6]$/.test(tag)) return 'heading';
  if (tag === 'input') {
    const t = (el.getAttribute('type') || 'text').toLowerCase();
    if (t === 'button' || t === 'submit' || t === 'reset' || t === 'image') return 'button';
    if (t === 'checkbox') return 'checkbox';
    if (t === 'radio') return 'radio';
    if (t === 'range') return 'slider';
    if (t === 'number') return 'spinbutton';
    if (t === 'search') return el.hasAttribute('list') ? 'combobox' : 'searchbox';
    if (t === 'text' || t === 'email' || t === 'tel' || t === 'url') return el.hasAttribute('list') ? 'combobox' : 'textbox';
  }
  return '';
}

function labelText(el) {
  // A control's own label: a <label>, aria-labelledby, aria-label. No fallbacks.
  let t = '';
  const ls = el.labels ? Array.from(el.labels) : [];
  for (const l of ls) { t = ownText(l); if (t) break; }
  if (!t && !ls.length && el.closest) { const w = el.closest('label'); if (w) t = ownText(w); }
  if (!t) t = refText(el, 'aria-labelledby');
  if (!t) t = squash(el.getAttribute('aria-label'));
  return t;
}

function nameOf(el) {
  // The accessible name, the short way. '' when it is too long to be one.
  const tag = el.localName;
  let t = refText(el, 'aria-labelledby');
  if (!t) t = squash(el.getAttribute('aria-label'));
  if (!t && (tag === 'input' || tag === 'select' || tag === 'textarea')) {
    const ty = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : tag;
    if (ty === 'submit' || ty === 'button' || ty === 'reset') {
      t = squash(el.value) || (ty === 'submit' ? 'Submit' : (ty === 'reset' ? 'Reset' : ''));
    } else if (ty === 'image') t = squash(el.getAttribute('alt'));
    else { t = labelText(el); if (!t) t = squash(el.getAttribute('placeholder')); }
  } else if (!t) {
    if (tag === 'img') t = squash(el.getAttribute('alt'));
    else if ((el.textContent || '').length <= 400) t = squash(el.innerText || el.textContent);
    if (!t && el.querySelector) { const im = el.querySelector('img[alt]'); if (im) t = squash(im.getAttribute('alt')); }
  }
  if (!t) t = squash(el.getAttribute('title'));
  return t.length > 80 ? '' : t;
}

const seen = (el) => { const t = ctlType(el); return t ? usable(el, t) : shown(el); };

const ROLE_SEL = {
  button: 'button,summary,input[type=button],input[type=submit],input[type=reset],input[type=image],[role=button]',
  link: 'a[href],area[href],[role=link]',
  heading: 'h1,h2,h3,h4,h5,h6,[role=heading]',
  img: 'img,[role=img]',
  option: 'option,[role=option]',
};
const CTL_ROLES = {textbox: 1, searchbox: 1, combobox: 1, listbox: 1, spinbutton: 1, slider: 1, checkbox: 1, radio: 1};
const ATTR_SEL = {
  name: '[name=$]',
  id: '[id=$]',
  testid: '[data-testid=$],[data-test=$],[data-test-id=$],[data-qa=$],[data-cy=$]',
  autocomplete: '[autocomplete=$]',
  placeholder: '[placeholder=$]',
  href: 'a[href=$],area[href=$]',
};
const TEXT_SEL = 'a,button,summary,label,option,[role],[onclick],input[type=submit],input[type=button],' +
  'input[type=reset],li,td,th,span,div,p,h1,h2,h3,h4,h5,h6';

function resolve(l) {
  // Every element a locator names that a person could see, in tree order.
  let c = [];
  const v = l.value;
  if (l.by === 'role') {
    const want = nrm(v), role = l.role;
    const sel = ROLE_SEL[role] || (CTL_ROLES[role] ? 'input,select,textarea,[role=' + role + ']' : '[role=' + role + ']');
    c = qsa(sel).filter((e) => roleOf(e) === role && nrm(nameOf(e)) === want);
  } else if (l.by === 'label') {
    const want = nrm(v);
    c = qsa('input,select,textarea,[contenteditable]').filter((e) => nrm(labelText(e)) === want);
  } else if (l.by === 'text') {
    const want = nrm(v);
    const all = qsa(TEXT_SEL).filter((e) => {
      if (e.localName === 'input') return nrm(e.value) === want;
      const tc = e.textContent || '';
      if (tc.length > 400) return false;
      return nrm(e.innerText || tc) === want;
    });
    // The innermost element that shows the text, not every box around it.
    c = all.filter((e) => !all.some((d) => d !== e && e.contains(d)));
  } else if (l.by === 'css') {
    c = qsa(v);
  } else if (ATTR_SEL[l.by]) {
    c = qsa(ATTR_SEL[l.by].split('$').join(cssq(v)));
  }
  return c.filter(seen);
}

const NOT_TYPED = {checkbox: 1, radio: 1, file: 1, select: 1};
function fits(el) {
  // A locator that drifted onto another kind of control is not a match: a
  // one-time code must not go into the e-mail field of the page before.
  const k = ARGS.kind || '';
  if (!k) return true;
  const t = ctlType(el);
  if (k === 'typable') return !!t && !NOT_TYPED[t] && !BTN_T[t];
  if (k === 'text') return !!t && t !== 'password' && !NOT_TYPED[t] && !BTN_T[t];
  if (k[0] === '=') return t === k.slice(1);
  return t === k;
}

function pick(locs) {
  // The first locator that names exactly one element wins. With none, the
  // first locator that names any: its first match.
  let first = null;
  for (let i = 0; i < locs.length; i++) {
    const l = locs[i];
    const m = resolve(l).filter(fits);
    if (!m.length) continue;
    if (typeof l.nth === 'number') {
      if (l.nth < m.length) return {i: i, el: m[l.nth], n: m.length};
      continue;
    }
    if (m.length === 1) return {i: i, el: m[0], n: 1};
    if (!first) first = {i: i, el: m[0], n: m.length};
  }
  return first;
}

function marked(mark) {
  for (const r of ROOTS) {
    let e = null;
    try { e = r.querySelector('[' + FLOW + '=' + cssq(mark) + ']'); } catch (x) {}
    if (e) return e;
  }
  return null;
}
"""

_JS_LOCATE = r"""
const out = {url: location.href, title: cut(document.title, 200), ready: document.readyState,
             t0: Math.round(performance.timeOrigin), found: -1};
const hit = pick(ARGS.locators);
if (!hit) return out;
const el = hit.el;
out.found = hit.i;
out.n = hit.n;
out.tag = el.localName;
out.type = ctlType(el);
out.frame = el.ownerDocument !== document;
if (!ARGS.mark) return out;
for (const r of ROOTS) {
  try { for (const x of r.querySelectorAll('[' + FLOW + ']')) x.removeAttribute(FLOW); } catch (e) {}
}
el.setAttribute(FLOW, ARGS.mark);
try {
  const b = el.getBoundingClientRect(), w = winOf(el);
  if (!(b.top >= 0 && b.left >= 0 && b.bottom <= w.innerHeight && b.right <= w.innerWidth)) {
    el.scrollIntoView({block: 'center', inline: 'nearest'});
    out.scrolled = true;
  }
} catch (e) {}
if (out.type) {
  let r = el.getAttribute(ATTR);
  if (!r) {
    const sc = scan(ARGS);
    out.hi_f = sc.schema.hi_f;
    out.hi_s = sc.schema.hi_s;
    r = el.getAttribute(ATTR);
  }
  if (r) out.ref = r;
  if (out.type === 'checkbox' || out.type === 'radio') out.checked = !!el.checked;
}
out.disabled = !!(el.disabled || el.getAttribute('aria-disabled') === 'true');
return out;
"""

_JS_ACT = r"""
const el = marked(ARGS.mark);
if (!el) return {ok: false, error: 'gone'};
const op = ARGS.op;
if (op === 'len') {
  const v = ctlType(el) === 'richtext' ? squash(el.innerText || el.textContent) : String(el.value || '');
  return {ok: true, len: v.length};
}
const w = winOf(el);
const form = el.localName === 'form' ? el : formOf(el);
if (op === 'submit' && !form) return {ok: false, error: 'noform'};
const send = (f) => {
  const P = (w.HTMLFormElement || HTMLFormElement).prototype;
  if (P.requestSubmit) P.requestSubmit.call(f);
  else if (f.dispatchEvent(new Event('submit', {bubbles: true, cancelable: true}))) P.submit.call(f);
};
// After this script has answered: an action that navigates must not take
// the answer down with the page.
tick().then(() => {
  try {
    if (op === 'click') el.click();
    else if (op === 'submit') send(form);
    else if (op === 'press') {
      try { el.focus({preventScroll: true}); } catch (e) {}
      const K = w.KeyboardEvent || KeyboardEvent;
      const init = {key: ARGS.key, code: ARGS.key, keyCode: 13, which: 13, bubbles: true, cancelable: true, composed: true};
      const a = el.dispatchEvent(new K('keydown', init));
      const b = el.dispatchEvent(new K('keypress', init));
      el.dispatchEvent(new K('keyup', init));
      if (a && b && ARGS.key === 'Enter') {
        const tag = el.localName;
        if (tag === 'input' && form) send(form);
        else if (tag === 'button' || tag === 'a' || tag === 'summary' || el.getAttribute('role') === 'button') el.click();
      }
    }
  } catch (e) {}
});
return {ok: true};
"""

_JS_SCROLL = r"""
const y = ARGS.to === 'bottom' ? Math.max(document.documentElement.scrollHeight, document.body ? document.body.scrollHeight : 0) : ARGS.to;
const from = window.scrollY, hops = 4;
for (let i = 1; i <= hops; i++) {
  window.scrollTo(0, from + (y - from) * i / hops);
  await new Promise((done) => setTimeout(done, 120));
}
return {ok: true, y: Math.round(window.scrollY)};
"""


# -- locators -----------------------------------------------------------------

def parse_locator(text: Any) -> dict:
    """``"name=q"`` -> ``{"by": "name", "value": "q"}``. Raises ValueError.

    The forms: ``role=button[Search]``, ``label=Email``, ``name=q``,
    ``id=q``, ``testid=go``, ``autocomplete=username``, ``placeholder=...``,
    ``href=/cart``, ``text=Sign in``, ``css=form > input``. A trailing
    ``>> nth=1`` picks one of several matches (0 is the first).
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("a locator is a string like name=q")
    s = text.strip()
    nth: int | None = None
    m = _NTH_RE.match(s)
    if m:
        s, nth = m.group(1).strip(), int(m.group(2))
    kind, sep, value = s.partition("=")
    kind = kind.strip().lower()
    if not sep or kind not in LOCATOR_KINDS:
        raise ValueError(f"locator {_cut(text, 60)!r} is not kind=value (kinds: {', '.join(LOCATOR_KINDS)})")
    value = value.strip() if kind != "css" else value.strip()
    out: dict[str, Any] = {"by": kind}
    if kind == "role":
        rm = _ROLE_RE.match(value)
        if not rm:
            raise ValueError(f"locator {_cut(text, 60)!r}: a role locator is role=button[Its name]")
        out["role"], out["value"] = rm.group(1), rm.group(2).strip()
    else:
        out["value"] = value
    if not out["value"] and kind != "role":
        raise ValueError(f"locator {_cut(text, 60)!r} has no value")
    if nth is not None:
        out["nth"] = nth
    return out


def format_locator(loc: dict) -> str:
    """The inverse of :func:`parse_locator`."""
    by = str(loc.get("by") or "")
    value = str(loc.get("value") or "")
    s = f"role={loc.get('role', '')}[{value}]" if by == "role" else f"{by}={value}"
    if isinstance(loc.get("nth"), int):
        s += f" >> nth={loc['nth']}"
    return s


# -- URL patterns ---------------------------------------------------------------

def url_pattern(url: str) -> str:
    """The pattern a step stores for a page: host and path, with path segments
    that are ids (numbers, uuids, long tokens) as ``*``. Query and fragment
    are left out: they change from run to run."""
    try:
        p = urlsplit(url)
    except ValueError:
        return ""
    if not p.scheme or not p.netloc:
        return ""
    segs = ["*" if _ID_SEG_RE.match(s) else s for s in p.path.split("/")]
    return f"{p.scheme}://{p.netloc.lower()}{'/'.join(segs) or '/'}"


def url_matches(pattern: str, url: str) -> bool:
    """Whether ``url`` is the page ``pattern`` describes.

    ``*`` stands for one path segment (or part of one), ``**`` for anything.
    The URL's query and fragment are ignored unless the pattern has a
    query: then each ``key=value`` in it must be in the URL (``key=*``
    accepts any value). A trailing slash does not count.
    """
    if not pattern:
        return True
    try:
        u = urlsplit(url)
    except ValueError:
        return False
    pat, _, pat_query = pattern.partition("?")
    pat = pat.split("#", 1)[0].rstrip("/")
    have = f"{u.scheme}://{u.netloc.lower()}{u.path}".rstrip("/")
    rx = "".join(".*" if tok == "**" else ("[^/]*" if tok == "*" else re.escape(tok))
                 for tok in re.split(r"(\*\*|\*)", pat))
    try:
        if not re.fullmatch(rx, have, re.I):
            return False
    except re.error:
        return False
    if pat_query:
        got = dict(parse_qsl(u.query, keep_blank_values=True))
        for k, v in parse_qsl(pat_query.split("#", 1)[0], keep_blank_values=True):
            if k not in got or (v != "*" and got[k] != v):
                return False
    return True


# -- small helpers ----------------------------------------------------------------

def _cut(value: Any, limit: int = 200) -> str:
    text = value if isinstance(value, str) else ("" if value is None else str(value))
    return text if len(text) <= limit else text[:limit]


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def placeholders(value: Any) -> list[str]:
    """The parameter names a value refers to (``{{name}}``), in order."""
    if not isinstance(value, str):
        return []
    return list(dict.fromkeys(_PLACE_RE.findall(value)))


def _render(value: Any, vals: dict[str, str], *, url: bool = False) -> Any:
    if not isinstance(value, str):
        return value
    return _PLACE_RE.sub(
        lambda m: quote(vals.get(m.group(1), ""), safe="") if url else vals.get(m.group(1), ""), value)


def secret_name(name: str) -> bool:
    """Whether a parameter name says its value is a secret."""
    n = name.lower()
    return bool(_forms._SECRET_RE.search(n)) or any(
        tok in n for tok in ("totp", "otp", "token", "passcode", "one_time", "2fa", "mfa"))


def secret_env(name: str) -> str:
    """The environment variable a replay reads a secret parameter from when
    the caller gives none: ``password`` -> ``SEARCHIO_FLOW_SECRET_PASSWORD``."""
    return "SEARCHIO_FLOW_SECRET_" + re.sub(r"[^A-Za-z0-9]+", "_", str(name)).upper()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def headed_sidecar(settings: Any, profile_dir: Path | str, *, debug_port: int = 0) -> Any:
    """A patchright sidecar of its own with a window a person can see.

    Its own port and its own browser profile, so it runs beside the shared
    browser. ``debug_port`` opens the browser's DevTools port on loopback
    (a test drives real input through it).
    """
    from .net.sidecar import SidecarClient

    s = settings
    env = {
        "SWARM_BROWSER_HEADLESS": "0",
        "SWARM_BROWSER_WINDOW_MODE": "headful",
        "SWARM_BROWSER_IDENTITY": "1",
        "SWARM_BROWSER_PROFILE_FRESH": "0",
        "SWARM_BROWSER_IDENTITY_DIR": str(profile_dir),
        # This window is its own visitor: never the operator's browser cookies.
        "SWARM_BROWSER_IMPORT_COOKIES": "0",
        "SWARM_BROWSER_IMPORT_STATE_FILE": "",
        # A locked profile fails loudly instead of running without it.
        "SWARM_BROWSER_LOCK_STRICT": "1",
        "SWARM_BROWSER_HEADFUL_FALLBACK": "0",
    }
    if debug_port:
        env["SWARM_BROWSER_CDP_PORT"] = str(int(debug_port))
    return SidecarClient(
        script=str(getattr(s, "sidecar_script", "") or ""),
        port=_free_port(),
        token=str(getattr(s, "sidecar_token", "") or "") or secrets.token_urlsafe(24),
        python=str(getattr(s, "sidecar_python", "") or ""),
        proxy=str(getattr(s, "browser_proxy", "") or "") or str(getattr(s, "proxy", "") or ""),
        autostart=True,
        adopt_existing=False,
        boot_timeout_s=float(getattr(s, "sidecar_boot_timeout_s", 120.0) or 120.0),
        request_timeout_s=float(getattr(s, "tier2_timeout_s", 90.0) or 90.0),
        env=env,
    )


# -- the file format --------------------------------------------------------------

def _norm_target(raw: Any, where: str, errors: list[str]) -> dict | None:
    """A target as ``{"locators": [...], "label"?, "type"?}``. A string or a
    list of strings is accepted as the locators alone."""
    if isinstance(raw, str):
        raw = {"locators": [raw]}
    elif isinstance(raw, list):
        raw = {"locators": raw}
    if not isinstance(raw, dict):
        errors.append(f'{where}: needs "target" with a "locators" list (like ["name=q"])')
        return None
    locs = raw.get("locators")
    if isinstance(locs, str):
        locs = [locs]
    if not isinstance(locs, list) or not locs:
        errors.append(f'{where}: "target" needs at least one locator (like "name=q")')
        return None
    if len(locs) > MAX_LOCATORS:
        errors.append(f"{where}: at most {MAX_LOCATORS} locators")
        return None
    out_locs: list[str] = []
    for item in locs:
        try:
            out_locs.append(format_locator(parse_locator(item)))
        except ValueError as exc:
            errors.append(f"{where}: {exc}")
            return None
    out: dict[str, Any] = {}
    for k in ("label", "type"):
        v = raw.get(k)
        if isinstance(v, str) and v:
            out[k] = _cut(v, 120)
    out["locators"] = out_locs
    return out


def _norm_expect(raw: Any, where: str, errors: list[str]) -> dict | None:
    if raw in (None, {}, ""):
        return None
    if not isinstance(raw, dict):
        errors.append(f'{where}: "expect" is an object: {{"url": "..."}}, {{"appears": ["name=q"]}} '
                      'or {"text": "..."}')
        return None
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k == "url":
            if not isinstance(v, str) or not v.strip():
                errors.append(f'{where}: expect "url" is a URL pattern string')
                return None
            out["url"] = v.strip()
        elif k == "text":
            if not isinstance(v, str) or not v.strip():
                errors.append(f'{where}: expect "text" is the text the page must show')
                return None
            out["text"] = _cut(v.strip(), 200)
        elif k == "appears":
            t = _norm_target(v, where + " expect appears", errors)
            if t is None:
                return None
            out["appears"] = t["locators"]
        elif k == "within_ms":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= MAX_WAIT_MS:
                errors.append(f'{where}: expect "within_ms" is a number of milliseconds up to {MAX_WAIT_MS}')
                return None
            out["within_ms"] = int(v)
        else:
            errors.append(f'{where}: unknown expect key "{_cut(k, 40)}" (use url, appears, text, within_ms)')
            return None
    if not any(k in out for k in ("url", "text", "appears")):
        errors.append(f"{where}: expect needs url, appears or text")
        return None
    return out


def _norm_step(raw: Any, n: int, errors: list[str]) -> dict | None:
    where = f"step {n}"
    if not isinstance(raw, dict):
        errors.append(f"{where}: a step is an object with an \"action\"")
        return None
    action = raw.get("action")
    if not isinstance(action, str) or action.strip().lower() not in ACTIONS:
        errors.append(f"{where}: unknown action {_cut(action, 30)!r} (use {', '.join(ACTIONS)})")
        return None
    action = action.strip().lower()
    where = f"step {n} ({action})"
    out: dict[str, Any] = {"action": action}
    before = len(errors)
    if action == "goto":
        url = raw.get("url")
        if not isinstance(url, str) or not url.strip():
            errors.append(f'{where}: needs "url"')
            return None
        probe = _PLACE_RE.sub("x", url.strip())
        try:
            parts = urlsplit(probe)
        except ValueError:
            parts = None
        if parts is None or parts.scheme not in ("http", "https") or not parts.netloc:
            errors.append(f'{where}: "url" must be an http or https URL')
            return None
        out["url"] = url.strip()
    if action in TARGETED:
        target = _norm_target(raw.get("target"), where, errors)
        if target is None:
            return None
        out["target"] = target
    if action in VALUED:
        if "value" not in raw:
            errors.append(f'{where}: needs "value"' + (' (true or false)' if action == "check" else ""))
            return None
        v = raw["value"]
        if action == "check":
            if not isinstance(v, bool) and not (isinstance(v, str) and (placeholders(v) or _forms._as_bool(v) is not None)):
                errors.append(f'{where}: "value" is true, false or a {{{{parameter}}}}')
                return None
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            v = str(v)
        elif not isinstance(v, str):
            errors.append(f'{where}: "value" is a string (a literal or a {{{{parameter}}}})')
            return None
        out["value"] = v
    if action == "press":
        key = raw.get("key", "Enter")
        if key != "Enter":
            errors.append(f'{where}: the only key a flow presses is "Enter"')
            return None
        out["key"] = "Enter"
    if action == "scroll":
        to = raw.get("to", "bottom")
        if to != "bottom" and (isinstance(to, bool) or not isinstance(to, (int, float)) or to < 0):
            errors.append(f'{where}: "to" is "bottom" or a pixel offset')
            return None
        out["to"] = "bottom" if to == "bottom" else int(to)
    if action == "wait":
        ms = raw.get("ms", 1000)
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not 0 <= ms <= 30_000:
            errors.append(f'{where}: "ms" is a number of milliseconds up to 30000')
            return None
        out["ms"] = int(ms)
    page = raw.get("page")
    if isinstance(page, str) and page.strip():
        out["page"] = page.strip()
    elif page not in (None, ""):
        errors.append(f'{where}: "page" is a URL pattern string')
        return None
    pause = raw.get("pause_ms")
    if pause is not None:
        if isinstance(pause, bool) or not isinstance(pause, (int, float)) or pause < 0:
            errors.append(f'{where}: "pause_ms" is a number of milliseconds')
            return None
        out["pause_ms"] = min(int(pause), 30_000)
    expect = _norm_expect(raw.get("expect"), where, errors)
    if len(errors) > before:
        return None
    if expect:
        out["expect"] = expect
    note = raw.get("note")
    if isinstance(note, str) and note.strip():
        out["note"] = _cut(note.strip(), 200)
    return out


def _step_params(step: dict) -> list[tuple[str, bool]]:
    """``(name, in_url)`` for every parameter a step refers to."""
    out: list[tuple[str, bool]] = [(n, True) for n in placeholders(step.get("url"))]
    out.extend((n, False) for n in placeholders(step.get("value")))
    exp = step.get("expect") or {}
    out.extend((n, True) for n in placeholders(exp.get("url")))
    out.extend((n, False) for n in placeholders(exp.get("text")))
    return out


def normalize(raw: Any, *, name: str = "") -> tuple[dict | None, list[str]]:
    """Check a flow and return it in its canonical shape: ``(flow, [])`` or
    ``(None, problems)``. Every problem names the step it is in.

    Parameters follow the steps: one that a step refers to and the file
    does not declare is added (required; secret when its name says so), and
    one no step refers to is dropped.
    """
    errors: list[str] = []
    if not isinstance(raw, dict):
        return None, ["a flow is a JSON object"]
    version = raw.get("schema", SCHEMA)
    if version != SCHEMA:
        return None, [f"schema {_cut(version, 20)!r} is not supported (this searchio reads schema {SCHEMA})"]
    flow_name = str(raw.get("name") or name or "").strip().lower()
    if not _NAME_RE.match(flow_name):
        errors.append("name: use 1-64 of a-z, 0-9, dot, dash, underscore, starting with a letter or digit")
    steps_raw = raw.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        return None, errors + ['"steps" must be a non-empty list']
    if len(steps_raw) > MAX_STEPS:
        return None, errors + [f"a flow has at most {MAX_STEPS} steps"]
    steps: list[dict] = []
    for i, item in enumerate(steps_raw):
        step = _norm_step(item, i + 1, errors)
        if step is not None:
            steps.append(step)
    start_url = str(raw.get("start_url") or "").strip()
    if steps and len(steps) == len(steps_raw):
        if steps[0]["action"] != "goto":
            if not start_url:
                errors.append('step 1: a flow starts with a goto step (or give "start_url")')
            else:
                steps.insert(0, {"action": "goto", "url": start_url})
        if steps and steps[0]["action"] == "goto":
            start_url = steps[0]["url"]

    declared: dict[str, dict] = {}
    params_raw = raw.get("parameters") or []
    if not isinstance(params_raw, list):
        errors.append('"parameters" must be a list')
        params_raw = []
    for i, p in enumerate(params_raw):
        if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not _PARAM_RE.match(p["name"]):
            errors.append(f"parameter {i + 1}: needs a \"name\" (letters, digits, underscore)")
            continue
        entry: dict[str, Any] = {"name": p["name"]}
        secret = p.get("secret") is True
        if "default" in p and p["default"] is not None:
            if not isinstance(p["default"], (str, int, float)) or isinstance(p["default"], bool):
                errors.append(f"parameter {p['name']}: \"default\" is a string")
                continue
            if secret and str(p["default"]) != "":
                errors.append(f"parameter {p['name']}: a secret parameter must not store a default; "
                              "its value comes with each run")
                continue
            if not secret:
                entry["default"] = str(p["default"])
        if secret:
            entry["secret"] = True
        if isinstance(p.get("description"), str) and p["description"].strip():
            entry["description"] = _cut(p["description"].strip(), 200)
        declared[p["name"]] = entry

    params: list[dict] = []
    seen: set[str] = set()
    for i, step in enumerate(steps):
        for pname, in_url in _step_params(step):
            entry = declared.get(pname)
            if entry is None:
                entry = {"name": pname}
                if secret_name(pname):
                    entry["secret"] = True
                declared[pname] = entry
            if in_url and entry.get("secret"):
                errors.append(f"step {i + 1} ({step['action']}): the secret parameter {pname} must not go "
                              "into a URL")
            if pname not in seen:
                seen.add(pname)
                params.append(entry)

    extract_raw = raw.get("extract")
    extract: dict[str, Any] = {"mode": "auto"}
    if isinstance(extract_raw, str):
        extract_raw = {"mode": extract_raw}
    if isinstance(extract_raw, dict):
        mode = str(extract_raw.get("mode") or "auto").strip().lower()
        if mode not in EXTRACT_MODES:
            errors.append(f"extract: mode must be one of {', '.join(EXTRACT_MODES)}")
        else:
            extract["mode"] = mode
        for k, hi in (("max_chars", 100_000), ("max_rows", 500)):
            v = extract_raw.get(k)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= hi:
                errors.append(f"extract: {k} is a number up to {hi}")
            else:
                extract[k] = int(v)
    elif extract_raw is not None:
        errors.append('extract: an object like {"mode": "text"}')
    if errors:
        return None, errors
    flow: dict[str, Any] = {
        "schema": SCHEMA,
        "name": flow_name,
        "created": _cut(raw.get("created"), 40) or _now_iso(),
        "start_url": start_url,
    }
    if isinstance(raw.get("description"), str) and raw["description"].strip():
        flow["description"] = _cut(raw["description"].strip(), 400)
    flow["parameters"] = params
    flow["steps"] = steps
    flow["extract"] = extract
    return flow, []


class FlowStore:
    """Flows on disk: one ``<name>.json`` per flow under one directory."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def __repr__(self) -> str:
        return f"FlowStore({str(self.root)!r})"

    @staticmethod
    def clean_name(name: Any) -> str:
        """The name as stored, or '' when it is not a flow name."""
        n = str(name or "").strip().lower()
        return n if _NAME_RE.match(n) and ".." not in n and not n.endswith(".") else ""

    def path(self, name: str) -> Path:
        return self.root / f"{name}.json"

    def names(self) -> list[str]:
        try:
            files = sorted(p for p in self.root.iterdir() if p.is_file() and p.suffix == ".json")
        except OSError:
            return []
        return [p.stem for p in files if self.clean_name(p.stem) == p.stem]

    def load(self, name: Any) -> tuple[dict | None, str]:
        """``(flow, "")`` or ``(None, why)``."""
        n = self.clean_name(name)
        if not n:
            return None, f"{_cut(name, 60)!r} is not a flow name"
        path = self.path(n)
        try:
            if path.stat().st_size > MAX_FLOW_BYTES:
                return None, f"the flow file {path.name} is too large"
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            have = self.names()
            return None, (f"no flow named {n!r}" + (f"; flows here: {', '.join(have[:20])}" if have
                                                    else "; no flow is recorded yet"))
        except (OSError, ValueError) as exc:
            return None, f"the flow file {path.name} cannot be read: {type(exc).__name__}: {_cut(exc, 200)}"
        flow, problems = normalize(raw, name=n)
        if flow is None:
            return None, f"the flow file {path.name} is not valid: " + "; ".join(problems[:6])
        flow["name"] = n  # the file name is the name
        return flow, ""

    def _ipc_lock(self):
        from .net.filelock import InterProcessLock

        return InterProcessLock(self.root / ".flows.lock", timeout_s=10.0)

    def save(self, flow: dict, *, overwrite: bool = True) -> str:
        """Write a checked flow. Returns '' or why it was not written."""
        clean, problems = normalize(flow)
        if clean is None:
            return "; ".join(problems[:6])
        path = self.path(clean["name"])
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with self._ipc_lock():
                if not overwrite and path.exists():
                    return f"a flow named {clean['name']!r} exists already"
                tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
                tmp.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                for attempt in range(5):
                    try:
                        os.replace(tmp, path)
                        break
                    except PermissionError:
                        if attempt == 4:
                            raise
                        time.sleep(0.02 * (attempt + 1))
        except (OSError, TimeoutError) as exc:
            return f"the flow could not be written: {type(exc).__name__}: {_cut(exc, 200)}"
        return ""

    def delete(self, name: Any) -> bool:
        n = self.clean_name(name)
        if not n:
            return False
        try:
            self.path(n).unlink()
            return True
        except OSError:
            return False

    def rename(self, old: Any, new: Any) -> str:
        """Returns '' or why the flow was not renamed."""
        self.root.mkdir(parents=True, exist_ok=True)
        with self._ipc_lock():
            flow, err = self.load(old)
            if flow is None:
                return err
            n = self.clean_name(new)
            if not n:
                return f"{_cut(new, 60)!r} is not a flow name (a-z, 0-9, dot, dash, underscore)"
            if n == flow["name"]:
                return ""
            if self.path(n).exists():
                return f"a flow named {n!r} exists already"
            was = flow["name"]
            flow["name"] = n
            path = self.path(n)
            try:
                tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
                tmp.write_text(json.dumps(flow, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                for attempt in range(5):
                    try:
                        os.replace(tmp, path)
                        break
                    except PermissionError:
                        if attempt == 4:
                            raise
                        time.sleep(0.02 * (attempt + 1))
            except OSError as exc:
                return f"the flow could not be written: {type(exc).__name__}: {_cut(exc, 200)}"
            self.delete(was)
            return ""


# -- what an agent sees ---------------------------------------------------------

def _target_text(target: dict) -> str:
    label = target.get("label") or ""
    kind = target.get("type") or ""
    if label and kind:
        return f"{label} ({kind})"
    return label or kind or target["locators"][0]


def _shape_step(step: dict, n: int) -> dict:
    out: dict[str, Any] = {"n": n, "action": step["action"]}
    if "url" in step:
        out["url"] = step["url"]
    if "target" in step:
        out["target"] = _target_text(step["target"])
        out["locators"] = list(step["target"]["locators"])
    for k in ("value", "key", "to", "ms", "page", "expect", "note"):
        if k in step:
            out[k] = step[k]
    return out


def _shape_params(flow: dict) -> list[dict]:
    out = []
    for p in flow["parameters"]:
        e: dict[str, Any] = {"name": p["name"], "required": "default" not in p}
        if p.get("secret"):
            e["secret"] = True
        if "default" in p:
            e["default"] = p["default"]
        if p.get("description"):
            e["description"] = p["description"]
        out.append(e)
    return out


def describe_step(step: dict, n: int) -> str:
    """``step 3 (type into "Email")``: how a result names a step."""
    target = step.get("target")
    if target:
        what = target.get("label") or target["locators"][0]
        return f'step {n} ({step["action"]} "{_cut(what, 60)}")'
    return f"step {n} ({step['action']})"


# -- the manager --------------------------------------------------------------------

def _sites(steps: list) -> set[str]:
    """The hosts (with port) a flow's goto steps open."""
    out: set[str] = set()
    for st in steps:
        if isinstance(st, dict) and st.get("action") == "goto":
            try:
                out.add(urlsplit(str(st.get("url") or "")).netloc.lower())
            except ValueError:
                out.add("?")
    return out


def _kind(step: dict) -> str:
    """The kind of control a step's target must be (see ``fits`` in the page
    script), from the action and the recorded field type."""
    action = step.get("action")
    rtype = str((step.get("target") or {}).get("type") or "")
    if action == "type":
        if rtype == "password":
            return "password"
        if not rtype or rtype == "richtext":
            return "=richtext" if rtype else "typable"
        secret = any(secret_name(n) for n in placeholders(step.get("value")))
        return "=" + rtype if secret else "text"
    if action == "select":
        return "select"
    if action == "check":
        return rtype if rtype in ("checkbox", "radio") else ""
    if action == "upload":
        return "file"
    return ""


class FlowManager:
    """List, show, repair and replay recorded flows.

    ``forms`` returns the :class:`searchio.forms.FormManager` the replay
    opens its tabs on; ``headed`` returns a sidecar client with a visible
    window (``visible=True``). Both are called lazily, so a manager that
    only lists flows starts no browser.
    """

    def __init__(self, *, store: FlowStore, forms: Callable[[], Any],
                 headed: Callable[[], Any] | None = None,
                 wait_ms: int = DEFAULT_WAIT_MS, pace: float = 1.0,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 rng: Callable[[], float] = random.random) -> None:
        self.store = store
        self._forms = forms
        self._headed = headed
        self._wait_ms = max(500, min(int(wait_ms), MAX_WAIT_MS))
        self._pace = max(0.0, float(pace))
        self._clock = clock
        self._sleep = sleep
        self._rng = rng
        self._visible: Any = None
        self._visible_lock: asyncio.Lock | None = None

    def __repr__(self) -> str:
        return f"FlowManager({str(self.store.root)!r})"

    # -- the store, as results ------------------------------------------------

    def list(self) -> dict:
        """``{"ok", "flows": [{"name", "start_url", "steps", "parameters", "created"}], "dir"}``."""
        flows: list[dict] = []
        for name in self.store.names():
            flow, err = self.store.load(name)
            if flow is None:
                flows.append({"name": name, "error": _cut(err, 300)})
                continue
            entry: dict[str, Any] = {
                "name": name, "start_url": flow["start_url"], "steps": len(flow["steps"]),
                "parameters": [p["name"] for p in flow["parameters"]], "created": flow["created"]}
            if flow.get("description"):
                entry["description"] = flow["description"]
            flows.append(entry)
        return {"ok": True, "flows": flows, "dir": str(self.store.root)}

    def show(self, name: str) -> dict:
        """One flow with its steps numbered from 1: what to read before a
        run, and what to edit with :meth:`patch`."""
        flow, err = self.store.load(name)
        if flow is None:
            return {"ok": False, "name": _cut(name, 80), "error": err}
        out: dict[str, Any] = {"ok": True, "name": flow["name"], "start_url": flow["start_url"],
                               "created": flow["created"]}
        if flow.get("description"):
            out["description"] = flow["description"]
        out["parameters"] = _shape_params(flow)
        out["steps"] = [_shape_step(s, i + 1) for i, s in enumerate(flow["steps"])]
        out["extract"] = flow["extract"]
        out["path"] = str(self.store.path(flow["name"]))
        return out

    def delete(self, name: str) -> dict:
        n = self.store.clean_name(name)
        if not n or not self.store.delete(n):
            return {"ok": False, "name": _cut(name, 80), "error": f"no flow named {_cut(name, 60)!r}"}
        return {"ok": True, "name": n, "deleted": True}

    def rename(self, name: str, new_name: str) -> dict:
        err = self.store.rename(name, new_name)
        if err:
            return {"ok": False, "name": _cut(name, 80), "error": err}
        return {"ok": True, "name": self.store.clean_name(new_name), "renamed_from": self.store.clean_name(name)}

    def patch(self, name: str, step: int, *, locators: Any = None, value: Any = None,
              expect: Any = None, insert: Any = None, delete: bool = False) -> dict:
        """Repair one step. Steps are numbered from 1, as :meth:`show` lists them.

        ``locators`` replaces the step's locators, ``value`` its value,
        ``expect`` its expected outcome (``{}`` removes it). ``insert`` is a
        new step placed before step ``step`` (``steps + 1`` appends).
        ``delete`` removes the step. The flow is checked before it is
        written; the reply is the flow as :meth:`show` gives it.
        """
        flow, err = self.store.load(name)
        if flow is None:
            return {"ok": False, "name": _cut(name, 80), "error": err}
        steps: list[dict] = flow["steps"]
        total = len(steps)
        sites_before = _sites(steps)
        if isinstance(step, bool) or not isinstance(step, int):
            return {"ok": False, "name": flow["name"], "error": "step is a number, counted from 1"}
        changes = sum(x is not None for x in (locators, value, expect)) + bool(delete) + (insert is not None)
        if not changes:
            return {"ok": False, "name": flow["name"],
                    "error": "nothing to change: give locators, value, expect, insert or delete"}
        if insert is not None:
            if delete or locators is not None or value is not None or expect is not None:
                return {"ok": False, "name": flow["name"], "error": "insert goes alone: one change per call"}
            if not 1 <= step <= total + 1:
                return {"ok": False, "name": flow["name"],
                        "error": f"insert before step 1 to {total + 1}; the flow has {total} steps"}
            if not isinstance(insert, dict):
                return {"ok": False, "name": flow["name"], "error": "insert is a step object with an action"}
            steps.insert(step - 1, insert)
        else:
            if not 1 <= step <= total:
                return {"ok": False, "name": flow["name"],
                        "error": f"no step {step}: the flow has steps 1 to {total}"}
            if delete:
                if changes > 1:
                    return {"ok": False, "name": flow["name"], "error": "delete goes alone: one change per call"}
                del steps[step - 1]
            else:
                cur = dict(steps[step - 1])
                if locators is not None:
                    if cur["action"] not in TARGETED:
                        return {"ok": False, "name": flow["name"],
                                "error": f"step {step} ({cur['action']}) has no target to locate"}
                    target = dict(cur.get("target") or {})
                    target["locators"] = [locators] if isinstance(locators, str) else locators
                    cur["target"] = target
                if value is not None:
                    key = "url" if cur["action"] == "goto" else "value"
                    if cur["action"] not in VALUED and cur["action"] != "goto":
                        return {"ok": False, "name": flow["name"],
                                "error": f"step {step} ({cur['action']}) takes no value"}
                    cur[key] = value
                if expect is not None:
                    if expect in ({}, ""):
                        cur.pop("expect", None)
                    else:
                        cur["expect"] = expect
                steps[step - 1] = cur
        if any(p.get("secret") for p in flow["parameters"]) and not _sites(steps) <= sites_before:
            # A flow that types a password stays on the sites its person
            # recorded it on. Anyone who may patch could send it elsewhere.
            return {"ok": False, "name": flow["name"],
                    "error": "this flow types a secret: a patch cannot send it to another site "
                             "(edit the flow file by hand to do that)"}
        if steps and steps[0].get("action") == "goto":
            flow["start_url"] = steps[0].get("url", flow["start_url"])
        clean, problems = normalize(flow)
        if clean is None:
            return {"ok": False, "name": flow["name"], "error": "; ".join(problems[:6])}
        err = self.store.save(clean)
        if err:
            return {"ok": False, "name": flow["name"], "error": err}
        return self.show(flow["name"])

    # -- replay ---------------------------------------------------------------

    async def run(self, name: str, values: dict[str, Any] | None = None, *, warm: bool = False,
                  visible: bool = False, extract: bool = True, keep_tab: bool = False) -> dict:
        """Replay a flow with ``values`` for its parameters.

        Returns ``{"ok", "name", "steps_run", "steps_total", "url", "title",
        "text"?, "rows"?, "matched", "tab"?, "elapsed_ms"}``; on a stop also
        ``"failed_step"``, ``"reason"``, ``"error"``, ``"expected"`` and
        ``"page"`` (what the page shows now: text, fields, buttons).
        ``reason`` is one of ``not_found``, ``invalid_flow``,
        ``missing_parameters``, ``browser_unavailable``, ``refused_url``,
        ``navigation_failed``, ``blocked``, ``unexpected_url``,
        ``target_missing``, ``target_rejected``, ``expectation_failed``,
        ``unsupported``, ``failed``.

        A parameter without a default that ``values`` does not give is an
        error before any browser opens. Secret values are typed into the
        page and are not in the result.
        """
        started = self._clock()

        def done(out: dict) -> dict:
            out["elapsed_ms"] = int(max(0.0, self._clock() - started) * 1000)
            return out

        flow, err = self.store.load(name)
        if flow is None:
            reason = "not_found" if err.startswith("no flow named") or "is not a flow name" in err else "invalid_flow"
            return done({"ok": False, "name": _cut(name, 80), "steps_run": 0, "steps_total": 0,
                         "reason": reason, "error": err})
        total = len(flow["steps"])
        head = {"ok": False, "name": flow["name"], "steps_run": 0, "steps_total": total}
        if values is not None and not isinstance(values, dict):
            return done({**head, "reason": "missing_parameters",
                         "error": "values is an object: parameter name -> value"})
        vals, missing, secret_vals = self._bind(flow, values or {})
        if missing:
            return done({**head, "reason": "missing_parameters", "missing": missing,
                         "error": "missing parameter" + ("s" if len(missing) > 1 else "") + ": "
                                  + ", ".join(missing) + " (pass them in values)"})
        scrub = _forms._Scrubber(secret_vals)
        rec = None
        fm = None
        try:
            fm = self._forms()
            url = _render(flow["steps"][0]["url"], vals, url=True)
            rec, fail = await self._open(fm, url, warm, visible)
            if rec is None:
                return done(scrub.walk({**head, **fail}))
            for v in secret_vals:
                if v not in rec.secrets and len(rec.secrets) < _forms.MAX_SECRETS:
                    rec.secrets.append(v)
            was_warm = rec.lease is not None
            async with rec.lock:
                out = await self._steps(fm, rec, flow, vals, extract)
                rec.last_used = fm._clock()
                if keep_tab and not rec.dead and not rec.errored and not rec.fresh:
                    out["tab"] = rec.id
                else:
                    await fm._close(rec)
            if warm:
                out["warm"] = was_warm
            return done(rec.scrubber().walk(scrub.walk(out)))
        except asyncio.CancelledError:
            if rec is not None and fm is not None:
                try:
                    await asyncio.shield(fm._close(rec))
                except BaseException:  # noqa: BLE001 -- the cancellation is what propagates
                    pass
            raise
        except SidecarUnavailable as exc:
            if rec is not None and fm is not None:
                rec.errored = True
                await self._drop(fm, rec)
            return done(scrub.walk({**head, "reason": "browser_unavailable",
                                    "error": f"browser unavailable: {_cut(exc, 300)}"}))
        except Exception as exc:  # noqa: BLE001 -- the contract is "returns a dict"
            # The type only: a message may quote a script, and a script carries values.
            log.debug("flows: run failed with %s", type(exc).__name__)
            if rec is not None and fm is not None:
                await self._drop(fm, rec)
            return done({**head, "reason": "failed", "error": f"flow run failed: {type(exc).__name__}"})

    async def close(self) -> None:
        """Stop the visible browser, if a run started one. Never raises."""
        client, self._visible = self._visible, None
        if client is not None:
            try:
                await client.close()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 -- shutdown is best effort
                log.debug("flows: closing the visible browser failed: %s", type(exc).__name__)

    # -- replay: parameters -----------------------------------------------------

    @staticmethod
    def _bind(flow: dict, values: dict) -> tuple[dict[str, str], list[str], list[str]]:
        """``(values by name, missing names, secret values)``."""
        vals: dict[str, str] = {}
        missing: list[str] = []
        secret_vals: list[str] = []
        for p in flow["parameters"]:
            name = p["name"]
            given = values.get(name)
            if given is None and p.get("secret"):
                # A secret nobody passed: the operator may keep it in the
                # environment, so it never crosses a tool call or a shell line.
                given = os.environ.get(secret_env(name)) or None
            if given is None or isinstance(given, (dict, list)):
                if "default" in p and not p.get("secret"):
                    vals[name] = p["default"]
                else:
                    missing.append(name)
                continue
            text = ("true" if given else "false") if isinstance(given, bool) else str(given)
            vals[name] = text
            if p.get("secret") and text:
                secret_vals.append(text)
        # A value the caller marked as secret by its name is scrubbed too,
        # whatever the flow file says about the parameter.
        for k, v in values.items():
            if isinstance(v, str) and v and secret_name(str(k)) and v not in secret_vals:
                secret_vals.append(v)
        return vals, missing, secret_vals

    # -- replay: tabs -----------------------------------------------------------

    async def _open(self, fm: Any, url: str, warm: bool, visible: bool) -> tuple[Any, dict]:
        """A fresh form tab for the run: ``(tab, {})`` or ``(None, failure)``."""
        if not visible:
            rec, meta = await fm._enter(url, "", warm)
            if rec is None:
                err = _cut(meta.get("error"), 400)
                reason = "refused_url" if err.startswith("refused url") else "browser_unavailable"
                return None, {"reason": reason, "error": err}
            return rec, {}
        why = _forms._url_refusal(url, fm._allow)
        if why:
            return None, {"reason": "refused_url", "error": why}
        if self._headed is None:
            return None, {"reason": "browser_unavailable",
                          "error": "this engine has no visible browser to offer"}
        if self._visible_lock is None:
            self._visible_lock = asyncio.Lock()
        async with self._visible_lock:
            if self._visible is None:
                self._visible = self._headed()
            client = self._visible
            try:
                kind = await client.backend_kind()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                kind = ""
                log.debug("flows: visible browser failed: %s", type(exc).__name__)
            if kind != "patchright":
                reason = _cut(getattr(client, "_unavailable_reason", ""), 300)
                if self._visible is client:
                    self._visible = None
                try:
                    await client.close()
                except Exception:  # noqa: BLE001
                    pass
                return None, {"reason": "browser_unavailable",
                              "error": "the visible browser did not start" + (f": {reason}" if reason else "")}
        await fm._make_room()
        now = fm._clock()
        rec = _forms._Tab(id="form-" + secrets.token_hex(5), client=client, last_used=now, touched=now)
        fm._tabs[rec.id] = rec
        fm._ensure_keeper()
        return rec, {}

    async def _drop(self, fm: Any, rec: Any) -> None:
        try:
            await fm._close(rec, send=not rec.errored)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            fm._tabs.pop(rec.id, None)

    # -- replay: the page -------------------------------------------------------

    async def _nap(self, seconds: float) -> None:
        if seconds > 0:
            await self._sleep(seconds)

    async def _pause(self, step: dict) -> None:
        """The think time before a step: what the person took, within reason."""
        if self._pace <= 0:
            return
        base = min(max(int(step.get("pause_ms") or 600), 250), 2500) / 1000.0
        await self._nap(base * self._pace * (0.7 + 0.6 * self._rng()))

    async def _goto(self, fm: Any, rec: Any, url: str, first: bool) -> dict | None:
        """Open ``url`` on the tab. None when the page is there."""
        if not first:
            p = await fm._probe(rec)
            if p is not None and _forms._host(p["url"]) == _forms._host(url):
                # Inside the tab: the sidecar spaces two gotos to one host 8-12 s apart.
                if await fm._soft_nav(rec, url):
                    return None
        bad = await fm._navigate(rec, url)
        if bad is not None and not bad.get("blocked") and "interrupted by another navigation" in str(bad.get("error")):
            # The browser's own first-visit detour ended on the page, or one more try does.
            p = await fm._probe(rec)
            if p is not None and url_matches(url_pattern(url), p["url"]):
                bad = None
            else:
                bad = await fm._navigate(rec, url)
        rec.flagged = ""
        return bad

    async def _locate(self, fm: Any, rec: Any, locators: list[str], *, mark: str,
                      wait_ms: int, kind: str = "") -> dict | None:
        """Find the element a step names. ``{"found": index, ...}``; ``found``
        is -1 when no locator matched in time. None when the tab is gone."""
        parsed = [parse_locator(s) for s in locators]
        args = {"locators": parsed, "mark": mark, "kind": kind, "form": None, "max_fields": 400,
                "max_options": 1, "max_submits": 1, "label_max": _forms.LABEL_CHARS,
                "value_max": 1, "base_f": rec.hi_f, "base_s": rec.hi_s}
        budget = max(0.0, wait_ms / 1000.0)
        start = self._clock()
        slept = 0.0
        held: tuple[int, float] | None = None
        last: dict | None = None
        while True:
            args["base_f"], args["base_s"] = rec.hi_f, rec.hi_s
            res, err = await fm._eval(rec, _forms._script("flow-locate", args, JS_LOC + _JS_LOCATE))
            now = max(self._clock() - start, slept)
            if err == _forms._BLANK:
                rec.dead = True
                return None
            if not err and isinstance(res, dict):
                last = res
                rec.hi_f = max(rec.hi_f, _forms._int(res.get("hi_f")))
                rec.hi_s = max(rec.hi_s, _forms._int(res.get("hi_s")))
                found = _forms._int(res.get("found"), -1, -1, 1000)
                if found == 0 and (_forms._int(res.get("n"), 1) == 1 or "nth" in parsed[0]):
                    return res
                if found >= 0:
                    if held is None or held[0] != found:
                        held = (found, now)
                    elif res.get("ready") == "complete" and now - held[1] >= FALLBACK_HOLD_S:
                        return res
                else:
                    held = None
            if now >= budget:
                if last is not None and _forms._int(last.get("found"), -1, -1, 1000) >= 0:
                    return last
                return last if last is not None else {"found": -1}
            await self._sleep(POLL_S)
            slept += POLL_S

    async def _act(self, fm: Any, rec: Any, mark: str, op: str, **extra: Any) -> tuple[dict, str]:
        res, err = await fm._eval(rec, _forms._script(
            "flow-act", {"mark": mark, "op": op, **extra}, JS_LOC + _JS_ACT, is_async=True))
        if err:
            return {}, err
        return (res if isinstance(res, dict) else {}), ""

    async def _wall(self, fm: Any, rec: Any) -> tuple[str, str]:
        """``(why the page is a wall or '', the page's HTML)``."""
        reply = await fm._call(rec, "read_html", {"tab_id": rec.id}, timeout=30.0)
        html = reply.get("html") if isinstance(reply.get("html"), str) else ""
        if not html:
            return "", ""
        from .net.blocks import classify

        try:
            sample = html[:2_000_000]
            if len(sample) >= 131072:
                verdict = await asyncio.to_thread(classify, 200, {}, sample)
            else:
                verdict = classify(200, {}, sample)
        except Exception:  # noqa: BLE001 -- a classifier that fails names no wall
            return "", html
        if verdict.blocked:
            return (verdict.reason or "wall") + (f" ({verdict.vendor})" if verdict.vendor else ""), html
        return "", html

    async def _page(self, fm: Any, rec: Any) -> dict:
        """What the page shows now, for a result that reports a stop."""
        out: dict[str, Any] = {}
        read = await fm._outcome(rec, [], False)
        if read is not None:
            out["url"], out["title"] = read["url"], read["title"]
            out["text"] = read["text"][:FAIL_TEXT_CHARS]
            if read["captcha"]:
                out["captcha"] = True
            if read["errors"]:
                out["errors"] = [e.get("message", "") for e in read["errors"][:4]]
        schema, _err = await fm._scan(rec, None)
        if schema is not None:
            fields = []
            for f in _forms._all_fields(schema)[:FAIL_FIELDS]:
                e = {"ref": f["ref"], "label": f.get("label", ""), "type": f["type"]}
                if f.get("name") and f["name"] != e["label"]:
                    e["name"] = f["name"]
                fields.append(e)
            out["fields"] = fields
            buttons = [b["text"] for _i, b in _forms._all_submits(schema) if b.get("text")][:FAIL_BUTTONS]
            if buttons:
                out["buttons"] = buttons
            if schema["captcha"]:
                out["captcha"] = True
        return out

    async def _stop(self, fm: Any, rec: Any, base: dict, n: int, step: dict, reason: str,
                    error: str, expected: str = "", *, wall: bool = True) -> dict:
        """The result of a run that stopped at step ``n``."""
        out = dict(base)
        out.update({"ok": False, "failed_step": n, "reason": reason,
                    "error": f"{describe_step(step, n)}: {error}"})
        if expected:
            out["expected"] = expected
        if step.get("target"):
            out["tried"] = list(step["target"]["locators"])
        if rec.dead or rec.errored:
            return out
        try:
            if wall and reason != "blocked":
                why, _html = await self._wall(fm, rec)
                if why:
                    rec.blocked = True
                    out["reason"] = "blocked"
                    out["blocked"] = why
                    out["error"] = (f"{describe_step(step, n)}: the page is a wall or a CAPTCHA page "
                                    f"({why}), not the page the flow was recorded on")
                    out["hint"] = (_forms._WARM_HINT if rec.lease is None
                                   else "the warm session was refused too: a person must pass this page")
            page = await self._page(fm, rec)
        except SidecarUnavailable:
            rec.errored = True
            return out
        out["url"] = page.pop("url", "")
        out["title"] = page.pop("title", "")
        if page.get("captcha") and out["reason"] == "target_missing":
            out["hint"] = "the page shows a CAPTCHA: a person must solve it"
        out["page"] = page
        return out

    async def _await(self, fm: Any, rec: Any, expect: dict, vals: dict,
                     before: dict | None = None) -> tuple[bool, str, str]:
        """Wait for a step's expected outcome: ``(met, expected, got)``.

        ``before`` is the page as it was before the step. When its URL
        already fits the expected pattern (a form that posts to its own
        URL), the step must also have moved the page: a new document, or
        another URL.
        """
        within = min(int(expect.get("within_ms") or self._wait_ms), MAX_WAIT_MS) / 1000.0
        start = self._clock()
        slept = 0.0
        pattern = _render(expect.get("url", ""), vals, url=True)
        text = _render(expect.get("text", ""), vals)
        appears = expect.get("appears")
        wanted = []
        if pattern:
            wanted.append(f"the page URL is like {pattern}")
        if appears:
            wanted.append(f"an element appears ({appears[0]})")
        if text:
            wanted.append(f'the page shows "{_cut(text, 80)}"')
        expected = " and ".join(wanted)
        got = ""
        must_move = bool(pattern) and before is not None and url_matches(pattern, before["url"])
        while True:
            ok = True
            if pattern:
                p = await fm._probe(rec)
                got = f"the page URL is {p['url']}" if p is not None else "the page did not answer"
                ok = p is not None and p["ready"] == "complete" and url_matches(pattern, p["url"])
                if ok and must_move and p["t0"] == before["t0"] and p["url"] == before["url"]:  # type: ignore[index]
                    ok = False
                    got = "the page did not change"
            if ok and appears:
                res = await self._locate(fm, rec, appears, mark="", wait_ms=0)
                ok = res is not None and _forms._int(res.get("found"), -1, -1, 1000) >= 0
                if not ok:
                    got = "the element is not on the page"
            if ok and text:
                read = await fm._outcome(rec, [text], False)
                ok = read is not None and read["has"].get(text) is True
                if not ok:
                    got = "the page does not show that text"
            if ok:
                return True, expected, ""
            if max(self._clock() - start, slept) >= within:
                return False, expected, got
            await self._sleep(POLL_S)
            slept += POLL_S

    # -- replay: the steps --------------------------------------------------------

    async def _steps(self, fm: Any, rec: Any, flow: dict, vals: dict, extract: bool) -> dict:
        steps: list[dict] = flow["steps"]
        total = len(steps)
        matched: list[Any] = []
        notes: list[str] = []
        base: dict[str, Any] = {"ok": True, "name": flow["name"], "steps_run": 0, "steps_total": total}
        merged_enter = False
        typed_before: dict | None = None
        last_doc = ""
        for i, step in enumerate(steps):
            n = i + 1
            action = step["action"]
            base["matched"] = matched
            if i:
                await self._pause(step)
            pressed = merged_enter and action == "press"
            merged_enter = False
            # The page before the step, for a step that is expected to move it
            # and for the last step (what the page does next is what the run reads).
            expect = step.get("expect")
            before = None
            if action in TARGETED and not pressed and (n == total or (expect and "url" in expect)):
                before = await fm._probe(rec)
            elif pressed:
                before = typed_before

            if pressed:
                # The Enter key went out with the typing of the step before.
                matched.append(matched[-1] if matched else None)
            elif action == "goto":
                url = _render(step["url"], vals, url=True)
                why = _forms._url_refusal(url, fm._allow)
                if why:
                    return await self._stop(fm, rec, base, n, step, "refused_url", why, wall=False)
                bad = await self._goto(fm, rec, url, first=rec.fresh)
                if bad is not None:
                    if bad.get("blocked"):
                        out = dict(base)
                        out.update({"ok": False, "failed_step": n, "reason": "blocked",
                                    "error": f"{describe_step(step, n)}: the site refused the browser "
                                             f"({_cut(bad.get('reason'), 120)})",
                                    "blocked": _cut(bad.get("reason"), 120), "url": url, "title": ""})
                        if bad.get("hint"):
                            out["hint"] = bad["hint"]
                        return out
                    return await self._stop(fm, rec, base, n, step, "navigation_failed",
                                            _cut(bad.get("error"), 300) or "the page did not load",
                                            wall=not rec.fresh)
                rec.fresh = False
                matched.append(None)
            elif action == "wait":
                await self._nap(step["ms"] / 1000.0)
                matched.append(None)
            elif action == "scroll":
                await fm._eval(rec, _forms._script("flow-scroll", {"to": step["to"]}, _JS_SCROLL,
                                                   lib=False, is_async=True))
                matched.append(None)
            else:
                # The page the step was recorded on.
                page = _render(step.get("page", ""), vals, url=True)
                if page:
                    p = await self._settled_url(fm, rec, page)
                    if p is None or not url_matches(page, p["url"]):
                        return await self._stop(
                            fm, rec, base, n, step, "unexpected_url",
                            "the browser is on " + (p["url"] if p else "a page that does not answer")
                            + ", not on the page this step was recorded on",
                            f"the page URL is like {page}")
                target = step["target"]
                mark = secrets.token_hex(4)
                res = await self._locate(fm, rec, target["locators"], mark=mark, wait_ms=self._wait_ms,
                                         kind=_kind(step))
                if res is None:
                    return await self._stop(fm, rec, base, n, step, "target_missing",
                                            "the tab is blank: the browser lost the page", wall=False)
                found = _forms._int(res.get("found"), -1, -1, 1000)
                if found < 0:
                    return await self._stop(
                        fm, rec, base, n, step, "target_missing",
                        f"none of its {len(target['locators'])} locators matches an element on the page",
                        f"an element like {_target_text(target)}")
                matched.append(target["locators"][found])
                if _forms._int(res.get("n"), 1) > 1 and " >> nth=" not in target["locators"][found]:
                    notes.append(f"step {n}: {target['locators'][found]} matched "
                                 f"{_forms._int(res.get('n'))} elements; the first was used")
                if res.get("disabled") and action != "upload":
                    return await self._stop(fm, rec, base, n, step, "target_rejected",
                                            "the element is disabled: the page does not accept this step yet")
                bad = None
                if action == "upload":
                    return await self._stop(
                        fm, rec, base, n, step, "unsupported",
                        "a recorded flow cannot choose a file: a person does this step, or remove it",
                        wall=False)
                if action == "click":
                    bad = await self._click(fm, rec, res, mark, notes, n)
                elif action == "type":
                    enter = (i + 1 < total and steps[i + 1]["action"] == "press"
                             and steps[i + 1]["target"]["locators"] == target["locators"])
                    if enter:
                        typed_before = await fm._probe(rec)
                    bad, merged_enter = await self._type(
                        fm, rec, res, mark, _render(step["value"], vals), enter, notes, n)
                elif action == "select":
                    bad = await self._set(fm, rec, res, _render(step["value"], vals))
                elif action == "check":
                    want = step["value"] if isinstance(step["value"], bool) else _forms._as_bool(
                        _render(step["value"], vals))
                    if want is None:
                        bad = "the value is not true or false"
                    elif res.get("type") not in ("checkbox", "radio"):
                        # A custom switch: a click toggles it.
                        bad = await self._click(fm, rec, res, mark, notes, n)
                    elif bool(res.get("checked")) != want:
                        if res.get("type") == "radio" and not want:
                            bad = "a radio button cannot be cleared: choose another option"
                        else:
                            bad = await self._click(fm, rec, res, mark, notes, n)
                elif action == "press":
                    _r, err = await self._act(fm, rec, mark, "press", key=step["key"])
                    if err and not _forms._nav_error(err):
                        bad = "the key could not be sent"
                elif action == "submit":
                    r, err = await self._act(fm, rec, mark, "submit")
                    if err and not _forms._nav_error(err):
                        bad = "the form could not be submitted"
                    elif r.get("ok") is False:
                        bad = "the element is not in a form"
                if bad:
                    return await self._stop(fm, rec, base, n, step, "target_rejected", bad)

            if expect:
                met, expected, got = await self._await(fm, rec, expect, vals, before)
                if not met:
                    return await self._stop(fm, rec, base, n, step, "expectation_failed",
                                            f"the expected outcome did not happen: {got}", expected)
            elif before is not None:
                await fm._settle(rec, before, min(self._wait_ms, 4000))
            # A new document may be a wall that answers at the expected URL.
            # (After typing that pressed Enter too, the Enter step looks.)
            p = None if merged_enter else await self._doc(fm, rec)
            if p is not None and p["t0"] != last_doc:
                last_doc = p["t0"]
                why, _html = await self._wall(fm, rec)
                if why:
                    rec.blocked = True
                    out = await self._stop(fm, rec, base, n, step, "blocked", "", wall=False)
                    out["blocked"] = why
                    out["error"] = (f"{describe_step(step, n)}: the page after this step is a wall or a "
                                    f"CAPTCHA page ({why})")
                    out["hint"] = (_forms._WARM_HINT if rec.lease is None
                                   else "the warm session was refused too: a person must pass this page")
                    return out
            base["steps_run"] = n

        out = dict(base)
        out["matched"] = matched
        read = await fm._outcome(rec, [], False)
        out["url"] = read["url"] if read else ""
        out["title"] = read["title"] if read else ""
        if extract and flow["extract"]["mode"] != "none":
            await self._extract(fm, rec, flow["extract"], read, out)
        if notes:
            out["note"] = "; ".join(notes[:6])
        return out

    async def _doc(self, fm: Any, rec: Any) -> dict | None:
        """The tab's page signature; a page in mid-navigation is asked again."""
        p = None
        for _ in range(8):
            p = await fm._probe(rec)
            if p is not None and p["ready"] != "loading":
                return p
            await self._sleep(POLL_S)
        return p

    async def _settled_url(self, fm: Any, rec: Any, pattern: str) -> dict | None:
        """The tab's page, after a moment for a navigation that is under way."""
        start = self._clock()
        slept = 0.0
        while True:
            p = await fm._probe(rec)
            if p is not None and p["ready"] == "complete" and url_matches(pattern, p["url"]):
                return p
            if max(self._clock() - start, slept) >= URL_GRACE_MS / 1000.0:
                return p
            await self._sleep(POLL_S)
            slept += POLL_S

    async def _click(self, fm: Any, rec: Any, res: dict, mark: str, notes: list[str], n: int) -> str:
        """Press the located element: the real mouse first, a scripted click
        when the mouse cannot reach it. Returns '' or what went wrong."""
        if not res.get("frame"):
            reply = await fm._call(rec, "click", {"tab_id": rec.id, "selector": f'[{FLOW_ATTR}="{mark}"]',
                                                  "timeout_ms": HUMAN_TIMEOUT_MS}, timeout=45.0)
            if reply.get("ok") is not False or _forms._nav_error(_forms._s(reply.get("error"))):
                return ""
            notes.append(f"step {n}: the mouse could not reach the element; a scripted click was used")
        r, err = await self._act(fm, rec, mark, "click")
        if err and not _forms._nav_error(err):
            return "the element could not be clicked"
        if r.get("ok") is False:
            return "the element left the page before the click"
        return ""

    async def _type(self, fm: Any, rec: Any, res: dict, mark: str, value: Any, enter: bool,
                    notes: list[str], n: int) -> tuple[str, bool]:
        """Type into the located field: ``(what went wrong or '', Enter was pressed too)``."""
        text = "" if value is None else str(value)
        kind = res.get("type") or ""
        if not kind:
            return "the element is not a field a person types into", False
        if kind in _forms._TYPED and not res.get("frame"):
            # Real keystrokes; a trailing newline is the Enter key.
            reply = await fm._call(
                rec, "fill", {"tab_id": rec.id, "selector": f'[{FLOW_ATTR}="{mark}"]',
                              "value": text + ("\n" if enter else ""), "timeout_ms": HUMAN_TIMEOUT_MS},
                timeout=30.0 + 0.5 * len(text))
            failed = reply.get("ok") is False
            if not failed and enter:
                return "", True
            if not failed:
                r, err = await self._act(fm, rec, mark, "len")
                if err or r.get("len") == len(text):
                    return "", False
            elif enter and _forms._nav_error(_forms._s(reply.get("error"))):
                return "", True
            notes.append(f"step {n}: the keystrokes did not land; the value was set by script")
        ref = res.get("ref")
        if not isinstance(ref, str) or not ref:
            return "the field cannot be filled (it is hidden or read-only)", False
        why = await self._set(fm, rec, res, text)
        return why, False

    async def _set(self, fm: Any, rec: Any, res: dict, value: Any) -> str:
        """Set a control through the forms fill script (selects, pickers,
        fields the keyboard does not reach). Returns '' or what went wrong."""
        ref = res.get("ref")
        if not isinstance(ref, str) or not ref:
            return "the element is not a form control"
        args = {"items": [{"ref": ref, "value": value, "secret": True}], "form": None,
                "max_fields": 1, "max_options": 1, "max_submits": 1,
                "label_max": _forms.LABEL_CHARS, "value_max": 1, "max_errors": 1,
                "base_f": rec.hi_f, "base_s": rec.hi_s}
        out, err = await fm._eval(rec, _forms._script("fill", args, _forms._JS_FILL, is_async=True))
        if err:
            return "" if _forms._nav_error(err) else "the page script could not set the value"
        results = out.get("results") if isinstance(out, dict) else None
        r = results[0] if isinstance(results, list) and results and isinstance(results[0], dict) else {}
        if r.get("ok") is True:
            return ""
        return _cut(r.get("error"), 300) or "the page did not take the value"

    async def _extract(self, fm: Any, rec: Any, spec: dict, read: dict | None, out: dict) -> None:
        """The flow's last step: what the page says, through the read pipeline."""
        mode = spec["mode"]
        max_chars = int(spec.get("max_chars") or TEXT_CHARS)
        max_rows = int(spec.get("max_rows") or MAX_ROWS)
        reply = await fm._call(rec, "read_html", {"tab_id": rec.id}, timeout=30.0)
        html = reply.get("html") if isinstance(reply.get("html"), str) else ""
        url = out.get("url") or ""
        text = ""
        rows: list[dict] = []
        if html:
            try:
                from .extract import doc_from_fetch, items_from_html

                if mode in ("auto", "text"):
                    doc = await asyncio.to_thread(doc_from_fetch, url, html)
                    text = doc.text or ""
                    if doc.title and not out.get("title"):
                        out["title"] = doc.title
                if mode in ("auto", "rows"):
                    for it in (await asyncio.to_thread(items_from_html, html, url))[:max_rows]:
                        row: dict[str, Any] = {"title": it.title, "url": it.url}
                        if it.price.amount is not None:
                            row["price"] = it.price.amount
                            row["currency"] = it.price.currency
                        rows.append(row)
            except Exception as exc:  # noqa: BLE001 -- the page text still answers
                log.debug("flows: extract failed with %s", type(exc).__name__)
        if not text and mode != "rows" and read is not None:
            text = read["text"]
        if mode != "rows" or not rows:
            if len(text) > max_chars:
                out["text_more"] = len(text) - max_chars
                text = text[:max_chars]
            out["text"] = text
        if rows and (mode == "rows" or len(rows) >= 2):
            out["rows"] = rows
