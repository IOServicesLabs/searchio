"""Site login: sign in to the sites the user listed, and keep the session.

Three things live here:

* **Scripted sign-in** for a site that has an entry in the credential store
  (:mod:`searchio.net.credstore`). The login page is opened in that site's
  own browser profile, the form is read with the form tools, filled with
  real keystrokes and submitted once. Two-step forms (user name, then
  password) and a TOTP step are handled. A CAPTCHA, a second factor that
  cannot be answered here, or a "suspicious sign-in" page stops the run and
  the result offers the by-hand window.
* **The by-hand window** for any site: a visible browser on the same profile,
  a person signs in, and the same session is saved.
* **The read hook**: a read of a listed site that comes back logged out
  signs in again once (bounded per site and per interval) and reads again.

Which browser profile, and why
------------------------------
Every site gets its own persistent Chromium profile under
``<state_dir>/login-profiles/<site>``, driven by its own sidecar process.
A sign-in from a brand-new profile is what gets an account checkpointed:
a persistent one keeps the "remember this device" cookies a site sets at
the first sign-in, so the second sign-in comes from a device the site has
seen. The by-hand window and the scripted sign-in share the profile: a
person who clears a CAPTCHA or a second factor once by hand leaves a
trusted device behind for the script. A warm-pool session was the other
candidate and is the wrong owner: the pool retires a burned session and
deletes its profile, and leases one session to many hosts.

Where the session goes
----------------------
On success the browser's ``storage_state`` is cut down to the site's own
cookies and saved through :class:`searchio.net.sessions.SessionStore`
(``<state_dir>/site-sessions/<site>.json``) with the method, the time and
the browser's user agent. Every read of the site then carries it: the cheap
tiers as a ``Cookie`` header under that user agent, the browser tier through
``storage_state_set``.

Secrets
-------
A password or TOTP secret is handed to the page (or to a recorded flow) and
to nothing else. Results use a fixed vocabulary of reasons; no page text, no
browser error text and no exception message is copied into a result or a
log line. See ``docs/LOGIN.md`` for what is and is not protected.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import random
import re
import secrets as _secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

from .errors import (Blocked, LoginHandoffCancelled, LoginHandoffError, LoginHandoffTimeout,
                     LoginHandoffUnavailable, RateLimited, SearchioError, TargetRefused, Throttled)
from .net import credstore
from .net.credstore import CredStore, CredentialError, LoginEntry, site_name
from .net.login_handoff import (LoginWindowClosed, SidecarDriver, display_available, page_facts,
                                request_human_login, site_cookies)

log = logging.getLogger(__name__)

__all__ = ["LoginManager", "install", "PROFILE_DIR", "STATE_FILE"]

PROFILE_DIR = "login-profiles"
STATE_FILE = "logins_state.json"
#: Consecutive rejected sign-ins after which a site is locked until its
#: entry changes.
MAX_FAILS = 2
#: How long the page gets to show what a submit did.
SETTLE_S = 12.0
SETTLE_POLL_S = 1.0
SUBMIT_WAIT_MS = 8000
MAX_STEPS = 4
BOOT_VERB_TIMEOUT_S = 90.0
CLOSE_FLUSH_S = 20.0
_SITES_CACHE_S = 2.0

_LOCKED_RE = re.compile(r"profile.{0,40}(lock|in use)|ProcessSingleton|SingletonLock|already running", re.I)

# Field recognition, over a field's name and label.
_USER_RE = re.compile(r"user|e-?mail|login|log.?in|identifier|account|phone|handle|member", re.I)
_NOT_USER_RE = re.compile(r"search|query|captcha|coupon|promo|newsletter|subscribe|\bq\b", re.I)
_OTP_RE = re.compile(r"otp|totp|2fa|mfa|two.?factor|two.?step|verification|authenticat|security.?code|"
                     r"one.?time|passcode|\bcode\b|\btoken\b", re.I)
_PASS_RE = re.compile(r"pass(word|wd|phrase)?\b|pwd", re.I)
_LOGIN_LINK_JS = (
    "(() => { const re = /(log|sign)[\\s_-]?in|login|signin/i; const here = location.href.split('#')[0];"
    " for (const a of document.querySelectorAll('a[href]')) { try {"
    " const r = a.getBoundingClientRect(); if (!(r.width > 0 && r.height > 0)) continue;"
    " const u = new URL(a.getAttribute('href'), location.href);"
    " if (u.protocol !== 'http:' && u.protocol !== 'https:') continue;"
    " if (u.href.split('#')[0] === here) continue;"
    " if (re.test(a.innerText || '') || re.test(u.pathname)) return u.href; } catch (e) {} }"
    " return ''; })()"
)

# What a page says when a sign-in cannot go on without a person.
_CH_CAPTCHA = re.compile(
    r"(complete|solve|pass) the captcha|captcha (challenge|verification|check)|"
    r"are you (a )?(human|robot)|verify (that )?you(?:'re| are) (a )?human|i'?m not a robot|"
    r"prove you(?:'re| are) (a )?human|enter the (characters|letters|text) (you see|shown)", re.I)
_CH_SUSPICIOUS = re.compile(
    r"suspicious (activity|sign-?in|log-?in|attempt)|unusual (activity|sign-?in|log-?in|traffic)|"
    r"verify (it'?s|that it'?s|it is) you|confirm (it'?s you|your identity)|checkpoint|"
    r"(don'?t|do not) recogni[sz]e (this|your) (device|browser)|"
    r"account (is |has been )?(temporarily )?(locked|disabled|suspended)|"
    r"too many (failed )?(attempts|tries)", re.I)
_CH_SECOND = re.compile(
    r"(sent|e-?mailed|texted) (you )?(a|an|the) (\w+ )?(code|link|e-?mail|text|message)|"
    r"check your (e-?mail|phone|inbox)|approve (the|this) (sign-?in|log-?in|request)|"
    r"security key|passkey", re.I)

_BY_HAND = {
    "captcha": "the page shows a CAPTCHA",
    "two_factor": "the site asks for a second factor this entry cannot answer",
    "suspicious_login": "the site asks to confirm the sign-in",
}


class _Stop(Exception):
    """An internal early exit that carries a reason from the fixed vocabulary."""

    def __init__(self, reason: str, *, challenge: str = "", sent_password: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.challenge = challenge
        self.sent_password = sent_password


class _Page:
    """What the logged-out rule looks at, when there is no FetchResult."""

    def __init__(self, *, status: int, body: str, final_url: str, url: str) -> None:
        self.status, self.body, self.final_url, self.url = status, body, final_url, url
        self.from_cache = False


def _path(url: str) -> str:
    try:
        return urlsplit(url).path.rstrip("/") or "/"
    except ValueError:
        return "/"


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _matches(pattern: str, text: str) -> bool:
    """A probe pattern against a URL: a regular expression, or plain text
    when it is not a valid one."""
    if not pattern:
        return False
    try:
        return re.search(pattern, text) is not None
    except re.error:
        return pattern in text


def _has(needle: str, text: str) -> bool:
    return bool(needle) and needle.casefold() in (text or "").casefold()


def _challenge(text: str) -> str:
    """Which kind of page a person must handle, or ''."""
    if _CH_SUSPICIOUS.search(text):
        return "suspicious_login"
    if _CH_CAPTCHA.search(text):
        return "captcha"
    if _CH_SECOND.search(text):
        return "two_factor"
    return ""


def _positive_probe(probe: dict) -> bool:
    return any(probe.get(k) for k in ("cookie", "url", "text"))


def signed_in(probe: dict, facts: dict, cookies: list[dict], login_path: str = "") -> bool:
    """Whether the page a browser is on is a signed-in page.

    With a probe (``cookie``, ``url``, ``text``): every one that is set must
    hold. With none, the general rule: the page is not the login page, shows
    no password or one-time-code field, is not a page a person must handle,
    and the site has set a cookie. ``logged_out_url`` and ``logged_out_text``
    veto both."""
    url, text = facts.get("url", ""), facts.get("text", "")
    if _matches(probe.get("logged_out_url", ""), url) or _has(probe.get("logged_out_text", ""), text):
        return False
    if _positive_probe(probe):
        if probe.get("cookie") and not any(c.get("name") == probe["cookie"] for c in cookies):
            return False
        if probe.get("url") and not _matches(probe["url"], url):
            return False
        if probe.get("text") and not _has(probe["text"], text):
            return False
        if not probe.get("url") and not probe.get("text") and (facts.get("password") or facts.get("otp")):
            # A cookie alone does not name the page: a profile can hold the
            # cookie of a session the site has ended, and a login form that
            # is still on the screen says the sign-in did not happen.
            return False
        return True
    if facts.get("password") or facts.get("otp") or not cookies:
        return False
    if login_path and _path(url) == login_path:
        return False
    return not _challenge(text)


# -- reading a login form ------------------------------------------------------

def _fields_of(ins: dict) -> list[dict]:
    out: list[dict] = []
    for i, fr in enumerate(ins.get("forms") or []):
        for f in fr.get("fields") or []:
            if isinstance(f, dict) and f.get("ref"):
                out.append({**f, "_form": fr.get("form", i)})
    for f in ins.get("loose_fields") or []:
        if isinstance(f, dict) and f.get("ref"):
            out.append({**f, "_form": -1})
    return out


def _submits_of(ins: dict) -> list[dict]:
    out: list[dict] = []
    for fr in ins.get("forms") or []:
        out.extend(b for b in fr.get("submits") or [] if isinstance(b, dict))
    out.extend(b for b in ins.get("loose_submits") or [] if isinstance(b, dict))
    return out


def _words(f: dict) -> str:
    return " ".join(str(f.get(k) or "") for k in ("name", "label", "hint"))


def _by_hint(fields: list[dict], hint: str) -> str:
    """The ref of the field a hint names (a ref, a name or a label)."""
    h = (hint or "").strip().casefold()
    if not h:
        return ""
    for f in fields:
        if h in (str(f.get("ref", "")).casefold(), str(f.get("name", "")).casefold(),
                 str(f.get("label", "")).strip(" *:").casefold()):
            return f["ref"]
    return ""


def login_fields(ins: dict, hints: dict | None = None) -> dict[str, str]:
    """``{"username", "password", "totp", "submit"}`` -> field refs on an
    inspected page ('' when the page has none). Pure, so it is tested
    without a browser."""
    hints = hints or {}
    fields = [f for f in _fields_of(ins) if not f.get("readonly")]
    pw = _by_hint(fields, hints.get("password", ""))
    otp = _by_hint(fields, hints.get("totp", ""))
    user = _by_hint(fields, hints.get("username", ""))
    typed = ("text", "email", "tel", "number", "password")
    for f in fields:
        t, words = f.get("type", "text"), _words(f)
        if t not in typed or f["ref"] in (pw, otp, user):
            continue
        looks_otp = bool(_OTP_RE.search(words)) and not _PASS_RE.search(words)
        if t == "password" and not looks_otp:
            pw = pw or f["ref"]
        elif looks_otp:
            otp = otp or f["ref"]
    if not user:
        pw_form = next((f["_form"] for f in fields if f["ref"] == pw), None)
        best, best_score = "", 0
        candidates = [f for f in fields if f.get("type", "text") in ("text", "email", "tel")
                      and f["ref"] not in (pw, otp)]
        for f in candidates:
            words = _words(f)
            score = 0
            if _USER_RE.search(words):
                score += 2
            if f.get("type") == "email":
                score += 2
            if pw_form is not None and f["_form"] == pw_form:
                score += 2
            if _NOT_USER_RE.search(words) or _OTP_RE.search(words):
                score -= 6
            if score > best_score:
                best, best_score = f["ref"], score
        user = best
    submit = ""
    want = (hints.get("submit") or "").strip().casefold()
    if want:
        for b in _submits_of(ins):
            if want in (str(b.get("ref", "")).casefold(), str(b.get("text", "")).strip().casefold()):
                submit = b["ref"]
                break
    return {"username": user, "password": pw, "totp": otp, "submit": submit}


# -- the small state file -------------------------------------------------------

class _State:
    """What searchio remembers about sign-ins, per site: the failures in a
    row, when the last attempt and the last automatic one were, and the
    login page it found. No secret: the fingerprint is a salted slow hash
    that only says whether the entry changed."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._doc: dict[str, Any] | None = None

    def _ipc_lock(self):
        from .net.filelock import InterProcessLock

        return InterProcessLock(self.path.with_name(self.path.name + ".lock"), timeout_s=10.0)

    def _load(self) -> dict[str, Any]:
        if self._doc is None:
            try:
                doc = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(doc, dict) or not isinstance(doc.get("sites"), dict):
                    raise ValueError
            except (OSError, ValueError):
                doc = {"sites": {}}
            if not isinstance(doc.get("salt"), str) or len(doc["salt"]) < 16:
                doc["salt"] = _secrets.token_hex(16)
            self._doc = doc
        return self._doc

    def reload(self) -> None:
        with self._lock:
            self._doc = None

    def salt(self) -> bytes:
        with self._lock:
            return bytes.fromhex(self._load()["salt"])

    def get(self, site: str) -> dict[str, Any]:
        with self._lock:
            row = self._load()["sites"].get(site)
            return dict(row) if isinstance(row, dict) else {}

    def put(self, site: str, **changes: Any) -> dict[str, Any]:
        with self._lock, self._ipc_lock():
            self._doc = None  # re-read under cross-process lock so sibling updates are not clobbered
            doc = self._load()
            row = doc["sites"].get(site)
            row = dict(row) if isinstance(row, dict) else {}
            row.update(changes)
            doc["sites"][site] = row
            self._save(doc)
            return dict(row)

    def drop(self, site: str) -> None:
        with self._lock, self._ipc_lock():
            self._doc = None
            doc = self._load()
            if doc["sites"].pop(site, None) is not None:
                self._save(doc)

    def _save(self, doc: dict[str, Any]) -> None:
        tmp = self.path.with_name(self.path.name + f".tmp-{os.getpid()}-{_secrets.token_hex(3)}")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            for attempt in range(5):
                try:
                    os.replace(tmp, self.path)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.02 * (attempt + 1))
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass


def _num(row: dict, key: str) -> float:
    try:
        return float(row.get(key) or 0.0)
    except (TypeError, ValueError):
        return 0.0


# -- the manager ----------------------------------------------------------------

class LoginManager:
    """Signs in to listed sites, keeps their sessions, and re-signs a read
    that came back logged out.

    The seams are duck-typed so tests script them: ``browser_factory(site,
    profile_dir, visible)`` returns anything with ``call(verb, params, *,
    timeout)``, ``backend_kind()`` and ``close()``; ``forms_factory(client)``
    returns anything with ``inspect``, ``fill`` and ``close``.
    """

    def __init__(self, settings: Any, sessions: Any, *, creds: CredStore | None = None,
                 engine: Any = None, browser_factory: Callable[..., Any] | None = None,
                 forms_factory: Callable[[Any], Any] | None = None,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 display: Callable[[], bool] = display_available) -> None:
        self.s = settings
        self.sessions = sessions
        state_dir = Path(getattr(settings, "state_dir", None) or Path.home() / ".searchio")
        self.creds = creds if creds is not None else CredStore(state_dir)
        self._engine = engine
        self._state = _State(state_dir / STATE_FILE)
        self._profiles = state_dir / PROFILE_DIR
        self._browser_factory = browser_factory
        self._forms_factory = forms_factory
        self._clock = clock
        self._sleep = sleep
        self._display = display
        self._rng = random.Random()
        #: Seconds between two looks at the by-hand window.
        self.poll_s = 1.5
        self._locks: dict[str, asyncio.Lock] = {}
        self._live: set[Any] = set()
        self._sites: tuple[float, tuple[str, ...]] = (float("-inf"), ())

    def __repr__(self) -> str:
        return f"LoginManager(sites={len(self.creds.sites())})"

    # -- settings ---------------------------------------------------------------

    def _f(self, name: str, default: float) -> float:
        try:
            return float(getattr(self.s, name, default))
        except (TypeError, ValueError):
            return default

    @property
    def auto(self) -> bool:
        return bool(getattr(self.s, "login_auto", True))

    def profile_dir(self, site: str) -> Path:
        return self._profiles / site

    def _max_age(self, entry: LoginEntry | None) -> float:
        own = entry.max_age_s if entry is not None else 0.0
        return own if own > 0 else max(0.0, self._f("login_session_max_age_s", 0.0))

    # -- results ----------------------------------------------------------------

    def _age(self, site: str) -> int | None:
        sess = self.sessions.local_session(site)
        if sess is None or not sess.created_at:
            return None
        return max(0, int(self._clock() - sess.created_at))

    def _result(self, site: str, ok: bool, method: str, reason: str, *, logged_in: bool | None = None,
                saved: bool = False, next_step: str = "", **extra: Any) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": ok, "site": site, "method": method,
            "logged_in": ok if logged_in is None else logged_in,
            "session_saved": saved, "age": self._age(site) if site else None,
            "reason": reason, "next": next_step,
        }
        out.update({k: v for k, v in extra.items() if v not in (None, "")})
        return out

    @staticmethod
    def _hand_hint(site: str, why: str = "") -> str:
        lead = (why + ": ") if why else ""
        return (f"{lead}a person must sign in once in the window: run `searchio login open {site}` "
                f"(or call login with by_hand=true)")

    # -- the public calls -------------------------------------------------------

    async def login(self, site: str, *, force: bool = False, by_hand: bool = False,
                    timeout_s: float | None = None, cancel: asyncio.Event | None = None,
                    done: asyncio.Event | None = None, on_window: Any = None,
                    auto: bool = False) -> dict[str, Any]:
        """Sign in to ``site`` and save the session.

        Returns ``{ok, site, method, logged_in, session_saved, age, reason,
        next}`` (``challenge`` is added when the site asked for something a
        script cannot give). Never raises for anything a site, a page or the
        browser does; ``asyncio.CancelledError`` propagates.

        ``site`` is a host name (``example.com``); for the by-hand window it
        may also be a URL to open. ``force`` signs in even when a session is
        saved. ``by_hand`` opens the visible window instead of the script and
        works for any site. ``done`` (by hand) is the person's "I am
        finished". ``on_window(client, tab)`` runs once the window is up.
        """
        target = (site or "").strip()
        key = site_name(target)
        if not key:
            return self._result("", False, "none", "bad_site",
                                next_step="pass a host name such as example.com")
        self.creds.refresh()
        entry = self.creds.for_host(key)
        if entry is not None:
            key = entry.site
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            return await self._login_locked(
                key, entry, target, force=force, by_hand=by_hand,
                timeout_s=timeout_s, cancel=cancel, done=done,
                on_window=on_window, auto=auto,
            )

    async def _login_locked(
        self, key: str, entry: LoginEntry | None, target: str, *,
        force: bool = False, by_hand: bool = False, timeout_s: float | None = None,
        cancel: asyncio.Event | None = None, done: asyncio.Event | None = None,
        on_window: Any = None, auto: bool = False,
    ) -> dict[str, Any]:
        try:
            if by_hand:
                return await self._by_hand(key, entry, target, timeout_s, cancel, done, on_window)
            return await self._scripted_entry(key, entry, force, timeout_s, auto)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 -- the contract is "returns a dict"
            # The type only: a message can quote a script, and a script carries values.
            log.warning("login: %s failed with %s", key, type(exc).__name__)
            return self._result(key, False, "by_hand" if by_hand else "scripted", "failed",
                                next_step="try again; if it repeats, " + self._hand_hint(key))

    def status(self, site: str = "") -> dict[str, Any]:
        """Every listed site and every saved session: who, how, how old.
        Never a secret."""
        self._state.reload()
        self.creds.refresh()
        want = site_name(site) if site else ""
        entries = {e.site: e for e in (self.creds.get(s) for s in self.creds.sites()) if e is not None}
        names = set(entries)
        names.update(self.sessions.local_sites())
        if want:
            hit = self.creds.for_host(want)
            names = {hit.site if hit is not None else want}
        rows = []
        for name in sorted(names):
            entry = entries.get(name)
            sess = self.sessions.local_session(name)
            row = self._state.get(name)
            fails = int(_num(row, "fails"))
            locked = bool(entry is not None and fails >= MAX_FAILS
                          and row.get("fingerprint") == entry.fingerprint(self._state.salt()))
            age = self._age(name)
            max_age = self._max_age(entry)
            item: dict[str, Any] = {
                "site": name, "configured": entry is not None,
                "session_saved": sess is not None,
                # False once a read came back logged out after the session was made.
                "logged_in": sess is not None and _num(row, "walled_at") <= sess.created_at,
                "method": sess.method if sess is not None else "",
                "age": age,
                "expired": bool(max_age and age is not None and age > max_age),
                "auto": bool(self.auto and entry is not None),
                "locked": locked,
            }
            if entry is not None:
                item["username"] = entry.username
                item["source"] = entry.source
                item["totp"] = bool(entry.totp)
            if sess is not None and sess.created_at:
                item["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(sess.created_at))
            if row.get("last_reason"):
                item["last_reason"] = str(row["last_reason"])[:40]
            if locked:
                item["next"] = (f"locked after {fails} rejected sign-ins: correct the entry "
                                f"(`searchio login add {name}`), or " + self._hand_hint(name))
            elif entry is None:
                item["next"] = "not listed: " + self._hand_hint(name)
            rows.append(item)
        result: dict[str, Any] = {"ok": not self.creds.last_error, "auto": self.auto, "sites": rows}
        if self.creds.last_error:
            result["credential_error"] = self.creds.last_error
        return result

    async def logout(self, site: str) -> dict[str, Any]:
        """Forget the site's saved session and its browser profile. The
        entry in the credential store stays; the site itself is not told."""
        key = site_name(site)
        entry = self.creds.for_host(key) if key else None
        if entry is not None:
            key = entry.site
        if not key:
            return {"ok": False, "site": "", "reason": "bad_site"}
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            removed = bool(self.sessions.drop_login(key))
            profile = self.profile_dir(key)
            had_profile = profile.is_dir()
            if had_profile:
                await asyncio.to_thread(shutil.rmtree, profile, True)
            self._state.drop(key)
            return {"ok": True, "site": key, "session_removed": removed,
                    "profile_removed": had_profile and not profile.exists()}

    async def close(self) -> None:
        """Stop every browser a sign-in still has open. Never raises."""
        for client in list(self._live):
            try:
                await self._close_client(client, flush=False)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 -- shutdown is best effort
                pass

    # -- the browser ------------------------------------------------------------

    def _launch(self, profile: Path, visible: bool) -> Any:
        from .net import warmpool as wp  # lazy: only a sign-in needs a browser

        headed = self._display()
        env = {
            "SWARM_BROWSER_IDENTITY": "1",
            "SWARM_BROWSER_PROFILE_FRESH": "0",
            # One persistent Chromium profile per site.
            "SWARM_BROWSER_IDENTITY_DIR": str(profile),
            # The profile holds this site's sign-in and nothing imported.
            "SWARM_BROWSER_IMPORT_COOKIES": "0",
            "SWARM_BROWSER_IMPORT_STATE_FILE": "",
            # A profile another process holds fails loudly, never cookie-less.
            "SWARM_BROWSER_LOCK_STRICT": "1",
            # Headed and parked off-screen for the script (headless is
            # fingerprinted); headless only where there is no display at all.
            "SWARM_BROWSER_WINDOW_MODE": "headful" if visible else ("offscreen" if headed else "headless"),
            "SWARM_BROWSER_HEADLESS": "",
            "SWARM_BROWSER_HEADFUL_FALLBACK": "0",
        }
        s = self.s
        wp.clear_stale_singleton(profile)
        return wp._PoolSidecar(
            script=str(getattr(s, "sidecar_script", "") or ""),
            port=wp._free_port(),
            token=str(getattr(s, "sidecar_token", "") or "") or _secrets.token_urlsafe(24),
            python=str(getattr(s, "sidecar_python", "") or ""),
            proxy=str(getattr(s, "browser_proxy", "") or "") or str(getattr(s, "proxy", "") or ""),
            autostart=True,
            adopt_existing=False,
            boot_timeout_s=self._f("sidecar_boot_timeout_s", 120.0),
            request_timeout_s=self._f("tier2_timeout_s", 90.0),
            env=env,
        )

    async def _open(self, site: str, visible: bool) -> Any:
        """A browser on the site's profile, started and proven. Raises
        :class:`_Stop` with ``browser_unavailable`` or ``profile_busy``."""
        profile = self.profile_dir(site)
        try:
            profile.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise _Stop("browser_unavailable") from None
        try:
            if self._browser_factory is not None:
                client = self._browser_factory(site, profile, visible)
            else:
                client = self._launch(profile, visible)
            if inspect.isawaitable(client):
                client = await client
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.debug("login: browser launch failed: %s", type(exc).__name__)
            raise _Stop("browser_unavailable") from None
        self._live.add(client)
        try:
            ensure = getattr(client, "ensure", None)
            if ensure is not None:
                await ensure()
            kind = await client.backend_kind()
            if kind != "patchright":
                raise _Stop("browser_unavailable")
            boot = await client.call("new_tab", {"tab_id": "default"}, timeout=BOOT_VERB_TIMEOUT_S)
            if isinstance(boot, dict) and boot.get("ok") is False:
                busy = bool(_LOCKED_RE.search(str(boot.get("error") or "")))
                raise _Stop("profile_busy" if busy else "browser_unavailable")
        except asyncio.CancelledError:
            await self._finish_cleanup(self._close_client(client, flush=False))
            raise
        except _Stop:
            await self._close_client(client, flush=False)
            raise
        except Exception as exc:  # noqa: BLE001 -- SidecarUnavailable and friends
            log.debug("login: browser boot failed: %s", type(exc).__name__)
            await self._close_client(client, flush=False)
            raise _Stop("browser_unavailable") from None
        return client

    async def _close_client(self, client: Any, *, flush: bool = True) -> None:
        """Close the browser cleanly (so Chromium writes the profile), then
        stop the process. Never raises, cancellation aside."""
        self._live.discard(client)
        try:
            client.autostart = False  # a dead sidecar must not be started again by the flush
        except Exception:  # noqa: BLE001
            pass
        try:
            if flush:
                from .net import warmer  # lazy

                await warmer.graceful_close(client, timeout_s=CLOSE_FLUSH_S)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            pass
        finally:
            try:
                out = client.close()
                if inspect.isawaitable(out):
                    await asyncio.shield(out)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.debug("login: browser close failed: %s", type(exc).__name__)

    def _forms(self, client: Any) -> Any:
        if self._forms_factory is not None:
            return self._forms_factory(client)
        from .forms import FormManager

        # human: real keystrokes and a real mouse path. keepalive off: the
        # tab lives for one sign-in, inside this call.
        return FormManager(client_for=lambda: client, pool=None, mode="human", keepalive_s=0.0)

    async def _pause(self, lo: float = 0.6, hi: float = 1.8) -> None:
        """A person does not act the instant a page appears."""
        await self._sleep(self._rng.uniform(lo, hi))

    # -- scripted sign-in ---------------------------------------------------------

    async def _scripted_entry(self, site: str, entry: LoginEntry | None, force: bool,
                              timeout_s: float | None, auto: bool) -> dict[str, Any]:
        if self.creds.last_error:
            return self._result(site, False, "none", "credential_store", logged_in=False,
                                next_step=self.creds.last_error)
        if entry is None:
            return self._result(
                site, False, "none", "not_configured", logged_in=self.sessions.local_session(site) is not None,
                next_step=(f"scripted sign-in is only for sites the user listed "
                           f"(`searchio login add {site}`); " + self._hand_hint(site)))
        sess = self.sessions.local_session(site)
        if sess is not None and not force:
            age = self._age(site) or 0
            max_age = self._max_age(entry)
            if not max_age or age <= max_age:
                return self._result(site, True, sess.method or "scripted", "session_present", saved=True,
                                    next_step="read the site; pass force=true to sign in again")
        self._state.reload()
        row = self._state.get(site)
        fp = ""
        if int(_num(row, "fails")) > 0:
            fp = await asyncio.to_thread(entry.fingerprint, self._state.salt())
            if row.get("fingerprint") != fp:
                row = self._state.put(site, fails=0, fingerprint="", last_reason="")
            elif int(_num(row, "fails")) >= MAX_FAILS:
                return self._result(
                    site, False, "scripted", "locked", logged_in=False, locked=True,
                    next_step=(f"the site rejected this entry {MAX_FAILS} times in a row; nothing is "
                               f"sent again until the entry changes (`searchio login add {site}`). "
                               + self._hand_hint(site)))
        budget = float(timeout_s) if timeout_s else self._f("login_timeout_s", 180.0)
        self._state.put(site, last_attempt=self._clock())
        try:
            saved_as = await asyncio.wait_for(self._scripted(entry, row), timeout=max(1.0, budget))
        except asyncio.TimeoutError:
            # Whether the password went out is unknown: counted like a
            # rejection would not be right, retried automatically even less.
            self._state.put(site, last_reason="timeout", last_ok=0)
            return self._result(site, False, "scripted", "timeout", logged_in=False,
                                next_step="try again later; " + self._hand_hint(site))
        except _Stop as stop:
            changes: dict[str, Any] = {"last_reason": stop.reason, "last_ok": 0}
            if stop.reason == "rejected":
                changes["fails"] = int(_num(row, "fails")) + 1
                changes["fingerprint"] = fp or await asyncio.to_thread(entry.fingerprint, self._state.salt())
            self._state.put(site, **changes)
            log.info("login: %s scripted sign-in stopped: %s", site, stop.reason)
            return self._stopped(site, stop, int(changes.get("fails", 0)))
        self._state.put(site, fails=0, fingerprint="", last_reason="ok", last_ok=self._clock(),
                        login_url=saved_as.get("login_url", ""))
        log.info("login: %s signed in (%s)", site, saved_as["method"])
        return self._result(site, True, saved_as["method"], saved_as["reason"], saved=True,
                            next_step="read the site: every read now carries this session")

    def _stopped(self, site: str, stop: _Stop, fails: int) -> dict[str, Any]:
        reason = stop.reason
        if stop.challenge:
            return self._result(site, False, "scripted", reason, logged_in=False, challenge=stop.challenge,
                                next_step=self._hand_hint(site, _BY_HAND.get(stop.challenge, "")))
        nexts = {
            "rejected": (
                "the site did not accept the sign-in. The password is not tried again by itself. "
                + (f"The site is now locked until the entry changes (`searchio login add {site}`)."
                   if fails >= MAX_FAILS else
                   f"Check the entry (`searchio login add {site}`); one more rejection locks the site.")),
            "form_not_found": "no login form was found: set login_url in the entry, or "
                              + self._hand_hint(site),
            "form_not_understood": "the login form could not be filled: name the fields in the entry "
                                   "(fields.username, fields.password), or " + self._hand_hint(site),
            "not_confirmed": "the page after the sign-in is neither a login form nor a signed-in page: "
                             "set a probe in the entry (probe.cookie, probe.url or probe.text), or "
                             + self._hand_hint(site),
            "no_session_cookie": "the sign-in worked but the site set no cookie to keep",
            "browser_unavailable": "the browser could not start: check `searchio doctor` "
                                   "(the patchright sidecar is needed)",
            "profile_busy": "another process is using this site's browser profile: wait for it to end",
            "blocked": "the site refused the browser before the login page: " + self._hand_hint(site),
            "page_not_opened": "the login page did not load: check login_url in the entry",
            "bad_totp_secret": f"the TOTP secret in the entry is not valid: `searchio login add {site}`",
            "flow_unavailable": "the entry names a recorded flow, but recorded flows are not available "
                                "in this build: remove flow from the entry",
            "flow_failed": "the recorded flow did not finish: record it again, or remove flow from the entry",
        }
        return self._result(site, False, "scripted", reason, logged_in=False,
                            locked=True if (reason == "rejected" and fails >= MAX_FAILS) else None,
                            next_step=nexts.get(reason, self._hand_hint(site)))

    def _start_url(self, entry: LoginEntry, row: dict) -> str:
        if entry.login_url:
            return entry.login_url
        known = str(row.get("login_url") or "")
        if known and site_name(known) and _host_in(_host(known), entry.site):
            return known
        return f"https://{entry.site}/"

    async def _scripted(self, entry: LoginEntry, row: dict) -> dict[str, Any]:
        """One scripted sign-in. Returns ``{method, reason, login_url}`` after
        the session is saved, or raises :class:`_Stop`."""
        if entry.flow:
            return await self._by_flow(entry)
        client = await self._open(entry.site, visible=False)
        forms = self._forms(client)
        try:
            login_url, facts = await self._form_login(entry, client, forms, self._start_url(entry, row))
            already = bool(facts.pop("_already", False))
            # profile: the site's browser profile was still signed in, so
            # nothing was typed.
            method = "profile" if already else "scripted"
            await self._save(entry.site, client, method, login_url, facts.get("ua", ""))
            return {"method": method, "reason": "already_signed_in" if already else "signed_in",
                    "login_url": login_url}
        finally:
            try:
                await forms.close()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass
            finally:
                await self._finish_cleanup(self._close_client(client))

    async def _look(self, client: Any, tab: str, site: str) -> tuple[dict | None, list[dict]]:
        facts = await page_facts(client, tab)
        if facts is None:
            return None, []
        return facts, await site_cookies(client, site)

    async def _form_login(self, entry: LoginEntry, client: Any, forms: Any,
                          start: str) -> tuple[str, dict]:
        site, probe = entry.site, entry.probe
        ins = await forms.inspect(url=start)
        if not isinstance(ins, dict) or not ins.get("ok") or not ins.get("tab"):
            raise _Stop("blocked" if isinstance(ins, dict) and ins.get("blocked") else "page_not_opened")
        tab = ins["tab"]
        login_url = start
        login_path = _path(entry.login_url) if entry.login_url else ""

        found = login_fields(ins, entry.fields)
        if not found["password"] and not (entry.login_url and found["username"]):
            # Not a login form yet: follow the page's own sign-in link, once.
            # (A user-name-only page at the entry's own login_url is step one
            # of a two-step form, not a page to leave.)
            reply = await client.call("eval", {"tab_id": tab, "js": _LOGIN_LINK_JS}, timeout=20.0)
            href = reply.get("result") if isinstance(reply, dict) else ""
            if isinstance(href, str) and href and _host_in(_host(href), site):
                await self._pause()
                nxt = await forms.inspect(url=href, tab=tab)
                if isinstance(nxt, dict) and nxt.get("ok"):
                    ins, login_url = nxt, href
                    found = login_fields(ins, entry.fields)
        if not found["password"] and not found["username"]:
            # No form to fill. The profile may still be signed in from last
            # time (a site sends a signed-in visitor away from its login
            # page). Only a rule that can tell says so: a probe, or a known
            # login page we were sent away from. A page that does show a
            # login form is never called signed in here, whatever cookie is
            # left in the profile: the site may have ended that session.
            facts, cookies = await self._look(client, tab, site)
            known_path = login_path or (_path(login_url) if login_url != start else "")
            if facts is not None and (_positive_probe(probe) or known_path) and signed_in(
                    probe, facts, cookies, known_path):
                facts["_already"] = True
                return login_url, facts
            raise _Stop("form_not_found")
        if not login_path:
            login_path = _path(login_url)
        pre_captcha = bool(ins.get("captcha"))
        if pre_captcha and entry.captcha != "ignore":
            raise _Stop("captcha", challenge="captcha")

        sent_user = sent_pw = sent_otp = False
        for _ in range(MAX_STEPS):
            values: dict[str, str] = {}
            if found["password"] and not sent_pw:
                if found["username"] and not sent_user:
                    values[found["username"]] = entry.username
                    sent_user = True
                values[found["password"]] = entry.password.reveal()
                sent_pw = True
            elif found["totp"] and not sent_otp:
                if not entry.totp:
                    raise _Stop("two_factor", challenge="two_factor", sent_password=sent_pw)
                try:
                    if credstore.totp_remaining(entry.totp.reveal()) < 4.0:
                        await self._sleep(4.5)  # a code about to change would arrive stale
                    values[found["totp"]] = credstore.totp(entry.totp.reveal())
                except CredentialError:
                    raise _Stop("bad_totp_secret", sent_password=sent_pw) from None
                sent_otp = True
            elif found["username"] and not sent_user:
                values[found["username"]] = entry.username
                sent_user = True
            else:
                raise _Stop("form_not_understood", sent_password=sent_pw)

            await self._pause()
            res = await forms.fill(values, tab=tab, submit=True, submit_ref=found["submit"],
                                   mode="human", wait_ms=SUBMIT_WAIT_MS)
            values.clear()
            if not isinstance(res, dict) or not res.get("submitted"):
                # Nothing left the page: no attempt was spent.
                raise _Stop("form_not_understood")
            verdict, facts = await self._outcome(
                client, tab, entry, login_path, sent_pw=sent_pw, sent_otp=sent_otp,
                new_captcha=bool(res.get("captcha")) and not pre_captcha)
            if verdict == "in":
                return login_url, facts or {}
            if verdict in _BY_HAND:
                raise _Stop(verdict, challenge=verdict, sent_password=sent_pw)
            if verdict != "more":
                raise _Stop(verdict, sent_password=sent_pw)
            await self._pause()
            ins = await forms.inspect(tab=tab)
            if not isinstance(ins, dict) or not ins.get("ok"):
                raise _Stop("not_confirmed", sent_password=sent_pw)
            found = login_fields(ins, entry.fields)
        raise _Stop("not_confirmed", sent_password=sent_pw)

    async def _outcome(self, client: Any, tab: str, entry: LoginEntry, login_path: str, *,
                       sent_pw: bool, sent_otp: bool, new_captcha: bool) -> tuple[str, dict | None]:
        """What a submit led to: ``in``, ``more`` (another step is on the
        page), ``rejected``, a challenge kind, or ``not_confirmed``. A
        verdict other than a probe's ``in`` must hold for two reads in a
        row: a page between two documents is not an answer."""
        probe = entry.probe
        explicit = _positive_probe(probe)
        last, facts = "", None
        waited = 0.0
        while True:
            facts, cookies = await self._look(client, tab, entry.site)
            verdict = ""
            if facts is not None and facts.get("ready") != "loading":
                kind = _challenge(facts.get("text", ""))
                if signed_in(probe, facts, cookies, login_path):
                    if explicit:
                        return "in", facts
                    verdict = "in"
                elif kind:
                    verdict = kind
                elif facts.get("otp") and not facts.get("password"):
                    verdict = "rejected" if sent_otp else "more"
                elif facts.get("password"):
                    verdict = "rejected" if sent_pw else "more"
                    if verdict == "rejected" and new_captcha:
                        verdict = "captcha"
            if verdict and verdict == last:
                return verdict, facts
            last = verdict
            if waited >= SETTLE_S:
                break
            await self._sleep(SETTLE_POLL_S)
            waited += SETTLE_POLL_S
        if new_captcha and last in ("", "rejected"):
            return "captcha", facts
        return (last or "not_confirmed"), facts

    async def _save(self, site: str, client: Any, method: str, login_url: str, ua: str) -> None:
        reply = await client.call("storage_state_get", {}, timeout=30.0)
        state = reply.get("storage_state") if isinstance(reply, dict) else None
        if not isinstance(state, dict):
            raise _Stop("no_session_cookie", sent_password=True)
        if self.sessions.save_login(site, state, method=method, login_url=login_url,
                                    user_agent=ua, created_at=self._clock()) is None:
            raise _Stop("no_session_cookie", sent_password=True)

    # -- a recorded flow instead of the form ----------------------------------------

    async def _by_flow(self, entry: LoginEntry) -> dict[str, Any]:
        """Replay the recorded flow the entry names (see
        ``searchio.recorder``), handing it the sign-in values by name."""
        run = getattr(self._engine, "flow_run", None) if self._engine is not None else None
        if not callable(run):
            raise _Stop("flow_unavailable")
        values = {"username": entry.username, "password": entry.password.reveal(), "totp": ""}
        if entry.totp:
            try:
                values["totp"] = credstore.totp(entry.totp.reveal())
            except CredentialError:
                raise _Stop("bad_totp_secret") from None
        store = getattr(getattr(self._engine, "flows", None), "store", None)
        if store is not None and callable(getattr(store, "load", None)):
            return await self._flow_in_profile(entry, values, store)
        try:
            params = inspect.signature(run).parameters
        except (TypeError, ValueError):
            params = {}
        takes_client = "client" in params
        # The recorder replays on a form tab of the engine's browser. Asked to
        # keep the tab, it names it, and the session is read from that tab.
        keeps_tab = not takes_client and "keep_tab" in params
        client = await self._open(entry.site, visible=False) if takes_client else None
        tab = ""
        try:
            try:
                kw: dict[str, Any] = {"client": client} if takes_client else {}
                if keeps_tab:
                    kw["keep_tab"] = True
                res = await run(entry.flow, values=values, **kw)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 -- the type only: a flow error may quote a value
                log.warning("login: flow for %s failed with %s", entry.site, type(exc).__name__)
                raise _Stop("flow_failed", sent_password=True) from None
            finally:
                values.clear()
            tab = str(res.get("tab") or "") if isinstance(res, dict) else ""
            if not isinstance(res, dict) or not res.get("ok"):
                # A flow that stopped before its first step sent nothing.
                ran = not isinstance(res, dict) or bool(res.get("steps_run", 1))
                raise _Stop("flow_failed", sent_password=ran)
            state = res.get("storage_state")
            ua = ""
            if not isinstance(state, dict) and tab:
                state, ua = await self._flow_tab_state(tab)
            if not isinstance(state, dict) and client is not None:
                reply = await client.call("storage_state_get", {}, timeout=30.0)
                state = reply.get("storage_state") if isinstance(reply, dict) else None
                try:
                    ua = await client.user_agent()
                except Exception:  # noqa: BLE001
                    ua = ""
            if not isinstance(state, dict):
                raise _Stop("no_session_cookie", sent_password=True)
            want = entry.probe.get("cookie")
            if want and not any(isinstance(c, dict) and c.get("name") == want
                                for c in state.get("cookies") or []):
                raise _Stop("not_confirmed", sent_password=True)
            if self.sessions.save_login(entry.site, state, method="flow", login_url=entry.login_url,
                                        user_agent=ua, created_at=self._clock()) is None:
                raise _Stop("no_session_cookie", sent_password=True)
            return {"method": "flow", "reason": "signed_in", "login_url": entry.login_url}
        finally:
            if tab:
                closer = getattr(self._engine, "form_close", None)
                if callable(closer):
                    try:
                        await asyncio.shield(closer(tab))
                    except Exception:  # noqa: BLE001 -- best effort: the tab idles out by itself
                        pass
            if client is not None:
                await self._finish_cleanup(self._close_client(client))

    async def _flow_in_profile(self, entry: LoginEntry, values: dict[str, str], store: Any) -> dict[str, Any]:
        """Replay the flow in the site's own browser profile, then judge the
        page it ends on the way a form sign-in is judged: a login form that
        is still there after the password went out is a rejection."""
        from .flows import FlowManager

        try:
            flow, _err = store.load(entry.flow)
            if flow is None:
                raise _Stop("flow_failed")            # no such flow: nothing was sent
            names = {str(p.get("name")) for p in flow.get("parameters") or [] if isinstance(p, dict)}
            if "totp" in names and not values.get("totp"):
                # The flow types a one-time code and the entry has no secret for one.
                raise _Stop("two_factor", challenge="two_factor")
            start = str(flow.get("start_url") or entry.login_url or "")
        except BaseException:
            values.clear()
            raise
        sent_otp = "totp" in names
        client = None
        forms = None
        try:
            try:
                client = await self._open(entry.site, visible=False)
                forms = self._forms(client)
                fl = FlowManager(store=store, forms=lambda: forms,
                                 wait_ms=int(self._f("flows_step_wait_ms", 8000.0)),
                                 pace=self._f("flows_pace", 1.0))
                res = await fl.run(entry.flow, values, extract=False, keep_tab=True)
            except (asyncio.CancelledError, _Stop):
                raise
            except Exception as exc:  # noqa: BLE001 -- the type only: a flow error may quote a value
                log.warning("login: flow for %s failed with %s", entry.site, type(exc).__name__)
                raise _Stop("flow_failed", sent_password=True) from None
            finally:
                values.clear()
            if not isinstance(res, dict):
                raise _Stop("flow_failed", sent_password=True)
            tab = str(res.get("tab") or "")
            if not res.get("steps_run"):
                raise _Stop("flow_failed")            # stopped before its first step
            if not tab:
                raise _Stop("flow_failed", sent_password=True)
            verdict, facts = await self._outcome(client, tab, entry, _path(start), sent_pw=True,
                                                 sent_otp=sent_otp, new_captcha=False)
            if verdict == "in":
                await self._save(entry.site, client, "flow", start, (facts or {}).get("ua", ""))
                return {"method": "flow", "reason": "signed_in", "login_url": start}
            if verdict in _BY_HAND:
                raise _Stop(verdict, challenge=verdict, sent_password=True)
            if verdict == "more" or not res.get("ok") and verdict != "rejected":
                raise _Stop("flow_failed", sent_password=True)
            raise _Stop(verdict, sent_password=True)   # rejected, not_confirmed
        finally:
            try:
                if forms is not None:
                    await forms.close()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass
            finally:
                if client is not None:
                    await asyncio.shield(self._close_client(client))

    async def _flow_tab_state(self, tab: str) -> tuple[dict | None, str]:
        """``(storage state, user agent)`` of the browser behind a form tab
        that a replayed flow left open; ``(None, "")`` when it cannot be read."""
        try:
            rec = getattr(getattr(self._engine, "forms", None), "_tabs", {}).get(tab)
            client = getattr(rec, "client", None)
            if client is None:
                return None, ""
            reply = await client.call("storage_state_get", {}, timeout=30.0)
            state = reply.get("storage_state") if isinstance(reply, dict) else None
            facts = await page_facts(client, tab)
            return (state if isinstance(state, dict) else None), str((facts or {}).get("ua") or "")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 -- the type only
            log.warning("login: could not read the flow's session (%s)", type(exc).__name__)
            return None, ""

    # -- the by-hand window -----------------------------------------------------------

    async def _by_hand(self, site: str, entry: LoginEntry | None, target: str,
                       timeout_s: float | None, cancel: asyncio.Event | None,
                       done: asyncio.Event | None, on_window: Any) -> dict[str, Any]:
        if not self._display():
            return self._result(
                site, False, "by_hand", "no_display", logged_in=False,
                next_step="this machine has no display: run `searchio login open` on a machine "
                          "with a screen and the same state directory, or set DISPLAY")
        if "//" in target and urlsplit(target).scheme in ("http", "https"):
            url = target
        elif entry is not None and entry.login_url:
            url = entry.login_url
        else:
            row = self._state.get(site)
            known = str(row.get("login_url") or "")
            url = known if known and _host_in(_host(known), site) else f"https://{site}/"
        probe = entry.probe if entry is not None else {}
        login_path = _path(url)
        explicit = _positive_probe(probe)

        def judge(facts: dict, cookies: list[dict]) -> bool:
            return signed_in(probe, facts, cookies, login_path)

        budget = float(timeout_s) if timeout_s else self._f("handoff_timeout_s", 300.0)
        try:
            client = await self._open(site, visible=True)
        except _Stop as stop:
            return self._stopped(site, stop, 0) | {"method": "by_hand"}
        # With no probe the general rule must hold on two reads in a row: the
        # page between a user-name step and a password step is not a sign-in.
        driver = SidecarDriver(client, site=site, judge=judge, stable=1 if explicit else 2,
                               done=done, on_open=on_window)
        try:
            try:
                got = await request_human_login(driver=driver, login_url=url, timeout_s=budget,
                                                poll_interval_s=self.poll_s, cancel=cancel)
            except LoginHandoffTimeout:
                return self._result(site, False, "by_hand", "timeout", logged_in=False,
                                    next_step=f"nobody signed in within {budget:.0f} s: open the window again")
            except LoginHandoffCancelled:
                return self._result(site, False, "by_hand", "cancelled", logged_in=False)
            except LoginWindowClosed:
                return self._result(site, False, "by_hand", "window_closed", logged_in=False,
                                    next_step="the window was closed before a sign-in was seen: open it "
                                              "again and leave it open until this command ends")
            except LoginHandoffUnavailable:
                return self._result(site, False, "by_hand", "browser_unavailable", logged_in=False,
                                    next_step="the browser could not start: check `searchio doctor`")
            except LoginHandoffError:
                return self._result(site, False, "by_hand", "no_session_cookie", logged_in=False,
                                    next_step="no sign-in was seen in the window: open it again")
            sess = self.sessions.save_login(site, got.state, method="by_hand", login_url=url,
                                            user_agent=driver.user_agent, created_at=self._clock())
            if sess is None:
                return self._result(site, False, "by_hand", "no_session_cookie", logged_in=True,
                                    next_step="the site set no cookie to keep")
            # A person signed in: an earlier run of rejections is over.
            self._state.put(site, fails=0, fingerprint="", last_reason="ok", last_ok=self._clock(),
                            login_url=url if entry is None or not entry.login_url else entry.login_url)
            log.info("login: %s signed in by hand", site)
            return self._result(site, True, "by_hand", "signed_in", saved=True,
                                next_step="read the site: every read now carries this session")
        finally:
            await self._finish_cleanup(self._close_client(client))

    # -- the read hook (Ladder.fetch) ---------------------------------------------------

    def covers(self, url: str) -> bool:
        """Whether ``url`` is on a listed site (and automatic sign-in is
        on). Cheap: it runs on every fetch."""
        if not self.auto:
            return False
        now = time.monotonic()
        if now - self._sites[0] >= _SITES_CACHE_S:
            try:
                self._sites = (now, tuple(self.creds.sites()))
            except Exception:  # noqa: BLE001 -- a broken store covers nothing
                self._sites = (now, ())
        sites = self._sites[1]
        if not sites:
            return False
        host = site_name(_host(url))
        return bool(host) and any(_host_in(host, s) for s in sites)

    def walled(self, entry: LoginEntry, url: str, res: Any) -> bool:
        """Whether a fetched page is the site's logged-out answer."""
        final = str(getattr(res, "final_url", "") or getattr(res, "url", "") or url)
        probe = entry.probe
        if _matches(probe.get("logged_out_url", ""), final):
            return True
        if _has(probe.get("logged_out_text", ""), str(getattr(res, "body", "") or "")):
            return True
        if int(getattr(res, "status", 0) or 0) == 401:
            return True
        # Sent to the login page: the one the sign-in found, the one the
        # session was made on, or the entry's own (which may be the home
        # page the login page was found from, so "/" never counts).
        sess = self.sessions.local_session(entry.site)
        known = (str(self._state.get(entry.site).get("login_url") or ""),
                 sess.login_url if sess is not None else "", entry.login_url)
        paths = {_path(u) for u in known if u} - {"/"}
        here = _path(final)
        return bool(here in paths and _path(url) != here
                    and _host_in(site_name(_host(final)), entry.site))

    @staticmethod
    def _wall_error(exc: BaseException) -> bool:
        reason = str(getattr(exc, "reason", "") or "")
        return reason.startswith("auth_required") or getattr(exc, "status", None) == 401

    async def _probe_walled(self, entry: LoginEntry, url: str) -> bool:
        """After a read that failed: one plain request for the same URL
        (through the ladder's own guarded client, with the saved session
        when there is one) and the logged-out rule on what came back."""
        ladder = getattr(self._engine, "ladder", None) if self._engine is not None else None
        tier0 = getattr(ladder, "_tier0", None)
        if tier0 is None:
            return False
        sess = self.sessions.local_session(entry.site)
        try:
            kw = {"session": sess} if sess is not None else {}
            status, _headers, body, _ctype, final = await tier0(url, **kw)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 -- a probe that fails proves nothing
            return False
        return self.walled(entry, url, _Page(status=status, body=body, final_url=final, url=url))

    async def read(self, fetch: Callable[..., Awaitable[Any]], url: str, **kw: Any) -> Any:
        """``fetch(url, **kw)``, signing in again when the page comes back
        logged out. At most one automatic sign-in per site per
        ``login_relogin_interval_s``, never after a failed attempt, and the
        page is read at most twice more: there is no loop here."""
        entry = self.creds.for_host(_host(url))
        if entry is None:
            return await fetch(url, **kw)
        fresh = {**kw, "use_cache": False}
        sess = self.sessions.local_session(entry.site)
        max_age = self._max_age(entry)
        if sess is not None and max_age and sess.created_at and \
                self._clock() - sess.created_at > max_age:
            if await self._auto_login(entry, "session_age"):
                kw = fresh
        try:
            res = await fetch(url, **kw)
        except (TargetRefused, RateLimited, Throttled):
            raise  # nothing was read and a sign-in changes nothing
        except SearchioError as exc:
            # A login page is often too thin to count as a page, so a
            # logged-out read commonly ends as "no usable content" or a
            # block, not as a result. One plain request says which it was.
            if not (self._wall_error(exc) or await self._probe_walled(entry, url)):
                raise
            if not await self._auto_login(entry, "login_wall"):
                self._state.put(entry.site, walled_at=self._clock())
                # Say what it is: the caller can act on "signed out", not on
                # "no usable content".
                raise Blocked(
                    f"auth_required_login: {entry.site} is signed out and was not signed in again; "
                    f"sign in with `searchio login run {entry.site}` (tool: site_login), "
                    "then read again") from exc
            return await fetch(url, **fresh)
        if not self.walled(entry, url, res):
            return res
        if getattr(res, "from_cache", False):
            # The cached copy may be older than the session: ask the site.
            res = await fetch(url, **fresh)
            if not self.walled(entry, url, res):
                return res
        if await self._auto_login(entry, "login_wall"):
            res = await fetch(url, **fresh)
        else:
            self._state.put(entry.site, walled_at=self._clock())
        return res

    @staticmethod
    async def _finish_cleanup(coro: Any) -> None:
        """Complete browser shutdown before releasing the site lock, even if
        the enclosing login task was cancelled or timed out."""
        task = asyncio.ensure_future(coro)
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
            except Exception:  # noqa: BLE001
                break
        if not task.cancelled():
            task.exception()  # mark retrieved
        if cancelled:
            raise asyncio.CancelledError

    async def _auto_login(self, entry: LoginEntry, why: str) -> bool:
        """One bounded automatic sign-in. True when the site is signed in
        now (by this call, or by another reader that got there first)."""
        site = entry.site
        entered = self._clock()
        lock = self._locks.setdefault(site, asyncio.Lock())
        waited = lock.locked()
        # Hold the site lock across the state check, last_auto stamp, and the
        # sign-in itself so N concurrent login-wall hits coalesce into 1 attempt
        # instead of sending N consecutive password submissions.
        async with lock:
            self._state.reload()
            row = self._state.get(site)
            if waited and _num(row, "last_ok") >= entered:
                return True
            interval = max(0.0, self._f("login_relogin_interval_s", 900.0))
            last_auto = _num(row, "last_auto")
            if last_auto and self._clock() - last_auto < interval:
                return False
            if row.get("last_reason") not in (None, "", "ok"):
                # The last attempt did not end signed in: a person decides what
                # happens next, a read does not send the password again.
                return False
            self._state.put(site, last_auto=self._clock())
            log.info("login: %s reads as logged out (%s); signing in again", site, why)
            self.creds.refresh()
            fresh_entry = self.creds.for_host(site) or entry
            try:
                res = await self._login_locked(site, fresh_entry, site, force=True, auto=True)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 -- a sign-in never fails a read
                log.debug("login: automatic sign-in failed: %s", type(exc).__name__)
                return False
            return bool(res.get("ok"))


def _host_in(host: str, site: str) -> bool:
    host = host.removeprefix("www.") if host.count(".") >= 2 else host
    return bool(host) and (host == site or host.endswith("." + site))


def install(engine: Any) -> LoginManager:
    """Build the engine's login manager and hang it on the ladder, so reads
    of a listed site sign in again when they come back logged out."""
    mgr = LoginManager(engine.s, engine.ladder.sessions, engine=engine)
    engine.ladder.login_hook = mgr
    return mgr
