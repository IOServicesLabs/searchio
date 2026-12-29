"""Seeded browser sessions: the platform's login jars, attached only on a wall.

The cloud (Swarmio_cloud, ``src/searchio_sessions.rs``) exports signed-in
cookie jars -- Playwright ``storage_state`` files plus a ``swarmio`` metadata
block -- into a directory it shares with searchio, and drains rotated cookies
back out of ``writeback/``. ``docs/SESSIONS.md`` is the binding contract; the
rules that matter for reading this module:

* **Attach on a wall, not by default.** A shared logged-in identity that
  touches every query is how an account gets rate-limited and locked. The
  ladder fetches anonymously first and only reaches for a jar when the site
  actually refuses the anonymous fetch -- and then retries the SAME cheap
  tier before anyone boots a browser.
* **One identity per logged-in site.** The platform captures cookies only,
  never the user agent, so the UA pin is ours to set: freeze one persona UA
  per site on first use and keep every jar-carrying request on it. The
  persona machinery steps aside for those hosts (the same discipline
  ``clearance.py`` pins on challenge cookies).
* **Write rotated cookies back.** A jar that is read but never refreshed
  dies in days; the cloud re-seals whatever lands in ``writeback/``.
* **Never log values.** Filenames, domains, cookie NAMES, and counts only --
  in logs, in errors, in stats.

This store is deliberately separate from ``clearance.py``: a login jar is
not clearance, has a different lifetime, and must never be replayed by logic
that assumes "this cookie proves we passed a challenge"
(``test_every_known_cookie_is_a_challenge_cookie`` is the guard). It is also
deliberately JSON-not-sqlite: the contract's shape is cloud-owned files, and
nothing here needs a query language.

Per-tenant isolation is NOT solved here (contract section 4): these are
platform accounts, so any run -- tenant-scoped or not -- that trips a wall
on that site uses the platform jar. The natural future seam is the
``session=`` tenant id ``/read`` already takes: key the store on
``(tenant, domain)`` and keep the platform jars as the fallback tenant.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from .. import _fastjson as _fjson
from . import persona as persona_mod

log = logging.getLogger(__name__)

#: Cap mirroring the cloud's validation (SESSION_MAX_COOKIES in the drain
#: path): a jar above it would be dropped whole, so don't bother writing it.
_MAX_COOKIES = 200

#: Public suffixes a cookie may never be scoped to (RFC 6265 s5.3 rule 5) --
#: the same table ``Ladder._HopCookies`` validates redirect-hop cookies
#: against (bug 91). sessions.py cannot import ladder (ladder imports
#: sessions), so the table lives in both places; a test pins them equal.
PUBLIC_SUFFIXES: frozenset[str] = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "ltd.uk", "plc.uk",
    "com.au", "net.au", "org.au", "edu.au", "gov.au", "co.nz", "org.nz",
    "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp", "co.kr", "or.kr",
    "com.br", "net.br", "org.br", "com.cn", "net.cn", "org.cn", "com.tw",
    "co.in", "net.in", "org.in", "com.mx", "com.tr", "com.ar", "com.sg",
    "co.za", "com.hk", "com.my", "co.id", "com.ph", "com.vn", "com.eg",
    "github.io", "herokuapp.com", "azurewebsites.net", "cloudfront.net",
    "amazonaws.com", "netlify.app", "vercel.app", "pages.dev", "workers.dev",
})


#: Site login: where sessions made by searchio's own sign-ins live, under the
#: state dir. One Playwright ``storage_state`` file per site plus a
#: ``searchio`` block (site, method, created_at, login_url, user_agent).
LOCAL_DIR = "site-sessions"
_LOCAL_STAT_S = 2.0


@lru_cache(maxsize=1024)
def _is_loopback(host: str) -> bool:
    h = host.lower().strip("[]")
    if h == "localhost" or h.endswith(".localhost"):
        return True
    if not h or (h[0].isalpha() and ":" not in h):
        return False
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _to_playwright(c: dict, *, dotted: bool = False) -> dict:
    """An internal record as a Playwright ``storage_state`` cookie. With
    ``dotted`` a domain cookie keeps its leading dot, so the host-only flag
    survives a round trip through a file."""
    dom = str(c.get("domain") or "")
    rec = {"name": c["name"], "value": c["value"],
           "domain": ("." + dom) if dotted and dom and not c.get("host_only") else dom,
           "path": c.get("path") or "/",
           "secure": bool(c.get("secure")),
           "httpOnly": bool(c.get("http_only"))}
    if c.get("expires") is not None:
        rec["expires"] = c["expires"]
    return rec


def _domain_matches(host: str, domain: str) -> bool:
    """The rule a browser follows: a parent-domain cookie is valid for a
    child; a child-scoped cookie is NOT valid for the parent."""
    return host == domain or host.endswith("." + domain)


def _is_public_suffix(domain: str) -> bool:
    return "." not in domain or domain in PUBLIC_SUFFIXES


@lru_cache(maxsize=2048)
def _norm_domain(domain: str) -> str:
    """Cookie domains compare dot- and www.-stripped (bug 155's rule)."""
    return domain.lstrip(".").removeprefix("www.").lower()


def _expired(rec: dict, now: float) -> bool:
    """Playwright convention: expires is SECONDS, -1/None = session cookie."""
    ex = rec.get("expires")
    return ex is not None and ex >= 0 and ex <= now


def _sendable(rec: dict, host: str, scheme: str, now: float) -> bool:
    """Would a browser attach this record to (host, scheme) right now?"""
    if _expired(rec, now):
        return False
    if rec.get("secure") and scheme != "https":
        return False
    dom = str(rec.get("domain") or "")
    if rec.get("host_only"):
        return host == dom
    return bool(dom) and _domain_matches(host, dom)


def _match_records(cookies: list[dict], want: str) -> list[dict]:
    """Full records a browser would send to ``want`` -- the ``relevant_cookies``
    domain rule (clearance.py) with the RETAINED_COOKIES name filter REMOVED:
    a login jar is whatever the site set, and dropping "unknown" names breaks
    sessions in ways that look like a dead account."""
    out: list[dict] = []
    want = want.removeprefix("www.")
    for c in cookies or []:
        name = str(c.get("name") or "")
        if not name:
            continue
        cdom = _norm_domain(str(c.get("domain") or ""))
        # A cookie with no domain belongs nowhere (relevant_cookies, bug 155).
        if not cdom or not (want == cdom or want.endswith("." + cdom)):
            continue
        out.append(c)
    return out


def _site_records(cookies: list[dict], key: str) -> list[dict]:
    """Every record scoped to the site's tree (the key or anything under it)
    -- the browser read-back's write-back scope. Unlike ``_match_records``
    (the send rule, child-host looking UP at parents), this keeps child-scope
    records too: the site logged in on a subdomain and that cookie belongs
    in the site's jar."""
    out: list[dict] = []
    for c in cookies or []:
        name = str(c.get("name") or "")
        if not name:
            continue
        cdom = _norm_domain(str(c.get("domain") or ""))
        if cdom and (cdom == key or cdom.endswith("." + key)):
            out.append(c)
    return out


def _parse_set_cookie(header: str, setting_host: str) -> dict | None:
    """One Set-Cookie value -> an internal snake_case record, a tombstone
    (``{"delete": True}``) for an expired/Max-Age<=0 deletion, or None for
    garbage (never raises -- a cookie is never worth a fetch).

    Domain validation mirrors ``_HopCookies.set_cookie``: the setter may only
    scope to its own host or a parent, never a public suffix (bug 91).
    """
    try:
        segs = header.split(";")
        name, eq, value = segs[0].partition("=")
        name, value = name.strip(), value.strip()
        if not name or not eq:
            return None
        host = setting_host.lower()
        domain_attr, secure, http_only = "", False, False
        max_age: int | None = None
        expires_at: float | None = None
        path = "/"
        for attr in segs[1:]:
            k, _, v = attr.partition("=")
            kl = k.strip().lower()
            if kl == "domain":
                domain_attr = v.strip().lstrip(".").lower()
            elif kl == "secure":
                secure = True
            elif kl == "httponly":
                http_only = True
            elif kl == "path" and v.strip():
                path = v.strip()
            elif kl == "max-age":
                try:
                    max_age = int(v.strip())
                except ValueError:
                    max_age = None  # s5.2: ignore unparsable attributes
            elif kl == "expires":
                try:
                    dt = parsedate_to_datetime(v.strip())
                    expires_at = dt.timestamp() if dt else None
                except (TypeError, ValueError, OverflowError):
                    expires_at = None  # unparseable -> attribute ignored
        if domain_attr:
            if not _domain_matches(host, domain_attr) or _is_public_suffix(domain_attr):
                return None
            scope, host_only_flag = domain_attr, False
        else:
            scope, host_only_flag = host, True
        if max_age is not None:
            if max_age <= 0:
                return {"name": name, "delete": True, "domain": scope,
                        "host_only": host_only_flag}
            expires: int | None = int(time.time()) + max_age
        elif expires_at is not None:
            if expires_at <= time.time():
                return {"name": name, "delete": True, "domain": scope,
                        "host_only": host_only_flag}
            expires = int(expires_at)
        else:
            expires = None
        return {"name": name, "value": value, "domain": scope, "path": path,
                "expires": expires, "secure": secure, "http_only": http_only,
                "host_only": host_only_flag}
    except Exception:  # noqa: BLE001 -- a cookie is never worth a fetch
        return None


def _normalize_playwright(cookies: list[dict]) -> list[dict]:
    """Playwright ``storage_state`` cookie records (``httpOnly`` camelCase)
    -> the internal snake_case shape. The cloud's exporter speaks Playwright;
    accepting the vault's snake_case spelling too costs one ``or``."""
    out: list[dict] = []
    for c in cookies or []:
        name = str(c.get("name") or "")
        if not name:
            continue
        raw_dom = str(c.get("domain") or "").lower()
        try:
            expires = c.get("expires")
            expires = None if expires in (None, -1) else int(float(expires))
        except (TypeError, ValueError):
            expires = None
        out.append({
            "name": name,
            "value": str(c.get("value") or ""),
            "domain": _norm_domain(raw_dom),
            "path": str(c.get("path") or "/") or "/",
            "expires": expires,
            "secure": bool(c.get("secure")),
            "http_only": bool(c.get("httpOnly") or c.get("http_only")),
            "host_only": bool(raw_dom) and not raw_dom.startswith("."),
        })
    return out


def _atomic_write(path: Path, data: bytes) -> None:
    """tmp file in the same directory + os.replace; chmod 0600 to match the
    directory discipline (contract section 2)."""
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


@dataclass
class SiteSession:
    """One site's planted jar: a parsed cloud session file."""

    key: str                        # registrable-ish key (first cookie domain)
    path: Path                      # source file (mtime watch + notes)
    mtime: float
    platform: str                   # write-back address from the swarmio block
    label: str
    cookies: list[dict]             # internal snake_case records, NO name filter
    planted_names: frozenset[str]   # names present at load (logged-out guard)
    ua: str = ""                    # pinned UA, frozen by the store on first use
    _wb_hash: str = field(default="", repr=False)  # last write-back content hash
    # Site login (searchio.login): a session the user's own sign-in made.
    local: bool = False             # lives in <state_dir>/site-sessions, not the cloud dir
    method: str = ""                # scripted | by_hand | flow | profile
    created_at: float = 0.0         # epoch seconds of the sign-in
    login_url: str = ""
    origins: list[dict] = field(default_factory=list, repr=False)  # localStorage, browser tier only

    @property
    def eager(self) -> bool:
        """Attach from the first request, not only after a wall. The cloud's
        jars are shared platform accounts and wait for a wall; a session the
        user signed in for is theirs, and a members page that answers a
        logged-out visit with a redirect to its login form is not a wall any
        classifier sees."""
        return self.local

    def names(self) -> frozenset[str]:
        return frozenset(str(c.get("name") or "") for c in self.cookies)


class SessionStore:
    """The cloud's session directory, read-mostly and never-raise.

    Absent directory (or unset ``sessions_dir``) means "no sessions" -- a
    silent no-op, never an error (contract section 4, acceptance #1). The
    cloud rewrites a file only when its content changes, so an mtime move is
    a real change: ``for_host`` re-scans the directory cheaply (a few files)
    and re-parses only moved mtimes. A file that disappears means the session
    is gone and must stop being used within one refresh (acceptance #5).

    Errors are counted, logged with filenames only, and never raised into a
    fetch -- same degradation discipline as ``ClearanceStore``.
    """

    def __init__(self, sessions_dir: str, state_dir: Path) -> None:
        self.errors = 0
        self._lock = threading.RLock()
        self._dir = Path(sessions_dir) if sessions_dir else None
        #: Site login: sessions searchio's own sign-ins made. Scanned before
        #: the cloud directory, so a local session owns its site's key.
        self._local = Path(state_dir) / LOCAL_DIR
        self._local_seen = False
        self._local_checked = float("-inf")
        self._sessions: dict[str, SiteSession] = {}   # key -> session
        self._sorted_keys: list[str] = []
        self._empty_dir_mtimes: dict[Path, int] = {}
        self._files: dict[Path, tuple[float, str]] = {}  # path -> (mtime, key)
        self._key_owner: dict[str, Path] = {}  # key -> the file that owns it
        self._pins_path = Path(state_dir) / "session_pins.json"
        try:
            self._pins: dict[str, str] = json.loads(self._pins_path.read_text())
            if not isinstance(self._pins, dict):
                self._pins = {}
        except (OSError, ValueError):
            self._pins = {}

    # ── introspection ────────────────────────────────────────────────────────

    @property
    def enabled(self) -> bool:
        return self._dir is not None or self._has_local()

    def _has_local(self) -> bool:
        """Whether the local (site login) directory exists. Looked at every
        couple of seconds at most: this sits on every fetch's path."""
        now = time.monotonic()
        if now - self._local_checked >= _LOCAL_STAT_S:
            self._local_checked = now
            try:
                self._local_seen = self._local.is_dir()
            except OSError:
                self._local_seen = False
        return self._local_seen

    @property
    def sites(self) -> int:
        return len(self._sessions)

    # ── loading ──────────────────────────────────────────────────────────────

    def for_host(self, dom: str) -> SiteSession | None:
        """The session whose jar covers ``dom``, refreshing the directory
        view first. Cookie scope rules ignore ports (RFC 6265) even though
        the ladder's ``domain_of`` keeps them for pacing identity, so a
        ``host:port`` lookup matches the bare-host jar. Exact key match wins;
        otherwise the first session (in sorted-filename order) whose jar
        domain-matches -- deterministic, so same-jar collisions (x.com vs
        twitter.com) resolve either way."""
        local = self._has_local()
        if self._dir is None and not local:
            return None
        with self._lock:
            self._rescan()
            dom = dom.removeprefix("www.")
            if ":" in dom:  # host:port -> host (IPv6 literals land on exact-key miss)
                dom = dom.rsplit(":", 1)[0]
            hit = self._sessions.get(dom)
            if hit is not None:
                return hit
            for key in self._sorted_keys:
                if _domain_matches(dom, key):
                    return self._sessions[key]
            return None

    def _rescan(self) -> None:
        """Re-read the directory: new/changed files re-parsed (a CHANGED file
        replaces its session even at the same key -- the cloud rotates cookie
        values in place), deleted files dropped. Called under the lock."""
        folders = [f for f in (self._local if self._local_seen else None, self._dir) if f is not None]
        if not self._files and folders:
            # Fast path when no sessions exist: if no watched folder's mtime
            # moved, skip scandir completely (1 stat instead of full glob).
            unchanged = True
            for folder in folders:
                try:
                    mt = folder.stat().st_mtime_ns
                except OSError:
                    unchanged = False
                    break
                if self._empty_dir_mtimes.get(folder) != mt:
                    unchanged = False
                    break
            if unchanged:
                return
        try:
            on_disk: dict[Path, float] = {}
            dir_mtimes: dict[Path, int] = {}
            for folder in folders:
                dir_mtimes[folder] = folder.stat().st_mtime_ns
                entries = []
                with os.scandir(folder) as it:
                    for entry in it:
                        if entry.name.endswith(".json"):
                            entries.append(entry)
                entries.sort(key=lambda e: e.name)
                for entry in entries:
                    try:
                        # os.scandir caches stat from FindFirstFile on Windows
                        # (zero extra stat syscalls per file).
                        on_disk[Path(entry.path)] = entry.stat().st_mtime
                    except OSError:
                        self.errors += 1
        except OSError:
            # Directory vanished (volume unmounted?): everything stops
            # matching until it comes back -- "no sessions", not an error.
            self._sessions.clear()
            self._sorted_keys = []
            self._empty_dir_mtimes.clear()
            self._files.clear()
            self._key_owner.clear()
            return
        changed = False
        for path in list(self._files):
            if path not in on_disk:
                _, key = self._files.pop(path)
                # Note: every rescan creates new Path objects -- compare with ==,
                # identity would never match across scans.
                if self._key_owner.get(key) == path:
                    self._key_owner.pop(key, None)
                    self._sessions.pop(key, None)
                    changed = True
                    log.info("sessions: %s gone; jar dropped", path.name)
                    # A colliding file may still hold this key: force its
                    # re-parse so the key is not lost until its mtime moves.
                    for other, (_, k2) in list(self._files.items()):
                        if k2 == key:
                            self._files.pop(other)
        for path, mtime in on_disk.items():
            prev = self._files.get(path)
            if prev is not None and prev[0] == mtime:
                continue
            sess = self._parse(path, mtime)
            if sess is None:
                if prev is not None:
                    _, old_key = prev
                    self._files.pop(path, None)
                    if self._key_owner.get(old_key) == path:
                        self._key_owner.pop(old_key, None)
                        self._sessions.pop(old_key, None)
                        changed = True
                continue
            self._files[path] = (mtime, sess.key)
            if prev is not None:
                _, old_key = prev
                if old_key != sess.key and self._key_owner.get(old_key) == path:
                    self._key_owner.pop(old_key, None)
                    self._sessions.pop(old_key, None)
                    changed = True
            # First file for a key owns it; a later collision keeps its mtime
            # bookmark so it is not re-parsed every scan, but never displaces.
            owner = self._key_owner.get(sess.key)
            if owner is None or owner == path:
                self._key_owner[sess.key] = path
                self._sessions[sess.key] = sess
                changed = True
        if changed:
            self._sorted_keys = sorted(self._sessions)
        if not self._files:
            self._empty_dir_mtimes = dir_mtimes
        else:
            self._empty_dir_mtimes.clear()

    def _parse(self, path: Path, mtime: float) -> SiteSession | None:
        try:
            doc = json.loads(path.read_text())
            if not isinstance(doc, dict):
                raise ValueError("not an object")
            raw = doc.get("cookies")
            if not isinstance(raw, list):
                raise ValueError("no cookies list")
            cookies = _normalize_playwright(raw)
            if not cookies:
                raise ValueError("empty jar")
        except (OSError, ValueError) as e:
            self.errors += 1
            log.warning("sessions: skipping unreadable %s (%s)", path.name,
                        type(e).__name__)
            return None
        swarmio = doc.get("swarmio") if isinstance(doc.get("swarmio"), dict) else {}
        # Site login: only a file in OUR directory may claim the local block
        # (a cloud file that carried one would otherwise turn itself eager).
        own = doc.get("searchio") if isinstance(doc.get("searchio"), dict) else {}
        local = bool(own) and path.parent == self._local
        key = _norm_domain(str(own.get("site") or "")) if local else ""
        if not key:
            key = next((str(c["domain"]) for c in cookies if c.get("domain")), "")
        if not key:
            key = path.stem
        sess = SiteSession(
            key=key,
            path=path,
            mtime=mtime,
            platform=str(swarmio.get("platform") or ""),
            label=str(swarmio.get("label") or ""),
            cookies=cookies,
            planted_names=frozenset(c["name"] for c in cookies),
        )
        # Carry a frozen pin across restarts; the cloud rewrites its file
        # but never our pin store.
        sess.ua = str(self._pins.get(key) or "")
        if local:
            sess.local = True
            sess.method = str(own.get("method") or "")[:40]
            sess.login_url = str(own.get("login_url") or "")[:2000]
            try:
                sess.created_at = float(own.get("created_at") or 0.0)
            except (TypeError, ValueError):
                sess.created_at = 0.0
            raw_origins = doc.get("origins")
            sess.origins = [o for o in raw_origins if isinstance(o, dict)] if isinstance(
                raw_origins, list) else []
            # The browser that signed in is the identity the cookies belong
            # to: its user agent is the site's pin, not a persona's.
            ua = str(own.get("user_agent") or "")
            if ua:
                sess.ua = ua
        return sess

    # ── attaching ────────────────────────────────────────────────────────────

    def cookie_header(self, sess: SiteSession, host: str, scheme: str) -> str:
        """The Cookie header value a browser would send right now: expired
        dropped, Secure kept off http, domain-matched. Names and values only
        -- this string IS a credential and never gets logged."""
        now = time.time()
        host = host.lower().removeprefix("www.")
        return "; ".join(
            f"{c['name']}={c['value']}"
            for c in sess.cookies
            if _sendable(c, host, scheme, now)
        )

    def attachable(self, sess: SiteSession, url: str) -> bool:
        """A jar attaches only over https (login credentials, like clearance,
        never ride plaintext) and only when it actually has a live cookie
        for this URL."""
        parts = urlsplit(url)
        # Loopback is the one plaintext exception, as in a browser's "secure
        # context" rule: the bytes never leave this machine.
        if parts.scheme != "https" and not _is_loopback(parts.hostname or ""):
            return False
        return bool(self.cookie_header(sess, parts.hostname or "", parts.scheme))

    def pinned_ua(self, sess: SiteSession) -> str:
        """The site's ONE identity UA (contract 3.4). The platform captures
        cookies only, so nothing is inherited: freeze the deterministic
        persona choice for this key on first use, persist it beside our
        state (NEVER in the cloud's file -- they rewrite theirs), and reuse
        it for every jar-carrying request. A jar arriving under a rotating
        fingerprint reads as stolen, which is worse than no jar at all."""
        if sess.ua:
            return sess.ua
        with self._lock:
            if not sess.ua:
                ua = persona_mod.for_domain(sess.key).ua
                sess.ua = ua
                self._pins[sess.key] = ua
                try:
                    _atomic_write(self._pins_path,
                                  json.dumps(self._pins, indent=1).encode())
                except OSError:
                    self.errors += 1
                log.info("sessions: pinned one UA for %s (%s)", sess.key,
                         ua.split(")", 1)[0].split("(")[-1][:40])
            return sess.ua

    # ── rotation and write-back ──────────────────────────────────────────────

    def apply_response(self, sess: SiteSession, set_cookie_headers: list[str],
                       host: str, scheme: str) -> bool:
        """Fold a jar-carrying response's Set-Cookie list into the jar.
        Only names ALREADY in the jar update (contract 3.5 -- a minimal
        parse is not the place to admit new identity cookies); a tombstone
        deletes. Returns True if any jar name was touched."""
        del scheme  # scope decisions ride on the setting host; kept for symmetry
        touched = False
        with self._lock:
            for header in set_cookie_headers or []:
                rec = _parse_set_cookie(header, host)
                if rec is None:
                    continue
                name = rec["name"]
                kept = [c for c in sess.cookies
                        if not (c.get("name") == name
                                and _domain_matches(host, str(c.get("domain") or "")))]
                if rec.get("delete"):
                    if len(kept) != len(sess.cookies):
                        sess.cookies = kept
                        touched = True
                    continue
                if not any(c.get("name") == name for c in sess.cookies):
                    continue  # unknown name: not ours to grow (cheap tiers)
                sess.cookies = kept + [rec]
                touched = True
        if touched:
            log.info("sessions: %s rotated (%d names)", sess.key,
                     len(sess.cookies))
        return touched

    def site_records(self, sess: SiteSession) -> list[dict]:
        with self._lock:
            return [dict(c) for c in sess.cookies]

    def replace_site_records(self, sess: SiteSession, records: list[dict]) -> None:
        """The browser jar is ground truth: after a tier-2 pass the site's
        records are REPLACED wholesale (new names included -- unlike the
        cheap tiers' known-names-only rule)."""
        with self._lock:
            sess.cookies = [dict(c) for c in records]

    def site_cookies_from_state(self, sess: SiteSession, state: dict) -> list[dict]:
        """Site-scoped records out of a ``storage_state_get`` artifact. The
        artifact is the WHOLE session jar -- other sites' cookies must never
        leak into this site's write-back, so the site-tree filter applies
        before anything is compared or written."""
        if not isinstance(state, dict):
            return []
        raw = state.get("cookies")
        if not isinstance(raw, list):
            return []
        now = time.time()
        return [c for c in _site_records(_normalize_playwright(raw), sess.key)
                if not _expired(c, now)]

    def playwright_records(self, sess: SiteSession) -> list[dict]:
        """The site's LIVE records as Playwright ``storage_state`` cookie
        dicts (``httpOnly`` camelCase; ``expires`` omitted for session
        cookies) -- the shape ``storage_state_set`` takes verbatim. Expired
        records are pre-filtered: ``add_cookies`` warns per file on those,
        and a dead cookie is no way to open a pass."""
        now = time.time()
        out: list[dict] = []
        with self._lock:
            for c in sess.cookies:
                if _expired(c, now):
                    continue
                rec = {"name": c["name"], "value": c["value"],
                       "domain": c["domain"], "path": c.get("path") or "/",
                       "secure": bool(c.get("secure")),
                       "httpOnly": bool(c.get("http_only"))}
                if c.get("expires") is not None:
                    rec["expires"] = c["expires"]
                out.append(rec)
        return out

    def request_writeback(self, sess: SiteSession) -> bool:
        """Write the WHOLE current jar for the site to
        ``<dir>/writeback/<uuid>.json`` in the platform's snake_case shape.
        The cloud drains and deletes each file on a timer whether or not it
        could use it, so: atomic tmp+rename (a half-written file is simply
        lost), guards before writing, and never an exception into the fetch.

        Guards, in order: no platform address (missing swarmio block) -> the
        refreshed jar cannot find its vault row, skip; NONE of the planted
        names survived (the site logged the session out) -> an empty or
        stripped jar would overwrite a good one, skip; everything expired ->
        skip; over the cloud's per-jar cap -> skip; content unchanged since
        the last write-back -> skip."""
        with self._lock:
            if sess.local:
                # A session searchio's own sign-in made has no vault row: the
                # rotation goes back into its own file.
                return self._persist_local(sess)
            if not sess.platform:
                return False
            names = sess.names()
            if not (sess.planted_names & names):
                log.info("sessions: %s looks logged out; not writing back",
                         sess.key)
                return False
            now = time.time()
            live = [c for c in sess.cookies if not _expired(c, now)]
            if not live or len(live) > _MAX_COOKIES:
                return False
            payload = {
                "platform": sess.platform,
                "label": sess.label,
                "cookies": [
                    {
                        "name": c["name"],
                        "value": c["value"],
                        "domain": c["domain"],
                        "path": c.get("path") or "/",
                        **({"expires": c["expires"]} if c.get("expires") is not None else {}),
                        "secure": bool(c.get("secure")),
                        "http_only": bool(c.get("http_only")),
                    }
                    for c in live
                ],
            }
            blob = json.dumps(payload, separators=(",", ":"), sort_keys=True)
            digest = hashlib.sha256(blob.encode()).hexdigest()
            if digest == sess._wb_hash:
                return False
            out_dir = self._dir / "writeback"
            try:
                # The cloud creates the directory with the volume, but a fresh
                # mount (or a cloud that only drains) may not have it yet --
                # creating it is ours, same as the tmp+rename discipline.
                out_dir.mkdir(parents=True, exist_ok=True)
                _atomic_write(out_dir / f"{uuid.uuid4().hex}.json", blob.encode())
            except OSError:
                # Windows: os.replace fails if the cloud's drain holds the
                # destination open -- the tmp is cleaned up and the next
                # rotation retries. Never propagates into the fetch.
                self.errors += 1
                return False
            sess._wb_hash = digest
            log.info("sessions: write-back queued for %s (%d cookies)",
                     sess.key, len(live))
            return True

    # ── site login: sessions searchio's own sign-ins made ────────────────────

    def _local_path(self, site: str) -> Path:
        return self._local / f"{_norm_domain(site)}.json"

    def _local_doc(self, sess: SiteSession, cookies: list[dict]) -> bytes:
        doc = {
            "cookies": [_to_playwright(c, dotted=True) for c in cookies],
            "origins": list(sess.origins),
            "searchio": {"site": sess.key, "method": sess.method,
                         "created_at": sess.created_at, "login_url": sess.login_url,
                         "user_agent": sess.ua},
        }
        return json.dumps(doc, separators=(",", ":")).encode()

    def save_login(self, site: str, state: dict, *, method: str, login_url: str = "",
                   user_agent: str = "", created_at: float | None = None) -> SiteSession | None:
        """Keep a signed-in browser's ``storage_state`` as the site's session.

        Only the site's own cookies (and its origins' localStorage) are kept:
        the artifact is the whole browser jar, and another site's cookies have
        no business in this site's file. Returns the stored session, or None
        when the state holds no live cookie for the site or the write failed.
        Never raises, and never logs a value."""
        key = _norm_domain(site)
        if not key or not isinstance(state, dict):
            return None
        now = time.time()
        raw = state.get("cookies")
        cookies = [c for c in _site_records(_normalize_playwright(raw if isinstance(raw, list) else []), key)
                   if not _expired(c, now)][:_MAX_COOKIES]
        if not cookies:
            return None
        origins = []
        for o in (state.get("origins") if isinstance(state.get("origins"), list) else []):
            if not isinstance(o, dict):
                continue
            try:
                host = _norm_domain(urlsplit(str(o.get("origin") or "")).hostname or "")
            except ValueError:
                continue
            if host and (host == key or host.endswith("." + key)):
                origins.append(o)
        path = self._local_path(key)
        sess = SiteSession(
            key=key, path=path, mtime=0.0, platform="", label="", cookies=cookies,
            planted_names=frozenset(c["name"] for c in cookies),
            ua=str(user_agent or ""), local=True, method=str(method or "")[:40],
            created_at=now if created_at is None else float(created_at),
            login_url=str(login_url or "")[:2000], origins=origins)
        with self._lock:
            try:
                self._local.mkdir(parents=True, exist_ok=True)
                try:
                    os.chmod(self._local, 0o700)
                except OSError:
                    pass
                _atomic_write(path, self._local_doc(sess, cookies))
                sess.mtime = path.stat().st_mtime
            except OSError:
                self.errors += 1
                log.warning("sessions: could not save the sign-in for %s", key)
                return None
            self._local_seen, self._local_checked = True, time.monotonic()
            if sess.ua:
                # The signing-in browser's user agent is the pin from now on.
                self._pins[key] = sess.ua
                try:
                    _atomic_write(self._pins_path, json.dumps(self._pins, indent=1).encode())
                except OSError:
                    self.errors += 1
            # Installed directly and as the key's owner: a cloud file for the
            # same site no longer answers for it.
            self._files[path] = (sess.mtime, key)
            self._key_owner[key] = path
            self._sessions[key] = sess
            self._sorted_keys = sorted(self._sessions)
            self._empty_dir_mtimes.clear()
        log.info("sessions: saved a %s sign-in for %s (%d cookies)", sess.method, key, len(cookies))
        return sess

    def local_session(self, site: str) -> SiteSession | None:
        """The session a sign-in made for exactly this site, if one is kept."""
        key = _norm_domain(site)
        if not self._has_local():
            return None
        with self._lock:
            self._rescan()
            sess = self._sessions.get(key)
            return sess if sess is not None and sess.local else None

    def local_sites(self) -> list[str]:
        """Every site a sign-in session is kept for."""
        if not self._has_local():
            return []
        with self._lock:
            self._rescan()
            return sorted(k for k, s in self._sessions.items() if s.local)

    def drop_login(self, site: str) -> bool:
        """Forget the site's signed-in session (its file and its pin)."""
        key = _norm_domain(site)
        path = self._local_path(key)
        with self._lock:
            had = False
            try:
                path.unlink()
                had = True
            except FileNotFoundError:
                pass
            except OSError:
                self.errors += 1
            sess = self._sessions.get(key)
            if sess is not None and sess.local:
                self._sessions.pop(key, None)
                self._key_owner.pop(key, None)
                self._sorted_keys = sorted(self._sessions)
                self._empty_dir_mtimes.clear()
                had = True
            for p in [p for p in self._files if p == path]:
                self._files.pop(p, None)
            # A cloud file for the same site may answer again: force its re-parse.
            for other, (_, k2) in list(self._files.items()):
                if k2 == key:
                    self._files.pop(other)
            if self._pins.pop(key, None) is not None:
                try:
                    _atomic_write(self._pins_path, json.dumps(self._pins, indent=1).encode())
                except OSError:
                    self.errors += 1
            return had

    def playwright_origins(self, sess: SiteSession) -> list[dict]:
        """The session's per-origin localStorage, for the browser tier."""
        with self._lock:
            return [dict(o) for o in sess.origins]

    def _persist_local(self, sess: SiteSession) -> bool:
        """Write a local session's rotated cookies back into its own file.
        Same guards as the cloud write-back: a jar the site logged out, an
        all-expired jar and an unchanged jar are not written. Called under
        the lock."""
        if not (sess.planted_names & sess.names()):
            log.info("sessions: %s looks logged out; not saving the rotation", sess.key)
            return False
        now = time.time()
        live = [c for c in sess.cookies if not _expired(c, now)]
        if not live or len(live) > _MAX_COOKIES:
            return False
        blob = self._local_doc(sess, live)
        digest = hashlib.sha256(blob).hexdigest()
        if digest == sess._wb_hash:
            return False
        try:
            _atomic_write(sess.path, blob)
            sess.mtime = sess.path.stat().st_mtime
        except OSError:
            self.errors += 1
            return False
        sess._wb_hash = digest
        # The mtime bookmark moves with the write, so the next scan does not
        # re-parse what this process just wrote.
        for p in list(self._files):
            if p == sess.path:
                self._files[p] = (sess.mtime, sess.key)
        return True

    def close(self) -> None:
        """Flush the pin store; pins are written eagerly too, so this is a
        belt-and-braces no-op on a healthy run."""
        with self._lock:
            try:
                _atomic_write(self._pins_path,
                              json.dumps(self._pins, indent=1).encode())
            except OSError:
                self.errors += 1
