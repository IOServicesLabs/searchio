"""Warm sessions: a pool of independent browser identities, leased on a wall.

Tier 2 has one challenge browser on one persistent profile. To an anti-bot
vendor that is one visitor. When DataDome, PerimeterX, Akamai or Cloudflare
decides it does not like that visitor there is nobody else to send, and the
fetch ends as Blocked however readily the same page would have opened for
somebody else.

This module keeps "somebody else" in stock. A session is a Chromium profile
directory of its own, with a pinned viewport and optionally an egress of its
own, that has already browsed ordinary sites the way a person does
(``warmer.py``), so it carries its own visitor ids, consent state and history.
The ladder leases one when the shared identity is refused, reads the page on
it, and hands it back with what the SITE said.

The rules that shape the code:

* **A fetch never waits for a warm.** A warm is minutes of real browsing.
  ``acquire`` hands out what is ready or answers None and counts a miss; the
  background maintainer reads misses as demand and grows the pool for the
  next caller.
* **A wall is a fact about (session, host).** A session one host refused is
  kept away from that host for a while and still serves every other host. A
  session a host let through is preferred for that host: its profile now
  holds that site's clearance. Three refusals in a row rest the whole session
  (quarantine), then it earns its way back through a warm.
* **One profile, one browser.** Chromium locks its profile directory, and a
  sidecar that cannot open the profile would quietly run on an empty one --
  cookie-less, exactly the visitor the pool exists to avoid. So sessions
  launch with ``SWARM_BROWSER_LOCK_STRICT=1``, the browser is started before
  a lease is handed out, and a launch that reports the fallback is refused.
* **Flush before the kill.** ``SidecarClient.close()`` is a process-tree kill
  and Chromium killed that way loses the cookies it had not written yet. A
  browser this pool closes is first closed gracefully (``close_fn``).
* **More than one process may share the directory** (a server and a CLI).
  Every state change is one conditional UPDATE (``WHERE id=? AND state=?``)
  whose rowcount says who won, a lease or warm records its owner (pid plus a
  per-pool tag), and a row whose owner died is reclaimed. A session whose
  browser runs in one process is not offered to another: the profile lock is
  held there.
* **Never raise into a fetch.** A store failure is counted (``errors``,
  ``last_error``), logged once, and the pool answers "nothing available" --
  the same degradation discipline as ``ClearanceStore``.
* **The address is the limit.** Every warm is real traffic from one egress,
  and the sites a warm visits count visitors too. Background warms are paced
  per egress (a budget per hour and per day, a gap between two warms), the
  pace slows when recent warms came back mostly walled, and the sites that
  walled recent warms are left out of the next plan. All of it is read from
  the store (``warms``, ``warm_sites``), so a restart does not reset it.
* **A visit ahead of need never costs a session.** A refusal on a prime is a
  wall for that (session, host) and nothing more: no block streak, no burn,
  no evidence that the host is hard.
* **Never a secret.** A session's cookies live in its browser profile and
  nowhere else; the operator's own browser cookies are never imported into
  one. Logs and ``status()`` carry session ids, hosts and counts -- never a
  cookie value, never a proxy URL (those can carry passwords).
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import os
import random
import re
import secrets
import shutil
import socket
import sqlite3
import sys
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import sidecar as sidecar_mod
from ._sqlite import connect_locked

log = logging.getLogger(__name__)

STATES: tuple[str, ...] = ("new", "warming", "ready", "leased", "quarantined", "retired")
#: States that count toward the pool's size: a session that is, or is about
#: to be, leasable. A quarantined one is resting and a retired one is gone.
USABLE: tuple[str, ...] = ("new", "warming", "ready", "leased")

#: Common desktop sizes. One is drawn per session and pinned for its life, so
#: the identity reports the same window on every launch.
VIEWPORTS: tuple[tuple[int, int], ...] = (
    (1366, 768), (1440, 900), (1536, 864), (1600, 900), (1920, 1080), (1280, 720),
)

#: A lease is one page read and a warm is minutes. A row held longer than
#: this was leaked (a cancelled task, or a dead owner whose pid was reused by
#: an unrelated process) and is reclaimed even though its pid looks alive.
LEASE_STALE_S = 1800.0
WARM_STALE_S = 7200.0

#: Three strikes: failed warms of a session that never warmed, launches its
#: own profile refused, quarantines.
MAX_WARM_FAILS = 3
MAX_LAUNCH_REFUSALS = 3
MAX_QUARANTINES = 3
#: Sessions one acquire() will try to open before it gives up.
MAX_CANDIDATES = 3

#: One cold launch inside acquire(), and all of them together: the caller's
#: fetch budget is running while a browser starts.
_OPEN_TIMEOUT_S = 45.0
_ACQUIRE_BUDGET_S = 60.0
#: On top of sidecar_boot_timeout_s for a launch nobody is waiting on.
_BROWSER_BOOT_S = 90.0
_BOOT_VERB_TIMEOUT_S = 75.0
_PROBE_TIMEOUT_S = 10.0
#: The graceful browser close, and the shorter one for a browser that just
#: failed a fetch and may not answer at all.
_FLUSH_TIMEOUT_S = 40.0
_DEAD_FLUSH_TIMEOUT_S = 5.0
#: A session whose own profile refused a launch rests this long.
_REFUSED_REST_S = 300.0
#: The sidecar spaces two navigations to one host 8-12 s apart inside its
#: goto verb. A session that passed a host less than this ago is offered
#: for that host after every other candidate.
_HOST_REST_S = 12.0
#: A quarantined session whose re-warm failed is tried again after this.
_REQUALIFY_RETRY_S = 900.0
#: Back-off after a launch the MACHINE failed (no interpreter, no browser,
#: boot timeout) and after a failed warm: doubling, capped.
_LAUNCH_BACKOFF_S = (15.0, 900.0)
_WARM_BACKOFF_S = (60.0, 3600.0)
#: Belt on a warm with no budget of its own.
_WARM_HARD_CAP_S = 3600.0
_FIRST_TICK_S = 1.0
_PRIME_TICK_S = 20.0
#: A host that turned this many identities away inside the wall TTL, and let
#: none through, refuses the address or every visitor: one more identity
#: would draw the same answer, and its wall says nothing about the session.
HARD_HOST_SESSIONS = 3
#: A session a host refused is burned when another session reads that host
#: within this long: the site judged the identity, not the address.
_BURN_PROOF_S = 900.0
#: Gap between the browser launches of one batch of background warms.
_WARM_STAGGER_S = 2.0
_BUSY_TICK_S = 5.0
_RMTREE_TRIES = 5
_RETIRED_KEEP_S = 7 * 86400.0

#: Warm quality: the share of sites that walled, over the last few finished
#: warms of one egress. Fewer warms or fewer sites than this is no evidence.
_QUALITY_WARMS = 6
_QUALITY_WINDOW_S = 6 * 3600.0
_QUALITY_MIN_WARMS = 2
_QUALITY_MIN_SITES = 6
#: At this wall share the warm sites are refusing the address outright.
_WALL_HEAVY = 0.6
#: The gap between two warms is multiplied by this when the level is "slow"
#: and "refused"; with no gap configured the base is one minute.
_SLOW_GAP_X = 3.0
_REFUSED_GAP_X = 12.0
_QUALITY_BASE_GAP_S = 60.0
#: A warm site's wall score: +1 per wall, quartered by a load, halved every
#: half-life. A site at or over the line is left out of the next plans.
_SITE_HALF_LIFE_S = 6 * 3600.0
_SITE_AVOID = 0.5
_SITE_AVOID_MAX = 24
#: A proxy whose launches or warms failed this many times in a row gets no
#: new session for a while, then one more chance.
EGRESS_MAX_FAILS = 3
_EGRESS_REST_S = 6 * 3600.0
PROXY_SCHEMES: tuple[str, ...] = ("http", "https", "socks4", "socks5", "socks5h")
#: A learned host that refused this many primes in a row is not primed again
#: until a wall TTL has passed.
PRIME_MAX_REFUSED = 2
#: The daily log keeps this many days; the warm log this many seconds.
HISTORY_KEEP_D = 90
_WARM_LOG_KEEP_S = 8 * 86400.0

#: What the daily log counts. ``sessions_peak`` is a gauge (the most usable
#: sessions seen that day); every other metric is a count of events.
HISTORY_METRICS: tuple[str, ...] = (
    "created", "warm_ok", "warm_failed", "warm_launch_failed",
    "sites_loaded", "sites_walled", "sites_failed",
    "leases", "passes", "blocks", "errors", "misses", "hard_skips",
    "burn_streak", "burn_proof",
    "retire_burn", "retire_age", "retire_uses", "retire_quarantines", "retire_profile",
    "retire_warm_fails", "retire_replaced", "retire_request",
    "prime_pass", "prime_block", "prime_other",
    "sessions_peak",
)

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_ERROR_ACCESS_DENIED = 5

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id             TEXT PRIMARY KEY,
    profile_dir    TEXT NOT NULL,
    state          TEXT NOT NULL DEFAULT 'new',
    created        REAL NOT NULL DEFAULT 0,
    warmed_at      REAL NOT NULL DEFAULT 0,
    warm_count     INTEGER NOT NULL DEFAULT 0,
    last_used      REAL NOT NULL DEFAULT 0,
    ready_at       REAL NOT NULL DEFAULT 0,
    uses           INTEGER NOT NULL DEFAULT 0,
    passes         INTEGER NOT NULL DEFAULT 0,
    blocks         INTEGER NOT NULL DEFAULT 0,
    total_blocks   INTEGER NOT NULL DEFAULT 0,
    quarantines    INTEGER NOT NULL DEFAULT 0,
    errors         INTEGER NOT NULL DEFAULT 0,
    cookies        INTEGER NOT NULL DEFAULT 0,
    cookie_domains INTEGER NOT NULL DEFAULT 0,
    sites_ok       INTEGER NOT NULL DEFAULT 0,
    viewport_w     INTEGER NOT NULL DEFAULT 0,
    viewport_h     INTEGER NOT NULL DEFAULT 0,
    proxy          TEXT NOT NULL DEFAULT '',
    seed           INTEGER NOT NULL DEFAULT 0,
    curriculum     INTEGER NOT NULL DEFAULT 0,
    note           TEXT NOT NULL DEFAULT '',
    owner          TEXT NOT NULL DEFAULT '',
    hot_owner      TEXT NOT NULL DEFAULT '',
    state_since    REAL NOT NULL DEFAULT 0,
    warm_fails     INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS hosts (
    session_id TEXT NOT NULL,
    host       TEXT NOT NULL,
    last_wall  REAL NOT NULL DEFAULT 0,
    last_pass  REAL NOT NULL DEFAULT 0,
    walls      INTEGER NOT NULL DEFAULT 0,
    passes     INTEGER NOT NULL DEFAULT 0,
    vendor     TEXT NOT NULL DEFAULT '',
    wall_spec  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (session_id, host)
);
CREATE TABLE IF NOT EXISTS daily (
    day    TEXT NOT NULL,
    metric TEXT NOT NULL,
    n      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, metric)
);
CREATE TABLE IF NOT EXISTS warms (
    at         REAL NOT NULL DEFAULT 0,
    session_id TEXT NOT NULL DEFAULT '',
    egress     TEXT NOT NULL DEFAULT '',
    kind       TEXT NOT NULL DEFAULT '',
    ok         INTEGER,
    loaded     INTEGER NOT NULL DEFAULT 0,
    walled     INTEGER NOT NULL DEFAULT 0,
    failed     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS warms_egress_at ON warms (egress, at);
CREATE TABLE IF NOT EXISTS warm_sites (
    egress TEXT NOT NULL,
    site   TEXT NOT NULL,
    score  REAL NOT NULL DEFAULT 0,
    at     REAL NOT NULL DEFAULT 0,
    walls  INTEGER NOT NULL DEFAULT 0,
    loads  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (egress, site)
);
CREATE TABLE IF NOT EXISTS egress (
    label          TEXT PRIMARY KEY,
    fails          INTEGER NOT NULL DEFAULT 0,
    total_fails    INTEGER NOT NULL DEFAULT 0,
    last_fail      REAL NOT NULL DEFAULT 0,
    disabled_until REAL NOT NULL DEFAULT 0,
    note           TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS primes (
    host       TEXT PRIMARY KEY,
    last       REAL NOT NULL DEFAULT 0,
    refused    INTEGER NOT NULL DEFAULT 0,
    rest_until REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS needs (
    host    TEXT PRIMARY KEY,
    origin  TEXT NOT NULL DEFAULT '',
    replay  INTEGER NOT NULL DEFAULT 0,
    first   REAL NOT NULL DEFAULT 0,
    last    REAL NOT NULL DEFAULT 0,
    hits    INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS counters (
    name TEXT PRIMARY KEY,
    n    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_hosts_host ON hosts(host);
CREATE INDEX IF NOT EXISTS idx_sessions_state_ready ON sessions(state, ready_at);
CREATE INDEX IF NOT EXISTS idx_needs_last ON needs(last);
"""

_CRED_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)[^/\s@]+@")
#: How the sidecar words a profile another browser holds (its strict-lock
#: error, and Chromium's own messages when the fallback is not forbidden).
_LOCKED_RE = re.compile(
    r"(?i)\bis locked\b|lock_strict|profile (?:is|appears to be) (?:already )?in use")
_LOCKED_REASON = "profile locked: another browser holds it, or its launch hung"


def _scrub(text: Any) -> str:
    """Drop ``user:pass@`` from anything URL-shaped: an error line or a
    sidecar's stderr tail can quote the proxy it was started with."""
    return _CRED_RE.sub(r"\1***@", str(text))


def _as_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _as_float(v: Any, default: float = 0.0) -> float:
    try:
        out = float(v)
    except (TypeError, ValueError):
        return default
    return out if out == out else default  # NaN is not a value


def _count(v: Any) -> int:
    """A report field that is a number in one warmer and a list in another."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return max(0, int(v))
    try:
        return len(v)
    except TypeError:
        return 0


def _norm_mode(mode: Any) -> str:
    m = str(mode or "").strip().lower()
    return m if m in ("quick", "full") else ""


def valid_proxy(entry: Any) -> bool:
    """Whether ``entry`` is a proxy URL a browser can be started with:
    ``http``, ``https``, ``socks4``, ``socks5`` or ``socks5h``, with a host
    and (when given) a numeric port."""
    raw = str(entry or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        return False
    try:
        parts = urlsplit(raw)
        _ = parts.port  # a port that is not a number raises here
    except ValueError:
        return False
    return parts.scheme.lower() in PROXY_SCHEMES and bool(parts.hostname)


_EGRESS_LABEL_RE = re.compile(r"^px-[0-9a-f]{8}$")


def egress_label(proxy: Any) -> str:
    """The name an egress goes by in ``status()``, the log and the store:
    ``direct`` for no proxy of its own, else ``px-`` and eight hex digits of
    a hash. Stable for one proxy URL; never the URL, never a credential.
    Idempotent when passed an already-hashed ``px-xxxxxxxx`` label."""
    raw = str(proxy or "").strip()
    if not raw or raw == "direct":
        return "direct"
    if _EGRESS_LABEL_RE.match(raw):
        return raw
    return "px-" + hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()[:8]


def _utc_day(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(max(0.0, float(ts))))


def _rate(num: float, den: float) -> float | None:
    return round(num / den, 3) if den > 0 else None


def _retire_metric(reason: str) -> str:
    """The daily metric a retirement is filed under, from its reason."""
    r = str(reason or "").lower()
    if r.startswith("burned"):
        return "retire_burn"
    if r == "too old":
        return "retire_age"
    if r == "used up":
        return "retire_uses"
    if r.endswith("quarantines"):
        return "retire_quarantines"
    if r == "profile cannot be opened":
        return "retire_profile"
    if r.endswith("failed warms"):
        return "retire_warm_fails"
    if r == "replaced while quarantined":
        return "retire_replaced"
    return "retire_request"


def _history_row(head: dict, got: dict, *, session_days: int) -> dict:
    """One row of ``history()``: the metrics, then the derived rates. A rate
    with nothing under it is None, not zero."""
    row: dict[str, Any] = dict(head)
    for m in HISTORY_METRICS:
        row[m] = _as_int(got.get(m, 0))
    burns = row["burn_streak"] + row["burn_proof"]
    row["burns"] = burns
    row["retired"] = sum(row[m] for m in HISTORY_METRICS if m.startswith("retire_"))
    row["session_days"] = session_days
    row["burn_per_lease"] = _rate(burns, row["leases"])
    row["burn_per_session_day"] = _rate(burns, session_days)
    row["rescue_pass_rate"] = _rate(row["passes"], row["passes"] + row["blocks"])
    row["warm_success_rate"] = _rate(row["warm_ok"], row["warm_ok"] + row["warm_failed"])
    row["warm_wall_share"] = _rate(row["sites_walled"], row["sites_loaded"] + row["sites_walled"])
    return row


def norm_host(host: Any) -> str:
    """The key a host's outcomes are filed under: lowercased, ``www.``
    stripped. A URL is reduced to its host."""
    h = str(host or "").strip().lower()
    if "://" in h:
        h = urlsplit(h).netloc.rsplit("@", 1)[-1]
    h = h.rstrip(".")
    return h[4:] if h.startswith("www.") else h


_K32: Any = None


def _win_kernel32():
    global _K32
    if _K32 is not None:
        return _K32
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    k32.CloseHandle.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _K32 = (ctypes, wintypes, k32)
    return _K32


def _pid_alive_windows(pid: int) -> bool:
    ctypes, wintypes, k32 = _win_kernel32()
    handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # Access denied means it exists and is somebody else's.
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == _STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def pid_alive(pid: Any) -> bool:
    """Whether a process with this pid exists right now.

    On Windows ``os.kill(pid, 0)`` is not a probe: signal 0 is not special
    there and the call TERMINATES the process. So Windows asks the kernel
    (OpenProcess + GetExitCodeProcess) and only POSIX uses the signal-0
    idiom. When the answer cannot be had the process counts as alive: a live
    owner's lease must never be reclaimed on a guess.
    """
    pid = _as_int(pid, 0)
    if pid <= 0 or pid > 0xFFFFFFFF:
        return False
    if sys.platform == "win32":
        try:
            return _pid_alive_windows(pid)
        except Exception:  # noqa: BLE001 -- cannot tell
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def proc_start(pid: Any) -> str:
    """When the process with this pid started, as an opaque mark, or "" when
    it cannot be read. Two processes that had the same pid at different times
    have different marks: a container that restarts gives its server the same
    pid again, and the pid alone would then read a dead owner as alive."""
    pid = _as_int(pid, 0)
    if pid <= 0:
        return ""
    try:
        if sys.platform == "win32":
            ctypes, wintypes, k32 = _win_kernel32()
            handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return ""
            try:
                times = [wintypes.FILETIME() for _ in range(4)]
                if not k32.GetProcessTimes(handle, *[ctypes.byref(t) for t in times]):
                    return ""
                return str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
            finally:
                k32.CloseHandle(handle)
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as fh:
            # Field 22 (start time), counted after the command name's ")".
            return fh.read().rpartition(")")[2].split()[19]
    except Exception:  # noqa: BLE001 -- no /proc, no access: unknown
        return ""


def clear_stale_singleton(profile_dir: Any) -> bool:
    """Remove a dead Chromium's lock from a profile directory (POSIX).

    Chromium marks a profile in use with ``SingletonLock``, a symlink to
    ``<hostname>-<pid>``. A browser that was killed leaves it behind, and a
    container that restarts has a new hostname: Chromium then reads the
    profile as open on another computer and refuses it for good. The caller
    already knows no browser of this pool runs on the profile, so a lock
    from another host, or from a process that is gone, is removed. A lock
    whose process is alive on this host is left alone. Never raises.
    """
    if os.name != "posix":
        return False  # Windows holds the profile with a file handle that dies with the process
    try:
        root = Path(profile_dir)
        lock = root / "SingletonLock"
        if not lock.is_symlink():
            return False
        host, _, pid = os.readlink(lock).rpartition("-")
        if host == socket.gethostname() and pid_alive(_as_int(pid, 0)):
            return False
        for name in ("SingletonLock", "SingletonCookie", "SingletonSocket"):
            try:
                (root / name).unlink()
            except OSError:
                pass
        log.info("warm pool: cleared a stale browser lock in %s", root.name)
        return True
    except OSError:
        return False


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class WarmSession:
    """One row of the pool. The proxy stays out of the repr: it can carry a
    password."""

    id: str
    profile_dir: Path
    state: str = "new"
    created: float = 0.0
    warmed_at: float = 0.0
    warm_count: int = 0
    last_used: float = 0.0
    ready_at: float = 0.0  # not leasable before this (cooldown, quarantine)
    uses: int = 0
    passes: int = 0
    blocks: int = 0  # consecutive
    total_blocks: int = 0
    quarantines: int = 0
    errors: int = 0
    cookies: int = 0
    cookie_domains: int = 0
    sites_ok: int = 0
    viewport_w: int = 0
    viewport_h: int = 0
    proxy: str = field(default="", repr=False)
    seed: int = 0
    curriculum: int = 0
    note: str = ""
    # Bookkeeping the store keeps beside the public row.
    owner: str = field(default="", repr=False)  # "pid:tag" holding a lease or warm
    hot_owner: str = field(default="", repr=False)  # "pid:tag" running its browser
    state_since: float = field(default=0.0, repr=False)
    warm_fails: int = field(default=0, repr=False)  # consecutive


_COLUMNS: tuple[str, ...] = tuple(f.name for f in fields(WarmSession))
_COLS = ", ".join(_COLUMNS)
_S_COLS = ", ".join("s." + c for c in _COLUMNS)
_FLOATS = frozenset({"created", "warmed_at", "last_used", "ready_at", "state_since"})
_TEXTS = frozenset({"id", "state", "proxy", "note", "owner", "hot_owner"})


def _session_from_row(row: Any) -> WarmSession | None:
    """A row as a session, coerced: a hand-edited or damaged row must not
    become a TypeError in a fetch. A row without an id is no session."""
    try:
        raw = dict(zip(_COLUMNS, row))
    except TypeError:
        return None
    if not raw.get("id"):
        return None
    kw: dict[str, Any] = {}
    for name, v in raw.items():
        if name == "profile_dir":
            kw[name] = Path(str(v or ""))
        elif name in _TEXTS:
            kw[name] = str(v or "")
        elif name in _FLOATS:
            kw[name] = _as_float(v)
        else:
            kw[name] = _as_int(v)
    return WarmSession(**kw)


@dataclass
class WarmLease:
    session_id: str
    client: Any = field(repr=False)  # a live sidecar client bound to the session's profile
    host: str = ""
    acquired: float = 0.0
    hot: bool = False  # the browser was already running when leased


@dataclass
class WarmSkipped:
    """What ``warm_session`` returns when no warm ran: the same reading
    surface as the warmer's report (``ok``, ``error``, ``to_dict()``)."""

    ok: bool = False
    error: str = ""
    session_id: str = ""
    skipped: bool = True

    def to_dict(self) -> dict:
        return {"ok": False, "error": self.error, "session_id": self.session_id, "skipped": True}


@dataclass
class _Live:
    """A browser this pool is running for a session."""

    client: Any
    last_used: float
    leased: bool = False


class _Refused(Exception):
    """A launch that may not be used. ``profile`` says the session's own
    profile is the cause; otherwise it is the machine."""

    def __init__(self, reason: str, *, profile: bool = False) -> None:
        super().__init__(reason)
        self.profile = profile


class _PoolSidecar(sidecar_mod.SidecarClient):
    """A SidecarClient whose close() reaps its process off the event loop.

    The parent's close() runs taskkill, a CIM process snapshot and netstat
    synchronously -- seconds on Windows. The ladder closes its one browser at
    shutdown, where that costs nothing. The pool closes browsers all day
    (keepalive expiry, every warm) inside a server that is answering other
    requests, so the same work goes to a thread.
    """

    @property
    def resolved_python(self) -> str:
        return self._resolved_python

    async def close(self) -> None:
        await sidecar_mod.SidecarClient.close(self)


def session_env(session: WarmSession, *, visible: bool = False, tabs: int = 4,
                environ: Any = None) -> dict[str, str]:
    """The environment that binds a sidecar to one session's identity. An
    empty value removes the variable (``SidecarClient(env=...)``). ``tabs``
    is how many tabs a warm drives at once; ``environ`` (the parent's
    environment) is read only to leave an operator's own verb cap alone."""
    env = {
        "SWARM_BROWSER_IDENTITY": "1",
        "SWARM_BROWSER_PROFILE_FRESH": "0",
        # One persistent Chromium profile per session.
        "SWARM_BROWSER_IDENTITY_DIR": str(session.profile_dir),
        # A session's ids are its own: never the operator's browser cookies.
        "SWARM_BROWSER_IMPORT_COOKIES": "0",
        "SWARM_BROWSER_IMPORT_STATE_FILE": "",
        # A locked profile fails loudly instead of running cookie-less.
        "SWARM_BROWSER_LOCK_STRICT": "1",
        # Pinned, so the identity is the same window on every launch.
        "SWARM_BROWSER_VIEWPORT_W": str(session.viewport_w),
        "SWARM_BROWSER_VIEWPORT_H": str(session.viewport_h),
        # Headed and parked off-screen: headless is fingerprinted.
        "SWARM_BROWSER_WINDOW_MODE": "headful" if visible else "offscreen",
        "SWARM_BROWSER_HEADLESS": "",
        # On a wall the sidecar would otherwise relaunch the whole browser
        # (every other tab dies mid-warm), then the profile in another browser.
        "SWARM_BROWSER_HEADFUL_FALLBACK": "0",
        # Auto-clear runs on the existing page/context; a leased session never
        # tears down sibling tabs to retry a challenge under another profile.
        "SWARM_BROWSER_FETCH_RELAUNCH": "0",
    }
    parent = os.environ if environ is None else environ
    if not str(parent.get("SWARM_SIDECAR_MAX_CONCURRENCY") or "").strip():
        # Verbs in flight are capped by this; a low cap queues a short call
        # behind the other tabs' navigations.
        env["SWARM_SIDECAR_MAX_CONCURRENCY"] = str(max(8, _as_int(tabs, 4) + 2))
    return env


class _Store:
    """The pool's sqlite file. Never-raise: a failure goes to ``on_error``
    and reads as "nothing there" (``read``) or "did not happen" (``write``)."""

    def __init__(self, path: Path, on_error: Any) -> None:
        self.path = path
        self._on_error = on_error
        self._db: Any = None

    @property
    def ok(self) -> bool:
        return self._db is not None

    def open(self) -> bool:
        if self._db is not None:
            return True
        db = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = connect_locked(str(self.path))  # serialized across threads
            db.executescript(_SCHEMA)
            # A store made before a column existed gets it added.
            have = {str(r[1]) for r in db.execute("PRAGMA table_info(hosts)").fetchall()}
            if "wall_spec" not in have:
                try:
                    db.execute("ALTER TABLE hosts ADD COLUMN wall_spec INTEGER NOT NULL DEFAULT 0")
                except sqlite3.OperationalError:
                    # Another process on the directory added it a moment ago.
                    have = {str(r[1]) for r in db.execute("PRAGMA table_info(hosts)").fetchall()}
                    if "wall_spec" not in have:
                        raise
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("PRAGMA journal_mode=WAL")
            # WAL keeps the file consistent without a sync per commit, and a
            # lease is written on the fetch path.
            db.execute("PRAGMA synchronous=NORMAL")
            db.commit()
        except (sqlite3.Error, OSError) as exc:
            if db is not None:
                try:
                    db.close()
                except sqlite3.Error:
                    pass
            self._on_error(exc, "the warm pool is unavailable for this process")
            return False
        try:
            os.chmod(self.path, 0o600)  # rows can hold a proxy URL
        except OSError:
            pass
        self._db = db
        return True

    def read(self, sql: str, params: tuple = (), what: str = "read") -> list:
        if self._db is None:
            return []
        try:
            return self._db.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            self._on_error(exc, what)
            return []

    def write(self, sql: str, params: tuple = (), what: str = "write") -> int:
        """Run one statement and commit. Returns its rowcount, -1 on failure."""
        if self._db is None:
            return -1
        try:
            cur = self._db.execute(sql, params)
            self._db.commit()
            return int(cur.rowcount)
        except sqlite3.Error as exc:
            self._on_error(exc, what)
            try:
                self._db.rollback()
            except sqlite3.Error:
                pass
            return -1

    def close(self) -> None:
        db, self._db = self._db, None
        if db is not None:
            try:
                db.close()
            except sqlite3.Error:
                pass


class WarmPool:
    """Pre-warmed browser identities the ladder can lease; see the module
    docstring for the rules. Every public method is never-raise."""

    def __init__(
        self,
        settings: Any,
        *,
        launcher: Any = None,
        warm_fn: Any = None,
        close_fn: Any = None,
        clock: Any = time.time,
        sleep: Any = asyncio.sleep,
    ) -> None:
        self.s = settings
        self._launcher = launcher or self._default_launcher
        self._warm_fn = warm_fn
        self._warm_takes_mode = warm_fn is not None and _accepts(warm_fn, "mode")
        self._warm_takes_avoid = warm_fn is not None and _accepts(warm_fn, "avoid")
        self._close_fn = close_fn or self._default_close
        self._clock = clock
        self._sleep = sleep
        #: sqlite failures and failed launches are counted, never raised.
        self.errors = 0
        self.last_error = ""
        #: "" or why this pool cannot launch browsers at all.
        self.unavailable_reason = ""

        base = str(getattr(settings, "warm_pool_dir", "") or "").strip()
        if base:
            self.dir = Path(base).expanduser()
        else:
            self.dir = Path(getattr(settings, "state_dir", None) or Path.home() / ".searchio") / "warm-pool"
        self._profiles = self.dir / "profiles"
        self._store = _Store(self.dir / "pool.sqlite3", self._fail)

        #: Owner mark on a lease or warm: the pid says whether the owner is
        #: alive, the tag tells two pools in one process apart.
        self._pid = os.getpid()
        # The host name and the process start time tell this process from
        # an earlier one with the same pid (a restarted container).
        self._me = (f"{self._pid}:{secrets.token_hex(4)}:"
                    f"{socket.gethostname().replace(':', '_')}:{proc_start(self._pid)}")
        self._clients: dict[str, _Live] = {}  # browsers running for a session
        self._busy: dict[str, Any] = {}  # browsers starting up or warming
        self._closing: set[str] = set()  # sessions whose browser is closing
        self._leases: dict[str, WarmLease] = {}
        self._refusals: dict[str, int] = {}  # consecutive refused launches
        self._task: asyncio.Task | None = None
        self._closed = False
        self._warm_lock = asyncio.Lock()  # one batch of background warms at a time
        self._wake = asyncio.Event()  # a burned session: the maintainer runs now
        #: Set by the ladder: ``async (client, url) -> "pass" | "block" |
        #: "neutral"``. Reads a learned host's front page on a session ahead
        #: of need (see ``_step_prime``).
        self.prime_fn: Any = None
        self._needs_cache: dict[str, bool] = {}  # host -> opens on the pool
        self._needs_read = -1e18
        self._burn_pending: set[str] = set()  # burned while on a fetch or in a warm
        self._burn_metric: dict[str, str] = {}  # how each pending burn is filed
        self._maint_lock = asyncio.Lock()
        self._target = self._size()
        self._misses_seen = 0
        self._local = {"misses": 0, "leases": 0, "passes": 0, "blocks": 0, "created": 0,
                       "burned": 0}
        self._launch_streak = 0
        self._launch_after = 0.0
        self._launch_sem = asyncio.Semaphore(
            max(1, int(getattr(settings, "warm_pool_max_cold_launches", 2) or 2))
        )
        self._last_fail_warn = 0.0
        self._suppressed_fails = 0
        self._warm_streak = 0
        self._warm_after = 0.0
        self._python = ""  # interpreter the first sidecar resolved
        self._bad_proxies_logged = False
        self._pruned_day = ""  # the UTC day the logs were last pruned on
        self._rng = random.Random()
        self._sys = random.SystemRandom()

        if not self.enabled:
            return  # an off pool opens no store and touches no disk
        if launcher is None:
            script = str(getattr(settings, "sidecar_script", "") or "")
            found = Path(script).is_file() if script else sidecar_mod.default_script_path() is not None
            if not found:
                self.unavailable_reason = (
                    "browser_sidecar.py not found: the warm pool needs the patchright "
                    "sidecar (set SEARCHIO_SIDECAR_SCRIPT)"
                )
        if self._store.open():
            self._misses_seen = self._counter("misses")

    # -- settings ------------------------------------------------------------

    def _i(self, name: str, default: int) -> int:
        return _as_int(getattr(self.s, name, default), default)

    def _f(self, name: str, default: float) -> float:
        return _as_float(getattr(self.s, name, default), default)

    def _size(self) -> int:
        return max(0, self._i("warm_pool_size", 0))

    def _cap(self) -> int:
        return max(self._size(), self._i("warm_pool_max", 0))

    @property
    def enabled(self) -> bool:
        return self._size() > 0

    def _why_not(self) -> str:
        """"" when the pool can work, else the reason it cannot."""
        if self._closed:
            return "the warm pool is closed"
        if not self.enabled:
            return "the warm pool is off (warm_pool_size is 0)"
        if self.unavailable_reason:
            return self.unavailable_reason
        if not self._store.ok:
            return "the warm pool store is unavailable"
        return ""

    def _retires_burned(self) -> bool:
        """warm_pool_burned: ``retire`` deletes a burned session and the
        maintainer warms a new one; ``rest`` quarantines it instead."""
        mode = str(getattr(self.s, "warm_pool_burned", "rest") or "rest").strip().lower()
        return mode == "retire"

    def _fail(self, exc: BaseException, what: str) -> None:
        self.errors += 1
        self.last_error = _scrub(f"{type(exc).__name__}: {exc}")[:200]
        now = time.monotonic()
        if self.errors == 1 or (now - self._last_fail_warn) >= 60.0:
            sup = self._suppressed_fails
            self._last_fail_warn = now
            self._suppressed_fails = 0
            if sup:
                log.warning("warm pool: %s (%s; %d earlier errors suppressed)",
                            self.last_error, what, sup)
            else:
                log.warning("warm pool: %s (%s)", self.last_error, what)
        else:
            self._suppressed_fails += 1
            log.debug("warm pool: %s (%s)", self.last_error, what)

    # -- store reads ---------------------------------------------------------

    def _hydrate(self, s: WarmSession | None) -> WarmSession | None:
        """Resolve an on-disk egress label (``px-xxxxxxxx``) back to the
        configured proxy URL in memory so plaintext credentials never touch
        ``pool.sqlite3``."""
        if s is not None and s.proxy and _EGRESS_LABEL_RE.match(s.proxy):
            proxies, _ = self._proxy_config()
            by_label = {egress_label(p): p for p in proxies}
            resolved = by_label.get(s.proxy)
            if resolved:
                s.proxy = resolved
        return s

    def _sessions(self, states: tuple[str, ...] = ()) -> list[WarmSession]:
        sql = f"SELECT {_COLS} FROM sessions"
        if states:
            sql += " WHERE state IN (" + ",".join("?" * len(states)) + ")"
        rows = self._store.read(sql + " ORDER BY created, id", tuple(states), "session read")
        out: list[WarmSession] = []
        for row in rows:
            s = _session_from_row(row)
            if s is not None:
                self._hydrate(s)
                out.append(s)
        return out

    def _get(self, sid: str) -> WarmSession | None:
        rows = self._store.read(f"SELECT {_COLS} FROM sessions WHERE id = ?", (sid,), "session read")
        return self._hydrate(_session_from_row(rows[0])) if rows else None

    def _usable(self) -> int:
        rows = self._store.read(
            "SELECT COUNT(*) FROM sessions WHERE state IN ('new','warming','ready','leased')",
            (), "count")
        return _as_int(rows[0][0]) if rows else 0

    def _counter(self, name: str) -> int:
        rows = self._store.read("SELECT n FROM counters WHERE name = ?", (name,), "counter read")
        return _as_int(rows[0][0]) if rows else 0

    def _bump(self, name: str, *, daily: bool = True) -> None:
        """Count an event: in the lifetime counters, and (``daily``) in the
        daily log under the same name."""
        self._local[name] = self._local.get(name, 0) + 1
        self._store.write(
            "INSERT INTO counters (name, n) VALUES (?, 1) "
            "ON CONFLICT(name) DO UPDATE SET n = n + 1", (name,), "counter")
        if daily:
            self._day(name)

    def _day(self, metric: str, n: int = 1) -> None:
        """Add ``n`` to a metric of today's (UTC) row of the daily log."""
        if n <= 0:
            return
        self._store.write(
            "INSERT INTO daily (day, metric, n) VALUES (?, ?, ?) "
            "ON CONFLICT(day, metric) DO UPDATE SET n = n + excluded.n",
            (_utc_day(self._clock()), metric, int(n)), "daily log")

    def _day_peak(self, metric: str, n: int) -> None:
        """A gauge of the daily log: the highest value seen today."""
        if n <= 0:
            return
        self._store.write(
            "INSERT INTO daily (day, metric, n) VALUES (?, ?, ?) "
            "ON CONFLICT(day, metric) DO UPDATE SET n = MAX(n, excluded.n)",
            (_utc_day(self._clock()), metric, int(n)), "daily log")

    def _owner_alive(self, owner: str) -> bool:
        if not owner:
            return False
        if owner == self._me:
            return True
        parts = str(owner).split(":")
        pid = _as_int(parts[0], 0)
        if len(parts) >= 4:
            if parts[2] != socket.gethostname().replace(":", "_"):
                return False  # another container's process: one pool per state directory
            if not pid_alive(pid):
                return False
            now = proc_start(pid)
            return not (parts[3] and now and parts[3] != now)  # same pid, a later process
        return pid_alive(pid)

    def _mine_or_free(self, s: WarmSession) -> bool:
        """Whether this pool may start a browser on the session's profile:
        nobody runs one, this pool does, or the process that did is gone."""
        return not s.hot_owner or s.hot_owner == self._me or not self._owner_alive(s.hot_owner)

    # -- clients -------------------------------------------------------------

    def _default_launcher(self, session: WarmSession) -> Any:
        s = self.s
        return _PoolSidecar(
            script=str(getattr(s, "sidecar_script", "") or ""),
            port=_free_port(),
            token=str(getattr(s, "sidecar_token", "") or "") or secrets.token_urlsafe(24),
            python=str(getattr(s, "sidecar_python", "") or "") or self._python,
            proxy=session.proxy or str(getattr(s, "browser_proxy", "") or "")
            or str(getattr(s, "proxy", "") or ""),
            autostart=True,
            adopt_existing=False,
            boot_timeout_s=self._f("sidecar_boot_timeout_s", 120.0),
            request_timeout_s=self._f("tier2_timeout_s", 90.0),
            env=session_env(session, visible=bool(getattr(s, "warm_pool_visible", False)),
                            tabs=max(1, self._i("warm_pool_tabs", 4))),
        )

    async def _default_close(self, client: Any) -> None:
        from . import warmer  # lazy: only a pool that closes a browser needs it

        await warmer.graceful_close(client, timeout_s=_FLUSH_TIMEOUT_S - 10.0)

    async def _default_warm(self, client: Any, session: WarmSession, mode: str,
                            avoid: list[str] | None = None) -> Any:
        from . import warmer  # lazy: only a pool that warms needs it

        sites = [str(x) for x in (getattr(self.s, "warm_pool_sites", None) or []) if str(x).strip()]
        more: dict[str, Any] = {"avoid": list(avoid)} if avoid else {}
        plan = warmer.build_plan(
            session.seed, mode=mode, sites=sites or None,
            tabs=max(1, self._i("warm_pool_tabs", 4)), **more)
        kw: dict[str, Any] = {"budget_s": max(0.0, self._f("warm_pool_warm_budget_s", 0.0))}
        steps = getattr(plan, "steps", None)
        if isinstance(steps, (list, tuple)) and len(steps) == 1:
            kw["min_ok"] = 1  # one configured site cannot meet the default of two
        return await warmer.run_warm(client, plan, **kw)

    async def _call_warm(self, client: Any, session: WarmSession, mode: str) -> Any:
        # The sites that walled recent warms from this session's egress are
        # left out of its plan: the next session reads other sites.
        avoid = self._avoid_sites(egress_label(session.proxy), self._clock())
        if self._warm_fn is None:
            out = self._default_warm(client, session, mode, avoid)
        else:
            kw: dict[str, Any] = {}
            if self._warm_takes_mode:
                kw["mode"] = mode
            if self._warm_takes_avoid:
                kw["avoid"] = avoid
            out = self._warm_fn(client, session, **kw)
        if not inspect.isawaitable(out):
            return out
        budget = self._f("warm_pool_warm_budget_s", 0.0)
        cap = budget + 120.0 if budget > 0 else _WARM_HARD_CAP_S
        return await asyncio.wait_for(out, timeout=cap)

    async def _close_client(self, client: Any, *, flush: bool = True,
                            grace_s: float = _FLUSH_TIMEOUT_S) -> None:
        """Graceful browser close (so Chromium writes its cookies), then the
        process kill. Never raises; the kill runs even when the flush is
        cancelled."""
        if client is None:
            return
        try:
            # A sidecar that already died must not be started again by the
            # flush call: SidecarClient.call() boots one when none answers.
            client.autostart = False
        except Exception:  # noqa: BLE001 -- a client without the knob
            pass
        try:
            if flush:
                try:
                    out = self._close_fn(client)
                    if inspect.isawaitable(out):
                        await asyncio.wait_for(out, timeout=grace_s)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 -- the kill still runs
                    self._fail(exc, "graceful browser close")
        finally:
            try:
                out = client.close()
                if inspect.isawaitable(out):
                    await out
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._fail(exc, "browser close")

    async def _shut(self, sid: str, client: Any, *, flush: bool = True,
                    grace_s: float = _FLUSH_TIMEOUT_S) -> None:
        """Close this pool's browser for a session and give the profile back.
        The session is not offered (here or in another process) until the
        browser is really gone: Chromium releases its profile lock late."""
        live = self._clients.get(sid)
        if live is not None and live.client is client:
            del self._clients[sid]
        self._closing.add(sid)
        closed_ok = False
        try:
            await self._close_client(client, flush=flush, grace_s=grace_s)
            closed_ok = True
        finally:
            self._closing.discard(sid)
            if closed_ok:
                self._store.write(
                    "UPDATE sessions SET hot_owner = '' WHERE id = ? AND hot_owner = ?",
                    (sid, self._me), "hot mark")

    def _register(self, sid: str, client: Any, *, leased: bool) -> _Live:
        live = _Live(client, self._clock(), leased)
        self._clients[sid] = live
        self._store.write(
            "UPDATE sessions SET hot_owner = ? WHERE id = ?", (self._me, sid), "hot mark")
        return live

    async def _boot(self, client: Any, s: WarmSession) -> None:
        """Start the sidecar AND its browser, then prove the browser is on
        the session's profile. The health verb alone does not launch
        Chromium, so its lock flag would always read false; the first tab
        does. With SWARM_BROWSER_LOCK_STRICT=1 a locked profile comes back
        as that verb's error (after the sidecar's own retries, about 30 s)."""
        await client.ensure()
        boot = await client.call("new_tab", {"tab_id": "default"}, timeout=_BOOT_VERB_TIMEOUT_S)
        if isinstance(boot, dict) and boot.get("ok") is False:
            raw = str(boot.get("error") or "the browser did not start")
            if _LOCKED_RE.search(raw):  # judged on the whole text: the path in it is long
                raise _Refused(_LOCKED_REASON, profile=True)
            raw = raw.replace(str(s.profile_dir), "<profile>")
            raise _Refused("browser launch failed: " + _scrub(raw)[:160])
        health = await client.call("health", {}, timeout=_PROBE_TIMEOUT_S)
        if not isinstance(health, dict) or health.get("ok") is False:
            raise _Refused("sidecar health check failed")
        if health.get("profile_locked_fallback"):
            raise _Refused(_LOCKED_REASON, profile=True)

    async def _open(self, s: WarmSession, *, budget_s: float) -> Any:
        """Launch a browser on the session's profile. A launch that fails is
        closed here (nothing to flush) and the failure re-raised."""
        async with self._launch_sem:
            clear_stale_singleton(s.profile_dir)
            client = self._launcher(s)
            if inspect.isawaitable(client):
                client = await client
            self._busy[s.id] = client
            try:
                await asyncio.wait_for(self._boot(client, s), timeout=max(1.0, budget_s))
            except BaseException:
                try:
                    await self._close_client(client, flush=False)
                finally:
                    self._busy.pop(s.id, None)
                raise
            self._busy.pop(s.id, None)
            self._launch_streak = 0
            self._launch_after = 0.0
            self._refusals.pop(s.id, None)
            if not self._python:
                self._python = str(getattr(client, "resolved_python", "") or "")
            return client

    def _launch_failed(self, s: WarmSession, exc: BaseException) -> tuple[str, bool]:
        """Count a failed launch. Returns (reason, the profile is at fault).
        The machine failing backs the whole pool off; a profile failing rests
        that one session (the caller writes its row)."""
        if isinstance(exc, asyncio.TimeoutError):
            reason = "browser launch timed out"
        else:
            reason = _scrub(str(exc) or type(exc).__name__)[:160]
        if isinstance(exc, _Refused) and exc.profile:
            n = self._refusals[s.id] = self._refusals.get(s.id, 0) + 1
            log.warning("warm pool: session %s refused at launch (%d in a row)", s.id, n)
            return reason, True
        self._launch_streak += 1
        base, top = _LAUNCH_BACKOFF_S
        self._launch_after = self._clock() + min(top, base * 2 ** (self._launch_streak - 1))
        self._fail(exc, "browser launch")
        return reason, False

    async def _probe(self, client: Any) -> str:
        """"ok", "locked" or "dead" for a browser this pool already runs."""
        try:
            health = await asyncio.wait_for(
                client.call("health", {}, timeout=_PROBE_TIMEOUT_S), _PROBE_TIMEOUT_S + 2.0)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 -- not answering is the finding
            return "dead"
        if not isinstance(health, dict) or health.get("ok") is False:
            return "dead"
        return "locked" if health.get("profile_locked_fallback") else "ok"

    def _launch_budget(self) -> float:
        return max(30.0, self._f("sidecar_boot_timeout_s", 120.0)) + _BROWSER_BOOT_S

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        """Start the background maintainer. Idempotent; a no-op when the pool
        is off, cannot launch browsers, or ``warm_pool_auto`` is false. Only
        this starts it -- a lease never does: a one-shot process must not
        begin a warm that dies with it a second later."""
        try:
            if self._closed or not self.enabled or self.unavailable_reason:
                return
            if not bool(getattr(self.s, "warm_pool_auto", True)):
                return
            if self._task is not None and not self._task.done():
                return
            self._task = asyncio.get_running_loop().create_task(
                self._run(), name="warmpool-maintainer")
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "maintainer start")

    async def _run(self) -> None:
        interval = max(1.0, self._f("warm_pool_interval_s", 60.0))
        delay = min(_FIRST_TICK_S, interval)
        while not self._closed:
            await self._nap(delay)
            await asyncio.sleep(0)  # an injected sleep that never yields must not starve the loop
            if self._closed:
                break
            did = await self.maintain_once()
            interval = max(1.0, self._f("warm_pool_interval_s", 60.0))
            delay = interval * self._rng.uniform(0.8, 1.2)
            if did.get("warm_ok"):
                delay = min(delay, _BUSY_TICK_S)  # there may be more to stock
            elif did.get("primed"):
                delay = min(delay, _PRIME_TICK_S)  # the next session, the next host

    async def _nap(self, delay: float) -> None:
        """Sleep until the next pass, or until a burned session asks for its
        replacement now."""
        if self._wake.is_set():
            self._wake.clear()
            return
        sleeper = asyncio.ensure_future(self._sleep(delay))
        waker = asyncio.ensure_future(self._wake.wait())
        try:
            await asyncio.wait({sleeper, waker}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (sleeper, waker):
                if not t.done():
                    t.cancel()
            await asyncio.gather(sleeper, waker, return_exceptions=True)
        self._wake.clear()
        if not sleeper.cancelled():
            sleeper.result()  # an injected sleep's own error still surfaces

    async def close(self) -> None:
        """Stop the maintainer, flush and close every browser, and hand this
        pool's leases back. Idempotent; never raises."""
        if self._closed:
            return
        self._closed = True
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001
                self._fail(exc, "maintainer stop")
        jobs = [self._shut(sid, live.client) for sid, live in list(self._clients.items())]
        jobs += [self._close_client(c, flush=False) for c in list(self._busy.values())]
        self._busy.clear()
        if jobs:
            for r in await asyncio.gather(*jobs, return_exceptions=True):
                if isinstance(r, Exception):
                    self._fail(r, "pool close")
        self._clients.clear()
        self._leases.clear()
        now = self._clock()
        self._store.write(
            "UPDATE sessions SET state = 'ready', owner = '', state_since = ? "
            "WHERE state = 'leased' AND owner = ?", (now, self._me), "close")
        self._store.write(
            "UPDATE sessions SET state = CASE WHEN warm_count > 0 THEN 'ready' ELSE 'new' END, "
            "owner = '', state_since = ? WHERE state = 'warming' AND owner = ?",
            (now, self._me), "close")
        self._store.write(
            "UPDATE sessions SET hot_owner = '' WHERE hot_owner = ?", (self._me,), "close")
        self._store.close()

    # -- lease ---------------------------------------------------------------

    async def acquire(self, host: str) -> WarmLease | None:
        """Lease a ready session for ``host``, or None. Never raises, never
        waits for a warm, never starts the maintainer. A session whose
        browser is not running costs one Chromium launch here."""
        try:
            return await self._acquire(norm_host(host))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "acquire")
            return None

    def _host_walls(self, host: str, now: float, *, skip: str = "",
                    egress: str = "") -> tuple[list[str], bool]:
        """(sessions ``host`` refused inside the wall TTL and has not let
        through since, whether any session read it in that time). When
        ``egress`` is provided, restricts evidence to sessions on that egress
        label so a burned proxy never poisons healthy egresses."""
        since = now - self._f("warm_pool_wall_ttl_s", 21600.0)
        walled: list[str] = []
        passed = False
        for sid, last_pass, last_wall, spec, s_proxy in self._store.read(
                "SELECT h.session_id, h.last_pass, h.last_wall, h.wall_spec, s.proxy FROM hosts h "
                "JOIN sessions s ON s.id = h.session_id "
                "WHERE h.host = ? AND s.state <> 'retired'", (host,), "host read"):
            if egress and egress_label(s_proxy) != egress:
                continue
            last_pass, last_wall = _as_float(last_pass), _as_float(last_wall)
            if last_pass > since:
                passed = True
            if (last_wall > since and last_wall > last_pass and str(sid) != skip
                    and not _as_int(spec)):
                walled.append(str(sid))
        return walled, passed

    def refuses(self, host: str, *, egress: str = "") -> bool:
        """Whether ``host`` turns every identity of this pool (or the given
        ``egress``) away: it refused ``HARD_HOST_SESSIONS`` of them recently
        and passed none. When multiple proxies are configured, returns True
        only when every active egress is refused (so one blocked proxy never
        disables healthy egresses). Never raises."""
        try:
            if self._why_not():
                return False
            h = norm_host(host)
            now = self._clock()
            if egress:
                walled, passed = self._host_walls(h, now, egress=egress)
                return not passed and len(walled) >= HARD_HOST_SESSIONS
            proxies, _ = self._proxy_config()
            if len(proxies) > 1:
                down = {lbl for lbl, (_f, _t, until, _n) in self._egress_state().items() if until > now}
                active = [egress_label(p) for p in proxies if egress_label(p) not in down]
                if active:
                    for lbl in active:
                        walled, passed = self._host_walls(h, now, egress=lbl)
                        if passed or len(walled) < HARD_HOST_SESSIONS:
                            return False
                    return True
            walled, passed = self._host_walls(h, now)
            return not passed and len(walled) >= HARD_HOST_SESSIONS
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "host read")
            return False

    # -- learned hosts -------------------------------------------------------

    def _need_since(self, now: float) -> float:
        return now - max(0.0, self._f("warm_pool_need_ttl_d", 14.0)) * 86400.0

    def note_need(self, host: str, *, origin: str = "", replay: bool = False) -> None:
        """Remember that ``host`` was only readable on a warm session.
        ``replay``: the cheap tiers can replay the clearance that pass
        earned, so the host need not open on the pool. Never raises."""
        try:
            host = norm_host(host)
            if not host or self._why_not():
                return
            now = self._clock()
            if replay:
                # The clearance was replayable last time too, and here the
                # host is again, rescued, inside the replay window: the cheap
                # tiers could not use it (it is tied to the browser). A new
                # process does not remember that window; the list does.
                window = max(0.0, self._f("warm_pool_first_ttl_s", 1800.0))
                rows = self._store.read("SELECT last FROM needs WHERE host = ?", (host,), "need read")
                if rows and now - _as_float(rows[0][0]) < window:
                    replay = False
            self._store.write(
                "INSERT INTO needs (host, origin, replay, first, last, hits) VALUES (?, ?, ?, ?, ?, 1) "
                "ON CONFLICT(host) DO UPDATE SET last = excluded.last, hits = hits + 1, "
                "replay = excluded.replay, "
                "origin = CASE WHEN excluded.origin <> '' THEN excluded.origin ELSE origin END",
                (host, str(origin or "")[:200], 1 if replay else 0, now, now), "need")
            self._needs_cache[host] = not replay
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "need")

    def need_cheap(self, host: str) -> None:
        """A cheap tier read ``host`` after all: it stays on the list (the
        sessions still visit it ahead of need) and stops opening on the pool."""
        try:
            host = norm_host(host)
            if self._needs_cache.get(host):
                self._store.write("UPDATE needs SET replay = 1 WHERE host = ?", (host,), "need")
                self._needs_cache[host] = False
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "need")

    def needs(self, host: str) -> bool:
        """Whether a read of ``host`` should open on a warm session: one was
        the only thing that got it through, on this machine, recently. Read
        from the store at most every 30 s (another process learns too)."""
        try:
            if self._why_not():
                return False
            now = self._clock()
            if abs(now - self._needs_read) > 30.0:
                self._needs_read = now
                self._needs_cache = {
                    str(h): not _as_int(r) for h, r in self._store.read(
                        "SELECT host, replay FROM needs WHERE last > ?",
                        (self._need_since(now),), "need read")}
            return bool(self._needs_cache.get(norm_host(host)))
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "need read")
            return False

    def needed_hosts(self, limit: int = 0) -> list[dict]:
        """The learned hosts, most used first. Never raises."""
        try:
            now = self._clock()
            rows = self._store.read(
                "SELECT n.host, n.origin, n.replay, n.hits, n.last, "
                "(SELECT COUNT(*) FROM hosts h JOIN sessions s ON s.id = h.session_id "
                " WHERE h.host = n.host AND h.last_pass > h.last_wall AND s.state <> 'retired') "
                "FROM needs n WHERE n.last > ? ORDER BY n.hits DESC, n.last DESC",
                (self._need_since(now),), "need read")
            out = [{"host": str(h), "origin": str(o or ""), "opens_on_pool": not _as_int(r),
                    "hits": _as_int(n), "age_h": round(max(0.0, now - _as_float(last)) / 3600.0, 1),
                    "sessions_through": _as_int(k)} for h, o, r, n, last, k in rows]
            return out[:limit] if limit > 0 else out
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "need read")
            return []

    async def _step_prime(self, did: dict) -> None:
        """(7) One learned host, one session, per pass: a ready session that
        has never been to a host on the list reads that host's front page
        now. The first real read of the host then finds a session the host
        has already let in, instead of meeting the wall and paying the
        refused climb.

        The visit is speculative, so it is released as one: a refusal keeps
        that session away from the host for the wall TTL and costs nothing
        else. It is also capped, so the visits cannot grind a site: one per
        host per ``warm_pool_prime_gap_s``, and a host that refused
        ``PRIME_MAX_REFUSED`` visits in a row is left alone for a wall TTL."""
        top = max(0, self._i("warm_pool_prime", 0))
        if top <= 0 or self.prime_fn is None or self._closed:
            return
        now = self._clock()
        ready = [s for s in self._sessions(("ready",))
                 if s.ready_at <= now and s.id not in self._closing and s.id not in self._busy
                 and self._mine_or_free(s)]
        if not ready:
            return
        gap = max(0.0, self._f("warm_pool_prime_gap_s", 0.0))
        visits = {str(h): (_as_float(last), _as_float(rest)) for h, last, rest in self._store.read(
            "SELECT host, last, rest_until FROM primes", (), "prime read")}
        for need in self.needed_hosts(top):
            host = need["host"]
            last, rest_until = visits.get(host, (0.0, 0.0))
            if rest_until > now or (gap > 0 and last > 0 and now - last < gap):
                continue
            if self.refuses(host):
                continue
            seen = {str(sid) for (sid,) in self._store.read(
                "SELECT session_id FROM hosts WHERE host = ? AND (last_pass > 0 OR last_wall > ?)",
                (host, now - self._f("warm_pool_wall_ttl_s", 21600.0)), "prime read")}
            fresh = [s for s in ready if s.id not in seen]
            if not fresh:
                continue
            s = min(fresh, key=lambda x: (x.last_used, x.id))
            lease = await self._acquire(host, only=s.id)
            if lease is None:
                continue
            outcome = "neutral"
            try:
                url = need["origin"] or f"https://{host}/"
                got = await asyncio.wait_for(self.prime_fn(lease.client, url), timeout=120.0)
                outcome = got if got in ("pass", "block", "error") else "neutral"
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 -- a prime never fails the pass
                self._fail(exc, "prime")
            finally:
                await asyncio.shield(self.release(lease, outcome, speculative=True))
            self._note_prime(host, outcome, now)
            did["primed"] = f"{s.id} {host} {outcome}"
            self._bump("primes", daily=False)
            log.info("warm pool: %s visited %s ahead of need (%s)", s.id, host, outcome)
            return

    def _note_prime(self, host: str, outcome: str, now: float) -> None:
        """Record a visit ahead of need against its host: when it was, and
        how many in a row the host refused. At ``PRIME_MAX_REFUSED`` the
        host rests for a wall TTL; a visit that got through clears the run."""
        self._day({"pass": "prime_pass", "block": "prime_block"}.get(outcome, "prime_other"))
        if outcome == "block":
            rest = now + max(0.0, self._f("warm_pool_wall_ttl_s", 21600.0))
            self._store.write(
                "INSERT INTO primes (host, last, refused, rest_until) VALUES (?, ?, 1, ?) "
                "ON CONFLICT(host) DO UPDATE SET last = excluded.last, refused = refused + 1, "
                "rest_until = CASE WHEN refused + 1 >= ? THEN ? ELSE rest_until END",
                (host, now, rest if PRIME_MAX_REFUSED <= 1 else 0.0, PRIME_MAX_REFUSED, rest),
                "prime record")
            return
        clear = ", refused = 0, rest_until = 0" if outcome == "pass" else ""
        self._store.write(
            "INSERT INTO primes (host, last) VALUES (?, ?) "
            "ON CONFLICT(host) DO UPDATE SET last = excluded.last" + clear,
            (host, now), "prime record")

    def _candidates(self, host: str, now: float) -> list[WarmSession]:
        """Leasable sessions for ``host``, best first: one that passed this
        host before (most recent pass first: its profile holds that site's
        clearance), then the least recently used, then a session that read
        this host within the last few seconds. The last rule spreads a run
        of reads of one host over the pool, each identity at a person's
        pace, instead of queueing them all on one browser."""
        rows = self._store.read(
            f"SELECT {_S_COLS}, COALESCE(h.last_pass, 0), COALESCE(h.last_wall, 0) "
            "FROM sessions s LEFT JOIN hosts h ON h.session_id = s.id AND h.host = ? "
            "WHERE s.state = 'ready' AND s.ready_at <= ?", (host, now), "candidate read")
        wall_ttl = self._f("warm_pool_wall_ttl_s", 21600.0)
        ranked: list[tuple[tuple, WarmSession]] = []
        for row in rows:
            s = _session_from_row(row[: len(_COLUMNS)])
            if s is None or s.id in self._closing or s.id in self._busy:
                continue
            # Candidate rows come straight from SQLite, where an egress is the
            # credential-free px-xxxxxxxx label. Resolve it before launch just
            # as _sessions()/_get() do; otherwise Chromium receives the label
            # itself as SWARM_BROWSER_PROXY and every cold alternate-egress
            # lease fails before it reaches the target. An egress removed from
            # configuration stays visible in status but is not leasable: it
            # must never silently fall back to the machine's direct address.
            self._hydrate(s)
            if s.proxy and _EGRESS_LABEL_RE.match(s.proxy):
                continue
            last_pass, last_wall = _as_float(row[-2]), _as_float(row[-1])
            if last_wall > last_pass and now - last_wall < wall_ttl:
                continue  # this host refused this identity recently
            live = self._clients.get(s.id)
            if (live is not None and live.leased) or not self._mine_or_free(s):
                continue
            hot_rank = 0 if live is not None else 1
            if last_pass > 0 and last_pass >= last_wall:
                if now - last_pass < _HOST_REST_S:
                    # It read this host seconds ago. Its browser spaces two
                    # visits to one host, so a lease now would sit in that
                    # wait; another identity reads the page meanwhile. Still
                    # a candidate, last: it is the one known to get through.
                    key: tuple = (2, last_pass, s.id)
                else:
                    key = (0, -last_pass, s.id)
            else:
                # Preserve LRU rotation across identities while preferring an
                # already-hot standby over a cold spawn when last_used ties.
                key = (1, s.last_used, hot_rank, s.id)
            ranked.append((key, s))
        ranked.sort(key=lambda pair: pair[0])
        return [s for _key, s in ranked]

    def _clear_dead_hot(self, s: WarmSession) -> None:
        """Drop the browser mark of a process that is gone, so the claim's
        own ``hot_owner`` condition can pass. Callers checked _mine_or_free."""
        if s.hot_owner and s.hot_owner != self._me:
            self._store.write(
                "UPDATE sessions SET hot_owner = '' WHERE id = ? AND hot_owner = ?",
                (s.id, s.hot_owner), "hot mark")

    def _lease_row(self, s: WarmSession, now: float, *, standby: bool = False) -> bool:
        """The atomic claim: one conditional UPDATE, and its rowcount says
        whether this pool won the session."""
        self._clear_dead_hot(s)
        if standby:  # a launch for the hot budget is not a use
            return self._store.write(
                "UPDATE sessions SET state = 'leased', owner = ?, state_since = ? "
                "WHERE id = ? AND state = 'ready' AND owner = '' "
                "AND (hot_owner = '' OR hot_owner = ?)",
                (self._me, now, s.id, self._me), "standby claim") == 1
        return self._store.write(
            "UPDATE sessions SET state = 'leased', owner = ?, state_since = ?, last_used = ? "
            "WHERE id = ? AND state = 'ready' AND owner = '' AND ready_at <= ? "
            "AND (hot_owner = '' OR hot_owner = ?)",
            (self._me, now, now, s.id, now, self._me), "lease") == 1

    def _unlease(self, sid: str, now: float, *, rest_s: float = 0.0, error: bool = False,
                 note: str = "") -> None:
        self._store.write(
            "UPDATE sessions SET state = 'ready', owner = '', state_since = ?, "
            "ready_at = MAX(ready_at, ?), errors = errors + ?, "
            "note = CASE WHEN ? <> '' THEN ? ELSE note END "
            "WHERE id = ? AND state = 'leased' AND owner = ?",
            (now, now + rest_s if rest_s > 0 else 0.0, 1 if error else 0,
             note, note, sid, self._me), "lease return")

    def _launch_unlease(self, s: WarmSession, exc: BaseException) -> bool:
        """Put a session back after its launch failed (the row write is
        synchronous, so a cancelled caller still returns it). Returns
        whether the session's own profile was at fault."""
        now = self._clock()
        if not isinstance(exc, Exception):  # cancelled: says nothing about the session
            self._unlease(s.id, now)
            return False
        reason, profile = self._launch_failed(s, exc)
        if profile:
            self._unlease(s.id, now, rest_s=_REFUSED_REST_S, error=True,
                          note="launch refused: " + reason)
        else:
            self._unlease(s.id, now, note="launch failed: " + reason)
        return profile

    async def _acquire(self, host: str, *, only: str = "") -> WarmLease | None:
        """``only``: lease that one session or nothing (a prime), and a miss
        is not demand."""
        if self._why_not():
            return None
        if host and self.refuses(host):
            if not only:
                self._day("hard_skips")
            return None  # not demand: no session of this pool gets through there
        deadline = time.monotonic() + _ACQUIRE_BUDGET_S
        tried = 0
        machine_down = False
        for s in self._candidates(host, self._clock()):
            if tried >= MAX_CANDIDATES or self._closed:
                break
            if only and s.id != only:
                continue
            if s.id in self._closing or s.id in self._busy:
                continue
            now = self._clock()
            live = self._clients.get(s.id)
            if live is not None and live.leased:
                continue
            if live is None and now < self._launch_after:
                machine_down = True  # no cold launches for now; a running browser still serves
                continue
            if not self._lease_row(s, now):
                continue  # another fetch, or another process, won it
            tried += 1
            if live is not None:
                live.leased = True
            client = None
            hot = False
            try:
                if live is not None:
                    verdict = await self._probe(live.client)
                    if verdict == "ok":
                        client, hot = live.client, True
                    else:
                        await self._shut(s.id, live.client, flush=False)
                        if verdict == "locked":
                            raise _Refused(_LOCKED_REASON, profile=True)
                if client is None:
                    budget = min(_OPEN_TIMEOUT_S, self._launch_budget(), deadline - time.monotonic())
                    if budget < 2.0:
                        self._unlease(s.id, now)
                        break
                    client = await self._open(s, budget_s=budget)
            except BaseException as exc:
                if live is not None and self._clients.get(s.id) is live:
                    live.leased = False
                profile_fault = self._launch_unlease(s, exc)
                if not isinstance(exc, Exception):
                    raise
                if profile_fault:
                    continue  # this profile; the next session may be fine
                machine_down = True
                break  # the machine: the next session would fail the same way
            if self._closed:
                self._unlease(s.id, now)
                if not hot:
                    await self._close_client(client, flush=False)
                return None
            if not hot:
                self._register(s.id, client, leased=True)
            lease = WarmLease(s.id, client, host, self._clock(), hot)
            self._leases[s.id] = lease
            if not only:  # a visit ahead of need is counted as a prime, not as a lease
                self._bump("leases")
            log.debug("warm pool: leased %s for %s (hot=%s)", s.id, host, hot)
            return lease
        if not machine_down and not only:
            # Demand the pool could not meet; the maintainer grows on it.
            self._bump("misses")
        return None

    async def release(self, lease: WarmLease, outcome: str, *, vendor: str = "",
                      speculative: bool = False) -> None:
        """Hand a lease back with what the site said: ``pass``, ``block``,
        ``error`` (the browser stopped answering) or ``neutral`` (the fetch
        says nothing about the identity; any other word reads as neutral).
        Never raises. The row is written before the first await, so a
        release left running after its caller is gone still completes it.

        ``speculative``: the read was a visit nobody asked for (a prime). Its
        refusal is a wall for this (session, host) and nothing else -- it is
        not a block in the session's run, it never burns the session and it
        is not evidence that the host is hard. Its pass is a pass for this
        (session, host), and is not proof that burns another session."""
        try:
            await self._release(lease, str(outcome or "").strip().lower(), str(vendor or ""),
                                bool(speculative))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "release")

    def _release_speculative(self, sid: str, host: str, outcome: str, vendor: str,
                             now: float, ready_at: float) -> int:
        """The row writes of a speculative release. Returns the rowcount of
        the session update (1 when the lease was this pool's)."""
        tail = "WHERE id = ? AND state = 'leased' AND owner = ?"
        won = "passes = passes + 1, " if outcome == "pass" else ""
        n = self._store.write(
            "UPDATE sessions SET state = 'ready', owner = '', state_since = ?, last_used = ?, "
            f"ready_at = ?, {won}uses = uses + 1 " + tail,
            (now, now, ready_at, sid, self._me), "release")
        if n != 1 or not host:
            return n
        if outcome == "pass":
            self._store.write(
                "INSERT INTO hosts (session_id, host, last_pass, passes) VALUES (?, ?, ?, 1) "
                "ON CONFLICT(session_id, host) DO UPDATE SET "
                "last_pass = excluded.last_pass, passes = passes + 1",
                (sid, host, now), "host pass")
        else:
            self._store.write(
                "INSERT INTO hosts (session_id, host, last_wall, walls, vendor, wall_spec) "
                "VALUES (?, ?, ?, 1, ?, 1) ON CONFLICT(session_id, host) DO UPDATE SET "
                "last_wall = excluded.last_wall, walls = walls + 1, wall_spec = 1, "
                "vendor = CASE WHEN excluded.vendor <> '' THEN excluded.vendor ELSE vendor END",
                (sid, host, now, vendor[:40]), "host wall")
            log.info("warm pool: %s refused %s on a visit ahead of need; the session "
                     "is not charged", host, sid)
        return n

    async def _release(self, lease: WarmLease, outcome: str, vendor: str,
                       speculative: bool = False) -> None:
        sid = str(getattr(lease, "session_id", "") or "")
        if not sid or self._leases.get(sid) is not lease:
            return  # released twice, reclaimed, or not this pool's lease
        del self._leases[sid]
        now = self._clock()
        host = str(getattr(lease, "host", "") or "")
        cooldown = max(0.0, self._f("warm_pool_cooldown_s", 3.0))
        ready_at = now + cooldown * self._rng.uniform(1.0, 2.0)
        tail = "WHERE id = ? AND state = 'leased' AND owner = ?"
        keep = True
        retire_burned = self._retires_burned()
        # (session, why, daily metric) to retire and replace
        burned: list[tuple[str, str, str]] = []
        if sid in self._burn_pending:
            burned.append((sid, "burned: a site refused it and passed another", "burn_proof"))
        if speculative and outcome in ("pass", "block"):
            n = self._release_speculative(sid, host, outcome, vendor, now, ready_at)
        elif outcome == "pass":
            n = self._store.write(
                "UPDATE sessions SET state = 'ready', owner = '', state_since = ?, last_used = ?, "
                "ready_at = ?, uses = uses + 1, passes = passes + 1, blocks = 0 " + tail,
                (now, now, ready_at, sid, self._me), "release")
            if n == 1:
                self._bump("passes")
                if host:
                    self._store.write(
                        "INSERT INTO hosts (session_id, host, last_pass, passes) VALUES (?, ?, ?, 1) "
                        "ON CONFLICT(session_id, host) DO UPDATE SET "
                        "last_pass = excluded.last_pass, passes = passes + 1",
                        (sid, host, now), "host pass")
                    if retire_burned:
                        # This identity got through where others were just
                        # refused: the site judged those identities. A wall
                        # from a visit ahead of need is not such a refusal.
                        for other, _lp, last_wall in self._store.read(
                                "SELECT session_id, last_pass, last_wall FROM hosts "
                                "WHERE host = ? AND session_id <> ? AND last_wall > last_pass "
                                "AND last_wall > ? AND wall_spec = 0",
                                (host, sid, now - _BURN_PROOF_S), "proof read"):
                            burned.append((str(other),
                                           f"burned: {host} refused it and passed another",
                                           "burn_proof"))
        elif outcome == "block":
            limit = self._i("warm_pool_max_blocks", 3)
            limit = limit if limit > 0 else 1 << 30
            # A host that refuses every identity (on this egress) says nothing about this one.
            proxies, _ = self._proxy_config()
            cur_s = self._get(sid) if len(proxies) > 1 else None
            eg = egress_label(cur_s.proxy) if cur_s is not None else ""
            others, passed = self._host_walls(host, now, skip=sid, egress=eg) if host else ([], False)
            hard = not passed and len(others) + 1 >= HARD_HOST_SESSIONS
            inc = 0 if hard else 1
            q_limit = (1 << 30) if retire_burned else limit
            rest = now + max(0.0, self._f("warm_pool_quarantine_s", 21600.0))
            note = "quarantined: blocked on " + (host or "a host")
            n = self._store.write(
                "UPDATE sessions SET "
                "state = CASE WHEN blocks + ? >= ? THEN 'quarantined' ELSE 'ready' END, "
                "quarantines = quarantines + CASE WHEN blocks + ? >= ? THEN 1 ELSE 0 END, "
                "ready_at = CASE WHEN blocks + ? >= ? THEN ? ELSE ? END, "
                "note = CASE WHEN blocks + ? >= ? THEN ? ELSE note END, "
                "owner = '', state_since = ?, last_used = ?, uses = uses + 1, "
                "blocks = blocks + ?, total_blocks = total_blocks + 1 " + tail,
                (inc, q_limit, inc, q_limit, inc, q_limit, rest, ready_at, inc, q_limit, note,
                 now, now, inc, sid, self._me),
                "release")
            if n == 1 and hard and len(others) + 1 == HARD_HOST_SESSIONS:
                # The host just proved itself hard: the walls it gave the
                # sessions before this one do not count against them either.
                marks = ",".join("?" * len(others))
                self._store.write(
                    f"UPDATE sessions SET blocks = MAX(0, blocks - 1) WHERE id IN ({marks}) "
                    "AND state IN ('ready','leased')", tuple(others), "hard host")
                log.info("warm pool: %s refuses every identity; its walls are not counted", host)
            if n == 1:
                self._bump("blocks")
                if host:
                    self._store.write(
                        "INSERT INTO hosts (session_id, host, last_wall, walls, vendor) "
                        "VALUES (?, ?, ?, 1, ?) ON CONFLICT(session_id, host) DO UPDATE SET "
                        "last_wall = excluded.last_wall, walls = walls + 1, wall_spec = 0, "
                        "vendor = CASE WHEN excluded.vendor <> '' THEN excluded.vendor ELSE vendor END",
                        (sid, host, now, vendor[:40]), "host wall")
                row = self._get(sid)
                if retire_burned and row is not None and row.blocks >= limit:
                    burned.append((sid, f"burned: {row.blocks} blocks in a row (last: {host or '?'})",
                                   "burn_streak"))
                if row is not None and row.state == "quarantined":
                    keep = False
                    log.info("warm pool: %s quarantined after %d blocks in a row (last: %s)",
                             sid, row.blocks, host or "?")
        elif outcome == "error":
            keep = False  # the browser may be dead: drop it
            n = self._store.write(
                "UPDATE sessions SET state = 'ready', owner = '', state_since = ?, last_used = ?, "
                "ready_at = ?, errors = errors + 1 " + tail,
                (now, now, ready_at, sid, self._me), "release")
            if n == 1 and not speculative:
                self._day("errors")
        else:  # neutral: nothing about the identity was learned
            n = self._store.write(
                "UPDATE sessions SET state = 'ready', owner = '', state_since = ?, last_used = ?, "
                "ready_at = ? " + tail, (now, now, ready_at, sid, self._me), "release")
        if n != 1:
            keep = False  # the row is not this pool's any more: do not sit on its profile
        if burned:
            mine = self._clients.get(sid)
            if mine is not None and mine.client is lease.client:
                mine.leased = False  # the fetch is over: a burn may close this browser
            for other, why, metric in burned:
                await self._burn(other, why, metric)
        live = self._clients.get(sid)
        if live is None or live.client is not lease.client:
            return  # already closed by whoever dropped it (close(), retire())
        if keep and not self._closed and (
                self._f("warm_pool_keepalive_s", 120.0) > 0 or self._i("warm_pool_hot", 1) > 0):
            live.leased = False
            live.last_used = now
            return
        await self._shut(
            sid, lease.client,
            grace_s=_DEAD_FLUSH_TIMEOUT_S if outcome == "error" else _FLUSH_TIMEOUT_S)

    # -- sessions ------------------------------------------------------------

    # -- egress, pace and warm quality ----------------------------------------

    def _proxy_config(self) -> tuple[list[str], int]:
        """(the configured proxies that are usable, in order and without
        repeats; how many entries were refused as not a proxy URL)."""
        good: list[str] = []
        bad = 0
        for entry in getattr(self.s, "warm_pool_proxies", None) or []:
            raw = str(entry or "").strip()
            if not raw:
                continue
            if not valid_proxy(raw):
                bad += 1
            elif raw not in good:
                good.append(raw)
        if bad and not self._bad_proxies_logged:
            self._bad_proxies_logged = True
            log.warning("warm pool: %d entr%s of warm_pool_proxies not a proxy URL "
                        "(want http://, https:// or socks5:// with a host); ignored",
                        bad, "y is" if bad == 1 else "ies are")
        return good, bad

    def _egress_state(self) -> dict[str, tuple[int, int, float, str]]:
        """label -> (failures in a row, failures in all, resting until, note)."""
        return {str(label): (_as_int(f), _as_int(t), _as_float(d), str(note or ""))
                for label, f, t, d, note in self._store.read(
                    "SELECT label, fails, total_fails, disabled_until, note FROM egress",
                    (), "egress read")}

    def _egress_failed(self, label: str, now: float, what: str) -> None:
        """A launch or a warm through a proxy got nowhere. After
        ``EGRESS_MAX_FAILS`` in a row the proxy gets no new session for
        ``_EGRESS_REST_S``; then it has one more try."""
        if label == "direct":
            return  # nothing to assign instead: the pool-wide back-off covers it
        rest = now + _EGRESS_REST_S
        self._store.write(
            "INSERT INTO egress (label, fails, total_fails, last_fail, disabled_until, note) "
            "VALUES (?, 1, 1, ?, ?, ?) ON CONFLICT(label) DO UPDATE SET fails = fails + 1, "
            "total_fails = total_fails + 1, last_fail = excluded.last_fail, note = excluded.note, "
            "disabled_until = CASE WHEN fails + 1 >= ? THEN ? ELSE disabled_until END",
            (label, now, rest if EGRESS_MAX_FAILS <= 1 else 0.0, _scrub(what)[:120],
             EGRESS_MAX_FAILS, rest), "egress record")
        state = self._egress_state().get(label)
        if state is not None and state[0] >= EGRESS_MAX_FAILS:
            log.warning("warm pool: proxy %s failed %d times in a row (%s); no new session "
                        "is assigned to it for %.0f h", label, state[0], _scrub(what)[:80],
                        _EGRESS_REST_S / 3600.0)

    def _egress_worked(self, label: str) -> None:
        if label != "direct":
            self._store.write(
                "UPDATE egress SET fails = 0, disabled_until = 0, note = '' "
                "WHERE label = ? AND (fails > 0 OR disabled_until > 0)", (label,), "egress record")

    def _quality(self, label: str, now: float) -> tuple[float | None, str]:
        """(wall share, level) of one egress, from its last finished warms.
        The share is walled sites over walled plus loaded. ``slow`` at
        ``warm_pool_wall_share``, ``refused`` at ``_WALL_HEAVY``; ``ok`` when
        there is too little to judge by, or the setting is 0."""
        rows = self._store.read(
            "SELECT loaded, walled FROM warms WHERE egress = ? AND ok IS NOT NULL AND at > ? "
            "ORDER BY at DESC LIMIT ?", (label, now - _QUALITY_WINDOW_S, _QUALITY_WARMS),
            "quality read")
        loaded = sum(_as_int(a) for a, _b in rows)
        walled = sum(_as_int(b) for _a, b in rows)
        if loaded + walled <= 0:
            return None, "ok"
        share = walled / (loaded + walled)
        line = self._f("warm_pool_wall_share", 0.34)
        if line <= 0 or len(rows) < _QUALITY_MIN_WARMS or loaded + walled < _QUALITY_MIN_SITES:
            return share, "ok"
        if share >= max(_WALL_HEAVY, line):
            return share, "refused"
        return share, "slow" if share >= line else "ok"

    def _pace(self, label: str, now: float, kind: str = "warmed",
              planned: int = 0) -> tuple[float, str]:
        """(seconds until a background warm of ``kind`` may start on this
        egress, why it waits). 0 means now. ``planned``: warms already picked
        for this egress in the batch being put together.

        The budget is warms per rolling hour and per rolling day. The gap
        between two warms does not apply to the first ``warm_pool_warm_burst``
        warms of an hour that make a NEW session (the first fill of a small
        pool, the replacement of a burned session); it always applies to a
        refresh and a re-qualification. When recent warms came back mostly
        walled the gap is multiplied, warms run one at a time, and at the
        ``refused`` level no session is refreshed at all."""
        per_hour = max(0, self._i("warm_pool_warms_per_hour", 0))
        per_day = max(0, self._i("warm_pool_warms_per_day", 0))
        gap = max(0.0, self._f("warm_pool_warm_gap_s", 0.0))
        burst = max(0, self._i("warm_pool_warm_burst", 0))
        ats = [_as_float(at) for (at,) in self._store.read(
            "SELECT at FROM warms WHERE egress = ? AND at > ? ORDER BY at",
            (label, now - 86400.0), "pace read")]
        hour = [at for at in ats if at > now - 3600.0]

        def until(rows: list[float], limit: int, span: float) -> float:
            # The warm that has to leave the window before one more fits.
            i = len(rows) + planned - limit
            return (rows[i] + span - now) if 0 <= i < len(rows) else span

        if per_day and len(ats) + planned >= per_day:
            return max(1.0, until(ats, per_day, 86400.0)), f"{per_day} warms a day"
        if per_hour and len(hour) + planned >= per_hour:
            return max(1.0, until(hour, per_hour, 3600.0)), f"{per_hour} warms an hour"
        _share, level = self._quality(label, now)
        if level != "ok":
            wait = (gap or _QUALITY_BASE_GAP_S) * (
                _REFUSED_GAP_X if level == "refused" else _SLOW_GAP_X)
            why = "warm sites are refusing this address"
            if kind == "refreshed" and level == "refused":
                return wait, why + ": no refresh"
            if planned:
                return wait, why + ": one warm at a time"
            if ats and now - ats[-1] < wait:
                return ats[-1] + wait - now, why
            return 0.0, ""
        if gap > 0 and (kind != "warmed" or len(hour) + planned >= burst):
            if planned:
                return gap, "the gap between two warms"
            if ats and now - ats[-1] < gap:
                return ats[-1] + gap - now, "the gap between two warms"
        return 0.0, ""

    def _avoid_sites(self, label: str, now: float) -> list[str]:
        """Warm sites that walled recent warms from this egress, worst
        first: the next plan leaves them out."""
        scored = []
        for site, score, at in self._store.read(
                "SELECT site, score, at FROM warm_sites WHERE egress = ? AND score > 0",
                (label,), "site read"):
            left = _as_float(score) * 0.5 ** (max(0.0, now - _as_float(at)) / _SITE_HALF_LIFE_S)
            if left >= _SITE_AVOID:
                scored.append((-left, str(site)))
        return [site for _neg, site in sorted(scored)[:_SITE_AVOID_MAX]]

    def _note_sites(self, label: str, report: Any, now: float) -> None:
        """Move each site's wall score by what this warm saw: +1 for a wall,
        quartered by a load. The score halves every ``_SITE_HALF_LIFE_S``."""
        seen: dict[str, bool] = {}
        for host in self._hosts_of(getattr(report, "walled", None)):
            seen[host] = True
        for host in self._hosts_of(getattr(report, "visited", None)):
            seen.setdefault(host, False)
        if not seen:
            return
        have = {str(site): (_as_float(score), _as_float(at)) for site, score, at in self._store.read(
            "SELECT site, score, at FROM warm_sites WHERE egress = ?", (label,), "site read")}
        for host, wall in seen.items():
            score, at = have.get(host, (0.0, now))
            score *= 0.5 ** (max(0.0, now - at) / _SITE_HALF_LIFE_S)
            score = score + 1.0 if wall else score * 0.25
            self._store.write(
                "INSERT INTO warm_sites (egress, site, score, at, walls, loads) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(egress, site) DO UPDATE SET "
                "score = excluded.score, at = excluded.at, walls = walls + excluded.walls, "
                "loads = loads + excluded.loads",
                (label, host, round(score, 4), now, 1 if wall else 0, 0 if wall else 1),
                "site record")

    @staticmethod
    def _hosts_of(value: Any) -> list[str]:
        """A report's host list as host keys; a report that only counts
        (a number instead of a list) names no site."""
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, set, frozenset)):
            return []
        out = []
        for item in value:
            host = norm_host(item)[:120]
            if host and host not in out:
                out.append(host)
        return out

    def _warm_begun(self, s: WarmSession, kind: str) -> str:
        """Enter a warm in the warm log before its browser starts: the
        budget counts it from now, here and in any other process."""
        label = egress_label(s.proxy)
        self._store.write(
            "DELETE FROM warms WHERE session_id = ? AND ok IS NULL", (s.id,), "warm log")
        self._store.write(
            "INSERT INTO warms (at, session_id, egress, kind) VALUES (?, ?, ?, ?)",
            (self._clock(), s.id, label, kind), "warm log")
        return label

    def _warm_ended(self, s: WarmSession, label: str, report: Any, failure: str, *,
                    launched: bool, machine: bool, cancelled: bool) -> None:
        """Close a warm's entry in the warm log and file what it saw: the
        daily log, the egress's health, and each site's wall score. A warm
        whose browser never started sent no traffic and leaves no entry."""
        mine = "WHERE session_id = ? AND ok IS NULL"
        if not launched:
            self._store.write("DELETE FROM warms " + mine, (s.id,), "warm log")
            if machine:
                self._day("warm_launch_failed")
                self._egress_failed(label, self._clock(), "the browser did not start")
            return
        if cancelled:
            return  # sites may have been reached: the entry stays in the budget
        now = self._clock()
        locked = bool(getattr(report, "profile_locked", False))
        ok = report is not None and bool(getattr(report, "ok", False)) and not locked
        loaded = _count(getattr(report, "visited", None)) if report is not None else 0
        walled = _count(getattr(report, "walled", None)) if report is not None else 0
        failed = _count(getattr(report, "failed", None)) if report is not None else 0
        self._store.write(
            "UPDATE warms SET ok = ?, loaded = ?, walled = ?, failed = ? " + mine,
            (1 if ok else 0, loaded, walled, failed, s.id), "warm log")
        self._day("warm_ok" if ok else "warm_failed")
        self._day("sites_loaded", loaded)
        self._day("sites_walled", walled)
        self._day("sites_failed", failed)
        if locked:
            return  # the profile, not the address: nothing about a site or a proxy
        if loaded > 0:
            self._egress_worked(label)
        elif walled == 0:
            # Not one site answered, not even with a wall: the way out is down.
            self._egress_failed(label, now, "no site could be reached")
        if report is not None:
            self._note_sites(label, report, now)

    # -- sessions ------------------------------------------------------------

    def _next_proxy(self, now: float | None = None, *, kind: str = "",
                    planned: dict[str, int] | None = None) -> str | None:
        """The proxy for a new session: the usable one that carries the
        fewest sessions (the first of them in the configured order). ""
        when no proxy is configured. None when proxies are configured and
        none can take a session now -- every one is resting after repeated
        failures, or (``kind`` set: a background warm) has no budget left.
        A pool told to use proxies never puts a session on the machine's own
        address instead."""
        proxies, bad = self._proxy_config()
        if not proxies:
            return None if bad else ""
        now = self._clock() if now is None else now
        down = {label for label, (_f, _t, until, _n) in self._egress_state().items() if until > now}
        load: dict[str, int] = {}
        for p, n in self._store.read(
                "SELECT proxy, COUNT(*) FROM sessions "
                "WHERE state IN ('new','warming','ready','leased') GROUP BY proxy", (), "proxy read"):
            lbl = egress_label(p)
            load[lbl] = load.get(lbl, 0) + _as_int(n)
        best: tuple[int, int] | None = None
        pick: str | None = None
        for i, proxy in enumerate(proxies):
            label = egress_label(proxy)
            if label in down:
                continue
            if kind and self._pace(label, now, kind, (planned or {}).get(label, 0))[0] > 0:
                continue
            key = (load.get(label, 0), i)
            if best is None or key < best:
                best, pick = key, proxy
        return pick

    def _create(self, now: float, *, limit: int, proxy: str | None = None) -> WarmSession | None:
        """Make one session row and its profile directory, unless the pool
        already holds ``limit`` usable sessions (checked in the INSERT, so
        two processes cannot both add the last one). ``proxy``: the egress
        the caller chose; by default the least used one."""
        if proxy is None:
            proxy = self._next_proxy(now)
            if proxy is None:
                return None  # proxies are configured and none is usable
        # Store only the opaque egress label (px-xxxxxxxx) on disk when the
        # proxy comes from configured proxies so plaintext credentials are never
        # persisted in pool.sqlite3; _hydrate() resolves it back in memory.
        proxies_cfg, _ = self._proxy_config()
        stored_proxy = egress_label(proxy) if (proxy and proxy in proxies_cfg) else proxy
        for _ in range(3):
            sid = "ws-" + secrets.token_hex(4)
            profile = self._profiles / sid
            try:
                profile.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                continue
            except OSError as exc:
                self._fail(exc, "profile directory")
                return None
            w, h = self._sys.choice(VIEWPORTS)
            n = self._store.write(
                "INSERT INTO sessions (id, profile_dir, state, created, state_since, "
                "viewport_w, viewport_h, proxy, seed) SELECT ?, ?, 'new', ?, ?, ?, ?, ?, ? "
                "WHERE (SELECT COUNT(*) FROM sessions "
                "WHERE state IN ('new','warming','ready','leased')) < ?",
                (sid, str(profile), now, now, w, h, stored_proxy,
                 self._sys.randrange(1, 2**31 - 1), limit), "session create")
            if n == 1:
                self._bump("created")
                self._day_peak("sessions_peak", self._usable())
                log.info("warm pool: created %s (%dx%d)", sid, w, h)
                return self._get(sid)
            try:
                profile.rmdir()
            except OSError:
                pass
            return None
        return None

    def _mode_for(self, s: WarmSession) -> str:
        if s.warm_count > 0:
            return "quick"  # a profile with history only needs topping up
        return _norm_mode(getattr(self.s, "warm_pool_mode", "quick")) or "quick"

    def _claim_warm(self, s: WarmSession) -> bool:
        if s.id in self._closing or s.id in self._busy or not self._mine_or_free(s):
            return False
        live = self._clients.get(s.id)
        if live is not None and live.leased:
            return False
        self._clear_dead_hot(s)
        return self._store.write(
            "UPDATE sessions SET state = 'warming', owner = ?, state_since = ? "
            "WHERE id = ? AND state = ? AND owner = '' AND (hot_owner = '' OR hot_owner = ?)",
            (self._me, self._clock(), s.id, s.state, self._me), "warm claim") == 1

    async def _warm(self, s: WarmSession, *, mode: str, kind: str = "manual") -> Any:
        """Warm a session this pool has claimed (``_claim_warm``): launch (or
        reuse) its browser, run the curriculum, close the browser gracefully,
        and only then write the outcome -- the row turns leasable after the
        profile is free again. ``kind`` is why it runs (``warmed``,
        ``refreshed``, ``requalified``, or ``manual`` for a warm asked for by
        name); it is kept in the warm log."""
        frm = s.state
        live = self._clients.pop(s.id, None)  # a browser already on this profile is reused
        client = live.client if live is not None else None
        report: Any = None
        failure = ""
        machine = refused = False
        cancelled = False
        egress = self._warm_begun(s, kind)
        try:
            if client is None:
                try:
                    client = await self._open(s, budget_s=self._launch_budget())
                except Exception as exc:
                    reason, refused = self._launch_failed(s, exc)
                    failure, machine = "launch: " + reason, not refused
            if client is not None:
                self._busy[s.id] = client
                self._store.write(
                    "UPDATE sessions SET hot_owner = ? WHERE id = ?", (self._me, s.id), "hot mark")
                try:
                    report = await self._call_warm(client, s, mode)
                except asyncio.TimeoutError:
                    failure = "warm timed out"
                except Exception as exc:  # noqa: BLE001 -- a warm never raises out of the pool
                    failure = _scrub(f"warm failed: {type(exc).__name__}: {exc}")[:160]
        except BaseException:
            cancelled = True
            raise
        finally:
            try:
                if client is not None:
                    await self._shut(s.id, client)
            finally:
                self._busy.pop(s.id, None)
                retire = self._finish_warm(s, frm, mode, report, failure, machine=machine,
                                           refused=refused, cancelled=cancelled)
                self._warm_ended(s, egress, report, failure, launched=client is not None,
                                 machine=machine, cancelled=cancelled)
        if retire:
            fresh = self._get(s.id)
            if fresh is not None:
                await self._retire(fresh, f"{MAX_WARM_FAILS} failed warms")
        if report is None:
            return WarmSkipped(error=failure or "the warm did not run", session_id=s.id)
        return _tag_report(report, s.id)

    def _finish_warm(self, s: WarmSession, frm: str, mode: str, report: Any, failure: str, *,
                     machine: bool, refused: bool, cancelled: bool) -> bool:
        """Write a warm's outcome. ``machine``: no browser could be started
        at all; ``refused``: this session's profile would not open. Returns
        whether the session should now be retired (three failed warms of a
        profile that is not in service)."""
        now = self._clock()
        tail = " WHERE id = ? AND state = 'warming' AND owner = ?"
        if cancelled or machine:
            # A shutdown mid-warm, or a machine that cannot start a browser,
            # says nothing about the session: it is as it was.
            note = "" if cancelled else _scrub(failure)[:160]
            self._store.write(
                "UPDATE sessions SET state = ?, owner = '', hot_owner = '', state_since = ?, "
                "note = CASE WHEN ? <> '' THEN ? ELSE note END" + tail,
                (frm, now, note, note, s.id, self._me), "warm restore")
            return False
        locked = bool(getattr(report, "profile_locked", False))
        if report is not None and bool(getattr(report, "ok", False)) and not locked:
            sites = _count(getattr(report, "visited", None))
            walled = _count(getattr(report, "walled", None))
            note = f"warmed ({mode}): {sites} sites" + (f", {walled} walled" if walled else "")
            self._store.write(
                "UPDATE sessions SET state = 'ready', owner = '', hot_owner = '', state_since = ?, "
                "warmed_at = ?, warm_count = warm_count + 1, warm_fails = 0, "
                "blocks = CASE WHEN ? = 'quarantined' THEN 0 ELSE blocks END, "
                "ready_at = CASE WHEN ? = 'ready' THEN ready_at ELSE ? END, "
                "cookies = ?, cookie_domains = ?, sites_ok = ?, seed = ?, curriculum = ?, note = ?"
                + tail,
                (now, now, frm, frm, now,
                 _count(getattr(report, "cookies", 0)), _count(getattr(report, "cookie_domains", 0)),
                 sites, _as_int(getattr(report, "seed", s.seed), s.seed),
                 _as_int(getattr(report, "curriculum", s.curriculum), s.curriculum),
                 note, s.id, self._me), "warm record")
            self._warm_streak = 0
            self._warm_after = 0.0
            log.info("warm pool: %s warmed (%s, %d sites)", s.id, mode, sites)
            return False
        if locked:
            # The browser lost the profile mid-warm: the same finding as a
            # launch it refused, and never a block against the identity.
            self._refusals[s.id] = self._refusals.get(s.id, 0) + 1
            refused = True
        reason = failure or _scrub(getattr(report, "error", "") or "")[:160] or (
            "profile locked" if locked else "the warm reached too few sites")
        fails = s.warm_fails + 1
        if frm == "ready":
            # A refresh that failed leaves a warmed profile exactly as good
            # as it was: it stays leasable and the refresh is tried again. A
            # profile that would not open rests like one refused at a lease.
            to = "ready"
            ready_at = max(s.ready_at, now + _REFUSED_REST_S) if refused else s.ready_at
        elif frm == "quarantined":
            to = "quarantined"
            ready_at = now + min(_REQUALIFY_RETRY_S,
                                 max(60.0, self._f("warm_pool_quarantine_s", 21600.0)))
        else:
            to, ready_at = "new", s.ready_at
        self._store.write(
            "UPDATE sessions SET state = ?, owner = '', hot_owner = '', state_since = ?, "
            "ready_at = ?, errors = errors + 1, warm_fails = ?, note = ?" + tail,
            (to, now, ready_at, fails, "warm failed: " + reason, s.id, self._me), "warm record")
        self._warm_streak += 1
        base, top = _WARM_BACKOFF_S
        self._warm_after = now + min(top, base * 2 ** (self._warm_streak - 1))
        log.warning("warm pool: warm of %s failed (%d in a row)", s.id, fails)
        return to != "ready" and fails >= MAX_WARM_FAILS

    async def warm_session(self, session_id: str = "", *, mode: str = "") -> Any:
        """Warm one session now and return the warm report. With no id: an
        unwarmed session if one is waiting, else a new one (while the pool is
        under its ceiling). When no warm ran the answer is a ``WarmSkipped``
        whose ``error`` says why. Never raises."""
        try:
            return await self._warm_session(str(session_id or ""), _norm_mode(mode))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "warm_session")
            return WarmSkipped(error=_scrub(f"{type(exc).__name__}: {exc}")[:160],
                               session_id=str(session_id or ""))

    async def _warm_session(self, sid: str, mode: str) -> Any:
        why = self._why_not()
        if why:
            return WarmSkipped(error=why, session_id=sid)
        now = self._clock()
        s: WarmSession | None = None
        if sid:
            s = self._get(sid)
            if s is None:
                return WarmSkipped(error="no such session", session_id=sid)
            if s.state not in ("new", "ready", "quarantined"):
                return WarmSkipped(error=f"session is {s.state}", session_id=sid)
            if not self._claim_warm(s):
                return WarmSkipped(error="session is in use", session_id=sid)
        else:
            for cand in self._sessions(("new",)):
                if self._claim_warm(cand):
                    s = cand
                    break
            if s is None:
                cap = self._cap()
                s = self._create(now, limit=cap)
                if s is None:
                    if self._store.ok and self._usable() >= cap:
                        why = f"the pool is full ({self._usable()} usable, max {cap})"
                    elif self._store.ok and self._next_proxy(now) is None:
                        why = ("no proxy can take a session: every entry of warm_pool_proxies "
                               "is resting after repeated failures, or is not a proxy URL")
                    else:
                        why = "could not create a session"
                    return WarmSkipped(error=why)
                if not self._claim_warm(s):
                    return WarmSkipped(error="session is in use", session_id=s.id)
        return await self._warm(s, mode=mode or self._mode_for(s))

    async def retire(self, session_id: str, *, reason: str = "") -> bool:
        """Retire a session: its browser stops and its profile is deleted. A
        session on a fetch or in a warm is not retired (False). Never raises."""
        try:
            if self._closed or not self._store.ok:
                return False
            s = self._get(str(session_id or ""))
            if s is None or s.state == "retired":
                return False
            return await self._retire(s, _scrub(reason)[:120] or "retired by request")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "retire")
            return False

    async def _retire(self, s: WarmSession, reason: str) -> bool:
        if s.state in ("leased", "warming") and self._owner_alive(s.owner):
            return False
        if s.id in self._closing or s.id in self._busy or not self._mine_or_free(s):
            return False  # its browser runs elsewhere: the profile cannot be deleted from here
        live = self._clients.get(s.id)
        if live is not None and live.leased:
            return False
        if self._store.write(
                "UPDATE sessions SET state = 'retired', owner = '', state_since = ?, note = ? "
                "WHERE id = ? AND state = ?",
                (self._clock(), reason, s.id, s.state), "retire") != 1:
            return False
        self._day(_retire_metric(reason))
        self._leases.pop(s.id, None)
        self._refusals.pop(s.id, None)
        if live is not None:
            await self._shut(s.id, live.client)
        self._store.write("DELETE FROM hosts WHERE session_id = ?", (s.id,), "retire")
        gone = await self._delete_profile(s.profile_dir)
        log.info("warm pool: retired %s (%s)%s", s.id, reason,
                 "" if gone else "; profile directory still in use")
        return True

    async def _burn(self, sid: str, why: str, metric: str = "") -> bool:
        """Retire a burned session now and ask for its replacement. One that
        is on a fetch or in a warm is retired when that ends. ``metric`` is
        how the burn is filed in the daily log (``burn_streak`` or
        ``burn_proof``)."""
        metric = metric or self._burn_metric.get(sid, "burn_proof")
        s = self._get(sid)
        if s is None or s.state == "retired":
            self._burn_pending.discard(sid)
            self._burn_metric.pop(sid, None)
            return False
        if not await self._retire(s, why[:120]):
            self._burn_pending.add(sid)
            self._burn_metric[sid] = metric
            return False
        self._burn_pending.discard(sid)
        self._burn_metric.pop(sid, None)
        self._bump("burned", daily=False)
        self._day(metric)
        self._wake.set()  # the maintainer warms the replacement now
        return True

    async def _delete_profile(self, path: Any, *, tries: int = _RMTREE_TRIES) -> bool:
        """Delete a profile directory, retrying: Windows releases a dead
        Chromium's file handles late. Only ever a directory under this
        pool's ``profiles/`` -- a damaged row must not aim rmtree elsewhere."""
        try:
            root = self._profiles.resolve()
            target = Path(path).resolve()
            target.relative_to(root)
        except (OSError, ValueError):
            return False
        if target == root:
            return False
        for attempt in range(max(1, tries)):
            await asyncio.to_thread(shutil.rmtree, target, True)
            if not target.exists():
                return True
            if attempt + 1 < tries:
                await self._sleep(0.5 * (attempt + 1))
        return not target.exists()

    # -- maintenance ---------------------------------------------------------

    async def maintain_once(self) -> dict:
        """One maintenance pass; returns what it did. Never raises: a step
        that fails is recorded and the rest still run."""
        did: dict[str, Any] = {
            "reclaimed": 0, "retired": 0, "created": "", "warmed": "", "requalified": "",
            "refreshed": "", "hot_started": 0, "hot_closed": 0,
            "usable": 0, "target": self._target,
        }
        why = ""
        if self._closed:
            why = "closed"
        elif not self.enabled:
            why = "off"
        elif self.unavailable_reason:
            why = self.unavailable_reason
        if why:
            did["skipped"] = why
            return did
        async with self._maint_lock:
            if not self._store.ok:
                if not self._store.open():
                    did["skipped"] = "store unavailable"
                    return did
                self._misses_seen = self._counter("misses")  # old misses are not new demand
            for step in (self._step_reclaim, self._step_retire, self._step_warm, self._step_hot,
                         self._step_prime):
                if self._closed:
                    break
                try:
                    await step(did)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 -- the next step still runs
                    self._fail(exc, step.__name__)
        return did

    async def _step_reclaim(self, did: dict) -> None:
        """(1) Rows a dead process left leased or warming go back."""
        now = self._clock()
        budget = self._f("warm_pool_warm_budget_s", 0.0)
        for s in self._sessions(("leased", "warming")):
            limit = LEASE_STALE_S if s.state == "leased" else max(WARM_STALE_S, 2.0 * budget)
            stale = s.state_since > 0 and now - s.state_since > limit
            if not stale and self._owner_alive(s.owner):
                continue
            to = "ready" if s.state == "leased" else "new"
            note = "reclaimed: held too long" if stale else "reclaimed: owner gone"
            if self._store.write(
                    "UPDATE sessions SET state = ?, owner = '', state_since = ?, note = ? "
                    "WHERE id = ? AND state = ? AND owner = ?",
                    (to, now, note, s.id, s.state, s.owner), "reclaim") == 1:
                did["reclaimed"] += 1
                log.info("warm pool: reclaimed %s (%s)", s.id, note)
                if s.owner == self._me:
                    self._leases.pop(s.id, None)
                    live = self._clients.get(s.id)
                    if live is not None:
                        live.leased = False
        for s in self._sessions(("new", "ready", "quarantined", "leased", "warming")):
            if s.hot_owner and s.hot_owner != self._me and not self._owner_alive(s.hot_owner):
                self._store.write(
                    "UPDATE sessions SET hot_owner = '' WHERE id = ? AND hot_owner = ?",
                    (s.id, s.hot_owner), "hot mark")

    def _retire_reason(self, s: WarmSession, now: float) -> str:
        age_d = self._f("warm_pool_max_age_d", 30.0)
        if age_d > 0 and s.created > 0 and now - s.created > age_d * 86400.0:
            return "too old"
        uses = self._i("warm_pool_max_uses", 400)
        if uses > 0 and s.uses >= uses:
            return "used up"
        if s.quarantines >= MAX_QUARANTINES:
            return f"{s.quarantines} quarantines"
        if self._refusals.get(s.id, 0) >= MAX_LAUNCH_REFUSALS:
            return "profile cannot be opened"
        return ""

    async def _step_retire(self, did: dict) -> None:
        """(2) Old, used-up and repeatedly quarantined sessions go; a retired
        profile directory that could not be deleted then is tried again."""
        now = self._clock()
        for sid in list(self._burn_pending):
            if await self._burn(sid, "burned: a site refused it and passed another"):
                did["retired"] += 1
        for s in self._sessions(("new", "ready", "quarantined")):
            why = self._retire_reason(s, now)
            if why and await self._retire(s, why):
                did["retired"] += 1
        for sid, profile, since in self._store.read(
                "SELECT id, profile_dir, state_since FROM sessions WHERE state = 'retired'",
                (), "retired read"):
            if Path(str(profile or "")).exists():
                await self._delete_profile(profile, tries=1)
            elif now - _as_float(since) > _RETIRED_KEEP_S:
                self._store.write(
                    "DELETE FROM sessions WHERE id = ? AND state = 'retired'", (sid,), "prune")
        today = _utc_day(now)
        if today != self._pruned_day:  # the logs are trimmed once a day
            self._pruned_day = today
            self._store.write(
                "DELETE FROM daily WHERE day < ?",
                (_utc_day(now - (HISTORY_KEEP_D - 1) * 86400.0),), "prune")
            self._store.write(
                "DELETE FROM warms WHERE at < ?", (now - _WARM_LOG_KEEP_S,), "prune")
            self._store.write(
                "DELETE FROM warm_sites WHERE at < ?", (now - _WARM_LOG_KEEP_S,), "prune")
            self._store.write(
                "DELETE FROM primes WHERE last < ? AND rest_until < ?",
                (now - _WARM_LOG_KEEP_S, now), "prune")

    async def _step_warm(self, did: dict) -> None:
        """(3)-(5) At most one warm per pass: a quarantined session whose
        time is served, else an unwarmed or missing one, else a stale one."""
        now = self._clock()
        usable = self._usable()
        misses = self._counter("misses")
        demand = misses > self._misses_seen
        self._misses_seen = misses
        size, cap = self._size(), self._cap()
        # Misses since the last pass are demand: one more than there is now.
        self._target = min(max(size, usable + 1), cap) if demand else size
        did["usable"], did["target"] = usable, self._target
        self._day_peak("sessions_peak", usable)
        wait = max(self._warm_after, self._launch_after) - now
        if wait > 0:
            did["backoff_s"] = round(wait, 1)
            return
        async with self._warm_lock:
            # Several new sessions warm side by side (warm_pool_parallel); a
            # session already in service is re-warmed one per pass, so the
            # pool never takes several identities out of service at once.
            # Each pick is also checked against its egress's pace (_pace).
            par = max(1, self._i("warm_pool_parallel", 1))
            picked: list[tuple[WarmSession, str]] = []
            planned: dict[str, int] = {}
            while len(picked) < par and not self._closed:
                s, kind = await self._pick_warm(now, self._usable() if picked else usable, did,
                                                planned)
                if s is None:
                    break
                picked.append((s, kind))
                label = egress_label(s.proxy)
                planned[label] = planned.get(label, 0) + 1
                if kind != "warmed":
                    break
            if not picked:
                return

            async def one(i: int, s: WarmSession, kind: str) -> Any:
                if i:
                    await asyncio.sleep(_WARM_STAGGER_S * i)
                mode = "quick" if kind in ("requalified", "refreshed") else self._mode_for(s)
                return await self._warm(s, mode=mode, kind=kind)

            reports = await asyncio.gather(*(one(i, s, k) for i, (s, k) in enumerate(picked)))
            for s, kind in reversed(picked):
                did[kind] = s.id  # the first of each kind, as one warm per pass reported it
            did["warms"] = [s.id for s, _kind in picked]
            did["warm_ok"] = any(bool(getattr(r, "ok", False)) for r in reports)

    async def _pick_warm(self, now: float, usable: int, did: dict,
                         planned: dict[str, int] | None = None) -> tuple[WarmSession | None, str]:
        """Claim the one session this pass will warm, and say which kind of
        warm it is (the key it is reported under). A session whose egress
        has no room in its pace is passed over, and the shortest such wait
        is reported as ``did["pace_wait_s"]`` with its reason."""
        planned = planned if planned is not None else {}

        def paced(s: WarmSession, kind: str) -> bool:
            label = egress_label(s.proxy)
            wait, why = self._pace(label, now, kind, planned.get(label, 0))
            if wait <= 0:
                return False
            if "pace_wait_s" not in did or wait < did["pace_wait_s"]:
                did["pace_wait_s"], did["pace"] = round(wait, 1), f"{label}: {why}"
            return True

        for s in sorted(self._sessions(("quarantined",)), key=lambda x: x.ready_at):
            if s.ready_at > now or not self._mine_or_free(s):
                continue
            if usable >= self._cap():
                # The pool replaced it while it rested: no room to take it back.
                if await self._retire(s, "replaced while quarantined"):
                    did["retired"] += 1
                continue
            if not paced(s, "requalified") and self._claim_warm(s):
                return s, "requalified"
        for s in self._sessions(("new",)):
            if not s.owner and not paced(s, "warmed") and self._claim_warm(s):
                return s, "warmed"
        if usable < self._target:
            proxy = self._next_proxy(now, kind="warmed", planned=planned)
            if proxy is None:
                # Proxies are configured and none can take a warm now.
                if self._next_proxy(now) is None:
                    did["pace"] = "no proxy can take a session"
                else:
                    waits = [self._pace(egress_label(p), now, "warmed",
                                        planned.get(egress_label(p), 0))
                             for p in self._proxy_config()[0]]
                    wait, why = min((w for w in waits if w[0] > 0), default=(0.0, ""))
                    if wait > 0 and ("pace_wait_s" not in did or wait < did["pace_wait_s"]):
                        did["pace_wait_s"], did["pace"] = round(wait, 1), why
                return None, ""
            if proxy == "":
                wait, why = self._pace("direct", now, "warmed", planned.get("direct", 0))
                if wait > 0:
                    if "pace_wait_s" not in did or wait < did["pace_wait_s"]:
                        did["pace_wait_s"], did["pace"] = round(wait, 1), f"direct: {why}"
                    return None, ""
            s = self._create(now, limit=self._target, proxy=proxy)
            if s is not None and self._claim_warm(s):
                did["created"] = s.id
                return s, "warmed"
            return None, ""
        refresh_s = self._f("warm_pool_refresh_h", 48.0) * 3600.0
        if refresh_s > 0:
            stale = [s for s in self._sessions(("ready",))
                     if s.warmed_at < now - refresh_s and s.ready_at <= now]
            for s in sorted(stale, key=lambda x: x.warmed_at):
                if not paced(s, "refreshed") and self._claim_warm(s):
                    return s, "refreshed"
        return None, ""

    async def _step_hot(self, did: dict) -> None:
        """(6) Keep up to ``warm_pool_hot`` ready sessions with a browser
        running, and close browsers idle past the keepalive beyond that.

        The standby set is the sessions acquire() reaches for first when no
        host has a favourite -- the least recently used ready ones -- so the
        next lease normally finds its browser already up."""
        hot = max(0, self._i("warm_pool_hot", 1))
        keepalive = max(0.0, self._f("warm_pool_keepalive_s", 120.0))
        for sid, live in list(self._clients.items()):
            if live.leased or self._clients.get(sid) is not live:
                continue
            row = self._get(sid)
            gone = row is None or row.state != "ready"
            verdict = "gone" if gone else await self._probe(live.client)
            if verdict == "ok" or self._clients.get(sid) is not live or live.leased:
                continue
            # Its session left the pool, or the browser died while idle.
            await self._shut(sid, live.client, flush=verdict == "gone")
            did["hot_closed"] += 1
        now = self._clock()
        # Leasable now or within a cooldown; a session resting after a
        # refused launch is not started again on spec.
        soon = now + max(1.0, 2.0 * max(0.0, self._f("warm_pool_cooldown_s", 3.0)))
        ready = [s for s in self._sessions(("ready",))
                 if s.ready_at <= soon and s.id not in self._closing
                 and s.id not in self._busy and self._mine_or_free(s)]
        standby = sorted(ready, key=lambda x: (x.last_used, x.id))[:hot]
        keep = {s.id for s in standby}
        for sid, live in list(self._clients.items()):
            if live.leased or sid in keep or now - live.last_used < keepalive:
                continue
            if self._clients.get(sid) is live and not live.leased:
                await self._shut(sid, live.client)
                did["hot_closed"] += 1
        for s in standby:
            if self._closed or self._clock() < self._launch_after:
                break
            if s.id in self._clients or s.id in self._closing or s.id in self._busy:
                continue
            if await self._standby(s):
                did["hot_started"] += 1

    async def _standby(self, s: WarmSession) -> bool:
        """Start a ready session's browser ahead of need. The row is held as
        leased while the browser starts, so no fetch (here or in another
        process) launches a second one on the same profile."""
        now = self._clock()
        if not self._lease_row(s, now, standby=True):
            return False
        try:
            client = await self._open(s, budget_s=self._launch_budget())
        except BaseException as exc:
            self._launch_unlease(s, exc)
            if not isinstance(exc, Exception):
                raise
            return False
        if self._closed:
            self._unlease(s.id, now)
            await self._close_client(client, flush=False)
            return False
        self._register(s.id, client, leased=False)
        self._unlease(s.id, self._clock())
        return True

    # -- status --------------------------------------------------------------

    def active_count(self) -> int:
        """Fast 1-query count of ready + leased sessions (avoids full status()
        aggregation on Ladder._warm_lease's hot path)."""
        if not self._store.ok:
            return 0
        rows = self._store.read(
            "SELECT COUNT(*) FROM sessions WHERE state IN ('ready', 'leased')",
            (), "active_count",
        )
        return int(rows[0][0]) if rows else 0

    def status(self) -> dict:
        """Counts and one line per session. Never a cookie value, never a
        proxy URL. Never raises."""
        counts = {st: 0 for st in STATES}
        out: dict[str, Any] = {
            "enabled": self.enabled,
            "available": False,
            "reason": "",
            "dir": str(self.dir),
            "target": self._target if self.enabled else 0,
            "max": self._cap(),
            "counts": counts,
            "hot": 0,
            "misses": self._local["misses"],
            "leases": self._local["leases"],
            "passes": self._local["passes"],
            "blocks": self._local["blocks"],
            "burned": self._local["burned"],
            "sessions": [],
            "pace": {},
            "egress": [],
            "history": {},
            "errors": self.errors,
            "last_error": self.last_error,
        }
        try:
            why = self._why_not()
            out["available"] = not why
            out["reason"] = why
            if not self.enabled or not self._store.ok:
                return out
            now = self._clock()
            for name in ("misses", "leases", "passes", "blocks", "burned"):
                out[name] = max(self._counter(name), self._local[name])
            walled = {
                str(sid): _as_int(n) for sid, n in self._store.read(
                    "SELECT session_id, COUNT(*) FROM hosts "
                    "WHERE last_wall > ? AND last_wall > last_pass GROUP BY session_id",
                    (now - self._f("warm_pool_wall_ttl_s", 21600.0),), "wall read")
            }
            for s in self._sessions():
                if s.state in counts:
                    counts[s.state] += 1
                if s.state == "retired":
                    continue
                hot = s.id in self._clients or (
                    bool(s.hot_owner) and s.hot_owner != self._me
                    and self._owner_alive(s.hot_owner))
                out["sessions"].append({
                    "id": s.id,
                    "state": s.state,
                    "created": s.created,
                    "warmed_at": s.warmed_at,
                    "age_h": round(max(0.0, now - s.created) / 3600.0, 1),
                    "warmed_h": (round(max(0.0, now - s.warmed_at) / 3600.0, 1)
                                 if s.warmed_at > 0 else None),
                    "warm_count": s.warm_count,
                    "uses": s.uses,
                    "passes": s.passes,
                    "blocks": s.blocks,
                    "total_blocks": s.total_blocks,
                    "cookies": s.cookies,
                    "cookie_domains": s.cookie_domains,
                    "sites_ok": s.sites_ok,
                    "viewport": f"{s.viewport_w}x{s.viewport_h}",
                    "proxy": bool(s.proxy),
                    "egress": egress_label(s.proxy),
                    "hot": hot,
                    "walled_hosts": walled.get(s.id, 0),
                    "note": _scrub(s.note),
                })
            out["hot"] = sum(1 for row in out["sessions"] if row["hot"])
            out["needs"] = self.needed_hosts()
            out["egress"] = self._egress_status(out["sessions"], now)
            out["pace"] = self._pace_status(out["egress"], now)
            days = self.history(7)
            if days:
                out["history"] = {"today": days[-1], "last_7d": self._history_total(days)}
            out["last_error"] = self.last_error
            out["errors"] = self.errors
        except Exception as exc:  # noqa: BLE001 -- a status read never fails its caller
            self._fail(exc, "status")
        return out

    def _egress_status(self, sessions: list[dict], now: float) -> list[dict]:
        """One row per egress: the configured proxies in their order, then
        any other egress a session still uses (``direct``, or a proxy taken
        out of the settings). A label, never a URL."""
        proxies, _bad = self._proxy_config()
        configured = [egress_label(p) for p in proxies]
        labels = list(configured)
        for row in sessions:
            if row["egress"] not in labels:
                labels.append(row["egress"])
        if not labels:
            labels.append("direct")
        state = self._egress_state()
        rows = []
        for label in labels:
            fails, total, until, note = state.get(label, (0, 0, 0.0, ""))
            ats = [_as_float(at) for (at,) in self._store.read(
                "SELECT at FROM warms WHERE egress = ? AND at > ?", (label, now - 86400.0),
                "pace read")]
            share, level = self._quality(label, now)
            wait, why = self._pace(label, now, "warmed")
            rows.append({
                "egress": label,
                "proxy": label != "direct",
                "configured": label in configured or (label == "direct" and not configured),
                "sessions": sum(1 for row in sessions if row["egress"] == label),
                "warms_hour": sum(1 for at in ats if at > now - 3600.0),
                "warms_day": len(ats),
                "wall_share": None if share is None else round(share, 2),
                "level": level,
                "next_warm_s": round(max(0.0, wait), 1),
                "waits_for": why,
                "avoided_sites": self._avoid_sites(label, now),
                "fails": fails,
                "total_fails": total,
                "disabled": until > now,
                "disabled_h": round(max(0.0, until - now) / 3600.0, 1),
                "note": _scrub(note) if until > now or fails else "",
            })
        return rows

    def _pace_status(self, egress: list[dict], now: float) -> dict:
        """The pace of background warms, and in one sentence why they are
        slower than usual when they are."""
        order = {"ok": 0, "slow": 1, "refused": 2}
        live = [e for e in egress if e["configured"] and not e["disabled"]] or egress
        worst = max(live, key=lambda e: order.get(e["level"], 0), default=None)
        level = worst["level"] if worst else "ok"
        gap = max(0.0, self._f("warm_pool_warm_gap_s", 0.0))
        par = max(1, self._i("warm_pool_parallel", 1))
        note = ""
        if worst is not None and level != "ok":
            eff = (gap or _QUALITY_BASE_GAP_S) * (
                _REFUSED_GAP_X if level == "refused" else _SLOW_GAP_X)
            where = "this address" if worst["egress"] == "direct" else f"proxy {worst['egress']}"
            note = (f"warm sites are refusing {where}: {round(100 * (worst['wall_share'] or 0))}% "
                    f"of the sites in recent warms were walled. Warms there run one at a time, "
                    f"{round(eff / 60.0)} min apart"
                    + (", and sessions are not refreshed." if level == "refused" else "."))
        proxies, bad = self._proxy_config()
        down = [e["egress"] for e in egress if e["disabled"]]
        if down:
            note = (note + " " if note else "") + (
                f"{len(down)} prox{'y is' if len(down) == 1 else 'ies are'} resting after "
                f"repeated failures and get no new session: {', '.join(down)}.")
        if bad:
            note = (note + " " if note else "") + (
                f"{bad} entr{'y' if bad == 1 else 'ies'} of warm_pool_proxies "
                f"{'is' if bad == 1 else 'are'} not a proxy URL and {'is' if bad == 1 else 'are'} "
                "ignored.")
        resting = [str(h) for (h,) in self._store.read(
            "SELECT host FROM primes WHERE rest_until > ? ORDER BY host", (now,), "prime read")]
        return {
            "level": level,
            "wall_share": worst["wall_share"] if worst else None,
            "note": note,
            "per_egress": bool(proxies),
            "warms_per_hour": max(0, self._i("warm_pool_warms_per_hour", 0)),
            "warms_per_day": max(0, self._i("warm_pool_warms_per_day", 0)),
            "gap_s": gap,
            "burst": max(0, self._i("warm_pool_warm_burst", 0)),
            "parallel": 1 if level != "ok" and not proxies else par,
            "next_warm_s": min((e["next_warm_s"] for e in live), default=0.0),
            "proxies": {"configured": len(proxies), "invalid": bad, "resting": len(down)},
            "primes_resting": resting,
        }

    # -- history -------------------------------------------------------------

    def history(self, days: int = 14) -> list[dict]:
        """The daily log, oldest day first, one row for each of the last
        ``days`` UTC days (today included; a day with nothing logged is a
        row of zeros). Each row holds ``day``, every metric of
        ``HISTORY_METRICS``, and the derived ``burns``, ``retired``,
        ``session_days``, ``burn_per_lease``, ``burn_per_session_day``,
        ``rescue_pass_rate``, ``warm_success_rate`` and ``warm_wall_share``
        (None when there is nothing to divide by). [] when the pool is off
        or its store is down. Never raises."""
        try:
            if not self.enabled or not self._store.ok:
                return []
            n = max(1, min(_as_int(days, 14), HISTORY_KEEP_D))
            now = self._clock()
            want = [_utc_day(now - i * 86400.0) for i in range(n - 1, -1, -1)]
            got: dict[str, dict[str, int]] = {}
            for day, metric, count in self._store.read(
                    "SELECT day, metric, n FROM daily WHERE day >= ?", (want[0],), "history read"):
                got.setdefault(str(day), {})[str(metric)] = _as_int(count)
            return [_history_row({"day": day}, got.get(day, {}),
                                 session_days=_as_int(got.get(day, {}).get("sessions_peak", 0)))
                    for day in want]
        except Exception as exc:  # noqa: BLE001
            self._fail(exc, "history")
            return []

    @staticmethod
    def _history_total(rows: list[dict]) -> dict:
        """Several days of ``history()`` as one row: counts summed, the
        ``sessions_peak`` gauge as its highest value, ``session_days`` as
        the sum of the daily peaks, and the rates over the whole span."""
        total = {m: sum(_as_int(r.get(m, 0)) for r in rows) for m in HISTORY_METRICS}
        total["sessions_peak"] = max((_as_int(r.get("sessions_peak", 0)) for r in rows), default=0)
        head = {"days": len(rows), "from": rows[0]["day"] if rows else "",
                "to": rows[-1]["day"] if rows else ""}
        return _history_row(head, total,
                            session_days=sum(_as_int(r.get("session_days", 0)) for r in rows))


def _tag_report(report: Any, sid: str) -> Any:
    """Name the session on a warm report: as ``session_id``, and in what its
    ``to_dict()`` answers (the warmer's report does not know which session
    it warmed, and callers print the dict)."""
    try:
        report.session_id = sid
        plain = getattr(report, "to_dict", None)
        if callable(plain):
            def to_dict() -> dict:
                out = plain()
                return {**out, "session_id": sid} if isinstance(out, dict) else out

            report.to_dict = to_dict
    except Exception:  # noqa: BLE001 -- a report that takes no attributes
        pass
    return report


def _accepts(fn: Any, name: str) -> bool:
    """Whether ``fn`` can be called with keyword ``name``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())
