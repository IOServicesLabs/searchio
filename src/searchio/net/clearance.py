"""Reusing the clearance a browser earns.

When tier 2 solves a challenge, the site hands back a cookie -- ``cf_clearance``
for Cloudflare, ``datadome`` for DataDome -- that says "this visitor already
passed". That cookie is the expensive part of the whole exchange: g2.com costs
~12 s and a Chromium launch to obtain, and roughly 600 ms to *use*.

Throwing it away after one request, which is what searchio did until now, means
paying the 12 s again for the very next page on that host. Keeping it turns the
browser into something you visit once per domain per session rather than once
per URL, which is the difference between "we can get through" and "we can get
through at scale".

Two constraints make this narrower than it first looks:

* **The cookie is bound to the User-Agent.** Cloudflare issues ``cf_clearance``
  against the UA that solved the challenge and rejects it under any other. So
  the browser's own UA is captured alongside the cookies and pinned on every
  request that reuses them -- which also means the persona machinery has to
  step aside for those hosts, and a mismatch here fails *worse* than not
  reusing at all.
* **It is bound to the egress IP.** Fine while everything runs from one
  machine; it is why this store is not shareable across a proxy pool without
  keying on the exit address too.
"""

from __future__ import annotations

import json
import logging
import sqlite3

from .. import _fastjson as _fjson
from ._sqlite import connect_locked
import time
from dataclasses import dataclass
from pathlib import Path

#: Cookies that actually represent a passed challenge. Storing the whole jar
#: would work but carries session and tracking cookies we have no business
#: replaying, so the store keeps only what earns its place.
CLEARANCE_COOKIES: frozenset[str] = frozenset(
    {
        "cf_clearance",  # Cloudflare managed challenge
        "__cf_bm",  # Cloudflare bot management
        "datadome",  # DataDome
        "_px3",  # PerimeterX
        "px-cts",
        "_abck",  # Akamai
        "bm_sz",
        "ak_bmsc",
        "incap_ses",  # Imperva/Incapsula
        "visid_incap",
    }
)

#: Continuity cookies harvested from ANY tier's ordinary responses (the
#: trust-cookie jar), as opposed to CLEARANCE_COOKIES, which are earned by a
#: challenge solve and banked from a browser jar. These three are the
#: vendor-trust class: Akamai's ``bm_sv`` accompanies ``bm_sz`` on ordinary
#: (non-challenge) responses, and PerimeterX's ``_pxvid``/``_pxhd`` identify
#: the visitor across requests -- exactly the "browser that has been here
#: before" signal an adaptive gate rewards (probe_realtor_patchright.py,
#: engine ec52690: the browser's jar grew these on the way to content).
#: Ad/analytics names (_ga, _gcl_au, NID, ...) are deliberately excluded:
#: they carry no anti-bot trust, and replaying trackers makes the client
#: MORE distinctive, not less.
TRUST_COOKIES: frozenset[str] = frozenset(
    {
        "bm_sv",  # Akamai sensor-validation companion to bm_sz
        "_pxvid",  # PerimeterX visitor id
        "_pxhd",  # PerimeterX header-print id (long-lived)
    }
)

#: Every name the jar retains, for one-membership test at harvest.
RETAINED_COOKIES: frozenset[str] = CLEARANCE_COOKIES | TRUST_COOKIES

#: Clearance is short-lived by design. cf_clearance is typically ~30 minutes;
#: replaying an expired one is a wasted round trip, not a failure, so this is a
#: conservative default rather than a guess at each vendor's policy.
DEFAULT_TTL_S = 1500

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS clearance (
    domain     TEXT PRIMARY KEY,
    cookies    TEXT NOT NULL,
    user_agent TEXT NOT NULL DEFAULT '',
    captured   REAL NOT NULL,
    uses       INTEGER NOT NULL DEFAULT 0,
    expires    REAL NOT NULL DEFAULT 0
);
"""


@dataclass
class Clearance:
    domain: str
    cookies: dict[str, str]
    user_agent: str = ""
    captured: float = 0.0
    uses: int = 0
    #: Earliest expiry (unix seconds) among the row's challenge cookies, or
    #: 0 when the jar did not say (session cookie, cheap-tier harvest).
    expires: float = 0.0

    def header(self) -> str:
        return "; ".join(f"{k}={v}" for k, v in self.cookies.items())

    def fresh(self, ttl_s: int = DEFAULT_TTL_S, *, max_ttl_s: int = 0) -> bool:
        """``max_ttl_s`` > 0 turns on the cookie's own expiry: the row lives
        until ``expires`` (capped at captured + max_ttl_s) when the jar gave
        one, and the flat ``ttl_s`` otherwise."""
        if not self.cookies:
            return False
        now = time.time()
        if max_ttl_s > 0 and self.expires > 0:
            return now < min(self.expires, self.captured + max_ttl_s)
        return (now - self.captured) < ttl_s

    def has_challenge_cookie(self) -> bool:
        return any(k in CLEARANCE_COOKIES for k in self.cookies)


def relevant_cookies(jar: list[dict], domain: str) -> dict[str, str]:
    """Pick out the retained cookies (clearance + trust) from a cookie jar.

    Used for the browser-jar capture after a tier-2 pass: the pass earned
    the full retained set -- challenge tokens AND the continuity names
    (_pxvid/bm_sv/...) a cheap tier harvest would also keep -- so both bank,
    under one retention policy. Session/login names stay excluded by design
    (test_every_known_cookie_is_a_challenge_cookie is the guard).
    """
    out: dict[str, str] = {}
    want = domain.removeprefix("www.")
    for c in jar or []:
        name = str(c.get("name") or "")
        if name not in RETAINED_COOKIES:
            continue
        cdom = str(c.get("domain") or "").lstrip(".").removeprefix("www.")
        # A cookie set on a parent domain is valid for the child; a cookie
        # set on a CHILD is not valid for the parent (bug 155: a __cf_bm
        # scoped to sub.example.com was replayed on example.com -- a browser
        # never sends it there). A cookie with no domain belongs nowhere.
        if not cdom or not (want == cdom or want.endswith("." + cdom)):
            continue
        out[name] = str(c.get("value") or "")
    return out


def _cookie_domain_ok(c: dict, want: str) -> str:
    cdom = str(c.get("domain") or "").lstrip(".").removeprefix("www.")
    return cdom if cdom and (want == cdom or want.endswith("." + cdom)) else ""


def cookie_expiry(jar: list[dict], domain: str) -> float:
    """Earliest expiry among the CHALLENGE cookies ``relevant_cookies`` would
    keep for ``domain``; 0 when none carries one (session cookies report
    -1 / 0 / nothing, by backend)."""
    want = domain.removeprefix("www.")
    best = 0.0
    for c in jar or []:
        if str(c.get("name") or "") not in CLEARANCE_COOKIES:
            continue
        if not _cookie_domain_ok(c, want):
            continue
        try:
            exp = float(c.get("expires") or 0)
        except (TypeError, ValueError):
            continue
        if exp > 0 and (best == 0.0 or exp < best):
            best = exp
    return best


def parent_scoped(jar: list[dict], domain: str) -> dict[str, dict[str, str]]:
    """Retained cookies set on a PARENT of ``domain``, grouped by that parent
    (``{"example.com": {"cf_clearance": "..."}}``): a browser sends those to
    every subdomain of the parent, so the store may too."""
    want = domain.removeprefix("www.")
    out: dict[str, dict[str, str]] = {}
    for c in jar or []:
        name = str(c.get("name") or "")
        if name not in RETAINED_COOKIES:
            continue
        cdom = _cookie_domain_ok(c, want)
        # A one-label "parent" is a public suffix; a host-only cookie (no
        # leading dot) belongs to the exact host.
        if not cdom or cdom == want or cdom.count(".") < 1:
            continue
        if not str(c.get("domain") or "").startswith("."):
            continue
        out.setdefault(cdom, {})[name] = str(c.get("value") or "")
    return out


class ClearanceStore:
    """Per-domain clearance cookies, persisted across runs.

    On disk rather than in memory because the cookie outlives the process and
    re-earning it costs a browser launch. A stale row is harmless -- it is
    checked for freshness before use and refreshed on the next tier-2 success.
    """

    def __init__(self, path: Path, enabled: bool = True, ttl_s: int = DEFAULT_TTL_S,
                 *, max_ttl_s: int = 0, domain_scope: bool = False) -> None:
        self.enabled = enabled
        self.ttl_s = ttl_s
        #: > 0 = honour each row's cookie expiry, capped at this many seconds.
        self.max_ttl_s = max_ttl_s
        #: Parent-scoped rows ("." + parent) answer for sibling subdomains.
        self.domain_scope = domain_scope
        self._db: sqlite3.Connection | None = None
        self._mem: dict[str, Clearance] = {}
        # Bounded negative-lookup cache so ordinary hosts without clearance
        # skip 1-4 synchronous SQLite SELECTs per request (TTL keeps cross-process
        # captures fresh).
        self._misses: dict[str, float] = {}
        self._pending_uses: dict[str, int] = {}
        self._pending_use_total = 0
        #: sqlite failures degrade to the in-memory layer and are counted,
        #: never raised (bug 71 -- the bug-67 class): a corrupt file used to
        #: raise out of Ladder construction, a locked db out of put() after
        #: a successful fetch.
        self.errors = 0
        self.last_error = ""
        if enabled:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                db = connect_locked(str(path))  # serialized across threads (bug 154)
                db.executescript(_SCHEMA)
                cols = {r[1] for r in db.execute("PRAGMA table_info(clearance)").fetchall()}
                if "expires" not in cols:  # a store written before #191
                    db.execute("ALTER TABLE clearance ADD COLUMN expires REAL NOT NULL DEFAULT 0")
                db.execute("PRAGMA journal_mode=WAL")
                db.commit()
                self._db = db
            except (sqlite3.Error, OSError) as exc:
                self._fail(exc, "clearance store is memory-only for this process")

    def _fail(self, exc: BaseException, what: str) -> None:
        self.errors += 1
        self.last_error = f"{type(exc).__name__}: {exc}"[:200]
        if self.errors == 1:
            log.warning("clearance store: %s (%s)", self.last_error, what)

    def _exec(self, sql: str, params: tuple, what: str):
        """Run one statement + commit atomically under the connection lock."""
        if self._db is None:
            return None
        try:
            with self._db.transaction():
                return self._db.execute(sql, params)
        except sqlite3.Error as exc:
            self._fail(exc, what)
            return None

    @staticmethod
    def _from_row(domain: str, row) -> Clearance | None:
        try:
            cookies = _fjson.loads(row[0])
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        if not isinstance(cookies, dict):
            return None  # a hand-edited row must not become a header() crash
        try:
            captured = float(row[2] or 0)
            uses = int(row[3] or 0)
            try:
                expires = float(row[4] or 0)
            except (IndexError, KeyError):
                expires = 0.0
        except (TypeError, ValueError):
            # The never-raise guard covered sqlite errors but not the value
            # coercion (bug 153): a corrupted `captured` made get() raise
            # ValueError into the fetch path. A row that cannot be read is
            # no clearance.
            return None
        return Clearance(domain, {str(k): str(v) for k, v in cookies.items()},
                         str(row[1] or ""), captured, uses, expires)

    @staticmethod
    def _scope_key(domain: str, tenant: str = "") -> str:
        return f"{tenant}@{domain}" if tenant else domain

    def get(self, domain: str, *, tenant: str = "") -> Clearance | None:
        """Return usable clearance for this domain (and optional tenant), or None."""
        c = self._get_exact(self._scope_key(domain, tenant))
        if c is not None or not self.domain_scope:
            return c
        for key in self._parent_keys(domain):
            c = self._get_exact(self._scope_key(key, tenant))
            if c is not None:
                return c
        return None

    @staticmethod
    def _parent_keys(domain: str) -> list[str]:
        """``a.b.example.com`` -> [".a.b.example.com", ".b.example.com",
        ".example.com"]: every cookie-domain scope that covers the host."""
        host = domain.removeprefix("www.")
        labels = host.split(".")
        return ["." + ".".join(labels[i:]) for i in range(0, len(labels) - 1)]

    def _get_exact(self, domain: str) -> Clearance | None:
        if not self.enabled:
            return None
        c = self._mem.get(domain)
        if c is None and self._db is not None:
            now = time.monotonic()
            miss_until = self._misses.get(domain)
            if miss_until is not None and miss_until > now:
                return None
            row = None
            try:
                row = self._db.execute(
                    "SELECT cookies, user_agent, captured, uses, expires FROM clearance WHERE domain = ?",
                    (domain,),
                ).fetchone()
            except sqlite3.Error as exc:
                self._fail(exc, "read served as a miss")
            if row:
                c = self._from_row(domain, row)
            if c:
                self._misses.pop(domain, None)
                if len(self._mem) >= 4096:
                    self._mem.pop(next(iter(self._mem)))
                self._mem[domain] = c
            else:
                if len(self._misses) >= 4096:
                    self._misses.pop(next(iter(self._misses)))
                self._misses[domain] = now + 5.0
        if c and c.fresh(self.ttl_s, max_ttl_s=self.max_ttl_s):
            return c
        return None

    def put(self, domain: str, cookies: dict[str, str], user_agent: str = "",
            *, expires: float = 0.0,
            scoped: dict[str, dict[str, str]] | None = None,
            tenant: str = "") -> None:
        """``expires``: the challenge cookie's own expiry (0 = unknown).
        ``scoped``: parent-domain cookies (see :func:`parent_scoped`), banked
        under "." + parent when the store's ``domain_scope`` is on."""
        if not self.enabled or not cookies:
            return
        rows = [(self._scope_key(domain, tenant), cookies)]
        if self.domain_scope:
            rows += [(self._scope_key("." + parent, tenant), ck)
                     for parent, ck in (scoped or {}).items() if ck]
        for key, ck in rows:
            c = Clearance(key, ck, user_agent, time.time(), 0, float(expires or 0))
            self._misses.pop(key, None)
            self._pending_uses.pop(key, None)
            if len(self._mem) >= 4096 and key not in self._mem:
                self._mem.pop(next(iter(self._mem)))
            self._mem[key] = c
            self._exec(
                "INSERT OR REPLACE INTO clearance "
                "(domain, cookies, user_agent, captured, uses, expires) VALUES (?,?,?,?,0,?)",
                (key, json.dumps(ck), user_agent, c.captured, c.expires), "write dropped")

    def _serving_key(self, domain: str, *, tenant: str = "") -> str:
        """The row ``get(domain)`` answers from: the host's own, else the
        first live parent-scoped one."""
        scoped = self._scope_key(domain, tenant)
        if not self.domain_scope or self._get_exact(scoped) is not None:
            return scoped
        for key in self._parent_keys(domain):
            skey = self._scope_key(key, tenant)
            if self._get_exact(skey) is not None:
                return skey
        return scoped

    def _flush_uses(self) -> None:
        if not self._pending_uses or self._db is None:
            self._pending_uses.clear()
            self._pending_use_total = 0
            return
        batch = list(self._pending_uses.items())
        self._pending_uses.clear()
        self._pending_use_total = 0
        try:
            with self._db.transaction():
                for dom, delta in batch:
                    self._db.execute(
                        "UPDATE clearance SET uses = uses + ? WHERE domain = ?", (delta, dom)
                    )
        except sqlite3.Error as exc:
            self._fail(exc, "use count not persisted")

    def record_use(self, domain: str, *, tenant: str = "") -> None:
        domain = self._serving_key(domain, tenant=tenant)
        c = self._mem.get(domain)
        if c:
            c.uses += 1
        # Batch use-count commits instead of fsyncing on every single request.
        self._pending_uses[domain] = self._pending_uses.get(domain, 0) + 1
        self._pending_use_total += 1
        if self._pending_use_total >= 16:
            self._flush_uses()

    def drop(self, domain: str, *, older_than: float | None = None, tenant: str = "") -> None:
        """Forget clearance that did not work -- a replayed cookie that gets a
        403 is worse than none, because it wastes a tier and looks like a
        replay attack.

        ``older_than`` scopes the drop to the entry that could actually have
        been replayed (bug 143): a block can only invalidate a clearance that
        existed when its attempt began. One captured since -- by another
        caller's browser rescue, while this request was in flight -- is not
        the one that failed and stays.
        """
        domain = self._serving_key(domain, tenant=tenant)
        if older_than is not None:
            cur = self._mem.get(domain) or self._get_exact(domain)
            if cur is not None and cur.captured >= older_than:
                return
        self._mem.pop(domain, None)
        self._misses.pop(domain, None)
        self._pending_uses.pop(domain, None)
        if self._exec("DELETE FROM clearance WHERE domain = ?", (domain,),
                      "drop not persisted") is None and self._db is not None:
            # The row survived on disk; make sure the next get() cannot
            # resurrect the cookie that just failed.
            self._mem[domain] = Clearance(domain, {}, "", 0.0)

    def all(self) -> list[Clearance]:
        self._flush_uses()
        if self._db is None:
            return list(self._mem.values())
        try:
            rows = self._db.execute(
                "SELECT domain, cookies, user_agent, captured, uses, expires FROM clearance "
                "ORDER BY captured DESC"
            ).fetchall()
        except sqlite3.Error as exc:
            self._fail(exc, "listing unavailable")
            return list(self._mem.values())
        out = []
        for r in rows:
            c = self._from_row(r[0], r[1:])
            if c:
                out.append(c)
        return out

    def close(self) -> None:
        self._flush_uses()
        if self._db:
            self._db.close()
            self._db = None
