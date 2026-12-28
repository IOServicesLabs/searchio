"""Content cache backed by SQLite.

Every cache hit is a request some site does not receive. That makes this the
cheapest anti-blocking measure available -- cheaper than any fingerprint work,
because traffic that never leaves the process cannot be profiled, rate-limited,
or challenged. During development especially, where the same query gets run
fifty times, it is the difference between a warm relationship with a host and a
cooled-off IP.

SQLite rather than a dict because the useful lifetime spans processes: a CLI
invocation, the server, and a test run should all share one body of
already-paid-for fetches.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3

from ._sqlite import connect_locked
import time
from pathlib import Path
from typing import Any

#: cache_compress: payloads at least this long are stored zstd-compressed,
#: as a BLOB with this magic in front (SQLite columns are dynamically typed;
#: a TEXT row from before the knob still reads back as JSON).
_ZMAGIC = b"\x00z1"
_ZMIN = 1024

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    key        TEXT PRIMARY KEY,
    url        TEXT NOT NULL,
    payload    TEXT NOT NULL,
    tier       INTEGER NOT NULL DEFAULT 0,
    created    REAL NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_created ON entries(created);
"""


def _key(url: str, variant: str = "") -> str:
    return hashlib.blake2b(f"{url}|{variant}".encode(), digest_size=16).hexdigest()


def _is_wall(value: Any) -> bool:
    """Classify cached FetchResult-shaped values before storage or serving.

    Persistent volumes outlive the release that wrote them. Reclassification on
    reads therefore removes rows that became recognizable walls after a block
    signature was fixed, while ordinary thin pages remain valid cache entries.
    """
    if not isinstance(value, dict) or not isinstance(value.get("body"), str):
        return False
    from .blocks import classify, is_captcha_url, is_homepage_bounce

    try:
        status = int(value.get("status") or 200)
    except (TypeError, ValueError):
        status = 200
    headers = value.get("headers") if isinstance(value.get("headers"), dict) else {}
    verdict = classify(
        status,
        headers,
        value["body"],
        content_type=str(value.get("content_type") or ""),
    )
    final_url = str(value.get("final_url") or value.get("url") or "")
    return (
        verdict.blocked
        # Legacy generic-200 item-not-found shells are no more servable than
        # walls. Reclassifying on read purges them from persistent volumes.
        or verdict.reason in ("http_404", "http_410")
        or (not verdict.ok and is_captcha_url(final_url))
        or is_homepage_bounce(str(value.get("url") or ""), final_url)
    )


class Cache:
    """TTL cache for fetch results and provider responses.

    One connection per instance; the async call sites are single-threaded.
    check_same_thread is disabled because asyncio may hand blocking work to a
    worker thread, not to invite concurrent writers.
    """

    def __init__(self, path: Path, ttl_s: int = 3600, enabled: bool = True,
                 *, compress: bool = False, purge_on_open: bool = False,
                 max_mb: int = 0) -> None:
        self.ttl_s = ttl_s
        self.enabled = enabled
        self.path = path
        self.compress = compress
        #: > 0: past this many MiB of payload, the oldest rows are evicted.
        self.max_bytes = max(0, int(max_mb)) * 1024 * 1024
        self._puts = 0
        self._pending: dict[str, tuple[Any, float]] = {}
        self._zc = self._zd = None
        if compress:
            try:
                import zstandard

                self._zc = zstandard.ZstdCompressor(level=3)
                self._zd = zstandard.ZstdDecompressor()
            except Exception:  # noqa: BLE001 -- no codec = plain rows
                self.compress = False
        self._db: sqlite3.Connection | None = None
        #: Failures are counted, not raised: a cache is an optimization, and
        #: every sqlite error is a miss (bug 67 -- a corrupt file used to
        #: raise out of Ladder construction; "database is locked" from a
        #: concurrent CLI run raised out of put() AFTER a successful fetch).
        self.errors = 0
        self.last_error = ""
        if enabled:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                db = connect_locked(str(path))  # serialized across threads (bug 154)
                db.executescript(_SCHEMA)
                try:
                    db.execute("ALTER TABLE entries ADD COLUMN size_bytes INTEGER NOT NULL DEFAULT 0")
                except sqlite3.OperationalError:
                    pass  # column already exists
                # WAL keeps a reader (the server) from blocking a writer (a
                # CLI run) against the same file.
                db.execute("PRAGMA journal_mode=WAL")
                db.commit()
                self._db = db
            except (sqlite3.Error, OSError) as exc:
                self._fail(exc, "cache disabled for this process")
            if self._db is not None and purge_on_open:
                # purge_expired had no caller: the file only ever grew.
                self.purge_expired()
                self._evict()

    def _fail(self, exc: BaseException, what: str) -> None:
        self.errors += 1
        self.last_error = f"{type(exc).__name__}: {exc}"[:200]
        if self.errors == 1:
            log.warning("cache %s: %s (%s)", self.path, self.last_error, what)

    def delete(self, url: str, variant: str = "") -> None:
        """Remove a poisoned entry from both write-behind memory and SQLite."""
        k = _key(url, variant)
        self._pending.pop(k, None)
        if not self._db:
            return
        try:
            with self._db.transaction():
                self._db.execute("DELETE FROM entries WHERE key = ?", (k,))
        except sqlite3.Error as exc:
            self._fail(exc, "poisoned entry delete skipped")

    def get(self, url: str, variant: str = "", stale_for: float = 0.0) -> Any | None:
        """The cached value, or None. ``stale_for`` > 0 also accepts an entry
        up to that many seconds past its TTL (stale-while-revalidate)."""
        res = self.get_with_age(url, variant=variant, max_age=self.ttl_s + max(stale_for, 0.0))
        return res[0] if res is not None else None

    def stage_pending(self, url: str, value: Any, variant: str = "") -> None:
        """Record a write-behind entry in memory before the worker thread
        commits it so immediate read-your-own-writes lookups never miss."""
        if _is_wall(value):
            self.delete(url, variant)
            return
        k = _key(url, variant)
        if len(self._pending) >= 256 and k not in self._pending:
            self._pending.pop(next(iter(self._pending)))
        self._pending[k] = (value, time.time())

    def get_with_age(self, url: str, variant: str = "", *, max_age: float | None = None) -> tuple[Any, float] | None:
        """Single-query lookup returning ``(value, age_s)`` or None, avoiding
        repeat SQLite reads for fresh / SWR / revalidate checks on one fetch."""
        k = _key(url, variant)
        pend = self._pending.get(k)
        if pend is not None:
            val, created = pend
            age = max(0.0, time.time() - created)
            if max_age is None or age <= max_age:
                if _is_wall(val):
                    self.delete(url, variant)
                    return None
                return val, age
        if not self._db:
            return None
        try:
            row = self._db.execute(
                "SELECT payload, created FROM entries WHERE key = ?", (k,)
            ).fetchone()
        except sqlite3.Error as exc:
            self._fail(exc, "read served as a miss")
            return None
        if not row:
            return None
        payload, created = row
        age = max(0.0, time.time() - created)
        if max_age is not None and age > max_age:
            return None
        try:
            value = json.loads(self._decode(payload))
            if _is_wall(value):
                self.delete(url, variant)
                return None
            return value, age
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    def _decode(self, payload: Any) -> str:
        """A row's JSON text: plain TEXT, or a zstd BLOB behind _ZMAGIC.
        Read regardless of the knob, so turning it off strands nothing."""
        if isinstance(payload, (bytes, memoryview)):
            raw = bytes(payload)
            if raw.startswith(_ZMAGIC):
                zd = self._zd
                if zd is None:
                    import zstandard

                    zd = self._zd = zstandard.ZstdDecompressor()
                try:
                    return zd.decompress(raw[len(_ZMAGIC):]).decode("utf-8")
                except Exception as exc:  # noqa: BLE001 -- a rotten row is a miss
                    raise ValueError(str(exc)) from exc
            return raw.decode("utf-8", errors="replace")
        return payload

    def _encode(self, text: str) -> Any:
        if self.compress and self._zc is not None and len(text) >= _ZMIN:
            return _ZMAGIC + self._zc.compress(text.encode("utf-8"))
        return text

    def _evict(self) -> int:
        """Drop oldest rows until the payload total is under the cap."""
        if not self._db or not self.max_bytes:
            return 0
        try:
            (total,) = self._db.execute(
                "SELECT COALESCE(SUM(CASE WHEN size_bytes > 0 THEN size_bytes ELSE LENGTH(payload) END), 0) "
                "FROM entries"
            ).fetchone()
            if total <= self.max_bytes:
                return 0
            # Evict to 90 % so one put past the line is not an evict per put.
            target = int(self.max_bytes * 0.9)
            rows = self._db.execute(
                "SELECT key, CASE WHEN size_bytes > 0 THEN size_bytes ELSE LENGTH(payload) END "
                "FROM entries ORDER BY created ASC"
            ).fetchall()
            to_drop: list[str] = []
            for key, size in rows:
                if total <= target:
                    break
                to_drop.append(key)
                total -= int(size or 0)
            if to_drop:
                with self._db.transaction():
                    for i in range(0, len(to_drop), 100):
                        chunk = to_drop[i:i + 100]
                        placeholders = ",".join("?" * len(chunk))
                        self._db.execute(f"DELETE FROM entries WHERE key IN ({placeholders})", tuple(chunk))
            return len(to_drop)
        except sqlite3.Error as exc:
            self._fail(exc, "evict skipped")
            return 0

    def put(self, url: str, value: Any, variant: str = "", tier: int = 0) -> None:
        if _is_wall(value):
            self.delete(url, variant)
            return
        k = _key(url, variant)
        if not self._db:
            self._pending.pop(k, None)
            return
        try:
            encoded = self._encode(json.dumps(value, default=str))
            sz = len(encoded) if isinstance(encoded, (bytes, bytearray, memoryview)) else len(encoded.encode("utf-8"))
            with self._db.transaction():
                self._db.execute(
                    "INSERT OR REPLACE INTO entries (key, url, payload, tier, created, size_bytes) "
                    "VALUES (?,?,?,?,?,?)",
                    (k, url, encoded, tier, time.time(), sz),
                )
            self._pending.pop(k, None)
            self._puts += 1
            if self.max_bytes and self._puts % 64 == 0:
                self._evict()
        except sqlite3.Error as exc:
            self._pending.pop(k, None)
            self._fail(exc, "write dropped")

    def purge_expired(self) -> int:
        if not self._db:
            return 0
        try:
            cur = self._db.execute(
                "DELETE FROM entries WHERE created < ?", (time.time() - self.ttl_s,)
            )
            self._db.commit()
            return cur.rowcount
        except sqlite3.Error as exc:
            self._fail(exc, "purge skipped")
            return 0

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {"entries": 0, "errors": self.errors}
        if self.last_error:
            out["error"] = self.last_error
        if not self._db:
            return out
        try:
            (n,) = self._db.execute("SELECT COUNT(*) FROM entries").fetchone()
            out["entries"] = n
        except sqlite3.Error as exc:
            self._fail(exc, "stats unavailable")
            out["errors"] = self.errors
            out["error"] = self.last_error
        return out

    def close(self) -> None:
        if self._db:
            self._db.close()
            self._db = None
