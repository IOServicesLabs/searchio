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
import threading
from collections import OrderedDict

from .. import _fastjson as _fjson
from ._sqlite import connect_locked
import time
from pathlib import Path
from typing import Any

#: Bumped whenever blocks.classify() gains a new wall signature that should
#: invalidate older cached rows on persistent volumes. Rows stamped with the
#: current version skip re-running blocks.classify() on every Cache.get().
CLASSIFIER_VERSION = 1
_HOT_MAX = 128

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
    size_bytes INTEGER NOT NULL DEFAULT 0,
    cver       INTEGER NOT NULL DEFAULT 0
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
                 max_mb: int = 0, backend: Any = None) -> None:
        self.ttl_s = ttl_s
        self.enabled = enabled
        self.path = path
        self.compress = compress
        self._backend = backend
        #: > 0: past this many MiB of payload, the oldest rows are evicted.
        self.max_bytes = max(0, int(max_mb)) * 1024 * 1024
        self._puts = 0
        self._mem_lock = threading.Lock()
        self._pending: dict[str, tuple[Any, float]] = {}
        #: Bounded in-memory LRU for hot entries: avoids SQLite lock, zstd
        #: decompress, json.loads, and classify() on repeat hits.
        self._hot: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        # ZstdCompressor / ZstdDecompressor wrap non-thread-safe C contexts
        # (ZSTD_CCtx / ZSTD_DCtx) and release the GIL; keep them thread-local
        # so concurrent write-behind puts and reads never race in backend_c.
        self._zlocal = threading.local()
        self._zstd: Any = None
        if compress:
            try:
                import zstandard

                self._zstd = zstandard
                self._zlocal.zc = zstandard.ZstdCompressor(level=3)
                self._zlocal.zd = zstandard.ZstdDecompressor()
            except Exception:  # noqa: BLE001 -- no codec = plain rows
                self.compress = False
        self._db: sqlite3.Connection | None = None
        #: Failures are counted, not raised: a cache is an optimization, and
        #: every sqlite error is a miss (bug 67 -- a corrupt file used to
        #: raise out of Ladder construction; "database is locked" from a
        #: concurrent CLI run raised out of put() AFTER a successful fetch).
        self.errors = 0
        self.last_error = ""
        if enabled and backend is None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                db = connect_locked(str(path))  # serialized across threads (bug 154)
                db.executescript(_SCHEMA)
                for col_ddl in (
                    "ALTER TABLE entries ADD COLUMN size_bytes INTEGER NOT NULL DEFAULT 0",
                    "ALTER TABLE entries ADD COLUMN cver INTEGER NOT NULL DEFAULT 0",
                ):
                    try:
                        db.execute(col_ddl)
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

    def _hot_put(self, k: str, value: Any, created: float) -> None:
        with self._mem_lock:
            self._hot[k] = (value, created)
            self._hot.move_to_end(k)
            while len(self._hot) > _HOT_MAX:
                self._hot.popitem(last=False)

    def delete(self, url: str, variant: str = "") -> None:
        """Remove a poisoned entry from hot memory, write-behind memory, and storage."""
        k = _key(url, variant)
        with self._mem_lock:
            self._pending.pop(k, None)
            self._hot.pop(k, None)
        if self._backend is not None:
            try:
                self._backend.kv_delete("cache", k)
            except Exception as exc:  # noqa: BLE001
                self._fail(exc, "backend delete skipped")
            return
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

    def stage_pending(
        self, url: str, value: Any, variant: str = "", *, verified_clean: bool = False
    ) -> None:
        """Record a write-behind entry in memory before the worker thread
        commits it so immediate read-your-own-writes lookups never miss."""
        if not verified_clean and _is_wall(value):
            self.delete(url, variant)
            return
        k = _key(url, variant)
        now = time.time()
        with self._mem_lock:
            if len(self._pending) >= 256 and k not in self._pending:
                self._pending.pop(next(iter(self._pending)))
            self._pending[k] = (value, now)
            self._hot[k] = (value, now)
            self._hot.move_to_end(k)
            while len(self._hot) > _HOT_MAX:
                self._hot.popitem(last=False)

    def get_with_age(self, url: str, variant: str = "", *, max_age: float | None = None) -> tuple[Any, float] | None:
        """Single-query lookup returning ``(value, age_s)`` or None, avoiding
        repeat SQLite reads for fresh / SWR / revalidate checks on one fetch."""
        if not self.enabled:
            return None
        k = _key(url, variant)
        with self._mem_lock:
            pend = self._pending.get(k)
        if pend is not None:
            val, created = pend
            age = max(0.0, time.time() - created)
            if max_age is None or age <= max_age:
                return val, age
        if self._backend is not None:
            with self._mem_lock:
                hot = self._hot.get(k)
                if hot is not None:
                    val, created = hot
                    age = max(0.0, time.time() - created)
                    if max_age is None or age <= max_age:
                        self._hot.move_to_end(k)
                        return val, age
                    self._hot.pop(k, None)
            try:
                raw = self._backend.kv_get("cache", k)
            except Exception as exc:  # noqa: BLE001
                self._fail(exc, "backend read served as a miss")
                return None
            if raw is None:
                return None
            try:
                env = _fjson.loads(self._decode_raw(raw))
                created = float(env.get("created", 0.0))
                age = max(0.0, time.time() - created)
                if max_age is not None and age > max_age:
                    return None
                val = env.get("value")
                cver = int(env.get("cver", 0) or 0)
                if cver < CLASSIFIER_VERSION and _is_wall(val):
                    self.delete(url, variant)
                    return None
                self._hot_put(k, val, created)
                return val, age
            except (json.JSONDecodeError, TypeError, ValueError):
                return None
        if not self._db:
            return None
        # Validate row presence & authoritative timestamp via an indexed
        # metadata-only probe before serving the hot deserialized object:
        # skips multi-MB payload reads, zstd decompress, JSON parse, and wall
        # reclassification on hits while staying 100% consistent with external
        # writes, evictions, and SQLite errors.
        try:
            meta = self._db.execute(
                "SELECT created, cver FROM entries WHERE key = ?", (k,)
            ).fetchone()
        except sqlite3.Error as exc:
            with self._mem_lock:
                self._hot.pop(k, None)
            self._fail(exc, "read served as a miss")
            return None
        if not meta:
            with self._mem_lock:
                self._hot.pop(k, None)
            return None
        created, cver = meta
        age = max(0.0, time.time() - created)
        if max_age is not None and age > max_age:
            return None
        with self._mem_lock:
            hot = self._hot.get(k)
            if hot is not None and hot[1] == created:
                self._hot.move_to_end(k)
                return hot[0], age
        try:
            row = self._db.execute(
                "SELECT payload FROM entries WHERE key = ?", (k,)
            ).fetchone()
        except sqlite3.Error as exc:
            self._fail(exc, "read served as a miss")
            return None
        if not row:
            return None
        payload = row[0]
        try:
            value = _fjson.loads(self._decode_raw(payload))
            if int(cver or 0) < CLASSIFIER_VERSION and _is_wall(value):
                self.delete(url, variant)
                return None
            self._hot_put(k, value, created)
            return value, age
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    def _compressor(self) -> Any:
        if not self.compress or self._zstd is None:
            return None
        zc = getattr(self._zlocal, "zc", None)
        if zc is None:
            zc = self._zstd.ZstdCompressor(level=3)
            self._zlocal.zc = zc
        return zc

    def _decompressor(self) -> Any:
        zd = getattr(self._zlocal, "zd", None)
        if zd is None:
            zstd = self._zstd
            if zstd is None:
                import zstandard

                zstd = self._zstd = zstandard
            zd = zstd.ZstdDecompressor()
            self._zlocal.zd = zd
        return zd

    def _decode_raw(self, payload: Any) -> bytes | str:
        """Return raw UTF-8 bytes or str for zero-copy ``orjson.loads``."""
        if isinstance(payload, (bytes, memoryview)):
            raw = bytes(payload)
            if raw.startswith(_ZMAGIC):
                try:
                    return self._decompressor().decompress(raw[len(_ZMAGIC):])
                except Exception as exc:  # noqa: BLE001 -- a rotten row is a miss
                    raise ValueError(str(exc)) from exc
            return raw
        return payload

    def _decode(self, payload: Any) -> str:
        """A row's JSON text: plain TEXT, or a zstd BLOB behind _ZMAGIC.
        Read regardless of the knob, so turning it off strands nothing."""
        raw = self._decode_raw(payload)
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return raw

    def _encode_bytes(self, raw: bytes) -> Any:
        zc = self._compressor()
        if zc is not None and len(raw) >= _ZMIN:
            return _ZMAGIC + zc.compress(raw)
        return raw.decode("utf-8")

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
                with self._mem_lock:
                    for dk in to_drop:
                        self._hot.pop(dk, None)
                with self._db.transaction():
                    for i in range(0, len(to_drop), 100):
                        chunk = to_drop[i:i + 100]
                        placeholders = ",".join("?" * len(chunk))
                        self._db.execute(f"DELETE FROM entries WHERE key IN ({placeholders})", tuple(chunk))
            return len(to_drop)
        except sqlite3.Error as exc:
            self._fail(exc, "evict skipped")
            return 0

    def put(
        self, url: str, value: Any, variant: str = "", tier: int = 0,
        *, verified_clean: bool = False,
    ) -> None:
        if not self.enabled:
            return
        if not verified_clean and _is_wall(value):
            self.delete(url, variant)
            return
        k = _key(url, variant)
        now = time.time()
        self._hot_put(k, value, now)
        if self._backend is not None:
            try:
                raw_json = _fjson.dumps_bytes(
                    {"value": value, "created": now, "tier": tier, "cver": CLASSIFIER_VERSION}
                )
                enc = self._encode_bytes(raw_json)
                blob = enc if isinstance(enc, (bytes, bytearray)) else enc.encode("utf-8")
                # Keep stale entries past TTL for SWR/revalidation windows
                ttl = max(float(self.ttl_s) * 2.0, 3600.0) if self.ttl_s > 0 else None
                self._backend.kv_set("cache", k, blob, ttl_s=ttl)
                with self._mem_lock:
                    self._pending.pop(k, None)
            except Exception as exc:  # noqa: BLE001
                with self._mem_lock:
                    self._pending.pop(k, None)
                self._fail(exc, "backend write dropped")
            return
        if not self._db:
            with self._mem_lock:
                self._pending.pop(k, None)
            return
        try:
            encoded = self._encode_bytes(_fjson.dumps_bytes(value))
            sz = len(encoded) if isinstance(encoded, (bytes, bytearray, memoryview)) else len(encoded.encode("utf-8"))
            with self._db.transaction():
                self._db.execute(
                    "INSERT OR REPLACE INTO entries (key, url, payload, tier, created, size_bytes, cver) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (k, url, encoded, tier, now, sz, CLASSIFIER_VERSION),
                )
            with self._mem_lock:
                self._pending.pop(k, None)
            self._puts += 1
            if self.max_bytes and self._puts % 64 == 0:
                self._evict()
        except sqlite3.Error as exc:
            with self._mem_lock:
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
