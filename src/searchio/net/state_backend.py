"""Pluggable shared-state backend seam for single-node to multi-worker scaling.

Single-node deployments run zero-config on ``SqliteStateBackend`` (WAL +
busy_timeout + atomic lease locks). Multi-worker / multi-tenant clusters can
plug in a Redis or Postgres implementation via :func:`register_state_backend`
and ``SEARCHIO_STATE_BACKEND=<name>`` + ``SEARCHIO_STATE_BACKEND_URL=...``
without changing callers.
"""

from __future__ import annotations

from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any, Callable, Protocol, runtime_checkable

from ..errors import ConfigError
from ._sqlite import LockedConnection


@runtime_checkable
class StateBackend(Protocol):
    """Minimal shared-state contract for caches, counters, and distributed locks."""

    kind: str

    def kv_get(self, namespace: str, key: str) -> bytes | None: ...

    def kv_set(
        self, namespace: str, key: str, value: bytes, *, ttl_s: float | None = None
    ) -> None: ...

    def kv_delete(self, namespace: str, key: str) -> None: ...

    def incr(
        self, namespace: str, key: str, delta: int = 1, *, ttl_s: float | None = None
    ) -> int: ...

    def try_lock(self, name: str, *, ttl_s: float = 30.0) -> str | None: ...

    def release_lock(self, name: str, token: str) -> bool: ...

    def health(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


class MemoryStateBackend:
    """In-process state backend for unit tests and ephemeral workers."""

    kind = "memory"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._kv: dict[tuple[str, str], tuple[bytes, float | None]] = {}
        self._counters: dict[tuple[str, str], tuple[int, float | None]] = {}
        self._leases: dict[str, tuple[str, float]] = {}

    def kv_get(self, namespace: str, key: str) -> bytes | None:
        now = time.time()
        with self._lock:
            hit = self._kv.get((namespace, key))
            if hit is None:
                return None
            val, exp = hit
            if exp is not None and exp <= now:
                self._kv.pop((namespace, key), None)
                return None
            return val

    def kv_set(
        self, namespace: str, key: str, value: bytes, *, ttl_s: float | None = None
    ) -> None:
        exp = (time.time() + float(ttl_s)) if (ttl_s is not None and ttl_s > 0) else None
        with self._lock:
            self._kv[(namespace, key)] = (bytes(value), exp)

    def kv_delete(self, namespace: str, key: str) -> None:
        with self._lock:
            self._kv.pop((namespace, key), None)

    def incr(
        self, namespace: str, key: str, delta: int = 1, *, ttl_s: float | None = None
    ) -> int:
        now = time.time()
        with self._lock:
            cur, exp = self._counters.get((namespace, key), (0, None))
            if exp is not None and exp <= now:
                cur, exp = 0, None
            new_val = cur + int(delta)
            if ttl_s is not None and ttl_s > 0 and exp is None:
                exp = now + float(ttl_s)
            self._counters[(namespace, key)] = (new_val, exp)
            return new_val

    def try_lock(self, name: str, *, ttl_s: float = 30.0) -> str | None:
        now = time.time()
        with self._lock:
            cur = self._leases.get(name)
            if cur is not None and cur[1] > now:
                return None
            tok = secrets.token_hex(12)
            self._leases[name] = (tok, now + max(0.1, float(ttl_s)))
            return tok

    def release_lock(self, name: str, token: str) -> bool:
        with self._lock:
            cur = self._leases.get(name)
            if cur is not None and cur[0] == token:
                del self._leases[name]
                return True
            return False

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {"ok": True, "kind": self.kind, "keys": len(self._kv)}

    def close(self) -> None:
        with self._lock:
            self._kv.clear()
            self._counters.clear()
            self._leases.clear()


class SqliteStateBackend:
    """Zero-config local SQLite state backend (WAL, busy_timeout, atomic leases)."""

    kind = "sqlite"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db = LockedConnection(conn)
        with self._db.transaction():
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS state_kv ("
                "ns TEXT NOT NULL, k TEXT NOT NULL, v BLOB NOT NULL, "
                "expires REAL, PRIMARY KEY (ns, k))"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS state_counters ("
                "ns TEXT NOT NULL, k TEXT NOT NULL, v INTEGER NOT NULL, "
                "expires REAL, PRIMARY KEY (ns, k))"
            )
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS state_locks ("
                "name TEXT PRIMARY KEY, token TEXT NOT NULL, expires REAL NOT NULL)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_state_kv_exp ON state_kv (expires)"
            )

    def kv_get(self, namespace: str, key: str) -> bytes | None:
        now = time.time()
        row = self._db.execute(
            "SELECT v, expires FROM state_kv WHERE ns = ? AND k = ?",
            (namespace, key),
        ).fetchone()
        if row is None:
            return None
        val, exp = row
        if exp is not None and float(exp) <= now:
            self.kv_delete(namespace, key)
            return None
        return bytes(val)

    def kv_set(
        self, namespace: str, key: str, value: bytes, *, ttl_s: float | None = None
    ) -> None:
        exp = (time.time() + float(ttl_s)) if (ttl_s is not None and ttl_s > 0) else None
        with self._db.transaction():
            self._db.execute(
                "INSERT OR REPLACE INTO state_kv (ns, k, v, expires) VALUES (?, ?, ?, ?)",
                (namespace, key, sqlite3.Binary(bytes(value)), exp),
            )

    def kv_delete(self, namespace: str, key: str) -> None:
        with self._db.transaction():
            self._db.execute(
                "DELETE FROM state_kv WHERE ns = ? AND k = ?", (namespace, key)
            )

    def incr(
        self, namespace: str, key: str, delta: int = 1, *, ttl_s: float | None = None
    ) -> int:
        now = time.time()
        with self._db.transaction():
            row = self._db.execute(
                "SELECT v, expires FROM state_counters WHERE ns = ? AND k = ?",
                (namespace, key),
            ).fetchone()
            cur = 0
            exp: float | None = None
            if row is not None:
                cur, exp = int(row[0]), (float(row[1]) if row[1] is not None else None)
                if exp is not None and exp <= now:
                    cur, exp = 0, None
            new_val = cur + int(delta)
            if ttl_s is not None and ttl_s > 0 and exp is None:
                exp = now + float(ttl_s)
            self._db.execute(
                "INSERT OR REPLACE INTO state_counters (ns, k, v, expires) VALUES (?, ?, ?, ?)",
                (namespace, key, new_val, exp),
            )
            return new_val

    def try_lock(self, name: str, *, ttl_s: float = 30.0) -> str | None:
        now = time.time()
        tok = secrets.token_hex(12)
        exp = now + max(0.1, float(ttl_s))
        with self._db.transaction():
            self._db.execute(
                "DELETE FROM state_locks WHERE name = ? AND expires <= ?",
                (name, now),
            )
            cur = self._db.execute(
                "INSERT OR IGNORE INTO state_locks (name, token, expires) VALUES (?, ?, ?)",
                (name, tok, exp),
            )
            return tok if cur.rowcount == 1 else None

    def release_lock(self, name: str, token: str) -> bool:
        with self._db.transaction():
            cur = self._db.execute(
                "DELETE FROM state_locks WHERE name = ? AND token = ?",
                (name, token),
            )
            return cur.rowcount == 1

    def health(self) -> dict[str, Any]:
        try:
            self._db.execute("SELECT 1").fetchone()
            return {"ok": True, "kind": self.kind, "path": str(self.path)}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "kind": self.kind, "error": str(exc)[:120]}

    def close(self) -> None:
        self._db.close()


BackendFactory = Callable[..., StateBackend]
_REGISTRY: dict[str, BackendFactory] = {}


def register_state_backend(name: str, factory: BackendFactory) -> None:
    """Register a custom cluster state backend (e.g. ``'redis'``, ``'postgres'``)."""
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("backend name must be non-empty")
    _REGISTRY[key] = factory


def build_state_backend(
    kind: str = "sqlite", *, state_dir: str | Path = ".", url: str = ""
) -> StateBackend:
    """Construct the configured :class:`StateBackend`."""
    k = (kind or "sqlite").strip().lower()
    if k in _REGISTRY:
        return _REGISTRY[k](state_dir=state_dir, url=url)
    if k == "sqlite":
        return SqliteStateBackend(Path(state_dir) / "state.sqlite")
    if k == "memory":
        return MemoryStateBackend()
    raise ConfigError(
        f"unknown state_backend {k!r}: built-ins are 'sqlite' and 'memory'; "
        "register cluster backends (e.g. redis/postgres) via register_state_backend()"
    )
