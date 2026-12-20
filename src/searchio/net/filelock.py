"""Small cross-process file lock used by the login credential store.

Atomic rename protects a file from torn writes. It does not protect a
read-modify-write sequence from a second process. This lock covers that whole
sequence on Windows and POSIX. Lock files contain no secret and are not removed
on unlock, which avoids unlink/recreate races.
"""

from __future__ import annotations

import os
import time
from pathlib import Path


class InterProcessLock:
    """An exclusive, re-openable file lock with a bounded wait."""

    def __init__(self, path: Path | str, timeout_s: float = 30.0) -> None:
        self.path = Path(path)
        self.timeout_s = timeout_s
        self._handle = None

    def __enter__(self) -> "InterProcessLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.path, flags, 0o600)
        handle = os.fdopen(fd, "a+b")
        self._handle = handle
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            deadline = time.monotonic() + self.timeout_s
            while True:
                try:
                    self._lock(handle)
                    return self
                except (OSError, BlockingIOError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out waiting for lock {self.path.name}") from None
                    time.sleep(0.05)
        except BaseException:
            handle.close()
            self._handle = None
            raise

    def __exit__(self, _type, _value, _traceback) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            self._unlock(handle)
        finally:
            handle.close()

    @staticmethod
    def _lock(handle) -> None:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    @staticmethod
    def _unlock(handle) -> None:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
