"""Fast JSON helpers backed by ``orjson`` when installed, else stdlib ``json``."""

from __future__ import annotations

import json
from typing import Any

try:
    import orjson as _orjson
except ImportError:  # pragma: no cover - optional accelerator
    _orjson = None

HAS_ORJSON: bool = _orjson is not None


def loads(data: str | bytes | bytearray | memoryview) -> Any:
    """Decode UTF-8 JSON bytes or text using ``orjson`` when available."""
    if _orjson is not None:
        try:
            return _orjson.loads(data)
        except Exception as exc:  # noqa: BLE001 -- normalize to ValueError like stdlib json
            raise ValueError(str(exc)) from exc
    if isinstance(data, (bytes, bytearray, memoryview)):
        return json.loads(bytes(data).decode("utf-8"))
    return json.loads(data)


def dumps_bytes(obj: Any) -> bytes:
    """Encode ``obj`` to UTF-8 JSON bytes."""
    if _orjson is not None:
        try:
            return _orjson.dumps(obj, default=str)
        except Exception:  # noqa: BLE001 -- e.g. non-str dict keys
            pass
    return json.dumps(obj, default=str, separators=(",", ":")).encode("utf-8")


def dumps(obj: Any) -> str:
    """Encode ``obj`` to a compact JSON string."""
    if _orjson is not None:
        try:
            return _orjson.dumps(obj, default=str).decode("utf-8")
        except Exception:  # noqa: BLE001 -- e.g. non-str dict keys
            pass
    return json.dumps(obj, default=str, separators=(",", ":"))
