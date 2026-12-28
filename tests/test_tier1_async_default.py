"""Default-off regression tests for native curl_cffi tier-1 session crashes."""

from __future__ import annotations

from unittest.mock import AsyncMock

from searchio.config import Settings
from searchio.net.ladder import Ladder


class _FakeHeaders(dict):
    def get_list(self, name: str) -> list[str]:
        return []


class _FakeResponse:
    def __init__(self, url: str) -> None:
        self.status_code = 200
        self.url = url
        self.headers = _FakeHeaders({"content-type": "text/html; charset=utf-8"})
        self._searchio_body = b"<html><body>ok</body></html>"

    def close(self) -> None:
        pass


def test_tier1_defaults_off(monkeypatch, tmp_path):
    monkeypatch.delenv("SEARCHIO_TIER1_POOL", raising=False)
    monkeypatch.delenv("SEARCHIO_TIER1_ASYNC", raising=False)
    s = Settings(_env_file=None, state_dir=str(tmp_path))
    assert s.tier1_pool is False
    assert s.tier1_async is False


def test_tier1_explicit_opt_ins(monkeypatch, tmp_path):
    monkeypatch.delenv("SEARCHIO_TIER1_POOL", raising=False)
    monkeypatch.delenv("SEARCHIO_TIER1_ASYNC", raising=False)
    s_pool = Settings(_env_file=None, state_dir=str(tmp_path), tier1_pool=True)
    assert s_pool.tier1_pool is True and s_pool.tier1_async is False

    s_async = Settings(_env_file=None, state_dir=str(tmp_path), tier1_async=True)
    assert s_async.tier1_async is True and s_async.tier1_pool is False

    monkeypatch.setenv("SEARCHIO_TIER1_POOL", "true")
    monkeypatch.setenv("SEARCHIO_TIER1_ASYNC", "true")
    s_env = Settings(_env_file=None, state_dir=str(tmp_path))
    assert s_env.tier1_pool is True and s_env.tier1_async is True

    monkeypatch.setenv("SEARCHIO_TIER1_POOL", "false")
    monkeypatch.setenv("SEARCHIO_TIER1_ASYNC", "false")
    s_env_off = Settings(_env_file=None, state_dir=str(tmp_path))
    assert s_env_off.tier1_pool is False and s_env_off.tier1_async is False


async def test_default_tier1_uses_one_shot_request_not_reused_sessions(monkeypatch, tmp_path):
    from curl_cffi import requests as cffi_requests

    monkeypatch.delenv("SEARCHIO_TIER1_POOL", raising=False)
    monkeypatch.delenv("SEARCHIO_TIER1_ASYNC", raising=False)
    lad = Ladder(Settings(
        _env_file=None, state_dir=str(tmp_path), respect_robots=False,
    ))
    async_spy = AsyncMock(side_effect=AssertionError("_tier1_async must not run by default"))
    def pool_spy(*args, **kwargs):
        raise AssertionError("_pooled_get must not run by default")
    monkeypatch.setattr(lad, "_tier1_async", async_spy)
    monkeypatch.setattr(lad, "_pooled_get", pool_spy)
    one_shot_calls: list[str] = []

    def fake_get(url, **kw):
        one_shot_calls.append(url)
        return _FakeResponse(url)

    monkeypatch.setattr(cffi_requests, "get", fake_get)
    try:
        status, _headers, body, _ct, final_url = await lad._tier1(
            "http://127.0.0.1:8765/page", session=None
        )
        assert status == 200 and "ok" in body and final_url == "http://127.0.0.1:8765/page"
        assert one_shot_calls == ["http://127.0.0.1:8765/page"]
        async_spy.assert_not_awaited()
        assert lad._async_cffi == {}
        assert lad._cffi_sessions == []
    finally:
        await lad.close()


async def test_explicit_pool_opt_in_routes_to_pooled_get(monkeypatch, tmp_path):
    from curl_cffi import requests as cffi_requests

    lad = Ladder(Settings(
        _env_file=None, state_dir=str(tmp_path), respect_robots=False,
        tier1_pool=True,
    ))
    async_spy = AsyncMock(side_effect=AssertionError("_tier1_async must not run"))
    monkeypatch.setattr(lad, "_tier1_async", async_spy)
    one_shot_spy = lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("one-shot get must not run when tier1_pool=True")
    )
    monkeypatch.setattr(cffi_requests, "get", one_shot_spy)
    pool_calls: list[str] = []

    def fake_pooled_get(url, target, cap, **kw):
        pool_calls.append(url)
        return _FakeResponse(url)

    monkeypatch.setattr(lad, "_pooled_get", fake_pooled_get)
    try:
        status, _headers, body, _ct, _url = await lad._tier1(
            "http://127.0.0.1:8765/pooled", session=None
        )
        assert status == 200 and "ok" in body
        assert pool_calls == ["http://127.0.0.1:8765/pooled"]
        async_spy.assert_not_awaited()
    finally:
        await lad.close()


async def test_explicit_async_opt_in_alone_routes_to_tier1_async(monkeypatch, tmp_path):
    lad = Ladder(Settings(
        _env_file=None, state_dir=str(tmp_path), respect_robots=False,
        tier1_async=True,
    ))
    assert lad.s.tier1_pool is False
    expected = (200, {"content-type": "text/html"}, "opt-in", "text/html", "http://127.0.0.1:8765/a")
    async_spy = AsyncMock(return_value=expected)
    monkeypatch.setattr(lad, "_tier1_async", async_spy)
    try:
        out = await lad._tier1("http://127.0.0.1:8765/a", session=None)
        assert out == expected
        async_spy.assert_awaited_once()
    finally:
        await lad.close()
