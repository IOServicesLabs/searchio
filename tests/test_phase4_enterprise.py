"""Phase 4 tests: instance-scoped DNS cache, configurable SSRF/egress policy,
multi-tenant isolation, WarmPool proxy credential redaction & egress scoping,
HTTP server auth/readiness/observability, and pluggable StateBackend seam."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from searchio import config as cfg_mod, server as server_mod
from searchio.config import Settings
from searchio.engine import Engine
from searchio.errors import ConfigError, TargetRefused
from searchio.forms import FormManager, MAX_TABS, _Tab
from searchio.leanread import alternate_template, markdown_alternate
from searchio.models import Doc
from searchio.net import ladder as ladder_mod
from searchio.net.clearance import ClearanceStore
from searchio.net.ladder import Ladder, _CUR_NET_CTX, _FETCH_SESSION, _refused_target, _resolve_checked
from searchio.net.state_backend import (
    MemoryStateBackend,
    SqliteStateBackend,
    StateBackend,
    build_state_backend,
    register_state_backend,
)
from searchio.net.warmpool import HARD_HOST_SESSIONS, WarmPool, egress_label


# ── 1. Instance-scoped DNS cache & defaults ──────────────────────────────────


def test_phase4_settings_defaults():
    s = Settings()
    assert s.dns_cache_ttl_s == 60.0
    assert s.allow_private_networks is True
    assert s.warm_pool_max_cold_launches == 2
    assert s.server_api_key == ""
    assert s.state_backend == "sqlite"


async def test_ladder_dns_cache_is_instance_scoped(tmp_path, monkeypatch):
    calls, ip = {"n": 0}, {"v": "93.184.216.34"}

    def fake_gai(host, port, *args):
        calls["n"] += 1
        return [(2, 1, 6, "", (ip["v"], port))]

    monkeypatch.setattr(ladder_mod.socket, "getaddrinfo", fake_gai)
    l1 = Ladder(Settings(state_dir=str(tmp_path / "l1"), dns_cache_ttl_s=60.0))
    l2 = Ladder(Settings(state_dir=str(tmp_path / "l2"), dns_cache_ttl_s=60.0))
    try:
        assert ladder_mod._DNS_TTL[0] == 0.0
        tok1 = _CUR_NET_CTX.set(l1._net_ctx)
        try:
            assert _resolve_checked("isolated.example", 443) == _resolve_checked("isolated.example", 443)
        finally:
            _CUR_NET_CTX.reset(tok1)
        assert calls["n"] == 1

        ip["v"] = "93.184.216.35"
        tok2 = _CUR_NET_CTX.set(l2._net_ctx)
        try:
            r3 = _resolve_checked("isolated.example", 443)
        finally:
            _CUR_NET_CTX.reset(tok2)
        assert calls["n"] == 2 and r3[0][4][0] == "93.184.216.35"
        assert ("isolated.example", 443) not in ladder_mod._DNS_CACHE
    finally:
        await l1.close()
        await l2.close()


# ── 2. Configurable SSRF & Egress Policy ─────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080/admin", "http://[::1]:8080/", "http://localhost:9222/json",
        "http://api.localhost/secret", "http://printer.local/", "http://metadata.google.internal/",
        "http://10.0.0.1/", "http://172.16.5.4/", "http://192.168.1.1/",
        "http://100.64.0.1/", "http://[fc00::1]/", "http://[fd12:3456::1]/",
        "http://[::ffff:127.0.0.1]/", "http://[::ffff:10.0.0.5]/",
        "http://169.254.169.254/latest/meta-data/",
    ],
)
def test_strict_ssrf_blocks_private_loopback_cgnat_ula(url):
    assert _refused_target(url, allow_private=False) is not None


async def test_ssrf_public_allowed_rebinding_blocked_and_leanread_same_origin(tmp_path, monkeypatch):
    assert _refused_target("https://93.184.216.34/", allow_private=False) is None
    assert _refused_target("http://127.0.0.1:8080/", allow_private=True) is None
    assert _refused_target("http://169.254.169.254/", allow_private=True) is not None

    monkeypatch.setattr(
        ladder_mod.socket, "getaddrinfo",
        lambda host, port, *a: [(2, 1, 6, "", ("10.20.30.40", port))],
    )
    lad = Ladder(Settings(
        state_dir=str(tmp_path), allow_private_networks=False,
        proxy="http://proxy.example:8080", respect_robots=False,
    ))
    try:
        with pytest.raises(TargetRefused):
            await lad.fetch("http://127.0.0.1:8080/", use_cache=False)
        with pytest.raises(TargetRefused, match="private:10.20.30.40"):
            await lad._check_hop_hook(httpx.Request("GET", "https://rebind.example/secret"))
    finally:
        await lad.close()

    page = "https://docs.example.com/guide/start"
    bad = '<html><head><link rel="alternate" type="text/markdown" href="http://127.0.0.1:8080/guide/start.md"></head></html>'
    good = '<html><head><link rel="alternate" type="text/markdown" href="/guide/start.md"></head></html>'
    assert markdown_alternate(page, bad) is None
    assert alternate_template(page, "https://evil.com/guide/start.md") is None
    assert alternate_template(page, markdown_alternate(page, good)) == "https://docs.example.com{path}.md"


# ── 3. Multi-tenant isolation & tab backpressure ─────────────────────────────


async def test_multi_tenant_memo_clearance_and_form_tabs(tmp_path):
    # Engine._read_memo isolation
    eng = Engine(Settings(state_dir=str(tmp_path)))
    try:
        for tenant, title in (("tenant_a", "Alice"), ("tenant_b", "Bob")):
            tok = _FETCH_SESSION.set(tenant)
            try:
                eng._memo_put("https://app.example/me", "same", Doc(url="https://app.example/me", title=title))
            finally:
                _FETCH_SESSION.reset(tok)
        assert eng._read_memo[("tenant_a", "https://app.example/me")][1].title == "Alice"
        assert eng._read_memo[("tenant_b", "https://app.example/me")][1].title == "Bob"
    finally:
        await eng.close()

    # ClearanceStore tenant + parent-scope isolation
    store = ClearanceStore(tmp_path / "cl.sqlite", enabled=True, domain_scope=True)
    try:
        store.put("api.shop.example", {"cf_clearance": "tok_a"}, "UA-A",
                  scoped={"shop.example": {"cf_clearance": "tok_a"}}, tenant="tenant_a")
        store.put("api.shop.example", {"cf_clearance": "tok_b"}, "UA-B", tenant="tenant_b")
        assert store.get("www.shop.example", tenant="tenant_a").cookies["cf_clearance"] == "tok_a"
        assert store.get("www.shop.example", tenant="tenant_b") is None
        assert store.get("api.shop.example") is None
        store.drop("api.shop.example", tenant="tenant_b")
        assert store.get("api.shop.example", tenant="tenant_b") is None
        assert store.get("api.shop.example", tenant="tenant_a").cookies["cf_clearance"] == "tok_a"
    finally:
        store.close()

    # FormManager owner isolation + strict MAX_TABS backpressure
    client = SimpleNamespace(backend_kind=AsyncMock(return_value="patchright"), call=AsyncMock(return_value={"ok": True}))
    fm = FormManager(client_for=lambda: client, keepalive_s=0)
    try:
        rec_a, _ = await fm._enter("https://example.com/a", "", False, owner="tenant_a")
        assert rec_a is not None
        assert (await fm._enter("", rec_a.id, False, owner="tenant_b"))[0] is None
        assert (await fm.close_tab(rec_a.id, owner="tenant_b"))["ok"] is False
        assert (await fm.close_tab(rec_a.id, owner="tenant_a"))["ok"] is True

        for i in range(MAX_TABS):
            t = _Tab(id=f"busy-{i}", client=client, last_used=float(i), touched=float(i))
            await t.lock.acquire()
            fm._tabs[t.id] = t
        over, err = await fm._enter("https://example.com/overflow", "", False)
        assert over is None and "busy" in err["error"] and len(fm._tabs) == MAX_TABS
    finally:
        for t in list(fm._tabs.values()):
            if t.lock.locked():
                t.lock.release()
        await fm.close()


# ── 4. WarmPool credential redaction, egress scoping & cold-launch cap ───────


async def test_warmpool_redacts_proxy_creds_scopes_refuses_and_caps_launches(tmp_path):
    p1 = "http://user1:super_secret_pw_1@proxy1.example:8080"
    p2 = "http://user2:super_secret_pw_2@proxy2.example:8080"
    active, peak = 0, 0

    async def _slow_ensure():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03)
        active -= 1

    def _launcher(sess):
        return SimpleNamespace(
            proxy=sess.proxy, ensure=_slow_ensure,
            call=AsyncMock(return_value={"ok": True}), close=AsyncMock(),
        )

    s = Settings(
        state_dir=str(tmp_path), warm_pool_size=HARD_HOST_SESSIONS + 2,
        warm_pool_proxies=[p1, p2], warm_pool_auto=False, warm_pool_max_cold_launches=2,
    )
    pool = WarmPool(s, launcher=_launcher)
    try:
        now = time.time()
        p1_sessions = [pool._create(now, limit=HARD_HOST_SESSIONS + 2, proxy=p1) for _ in range(HARD_HOST_SESSIONS)]
        s_p2 = pool._create(now, limit=HARD_HOST_SESSIONS + 2, proxy=p2)
        assert p1_sessions[0].proxy == p1 and s_p2.proxy == p2

        raw_proxies = [r[0] for r in pool._store.read("SELECT proxy FROM sessions")]
        assert all("super_secret_pw" not in p for p in raw_proxies)
        assert {egress_label(p1), egress_label(p2)}.issubset(set(raw_proxies))

        for sess in p1_sessions:
            pool._store.write(
                "INSERT INTO hosts (session_id, host, last_wall, walls, wall_spec) VALUES (?, ?, ?, 1, 0)",
                (sess.id, "wall.example", now),
            )
        assert pool.refuses("wall.example", egress=egress_label(p1)) is True
        assert pool.refuses("wall.example", egress=egress_label(p2)) is False
        assert pool.refuses("wall.example") is False

        await asyncio.gather(*(pool._open(sess, budget_s=5.0) for sess in (*p1_sessions, s_p2)))
        assert peak <= 2
    finally:
        await pool.close()


# ── 5. HTTP Server Auth, Readiness, Request-ID, JSON Logs & StateBackend ─────


async def test_http_server_auth_readyz_request_id_and_json_logs(tmp_path, monkeypatch, caplog):
    s = Settings(
        state_dir=str(tmp_path), warmup_on_start=False, warm_pool_size=0,
        server_api_key="ent-key-12345", server_json_logs=True,
    )
    eng = Engine(s)
    monkeypatch.setattr(server_mod, "_engine", eng)
    monkeypatch.setattr(cfg_mod, "_settings", s)

    transport = httpx.ASGITransport(app=server_mod.app)
    try:
        with caplog.at_level(logging.INFO, logger="searchio.http"):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r_health = await client.get("/healthz", headers={"X-Request-Id": "req-abc-1"})
                assert r_health.status_code == 200 and r_health.headers["x-request-id"] == "req-abc-1"

                r_ready = await client.get("/readyz")
                assert r_ready.status_code == 200 and r_ready.json()["ready"] is True

                assert (await client.get("/stats")).status_code == 401
                assert (await client.get("/stats", headers={"Authorization": "Bearer wrong"})).status_code == 401
                assert (await client.get("/stats", headers={"Authorization": "Bearer ent-key-12345"})).status_code == 200
                assert (await client.get("/stats", headers={"X-API-Key": "ent-key-12345"})).status_code == 200

        logs = [json.loads(rec.message) for rec in caplog.records if rec.name == "searchio.http"]
        assert any(r["path"] == "/stats" and r["status"] == 200 and "elapsed_ms" in r for r in logs)
    finally:
        await eng.close()
        monkeypatch.setattr(server_mod, "_engine", None)


def test_state_backend_sqlite_memory_and_custom_registry(tmp_path):
    for backend in (SqliteStateBackend(tmp_path / "state.sqlite"), MemoryStateBackend()):
        assert isinstance(backend, StateBackend)
        try:
            assert backend.health()["ok"] is True
            backend.kv_set("ns", "k1", b"val1", ttl_s=60.0)
            assert backend.kv_get("ns", "k1") == b"val1"
            backend.kv_delete("ns", "k1")
            assert backend.kv_get("ns", "k1") is None

            backend.kv_set("ns", "short", b"bye", ttl_s=0.03)
            time.sleep(0.05)
            assert backend.kv_get("ns", "short") is None

            assert backend.incr("rl", "host", 1, ttl_s=60.0) == 1
            assert backend.incr("rl", "host", 4, ttl_s=60.0) == 5

            tok = backend.try_lock("warm:ws-1", ttl_s=5.0)
            assert tok is not None and backend.try_lock("warm:ws-1", ttl_s=5.0) is None
            assert backend.release_lock("warm:ws-1", "wrong") is False
            assert backend.release_lock("warm:ws-1", tok) is True
            assert backend.try_lock("warm:ws-1", ttl_s=5.0) is not None
        finally:
            backend.close()

    with pytest.raises(ConfigError, match="register_state_backend"):
        build_state_backend("redis", state_dir=tmp_path)
    register_state_backend("custom_test", lambda **kw: MemoryStateBackend())
    custom = build_state_backend("custom_test", state_dir=tmp_path)
    assert custom.kind == "memory"
    custom.close()
