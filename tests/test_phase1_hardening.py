"""Phase 1 hardening tests: security, process lifecycle, shutdown & concurrency races."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import searchio.mcp as mcp_mod
from searchio.config import Settings, get_settings, set_settings
from searchio.errors import LoginHandoffError, SidecarUnavailable
from searchio.models import Doc, Query
from searchio.net import credcrypt
from searchio.net import sidecar as sidecar_mod
from searchio.net.ladder import Ladder
from searchio.net.login_handoff import PatchrightDriver, apply_to_engine
from searchio.net.robots import RobotsCache
from searchio.net.sidecar import SidecarClient, _WinJob
from searchio.providers.base import Provider
from searchio.router import Registry, Router


def _stub_engine(**overrides):
    base = {
        "stats": lambda: {"ok": True},
        "pool_status": lambda: {"ready": 0},
        "login_status": lambda site: {"site": site},
        "flow_patch": lambda *a, **k: {"ok": True},
        "close": AsyncMock(),
    }
    base.update(overrides)
    return SimpleNamespace(**base)


# ── 1. MCP Auth, Secret Leak & Shutdown ──────────────────────────────────────


class TestMcpSecurityAndLifecycle:
    async def test_health_resource_never_leaks_static_secret(self, monkeypatch):
        monkeypatch.setattr(mcp_mod, "_gate", mcp_mod.PaymentGate("static:super-secret-token-123"))
        monkeypatch.setattr(mcp_mod, "_ENGINE", _stub_engine())
        res = await mcp_mod.build_server().read_resource("searchio://health")
        text = res[0].content if isinstance(res, list) else str(res)
        assert "super-secret-token-123" not in text
        data = json.loads(text)
        assert data["ok"] is True and data["payment"] == "static"

    @pytest.mark.parametrize("spec", ("static:", "unknown:tok", "x402", "bogus"))
    async def test_payment_gate_fails_closed(self, spec):
        gate = mcp_mod.PaymentGate(spec)
        assert gate.enabled is True
        with pytest.raises(mcp_mod.PaymentRequired):
            await gate.verify("search", "Bearer anything")

    async def test_payment_gate_guards_all_tools(self, monkeypatch):
        monkeypatch.setattr(mcp_mod, "_gate", mcp_mod.PaymentGate("static:right-secret"))
        monkeypatch.delenv("SEARCHIO_MCP_BEARER", raising=False)
        monkeypatch.setattr(mcp_mod, "_ENGINE", _stub_engine())
        monkeypatch.setattr(
            mcp_mod, "get_settings",
            lambda: Settings(sidecar_autostart=False, flows_enabled=True),
        )
        srv = mcp_mod.build_server()
        for tool_name, args in (
            ("stats", {}),
            ("session_pool", {"warm": 0}),
            ("site_login", {"site": "example.com", "status_only": True}),
            ("flow", {"action": "patch", "name": "f", "step": 1, "patch": {"delete": True}}),
        ):
            with pytest.raises(Exception) as exc:
                await srv.call_tool(tool_name, args)
            assert "payment" in str(exc.value).lower() or "402" in str(exc.value)

    async def test_warm_lifespan_closes_engine_inside_active_loop(self, monkeypatch):
        closed = []

        async def _close():
            closed.append(asyncio.get_running_loop().is_running())

        monkeypatch.setattr(mcp_mod, "_ENGINE", _stub_engine(close=_close))
        monkeypatch.setattr(
            mcp_mod, "get_settings",
            lambda: Settings(warmup_on_start=False, warm_pool_size=0, sidecar_autostart=False),
        )
        async with mcp_mod._warm_lifespan(None):
            assert mcp_mod._ENGINE is not None
        assert closed == [True] and mcp_mod._ENGINE is None


# ── 2. Path Safety, Vault Lock & Dockerfile ──────────────────────────────────


class TestPathAndBuildSecurity:
    async def test_forms_screenshot_blocks_traversal_and_confines_to_dir(self, tmp_path):
        from searchio.forms import FormManager

        async def _call(verb, params=None, **kw):
            return {"ok": True, "path": params["path"]} if verb == "screenshot" else {"ok": True}

        client = SimpleNamespace(backend_kind=AsyncMock(return_value="patchright"), call=_call)
        shots = tmp_path / "shots"
        shots.mkdir()
        fm = FormManager(client_for=lambda: client, screenshot_dir=str(shots), keepalive_s=0)
        rec = SimpleNamespace(id="t1", client=client, lease=None)

        p, err = await fm._shoot(rec, "../escape.png")
        assert p == "" and ".." in err
        p, err = await fm._shoot(rec, "bad\x00.png")
        assert p == "" and err
        p, err = await fm._shoot(rec, str(tmp_path / "outside.png"))
        assert p == "" and "forms_screenshot_dir" in err
        p, err = await fm._shoot(rec, "sub/ok.png")
        assert err == "" and Path(p).resolve().is_relative_to(shots.resolve())

    async def test_apply_to_engine_rejects_traversal_and_confines_allowed_dir(self, tmp_path):
        sc = SimpleNamespace(
            call=AsyncMock(side_effect=lambda v, p=None: {"ok": True, "path": (p or {}).get("path")})
        )
        with pytest.raises(LoginHandoffError, match="traversal"):
            await apply_to_engine(sc, {"cookies": []}, save_path="../evil.json")
        allowed = tmp_path / "sessions"
        allowed.mkdir()
        with pytest.raises(LoginHandoffError, match="allowed_dir"):
            await apply_to_engine(
                sc, {"cookies": []}, save_path=str(tmp_path / "other.json"), allowed_dir=allowed
            )
        out = await apply_to_engine(sc, {"cookies": []}, save_path="ok.json", allowed_dir=allowed)
        assert Path(out["saved"]["path"]).resolve().is_relative_to(allowed.resolve())

    def test_vault_lock_not_in_shared_tempdir_and_dockerfile_enables_impersonate(self):
        assert credcrypt._vault_lock_path().parent != Path(tempfile.gettempdir())
        df = (Path(__file__).parents[1] / "Dockerfile").read_text(encoding="utf-8")
        assert "ARG ENGINE_FEATURES=impersonate" in df
        assert '--features "${ENGINE_FEATURES}"' in df


# ── 3. Sidecar Lifecycle, Job Objects, Killpg & Port Hijack ──────────────────


class TestSidecarLifecycleAndIsolation:
    @pytest.mark.skipif(sys.platform != "win32", reason="Win32 Job Object test")
    def test_win32_job_object_kills_parent_and_grandchild_fast(self, tmp_path):
        pid_file = tmp_path / "grandchild.pid"
        code = (
            "import subprocess, sys, time; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_file)!r}, 'w').write(str(p.pid)); time.sleep(60)"
        )
        job = _WinJob.create()
        assert job is not None
        proc = subprocess.Popen([sys.executable, "-c", code])
        assert job.assign(proc) is True
        try:
            deadline = time.monotonic() + 5.0
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert pid_file.exists(), "grandchild did not start"
            grand_pid = int(pid_file.read_text().strip())

            t0 = time.perf_counter()
            assert job.terminate_and_close(proc.pid) is True
            proc.wait(timeout=3)
            assert (time.perf_counter() - t0) < 1.0

            from searchio.net.warmpool import _pid_alive_windows

            time.sleep(0.1)
            assert _pid_alive_windows(grand_pid) is False
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3)

    def test_posix_kill_tree_uses_killpg_and_escalates_on_timeout(self, monkeypatch):
        monkeypatch.setattr(sidecar_mod.sys, "platform", "linux")
        sigs = []
        monkeypatch.setattr(sidecar_mod.os, "killpg", lambda pid, sig: sigs.append((pid, sig)), raising=False)
        waits = [0]

        def _wait(timeout=None):
            waits[0] += 1
            if waits[0] == 1:
                raise subprocess.TimeoutExpired("cmd", 10)
            return 0

        proc = SimpleNamespace(pid=9876, terminate=lambda: None, kill=lambda: None, wait=_wait)
        sidecar_mod._kill_tree(proc)
        assert sigs[0] == (9876, signal.SIGTERM)
        assert sigs[1] == (9876, getattr(signal, "SIGKILL", signal.SIGTERM))

    async def test_adopt_existing_false_rerolls_port_instead_of_hijacking(self, tmp_path):
        script = tmp_path / "fake_sidecar.py"
        script.write_text("# stub")
        sc = SidecarClient(script=str(script), port=44001, autostart=True, adopt_existing=False)
        spawned_urls = []
        sc._healthy = AsyncMock(side_effect=lambda url: url.endswith(":44001"))
        sc._spawn = AsyncMock(side_effect=lambda path, url: spawned_urls.append(url))
        sc._identity_ok = AsyncMock(return_value=True)

        got = await sc.ensure()
        assert not got.endswith(":44001") and spawned_urls == [got] and sc.port != 44001

    async def test_spawn_reaps_process_on_boot_timeout(self, tmp_path, monkeypatch):
        script = tmp_path / "slow_sidecar.py"
        script.write_text("# stub")
        reaped = []
        fake_proc = SimpleNamespace(pid=55555, returncode=None, stderr=None, poll=lambda: None, wait=lambda timeout=None: 0)
        monkeypatch.setattr(sidecar_mod.subprocess, "Popen", lambda *a, **k: fake_proc)
        monkeypatch.setattr(sidecar_mod._WinJob, "create", classmethod(lambda cls: None))
        monkeypatch.setattr(sidecar_mod, "_tree_pids", lambda pid: {pid})
        monkeypatch.setattr(sidecar_mod, "_kill_tree", lambda proc: reaped.append(proc.pid))
        monkeypatch.setattr(sidecar_mod, "_kill_listener_on_port", lambda port, allowed=None: None)

        sc = SidecarClient(script=str(script), port=44002, autostart=True, boot_timeout_s=0.05)
        sc._interpreter = lambda: sys.executable
        sc._healthy = AsyncMock(return_value=False)
        with pytest.raises(SidecarUnavailable):
            await sc._spawn(script, "http://127.0.0.1:44002")
        assert reaped == [55555] and sc._proc is None

    def test_ephemeral_sidecars_autogenerate_unique_tokens_and_disable_adopt(self, tmp_path):
        from searchio.flows import headed_sidecar
        from searchio.login import LoginManager
        from searchio.net.sessions import SessionStore
        from searchio.net.warmpool import WarmPool, WarmSession

        s = Settings(state_dir=tmp_path, sidecar_token="", sidecar_autostart=False)
        hs = headed_sidecar(s, tmp_path / "prof")
        ps = WarmPool(s)._default_launcher(
            WarmSession(id="ws-1", profile_dir=str(tmp_path / "p1"), seed=1, viewport_w=1280, viewport_h=800)
        )
        ls = LoginManager(s, SessionStore("", tmp_path))._launch(tmp_path / "lp", visible=False)
        tokens = [hs.token, ps.token, ls.token]
        assert all(len(t) >= 24 for t in tokens) and len(set(tokens)) == 3
        assert not hs.adopt_existing and not ps.adopt_existing and not ls.adopt_existing

    async def test_forms_enter_releases_warm_lease_on_cancel(self):
        from searchio.forms import FormManager

        released, entered = [], asyncio.Event()

        async def _slow_kind():
            entered.set()
            await asyncio.sleep(10)
            return "patchright"

        client = SimpleNamespace(backend_kind=_slow_kind)
        lease = SimpleNamespace(session_id="ws-cancel", client=client)
        pool = SimpleNamespace(
            acquire=AsyncMock(return_value=lease),
            release=AsyncMock(side_effect=lambda l, o: released.append((l.session_id, o))),
        )
        fm = FormManager(client_for=lambda: client, pool=pool, keepalive_s=0)
        task = asyncio.create_task(fm._enter("https://shop.example/form", "", True))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert released == [("ws-cancel", "error")]

    async def test_patchright_driver_splits_authenticated_proxy(self, monkeypatch):
        captured = {}
        page = SimpleNamespace(goto=AsyncMock())
        ctx = SimpleNamespace(new_page=AsyncMock(return_value=page))
        browser = SimpleNamespace(new_context=AsyncMock(return_value=ctx), close=AsyncMock())

        async def _launch(**kw):
            captured.update(kw)
            return browser

        pw = SimpleNamespace(chromium=SimpleNamespace(launch=_launch), stop=AsyncMock())
        fake_mod = SimpleNamespace(async_playwright=lambda: SimpleNamespace(start=AsyncMock(return_value=pw)))
        monkeypatch.setitem(sys.modules, "patchright", SimpleNamespace(async_api=fake_mod))
        monkeypatch.setitem(sys.modules, "patchright.async_api", fake_mod)

        drv = PatchrightDriver(proxy="http://alice:s3cr3t@proxy.internal:8080")
        await drv.open("https://example.test/login")
        try:
            assert captured["proxy"] == {
                "server": "http://proxy.internal:8080",
                "username": "alice",
                "password": "s3cr3t",
            }
        finally:
            await drv.close()


# ── 4. Concurrency Races & Ladder Close Safety ───────────────────────────────


class TestConcurrencyRacesAndCloseSafety:
    async def test_concurrent_marketplace_calls_do_not_clobber_city(self, tmp_path):
        from searchio.engine import Engine
        from searchio.providers.facebook import FacebookMarketplace

        seen_urls = []

        async def _goto(url, *, tab_id="default", **kw):
            seen_urls.append(url)
            await asyncio.sleep(0.03)
            return {"ok": True, "status": 200}

        eng = Engine(Settings(state_dir=tmp_path, sidecar_autostart=False, robots_policy="off"))
        eng.ladder.sidecar = SimpleNamespace(
            available=True, goto=_goto,
            read_html=AsyncMock(return_value="<html><body></body></html>"),
            call=AsyncMock(return_value={"ok": True}),
            close=AsyncMock(),
        )
        fb = FacebookMarketplace()
        eng.registry.get = lambda name: fb if name == "facebook_marketplace" else None
        try:
            await asyncio.gather(
                eng.find_local_items("f150", city="Austin"),
                eng.find_local_items("f150", city="Seattle"),
            )
            assert any("/marketplace/austin/search" in u for u in seen_urls)
            assert any("/marketplace/seattle/search" in u for u in seen_urls)
            assert fb.city == ""
        finally:
            await eng.close()

    def test_extract_with_listings_packages_is_thread_safe(self):
        from searchio import extract

        html = (
            '<html><body><script>var x = {"vin":"1FTFW1E85NFA12345","name":"2022 Ford F-150",'
            '"price":42000,"packages":["FX4 Off-Road Package"]};</script></body></html>'
        )
        old = get_settings()
        set_settings(Settings(listing_generic=True, listing_packages=False, sidecar_autostart=False))
        try:
            def work(i: int) -> tuple[bool, bool]:
                want = (i % 2 == 0)
                return want, ("pkgs: FX4 Off-Road Package" in extract.with_listings("", html, "https://dealer.test/s", packages=want))

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                assert all(want == got for want, got in ex.map(work, range(40)))
        finally:
            set_settings(old)

    async def test_router_singleflight_superset_does_not_truncate_larger_k(self, tmp_path):
        class _Prov(Provider):
            name = "mock_p"
            intents = frozenset({"web"})

            async def search(self, q: Query, ctx):
                await asyncio.sleep(0.03)
                return [
                    Doc(url=f"https://ex.test/{i}", title=f"Doc {i}", snippet="s", source=self.name, rank=i)
                    for i in range(q.k)
                ]

        s = Settings(
            state_dir=tmp_path, singleflight=True, qcache_k_superset=True, query_cache_ttl_s=60.0,
            sidecar_autostart=False, persist_query_cache=False, persist_health=False, persist_holds=False,
        )
        reg = Registry()
        reg._providers = [_Prov()]
        lad = Ladder(s)
        router = Router(lad, registry=reg, settings=s)
        try:
            t_small = asyncio.create_task(router.search(Query(text="2023 f150 fx4", k=2)))
            await asyncio.sleep(0.01)
            t_large = asyncio.create_task(router.search(Query(text="2023 f150 fx4", k=10)))
            r_small, r_large = await asyncio.gather(t_small, t_large)
            assert len(r_small.docs) == 2 and len(r_large.docs) == 10
        finally:
            await lad.close()

    async def test_auto_login_coalesces_concurrent_wall_hits(self, tmp_path):
        from searchio.login import LoginManager
        from searchio.net.credstore import LoginEntry
        from searchio.net.sessions import SessionStore

        s = Settings(state_dir=tmp_path, sidecar_autostart=False, login_relogin_interval_s=900.0)
        mgr = LoginManager(s, SessionStore("", tmp_path))
        entry = LoginEntry(site="dealer.test", username="u", password="p")
        attempts = []

        async def fake_locked(key, ent, target, **kw):
            attempts.append(key)
            await asyncio.sleep(0.03)
            mgr._state.put(key, last_ok=mgr._clock(), last_reason="ok")
            return {"ok": True, "site": key}

        mgr._login_locked = fake_locked  # type: ignore[method-assign]
        res = await asyncio.gather(*(mgr._auto_login(entry, "login_wall") for _ in range(5)))
        assert len(attempts) == 1 and all(r is True for r in res)

    async def test_robots_cancelling_first_caller_does_not_cancel_waiters(self):
        started, release, fetches = asyncio.Event(), asyncio.Event(), 0

        async def fetch(url: str):
            nonlocal fetches
            fetches += 1
            started.set()
            await release.wait()
            return 200, "User-agent: *\nAllow: /\n"

        rc = RobotsCache(fetch, policy="enforce")
        t1 = asyncio.create_task(rc.check("https://cars.test/1"))
        await started.wait()
        t2 = asyncio.create_task(rc.check("https://cars.test/2"))
        t3 = asyncio.create_task(rc.check("https://cars.test/3"))
        await asyncio.sleep(0.01)

        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        release.set()
        r2, r3 = await asyncio.gather(t2, t3)
        assert fetches == 1 and r2.allowed and r3.allowed

    async def test_ladder_close_closes_idle_cffi_sessions(self, tmp_path):
        lad = Ladder(Settings(state_dir=tmp_path, sidecar_autostart=False, max_tier=0, robots_policy="off"))
        closed = []
        lad._cffi_sessions = [SimpleNamespace(close=lambda: closed.append(True))]
        await lad.close()
        assert closed == [True]
