"""The warm session pool (net/warmpool.py): leases, outcome bookkeeping, the
maintainer's passes, cross-process sharing of one pool directory, and the
``env`` seam on SidecarClient that binds a sidecar to one session's profile.

No browser, no network, no waiting: a fake launcher hands out FakeClients,
the warm and the graceful close are fakes, the clock is advanced by hand and
the injected sleep returns at once.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import sqlite3
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

import searchio.net
from searchio.errors import SidecarUnavailable
from searchio.net import sidecar as sidecar_mod
from searchio.net import warmpool as wp
from searchio.net.sidecar import SidecarClient
from searchio.net.warmpool import WarmLease, WarmPool, WarmSession, WarmSkipped

T0 = 1_800_000_000.0
PROXY = "http://user:s3cret@proxy.example:8080"
PROXY2 = "http://other:pw2@egress.example:3128"
DAY = 86400.0


def make_settings(tmp_path: Path, **over):
    base = dict(
        state_dir=tmp_path / "state",
        warm_pool_size=2,
        warm_pool_max=0,
        warm_pool_auto=False,
        warm_pool_mode="quick",
        warm_pool_tabs=4,
        warm_pool_sites=[],
        warm_pool_hot=0,
        warm_pool_keepalive_s=120.0,
        warm_pool_refresh_h=48.0,
        warm_pool_max_age_d=30.0,
        warm_pool_max_uses=400,
        warm_pool_cooldown_s=3.0,
        warm_pool_wall_ttl_s=21600.0,
        warm_pool_max_blocks=3,
        warm_pool_quarantine_s=21600.0,
        warm_pool_visible=False,
        warm_pool_proxies=[],
        warm_pool_dir="",
        warm_pool_interval_s=60.0,
        warm_pool_warm_budget_s=0.0,
        sidecar_script="",
        sidecar_python="",
        sidecar_token="",
        sidecar_boot_timeout_s=120.0,
        tier2_timeout_s=90.0,
        browser_proxy="",
        proxy="",
    )
    base.update(over)
    return types.SimpleNamespace(**base)


class Report:
    """The reading surface of the warmer's WarmReport."""

    def __init__(self, ok=True, visited=("a.example", "b.example", "c.example"), error="",
                 cookies=41, cookie_domains=17, seed=None, curriculum=1, profile_locked=False,
                 walled=()):
        self.ok = ok
        self.mode = "quick"
        self.visited = list(visited)
        self.walled = list(walled)
        self.failed = []
        self.cookies = cookies
        self.cookie_domains = cookie_domains
        self.curriculum = curriculum
        self.profile_locked = profile_locked
        self.error = error
        if seed is not None:
            self.seed = seed

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class FakeClient:
    def __init__(self, rig: "Rig", session: WarmSession) -> None:
        self.rig = rig
        self.sid = session.id
        self.proxy = session.proxy
        self.autostart = True
        self.calls: list[str] = []
        self.closed = False
        self.health: dict | Exception = {
            "ok": True, "engine": "patchright", "tabs": [], "profile_locked_fallback": False}
        self.boot: dict = {"ok": True, "tab_id": "default"}
        self.ensure_error: Exception | None = None

    async def ensure(self) -> str:
        self.rig.events.append(("ensure", self.sid))
        if self.ensure_error is not None:
            raise self.ensure_error
        return "http://127.0.0.1:1"

    async def call(self, verb: str, params: dict, *, timeout: float | None = None) -> dict:
        self.calls.append(verb)
        if self.closed:
            raise SidecarUnavailable(f"{verb}: connection refused")
        if verb == "health":
            if isinstance(self.health, Exception):
                raise self.health
            return dict(self.health)
        if verb == "new_tab":
            return dict(self.boot)
        return {"ok": True}

    async def close(self) -> None:
        self.closed = True
        self.rig.events.append(("close", self.sid))


class Rig:
    """One pool directory, a hand-driven clock, and a record of what the
    pool did to its browsers."""

    def __init__(self, tmp_path: Path, **over) -> None:
        self.now = T0
        self.events: list[tuple[str, str]] = []
        self.clients: list[FakeClient] = []
        self.slept: list[float] = []
        self.modes: list[str] = []
        self.reports: list = []  # queued warm outcomes; empty means an ok report
        self.prepare = None  # called with each new FakeClient before the pool uses it
        self.warm_gate: asyncio.Event | None = None
        self.flush_gate: asyncio.Event | None = None
        self.settings = make_settings(tmp_path, **over)
        self.pools: list[WarmPool] = []
        self.pool = self.make_pool()

    def make_pool(self) -> WarmPool:
        pool = WarmPool(self.settings, launcher=self.launch, warm_fn=self.warm,
                        close_fn=self.flush, clock=lambda: self.now, sleep=self.sleep)
        self.pools.append(pool)
        return pool

    def launch(self, session: WarmSession) -> FakeClient:
        client = FakeClient(self, session)
        self.clients.append(client)
        self.events.append(("launch", session.id))
        if self.prepare is not None:
            self.prepare(client)
        return client

    async def warm(self, client: FakeClient, session: WarmSession, mode: str = ""):
        self.events.append(("warm", session.id))
        self.modes.append(mode)
        if self.warm_gate is not None:
            await self.warm_gate.wait()
        out = self.reports.pop(0) if self.reports else Report()
        if isinstance(out, BaseException):
            raise out
        return out

    async def flush(self, client: FakeClient) -> None:
        self.events.append(("flush", client.sid))
        if self.flush_gate is not None:
            await self.flush_gate.wait()

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)

    def row(self, sid: str, pool: WarmPool | None = None) -> WarmSession:
        got = (pool or self.pool)._get(sid)
        assert got is not None, sid
        return got

    def set(self, sid: str, **cols) -> None:
        sets = ", ".join(f"{k} = ?" for k in cols)
        assert self.pool._store.write(
            f"UPDATE sessions SET {sets} WHERE id = ?", (*cols.values(), sid)) == 1

    def of(self, sid: str, *kinds: str) -> list[str]:
        return [k for k, s in self.events if s == sid and (not kinds or k in kinds)]

    def client_of(self, sid: str) -> FakeClient:
        return [c for c in self.clients if c.sid == sid][-1]

    async def stock(self, n: int) -> list[str]:
        """Create and warm ``n`` sessions, one second apart."""
        ids = []
        for _ in range(n):
            report = await self.pool.warm_session()
            assert report.ok, getattr(report, "error", "")
            ids.append(report.session_id)
            self.now += 1.0
        return ids


@pytest.fixture
async def make(tmp_path):
    rigs: list[Rig] = []

    def _make(**over) -> Rig:
        rig = Rig(tmp_path, **over)
        rigs.append(rig)
        return rig

    yield _make
    for rig in rigs:
        if rig.warm_gate is not None:
            rig.warm_gate.set()
        if rig.flush_gate is not None:
            rig.flush_gate.set()
        for pool in rig.pools:
            await pool.close()


def dead_pid() -> int:
    """The pid of a process that has exited."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=60)
    return proc.pid


async def spin(until, turns: int = 400) -> None:
    """Yield to the loop until ``until()`` holds (bounded; no real waiting)."""
    for _ in range(turns):
        if until():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never held")


# -- helpers --------------------------------------------------------------------


class TestPidAlive:
    def test_this_process_is_alive(self):
        assert wp.pid_alive(os.getpid()) is True

    def test_an_exited_process_is_dead(self):
        assert wp.pid_alive(dead_pid()) is False

    @pytest.mark.parametrize("pid", [0, -1, None, "nope", 2**40, 99_999_999])
    def test_no_such_pid_is_dead(self, pid):
        assert wp.pid_alive(pid) is False

    def test_this_process_survives_the_probe(self):
        # The reason the Windows path exists: os.kill(pid, 0) there would
        # have ended this test run.
        for _ in range(3):
            assert wp.pid_alive(os.getpid())


class TestSmallPieces:
    def test_host_key(self):
        assert wp.norm_host("WWW.Shop.Example") == "shop.example"
        assert wp.norm_host("https://user:pw@www.shop.example/a?b") == "shop.example"
        assert wp.norm_host("shop.example.") == "shop.example"
        assert wp.norm_host(None) == ""

    def test_scrub_drops_credentials(self):
        assert "s3cret" not in wp._scrub(f"proxy {PROXY} refused")
        assert "proxy.example:8080" in wp._scrub(f"proxy {PROXY} refused")

    def test_session_repr_hides_the_proxy(self, tmp_path):
        s = WarmSession(id="ws-00000001", profile_dir=tmp_path, proxy=PROXY)
        assert "s3cret" not in repr(s) and "proxy.example" not in repr(s)
        assert s.proxy == PROXY

    def test_session_env_is_the_contract(self, tmp_path):
        s = WarmSession(id="ws-00000001", profile_dir=tmp_path / "p", viewport_w=1440, viewport_h=900)
        assert wp.session_env(s, environ={}) == {
            "SWARM_BROWSER_IDENTITY": "1",
            "SWARM_BROWSER_PROFILE_FRESH": "0",
            "SWARM_BROWSER_IDENTITY_DIR": str(tmp_path / "p"),
            "SWARM_BROWSER_IMPORT_COOKIES": "0",
            "SWARM_BROWSER_IMPORT_STATE_FILE": "",
            "SWARM_BROWSER_LOCK_STRICT": "1",
            "SWARM_BROWSER_VIEWPORT_W": "1440",
            "SWARM_BROWSER_VIEWPORT_H": "900",
            "SWARM_BROWSER_WINDOW_MODE": "offscreen",
            "SWARM_BROWSER_HEADLESS": "",
            "SWARM_BROWSER_HEADFUL_FALLBACK": "0",
            "SWARM_BROWSER_FETCH_RELAUNCH": "0",
            "SWARM_SIDECAR_MAX_CONCURRENCY": "8",
        }
        assert wp.session_env(s, visible=True)["SWARM_BROWSER_WINDOW_MODE"] == "headful"

    def test_the_verb_cap_follows_the_tabs_unless_the_operator_set_one(self, tmp_path, monkeypatch):
        s = WarmSession(id="ws-00000001", profile_dir=tmp_path / "p")
        key = "SWARM_SIDECAR_MAX_CONCURRENCY"
        assert wp.session_env(s, tabs=1, environ={})[key] == "8"
        assert wp.session_env(s, tabs=6, environ={})[key] == "8"
        assert wp.session_env(s, tabs=9, environ={})[key] == "11"
        assert wp.session_env(s, tabs="junk", environ={})[key] == "8"
        assert wp.session_env(s, tabs=9, environ={key: "  "})[key] == "11"
        # The operator's own cap rides through from the parent: not set here.
        assert key not in wp.session_env(s, tabs=9, environ={key: "3"})
        monkeypatch.setenv(key, "5")
        assert key not in wp.session_env(s, tabs=9)
        monkeypatch.delenv(key)
        assert wp.session_env(s, tabs=9)[key] == "11"


# -- the off switch --------------------------------------------------------------


class TestDisabledPool:
    async def test_is_inert_and_touches_no_disk(self, make, tmp_path):
        r = make(warm_pool_size=0, warm_pool_auto=True)
        pool = r.pool
        assert pool.enabled is False
        assert await pool.acquire("shop.example") is None
        await pool.start()
        assert pool._task is None
        assert (await pool.maintain_once())["skipped"] == "off"
        report = await pool.warm_session()
        assert isinstance(report, WarmSkipped) and report.ok is False and "off" in report.error
        assert report.to_dict()["ok"] is False
        assert await pool.retire("ws-00000000") is False
        await pool.release(WarmLease("ws-00000000", object()), "pass")
        st = pool.status()
        assert st["enabled"] is False and st["available"] is False and st["sessions"] == []
        assert st["target"] == 0 and st["misses"] == 0
        await pool.close()
        assert r.events == []
        assert not (tmp_path / "state").exists()


# -- warming ---------------------------------------------------------------------


class TestWarmSession:
    async def test_creates_warms_and_ends_ready(self, make, tmp_path):
        r = make()
        report = await r.pool.warm_session()
        assert report.ok
        sid = report.session_id
        assert sid.startswith("ws-") and len(sid) == 11 and int(sid[3:], 16) >= 0
        s = r.row(sid)
        assert s.state == "ready" and s.owner == "" and s.hot_owner == ""
        assert (s.warm_count, s.warmed_at, s.ready_at) == (1, T0, T0)
        assert (s.cookies, s.cookie_domains, s.sites_ok, s.curriculum) == (41, 17, 3, 1)
        assert (s.viewport_w, s.viewport_h) in wp.VIEWPORTS
        assert s.seed > 0 and "3 sites" in s.note
        assert s.profile_dir == tmp_path / "state" / "warm-pool" / "profiles" / sid
        assert s.profile_dir.is_dir()
        assert (tmp_path / "state" / "warm-pool" / "pool.sqlite3").is_file()
        # The graceful close THEN the kill, after the warm.
        assert r.events == [("launch", sid), ("ensure", sid), ("warm", sid),
                            ("flush", sid), ("close", sid)]
        client = r.clients[0]
        # The browser is started and its profile checked before the warm.
        assert client.calls[:2] == ["new_tab", "health"]
        assert r.modes == ["quick"]

    async def test_a_new_session_gets_the_configured_curriculum(self, make):
        r = make(warm_pool_mode="full")
        first = await r.pool.warm_session()
        await r.pool.warm_session(first.session_id)  # a profile with history tops up
        await r.pool.warm_session(first.session_id, mode="full")  # unless asked
        assert r.modes == ["full", "quick", "full"]
        assert r.row(first.session_id).warm_count == 3

    async def test_the_report_seed_is_recorded(self, make):
        r = make()
        r.reports = [Report(seed=777, curriculum=5)]
        report = await r.pool.warm_session()
        s = r.row(report.session_id)
        assert (s.seed, s.curriculum) == (777, 5)

    async def test_a_failed_warm_goes_back_to_new_and_the_third_retires(self, make):
        r = make()
        r.reports = [Report(ok=False, visited=(), error="too few sites")] * 3
        first = await r.pool.warm_session()
        assert first.ok is False
        sid = first.session_id
        s = r.row(sid)
        assert (s.state, s.errors, s.warm_count, s.warm_fails) == ("new", 1, 0, 1)
        assert "too few sites" in s.note and s.profile_dir.is_dir()
        # With no id the waiting unwarmed session is taken, not a new one.
        second = await r.pool.warm_session()
        assert second.session_id == sid
        assert (r.row(sid).state, r.row(sid).errors) == ("new", 2)
        third = await r.pool.warm_session()
        assert third.session_id == sid
        s = r.row(sid)
        assert s.state == "retired" and "failed warms" in s.note
        assert not s.profile_dir.exists()
        assert len(r.pool._sessions()) == 1
        # Every attempt closed its browser the graceful way.
        assert r.of(sid, "flush", "close") == ["flush", "close"] * 3

    async def test_a_warm_that_raises_is_a_failed_warm(self, make):
        r = make()
        r.reports = [RuntimeError(f"boom via {PROXY}")]
        report = await r.pool.warm_session()
        assert isinstance(report, WarmSkipped) and report.ok is False
        s = r.row(report.session_id)
        assert s.state == "new" and "boom" in s.note and "s3cret" not in s.note
        assert r.of(s.id, "flush", "close") == ["flush", "close"]

    async def test_a_warm_on_a_locked_profile_does_not_count_as_warmed(self, make):
        r = make()
        r.reports = [Report(ok=True, profile_locked=True)]
        report = await r.pool.warm_session()
        s = r.row(report.session_id)
        assert s.state == "new" and s.warm_count == 0 and "profile locked" in s.note
        # Retried later; never a block against the identity.
        assert (s.blocks, s.total_blocks, s.quarantines, s.warm_fails) == (0, 0, 0, 1)
        assert r.pool._refusals[s.id] == 1

    async def test_the_report_dict_names_the_session(self, make):
        @dataclasses.dataclass
        class Plain:  # the warmer's report: a plain dataclass, to_dict() is asdict()
            ok: bool = True
            visited: list = dataclasses.field(default_factory=lambda: ["a.example"])
            walled: list = dataclasses.field(default_factory=list)
            cookies: int = 12
            cookie_domains: int = 5
            profile_locked: bool = False
            error: str = ""

            def to_dict(self) -> dict:
                return dataclasses.asdict(self)

        r = make()
        r.reports = [Plain()]
        report = await r.pool.warm_session()
        assert isinstance(report, Plain) and report.ok
        sid = report.session_id
        assert report.to_dict() == {
            "ok": True, "visited": ["a.example"], "walled": [], "cookies": 12,
            "cookie_domains": 5, "profile_locked": False, "error": "", "session_id": sid}
        assert "session_id" not in Plain().to_dict()  # only this report was named
        assert r.row(sid).state == "ready" and r.row(sid).cookies == 12
        skipped = await r.pool.warm_session("ws-ffffffff")
        assert skipped.to_dict() == {"ok": False, "error": "no such session",
                                     "session_id": "ws-ffffffff", "skipped": True}

    async def test_by_id_and_refusals(self, make):
        r = make()
        a, b = await r.stock(2)
        again = await r.pool.warm_session(a)
        assert again.ok and r.row(a).warm_count == 2
        missing = await r.pool.warm_session("ws-ffffffff")
        assert isinstance(missing, WarmSkipped) and missing.error == "no such session"
        lease = await r.pool.acquire("shop.example")
        busy = await r.pool.warm_session(lease.session_id)
        assert isinstance(busy, WarmSkipped) and "leased" in busy.error
        full = await r.pool.warm_session()
        assert isinstance(full, WarmSkipped) and "full" in full.error
        assert len(r.pool._sessions()) == 2

    async def test_explicit_warms_may_run_side_by_side(self, make):
        r = make(warm_pool_size=3)
        reports = await asyncio.gather(*(r.pool.warm_session() for _ in range(3)))
        assert all(rep.ok for rep in reports)
        assert len({rep.session_id for rep in reports}) == 3
        assert [s.state for s in r.pool._sessions()] == ["ready"] * 3

    async def test_a_cancelled_warm_leaves_the_session_as_it_was(self, make):
        r = make()
        r.warm_gate = asyncio.Event()
        task = asyncio.create_task(r.pool.warm_session())
        await spin(lambda: any(k == "warm" for k, _ in r.events))
        sid = r.events[0][1]
        assert r.row(sid).state == "warming" and r.row(sid).owner == r.pool._me
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        s = r.row(sid)
        assert (s.state, s.owner, s.hot_owner, s.errors, s.warm_count) == ("new", "", "", 0, 0)
        assert r.of(sid, "flush", "close") == ["flush", "close"]

    async def test_round_robin_proxies(self, make):
        r = make(warm_pool_size=3, warm_pool_proxies=[PROXY, " ", PROXY2])
        ids = await r.stock(3)
        assert [r.row(i).proxy for i in ids] == [PROXY, PROXY2, PROXY]
        assert [c.proxy for c in r.clients] == [PROXY, PROXY2, PROXY]


# -- acquire ---------------------------------------------------------------------


class TestAcquire:
    async def test_picks_the_least_recently_used(self, make):
        r = make(warm_pool_size=3)
        ids = await r.stock(3)
        order = []
        for _ in range(5):
            lease = await r.pool.acquire("news.example")
            order.append(lease.session_id)
            await r.pool.release(lease, "neutral")
            r.now += 10.0
        assert set(order[:3]) == set(ids)
        assert order[3:] == order[:2]

    async def test_a_lease_is_a_live_client_on_the_session(self, make):
        r = make()
        (sid,) = await r.stock(1)
        lease = await r.pool.acquire("WWW.Shop.Example")
        assert isinstance(lease, WarmLease)
        assert (lease.session_id, lease.host, lease.acquired, lease.hot) == (
            sid, "shop.example", r.now, False)
        assert lease.client is r.clients[-1] and not lease.client.closed
        assert lease.client.calls == ["new_tab", "health"]
        s = r.row(sid)
        assert (s.state, s.owner, s.hot_owner, s.last_used) == (
            "leased", r.pool._me, r.pool._me, r.now)
        assert r.pool._me.startswith(f"{os.getpid()}:")

    async def test_honours_the_cooldown(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        lease = await r.pool.acquire("shop.example")
        await r.pool.release(lease, "pass")
        rest = r.row(sid).ready_at - r.now
        assert 3.0 <= rest <= 6.0
        assert await r.pool.acquire("shop.example") is None
        r.now += rest - 0.01
        assert await r.pool.acquire("shop.example") is None
        r.now += 0.02
        again = await r.pool.acquire("shop.example")
        assert again.session_id == sid and again.hot is True

    async def test_honours_the_host_wall_ttl(self, make):
        r = make()
        ids = await r.stock(2)
        walled = await r.pool.acquire("www.shop.example")
        await r.pool.release(walled, "block", vendor="datadome")
        other = next(i for i in ids if i != walled.session_id)
        r.now += 10.0
        on_shop = await r.pool.acquire("shop.example")
        assert on_shop.session_id == other
        # The walled session is refused to that host only.
        assert await r.pool.acquire("SHOP.example") is None
        elsewhere = await r.pool.acquire("news.example")
        assert elsewhere.session_id == walled.session_id
        await r.pool.release(on_shop, "neutral")
        await r.pool.release(elsewhere, "neutral")
        r.now += 21600.0 - 20.0
        only = await r.pool.acquire("shop.example")
        assert only.session_id == other
        assert await r.pool.acquire("shop.example") is None
        await r.pool.release(only, "neutral")
        r.now += 30.0  # the wall has aged out
        pair = [await r.pool.acquire("shop.example"), await r.pool.acquire("shop.example")]
        assert {p.session_id for p in pair} == set(ids)

    async def test_prefers_the_session_that_passed_the_host(self, make):
        r = make(warm_pool_size=3)
        ids = await r.stock(3)
        first = await r.pool.acquire("shop.example")
        second = await r.pool.acquire("shop.example")
        await r.pool.release(first, "pass")
        r.now += 10.0
        await r.pool.release(second, "pass")  # the more recent pass
        r.now += 30.0  # past the per-host rest: both browsers may visit again
        # Both are the most recently used; the third has never been used.
        fresh = next(i for i in ids if i not in (first.session_id, second.session_id))
        a = await r.pool.acquire("shop.example")
        b = await r.pool.acquire("shop.example")
        c = await r.pool.acquire("shop.example")
        assert [a.session_id, b.session_id, c.session_id] == [
            second.session_id, first.session_id, fresh]
        for lease in (a, b, c):
            await r.pool.release(lease, "neutral")
            r.now += 10.0
        # A host nobody passed goes to the least recently used.
        assert (await r.pool.acquire("other.example")).session_id == second.session_id

    async def test_a_session_that_just_read_the_host_is_offered_last(self, make):
        # The sidecar spaces two visits to one host 8-12 s apart, so a run
        # of reads of one host rotates through the pool instead of queueing
        # on the one browser that passed it.
        r = make(warm_pool_size=3)
        ids = await r.stock(3)
        first = await r.pool.acquire("shop.example")
        await r.pool.release(first, "pass")
        r.now += 7.0  # past the lease cooldown, inside the host rest
        nxt = await r.pool.acquire("shop.example")
        assert nxt.session_id != first.session_id
        await r.pool.release(nxt, "pass")
        r.now += 7.0
        third = await r.pool.acquire("shop.example")
        # first passed 14 s ago (rested), nxt 7 s ago (resting): the rested passer wins.
        assert third.session_id == first.session_id
        await r.pool.release(third, "neutral")

    async def test_the_only_session_is_leased_even_while_it_rests_for_the_host(self, make):
        r = make(warm_pool_size=1)
        (only,) = await r.stock(1)
        a = await r.pool.acquire("shop.example")
        await r.pool.release(a, "pass")
        r.now += 7.0
        again = await r.pool.acquire("shop.example")
        assert again is not None and again.session_id == only

    async def test_two_acquires_never_share_a_session(self, make):
        r = make(warm_pool_size=3)
        ids = await r.stock(3)
        leases = await asyncio.gather(*(r.pool.acquire("shop.example") for _ in range(7)))
        got = [x.session_id for x in leases if x is not None]
        assert sorted(got) == sorted(ids)
        assert r.pool.status()["counts"]["leased"] == 3
        assert r.pool.status()["leases"] == 3 and r.pool.status()["misses"] == 4

    async def test_a_second_pool_on_the_directory_cannot_lease_a_leased_session(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        other = r.make_pool()
        lease = await r.pool.acquire("shop.example")
        assert await other.acquire("shop.example") is None
        # Released, its browser still runs in the first pool: the profile is
        # locked there, so the second pool is not offered it either.
        await r.pool.release(lease, "pass")
        r.now += 10.0
        assert r.row(sid).state == "ready"
        assert await other.acquire("shop.example") is None
        assert other.status()["sessions"][0]["hot"] is True
        await r.pool.close()
        taken = await other.acquire("shop.example")
        assert taken is not None and taken.session_id == sid
        assert r.row(sid, other).owner == other._me

    @pytest.mark.parametrize("how", ["health_flag", "strict_lock_error"])
    async def test_a_locked_profile_is_refused_and_the_next_is_tried(self, make, how):
        r = make()
        ids = await r.stock(2)
        bad = min(ids)  # equally unused: the tie goes to the lower id
        good = max(ids)

        def lock(client: FakeClient) -> None:
            if client.sid != bad:
                return
            if how == "health_flag":
                client.health["profile_locked_fallback"] = True
            else:
                # The sidecar's own wording, with a profile path long enough
                # to push "is locked" past any truncation.
                client.boot = {"ok": False, "error": (
                    "RuntimeError: persistent browser profile C:/Users/someone/AppData/"
                    + "x" * 200 + "/profiles/" + bad + " is locked (or its launch hung) and "
                    "SWARM_BROWSER_LOCK_STRICT=1 forbids the transient-context fallback")}

        r.prepare = lock
        before = len(r.events)
        lease = await r.pool.acquire("shop.example")
        assert lease.session_id == good
        # The refused browser is killed outright: there is nothing to flush.
        assert [k for k, s in r.events[before:] if s == bad] == ["launch", "ensure", "close"]
        s = r.row(bad)
        assert (s.state, s.owner, s.errors) == ("ready", "", 1)
        assert s.note == "launch refused: " + wp._LOCKED_REASON
        assert s.ready_at == r.now + 300.0
        assert bad not in r.pool._clients and r.pool._refusals[bad] == 1
        assert r.pool.errors == 0  # the profile's fault, not the machine's

    async def test_a_browser_that_will_not_start_is_the_machine_s_fault(self, make):
        r = make()
        ids = await r.stock(2)
        profile = str(r.row(min(ids)).profile_dir)
        r.prepare = lambda c: setattr(c, "boot", {
            "ok": False, "error": "BrowserType.launch_persistent_context: Executable doesn't "
            f"exist; navigation blocked for {profile}"})
        before = len(r.clients)
        assert await r.pool.acquire("shop.example") is None
        assert len(r.clients) - before == 1  # not tried on the next session
        s = r.row(min(ids))
        assert (s.state, s.errors) == ("ready", 0) and r.pool._refusals == {}
        assert s.note.startswith("launch failed: browser launch failed:")
        assert "<profile>" in s.note and profile not in s.note
        assert r.pool.errors == 1 and r.pool._launch_after == r.now + 15.0

    async def test_at_most_three_sessions_are_tried(self, make):
        r = make(warm_pool_size=5)
        await r.stock(5)
        r.prepare = lambda c: c.health.update(profile_locked_fallback=True)
        before = len(r.clients)
        assert await r.pool.acquire("shop.example") is None
        assert len(r.clients) - before == 3

    async def test_a_profile_refused_three_times_is_retired(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        r.prepare = lambda c: c.health.update(profile_locked_fallback=True)
        for _ in range(3):
            assert await r.pool.acquire("shop.example") is None
            r.now += 301.0
        r.prepare = None
        did = await r.pool.maintain_once()
        assert did["retired"] == 1 and r.row(sid).state == "retired"
        assert r.row(sid).note == "profile cannot be opened"

    async def test_a_machine_that_cannot_launch_backs_the_pool_off(self, make):
        r = make()
        ids = await r.stock(2)
        r.prepare = lambda c: setattr(
            c, "ensure_error", SidecarUnavailable(f"sidecar exited during boot: proxy {PROXY}"))
        before = len(r.clients)
        assert await r.pool.acquire("shop.example") is None
        # One attempt: the next session would fail the same way.
        assert len(r.clients) - before == 1 and r.clients[-1].closed
        assert r.pool.errors == 1 and "s3cret" not in r.pool.last_error
        assert "sidecar exited" in r.pool.last_error
        rows = [r.row(i) for i in ids]
        assert [(s.state, s.errors) for s in rows] == [("ready", 0), ("ready", 0)]
        assert any(s.note.startswith("launch failed:") and "s3cret" not in s.note for s in rows)
        # Backed off: no launch at all, and no demand recorded for it.
        assert await r.pool.acquire("shop.example") is None
        assert len(r.clients) - before == 1
        assert r.pool.status()["misses"] == 0
        r.prepare = None
        r.now += 16.0
        assert await r.pool.acquire("shop.example") is not None

    async def test_a_running_browser_is_reused_and_a_dead_one_replaced(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        first = await r.pool.acquire("shop.example")
        await r.pool.release(first, "pass")
        r.now += 10.0
        launches = len(r.clients)
        second = await r.pool.acquire("shop.example")
        assert second.hot is True and second.client is first.client
        assert len(r.clients) == launches
        await r.pool.release(second, "pass")
        r.now += 10.0
        first.client.health = SidecarUnavailable("health: ConnectError")
        third = await r.pool.acquire("shop.example")
        assert third.hot is False and third.client is not first.client
        assert first.client.closed and first.client.autostart is False
        assert r.pool._clients[sid].client is third.client

    async def test_never_starts_the_maintainer(self, make):
        r = make(warm_pool_auto=True)
        assert await r.pool.acquire("shop.example") is None
        assert r.pool._task is None
        await asyncio.sleep(0)
        assert r.events == [] and r.pool._sessions() == []
        await r.stock(1)
        assert await r.pool.acquire("shop.example") is not None
        assert r.pool._task is None

    async def test_a_cancelled_acquire_returns_the_session(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        gate = asyncio.Event()

        def stall(client: FakeClient) -> None:
            async def ensure() -> str:
                r.events.append(("ensure", client.sid))
                await gate.wait()
                return "http://127.0.0.1:1"
            client.ensure = ensure

        r.prepare = stall
        task = asyncio.create_task(r.pool.acquire("shop.example"))
        await spin(lambda: r.row(sid).state == "leased")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        s = r.row(sid)
        assert (s.state, s.owner, s.errors) == ("ready", "", 0)
        assert r.clients[-1].closed and not r.pool._busy and not r.pool._leases


# -- release ---------------------------------------------------------------------


def host_rows(pool: WarmPool) -> list[tuple]:
    return pool._store.read(
        "SELECT session_id, host, last_wall, last_pass, walls, passes, vendor FROM hosts "
        "ORDER BY host")


class TestRelease:
    async def test_pass(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        r.set(sid, blocks=2)
        lease = await r.pool.acquire("shop.example")
        r.now += 4.0
        await r.pool.release(lease, "pass")
        s = r.row(sid)
        assert (s.state, s.owner, s.uses, s.passes, s.blocks, s.errors) == ("ready", "", 1, 1, 0, 0)
        assert s.last_used == r.now and r.now + 3.0 <= s.ready_at <= r.now + 6.0
        assert host_rows(r.pool) == [(sid, "shop.example", 0.0, r.now, 0, 1, "")]
        # The browser stays up for the next lease.
        assert not lease.client.closed and r.pool._clients[sid].leased is False
        assert r.pool.status()["passes"] == 1 and r.pool.status()["hot"] == 1

    async def test_block_and_quarantine_at_max_blocks(self, make):
        r = make(warm_pool_size=1, warm_pool_max_blocks=3)
        (sid,) = await r.stock(1)
        for n, host in enumerate(["one.example", "two.example"], start=1):
            lease = await r.pool.acquire(host)
            await r.pool.release(lease, "block", vendor="perimeterx")
            s = r.row(sid)
            assert (s.state, s.uses, s.blocks, s.total_blocks, s.quarantines) == ("ready", n, n, n, 0)
            assert not lease.client.closed
            r.now += 10.0
        assert host_rows(r.pool)[0] == (sid, "one.example", T0 + 1.0, 0.0, 1, 0, "perimeterx")
        lease = await r.pool.acquire("three.example")
        before = len(r.events)
        await r.pool.release(lease, "block", vendor="akamai")
        s = r.row(sid)
        assert (s.state, s.blocks, s.total_blocks, s.quarantines) == ("quarantined", 3, 3, 1)
        assert s.ready_at == r.now + 21600.0 and s.owner == "" and s.hot_owner == ""
        assert "quarantined" in s.note
        # Its browser is flushed, then closed.
        assert r.events[before:] == [("flush", sid), ("close", sid)]
        assert sid not in r.pool._clients
        assert r.pool.status()["blocks"] == 3
        assert await r.pool.acquire("four.example") is None

    async def test_a_pass_resets_the_block_run(self, make):
        r = make(warm_pool_size=1, warm_pool_max_blocks=2)
        (sid,) = await r.stock(1)
        for host, outcome in [("a.example", "block"), ("b.example", "pass"),
                              ("c.example", "block")]:
            lease = await r.pool.acquire(host)
            await r.pool.release(lease, outcome)
            r.now += 10.0
        s = r.row(sid)
        assert (s.state, s.blocks, s.total_blocks, s.passes, s.uses) == ("ready", 1, 2, 1, 3)

    async def test_error_drops_the_browser(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        lease = await r.pool.acquire("shop.example")
        before = len(r.events)
        await r.pool.release(lease, "error")
        s = r.row(sid)
        assert (s.state, s.owner, s.hot_owner) == ("ready", "", "")
        assert (s.errors, s.uses, s.passes, s.blocks) == (1, 0, 0, 0)
        assert r.now + 3.0 <= s.ready_at <= r.now + 6.0
        assert host_rows(r.pool) == []
        assert r.events[before:] == [("flush", sid), ("close", sid)]
        assert lease.client.closed and lease.client.autostart is False
        assert sid not in r.pool._clients
        r.now += 10.0
        again = await r.pool.acquire("shop.example")
        assert again.hot is False and again.client is not lease.client

    @pytest.mark.parametrize("outcome", ["neutral", "no-such-outcome", "", None])
    async def test_neutral_changes_nothing_but_the_rest(self, make, outcome):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        r.set(sid, blocks=1, uses=5, passes=4, errors=2, total_blocks=1)
        lease = await r.pool.acquire("shop.example")
        r.now += 2.0
        before = len(r.events)
        await r.pool.release(lease, outcome, vendor="datadome")
        s = r.row(sid)
        assert (s.state, s.owner) == ("ready", "")
        assert (s.uses, s.passes, s.blocks, s.total_blocks, s.errors, s.quarantines) == (
            5, 4, 1, 1, 2, 0)
        assert r.now + 3.0 <= s.ready_at <= r.now + 6.0
        assert host_rows(r.pool) == []  # no pass and no wall on record
        # The browser keeps running, tracked for the keepalive like after a pass.
        assert r.events[before:] == [] and not lease.client.closed
        live = r.pool._clients[sid]
        assert live.client is lease.client and live.leased is False and live.last_used == r.now
        st = r.pool.status()
        assert (st["passes"], st["blocks"], st["hot"]) == (0, 0, 1)
        r.now += 10.0
        again = await r.pool.acquire("shop.example")
        assert again.hot is True and again.client is lease.client

    async def test_releasing_twice_is_a_no_op(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        lease = await r.pool.acquire("shop.example")
        await r.pool.release(lease, "pass")
        await r.pool.release(lease, "block")
        await r.pool.release(WarmLease("ws-ffffffff", object()), "pass")
        await r.pool.release(None, "pass")
        s = r.row(sid)
        assert (s.uses, s.passes, s.blocks) == (1, 1, 0) and r.pool.errors == 0

    async def test_runs_to_completion_after_its_caller_is_gone(self, make):
        # The ladder releases with asyncio.shield() from a finally.
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        lease = await r.pool.acquire("shop.example")
        r.flush_gate = asyncio.Event()
        box: dict = {}

        async def fetch() -> None:
            try:
                await asyncio.sleep(3600)
            finally:
                box["release"] = asyncio.ensure_future(r.pool.release(lease, "error"))
                await asyncio.shield(box["release"])

        task = asyncio.create_task(fetch())
        await asyncio.sleep(0)
        task.cancel()
        await spin(lambda: ("flush", sid) in r.events[-1:])
        # The row was written before the first await.
        assert (r.row(sid).state, r.row(sid).errors) == ("ready", 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not box["release"].done()
        r.flush_gate.set()
        await box["release"]
        assert lease.client.closed and sid not in r.pool._clients
        assert r.row(sid).hot_owner == ""

    async def test_no_keepalive_and_no_hot_budget_closes_at_once(self, make):
        r = make(warm_pool_size=1, warm_pool_keepalive_s=0.0, warm_pool_hot=0)
        (sid,) = await r.stock(1)
        lease = await r.pool.acquire("shop.example")
        before = len(r.events)
        await r.pool.release(lease, "pass")
        assert r.events[before:] == [("flush", sid), ("close", sid)]
        assert r.row(sid).passes == 1


# -- maintenance -----------------------------------------------------------------


class TestMaintain:
    async def test_stocks_the_pool_one_warm_per_pass(self, make):
        r = make(warm_pool_size=2)
        first = await r.pool.maintain_once()
        assert first["created"] and first["warmed"] == first["created"] and first["warm_ok"]
        assert (first["usable"], first["target"]) == (0, 2)
        second = await r.pool.maintain_once()
        assert second["created"] and second["created"] != first["created"]
        third = await r.pool.maintain_once()
        assert third["created"] == "" and third["warmed"] == "" and third["usable"] == 2
        assert [s.state for s in r.pool._sessions()] == ["ready", "ready"]

    async def test_a_miss_grows_the_pool_by_one_up_to_the_max(self, make):
        r = make(warm_pool_size=1, warm_pool_max=2)
        assert r.pool.status()["misses"] == 0
        assert await r.pool.acquire("shop.example") is None  # nothing warmed yet
        assert r.pool.status()["misses"] == 1
        did = await r.pool.maintain_once()
        assert did["created"] and did["target"] == 1
        held = [await r.pool.acquire("shop.example")]
        assert held[0] is not None
        assert await r.pool.acquire("shop.example") is None  # demand
        did = await r.pool.maintain_once()
        assert did["created"] and did["target"] == 2
        assert len(r.pool._sessions()) == 2
        held.append(await r.pool.acquire("shop.example"))
        assert await r.pool.acquire("shop.example") is None  # demand again, at the ceiling
        did = await r.pool.maintain_once()
        assert did["created"] == "" and did["target"] == 2
        assert len(r.pool._sessions()) == 2
        st = r.pool.status()
        assert (st["target"], st["max"], st["misses"]) == (2, 2, 3)
        # No demand since the last pass: back to the configured size.
        assert (await r.pool.maintain_once())["target"] == 1

    async def test_a_stale_lease_is_reclaimed_when_its_owner_is_dead(self, make):
        r = make(warm_pool_hot=0)
        a, b = await r.stock(2)
        ghost = r.make_pool()
        ghost._me = f"{dead_pid()}:feedf00d"
        lease = await ghost.acquire("shop.example")
        assert r.row(lease.session_id).state == "leased"
        other = b if lease.session_id == a else a
        r.set(other, state="warming", owner=ghost._me)
        did = await r.pool.maintain_once()
        assert did["reclaimed"] == 2
        s = r.row(lease.session_id)
        assert (s.state, s.owner, s.hot_owner) == ("ready", "", "")
        assert "owner gone" in s.note
        # warming -> new, and the same pass warms it again.
        assert did["warmed"] == other and r.row(other).state == "ready"

    async def test_a_live_owner_keeps_its_lease_until_it_is_held_too_long(self, make):
        r = make(warm_pool_size=1, warm_pool_max_age_d=0, warm_pool_refresh_h=0)
        (sid,) = await r.stock(1)
        other = r.make_pool()
        lease = await other.acquire("shop.example")
        assert (await r.pool.maintain_once())["reclaimed"] == 0
        r.now += wp.LEASE_STALE_S + 1.0
        assert (await r.pool.maintain_once())["reclaimed"] == 1
        assert (r.row(sid).state, r.row(sid).note) == ("ready", "reclaimed: held too long")
        # The late release of the reclaimed lease changes nothing.
        await other.release(lease, "pass")
        assert r.row(sid).passes == 0

    async def test_retires_by_uses_and_by_age(self, make):
        r = make()
        a, b = await r.stock(2)  # created at T0 and T0 + 1
        r.set(a, uses=400)
        profile = r.row(a).profile_dir
        (profile / "Cookies").write_text("x")
        did = await r.pool.maintain_once()
        assert did["retired"] == 1
        s = r.row(a)
        assert (s.state, s.note) == ("retired", "used up")
        assert not profile.exists()
        # The same pass replaces it.
        c = did["created"]
        assert c and r.row(c).state == "ready"
        st = r.pool.status()
        assert st["counts"]["retired"] == 1 and st["counts"]["ready"] == 2
        assert a not in [row["id"] for row in st["sessions"]]
        r.now = T0 + 1.0 + 30 * DAY - 1.0
        assert (await r.pool.maintain_once())["retired"] == 0
        r.now = T0 + 1.0 + 30 * DAY + 0.5  # b is past the age; c, made later, is not
        did = await r.pool.maintain_once()
        assert did["retired"] == 1
        assert (r.row(b).state, r.row(b).note) == ("retired", "too old")
        assert r.row(c).state == "ready"

    async def test_a_leased_session_is_retired_only_after_its_release(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        lease = await r.pool.acquire("shop.example")
        r.set(sid, uses=400)
        assert (await r.pool.maintain_once())["retired"] == 0
        assert await r.pool.retire(sid) is False
        await r.pool.release(lease, "pass")
        before = len(r.events)
        did = await r.pool.maintain_once()
        assert did["retired"] == 1 and r.row(sid).state == "retired"
        # Its running browser is flushed and closed before the profile goes.
        assert r.events[before:before + 2] == [("flush", sid), ("close", sid)]

    async def test_three_quarantines_retire(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        r.set(sid, state="quarantined", quarantines=3, ready_at=r.now + 999.0)
        did = await r.pool.maintain_once()
        assert did["retired"] == 1 and r.row(sid).note == "3 quarantines"

    async def test_a_served_quarantine_is_warmed_back_in(self, make):
        r = make(warm_pool_size=1, warm_pool_max=2, warm_pool_max_blocks=1)
        (sid,) = await r.stock(1)
        lease = await r.pool.acquire("shop.example")
        await r.pool.release(lease, "block")
        assert r.row(sid).state == "quarantined"
        did = await r.pool.maintain_once()  # the pool is short: a replacement
        replacement = did["created"]
        assert replacement and did["requalified"] == ""
        r.now += 21600.0 - 5.0
        assert (await r.pool.maintain_once())["requalified"] == ""
        r.now += 10.0
        r.modes.clear()
        did = await r.pool.maintain_once()
        assert did["requalified"] == sid and did["warm_ok"] is True
        s = r.row(sid)
        assert (s.state, s.blocks, s.total_blocks, s.quarantines, s.warm_count) == (
            "ready", 0, 1, 1, 2)
        assert s.ready_at == r.now and r.modes == ["quick"]

    async def test_a_quarantined_session_the_pool_replaced_is_retired(self, make):
        r = make(warm_pool_size=1, warm_pool_max=0, warm_pool_max_blocks=1)
        (sid,) = await r.stock(1)
        lease = await r.pool.acquire("shop.example")
        await r.pool.release(lease, "block")
        assert (await r.pool.maintain_once())["created"]
        r.now += 21600.0 + 1.0
        did = await r.pool.maintain_once()
        assert did["retired"] == 1 and did["requalified"] == ""
        assert r.row(sid).note == "replaced while quarantined"

    async def test_refreshes_an_old_ready_session(self, make):
        r = make(warm_pool_mode="full")
        a, b = await r.stock(2)  # warmed at T0 and T0 + 1
        r.now = T0 + 48 * 3600.0 - 1.0
        assert (await r.pool.maintain_once())["refreshed"] == ""
        r.now = T0 + 48 * 3600.0 + 60.0
        r.modes.clear()
        did = await r.pool.maintain_once()
        assert did["refreshed"] == a
        s = r.row(a)
        assert (s.state, s.warm_count, s.warmed_at) == ("ready", 2, r.now)
        assert (await r.pool.maintain_once())["refreshed"] == b
        assert (await r.pool.maintain_once())["refreshed"] == ""
        assert r.modes == ["quick", "quick"]

    async def test_a_failed_refresh_keeps_the_session_leasable_and_backs_off(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        r.now = T0 + 49 * 3600.0
        r.reports = [Report(ok=False, visited=(), error="offline")]
        did = await r.pool.maintain_once()
        assert did["refreshed"] == sid and did["warm_ok"] is False
        s = r.row(sid)
        assert (s.state, s.errors, s.warm_count, s.warmed_at) == ("ready", 1, 1, T0)
        assert "offline" in s.note
        did = await r.pool.maintain_once()
        assert did["refreshed"] == "" and did["backoff_s"] == 60.0
        assert (await r.pool.acquire("shop.example")).session_id == sid
        r.now += 61.0
        # Leased now, so there is nothing to refresh; the back-off is over.
        assert "backoff_s" not in await r.pool.maintain_once()

    async def test_a_refresh_that_finds_the_profile_locked_rests_the_session(self, make):
        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        r.now = T0 + 49 * 3600.0
        r.reports = [Report(ok=False, visited=(), profile_locked=True, error="profile locked")]
        did = await r.pool.maintain_once()
        assert did["refreshed"] == sid and did["warm_ok"] is False
        s = r.row(sid)
        assert (s.state, s.warm_count, s.blocks, s.quarantines) == ("ready", 1, 0, 0)
        assert s.ready_at == r.now + 300.0 and r.pool._refusals[sid] == 1
        assert await r.pool.acquire("shop.example") is None  # resting
        r.now += 301.0
        assert (await r.pool.acquire("shop.example")).session_id == sid

    async def test_hot_standby_and_the_keepalive(self, make):
        r = make(warm_pool_size=3, warm_pool_hot=1, warm_pool_keepalive_s=120.0)
        ids = await r.stock(3)
        launches = len(r.clients)
        did = await r.pool.maintain_once()
        assert (did["hot_started"], did["hot_closed"]) == (1, 0)
        assert len(r.clients) == launches + 1
        first = min(ids)  # equally unused: the one acquire() reaches for first
        standby = r.clients[-1]
        assert standby.sid == first and standby.calls == ["new_tab", "health"]
        s = r.row(first)
        assert (s.state, s.owner, s.hot_owner, s.last_used) == ("ready", "", r.pool._me, 0.0)
        assert r.pool.status()["hot"] == 1
        assert (await r.pool.maintain_once())["hot_started"] == 0
        # The lease finds its browser already up.
        lease = await r.pool.acquire("shop.example")
        assert lease.session_id == first and lease.hot is True and lease.client is standby
        assert len(r.clients) == launches + 1
        await r.pool.release(lease, "pass")
        # The next in line is started; the released one idles inside its keepalive.
        did = await r.pool.maintain_once()
        assert (did["hot_started"], did["hot_closed"]) == (1, 0)
        second = sorted(ids)[1]
        assert r.clients[-1].sid == second and r.pool.status()["hot"] == 2
        r.now += 119.0
        assert (await r.pool.maintain_once())["hot_closed"] == 0
        r.now += 2.0
        before = len(r.events)
        did = await r.pool.maintain_once()
        assert (did["hot_started"], did["hot_closed"]) == (0, 1)
        assert r.events[before:] == [("flush", first), ("close", first)]
        assert set(r.pool._clients) == {second} and r.row(first).hot_owner == ""

    async def test_the_hot_budget_is_a_number_of_sessions(self, make):
        r = make(warm_pool_size=3, warm_pool_hot=2)
        ids = await r.stock(3)
        assert (await r.pool.maintain_once())["hot_started"] == 2
        assert set(r.pool._clients) == set(sorted(ids)[:2])

    async def test_a_standby_that_died_is_replaced(self, make):
        r = make(warm_pool_size=1, warm_pool_hot=1)
        (sid,) = await r.stock(1)
        await r.pool.maintain_once()
        dead = r.pool._clients[sid].client
        dead.health = SidecarUnavailable("health: ConnectError")
        did = await r.pool.maintain_once()
        assert (did["hot_closed"], did["hot_started"]) == (1, 1)
        assert dead.closed and r.pool._clients[sid].client is not dead
        # A dead sidecar gets the kill, not a flush call that would start it again.
        assert r.of(sid, "flush", "close")[-1:] == ["close"]
        assert r.events.count(("flush", sid)) == 1  # only the warm's

    async def test_a_standby_launch_that_fails_does_not_raise(self, make):
        r = make(warm_pool_size=1, warm_pool_hot=1)
        (sid,) = await r.stock(1)
        r.prepare = lambda c: setattr(c, "ensure_error", SidecarUnavailable("no interpreter"))
        did = await r.pool.maintain_once()
        assert did["hot_started"] == 0 and r.pool.errors == 1
        assert (r.row(sid).state, r.row(sid).owner) == ("ready", "")
        launches = len(r.clients)
        await r.pool.maintain_once()  # backed off: not tried again yet
        assert len(r.clients) == launches

    async def test_a_failing_step_does_not_stop_the_pass(self, make, monkeypatch):
        r = make(warm_pool_size=1)

        async def boom(did):
            raise RuntimeError("step blew up")

        monkeypatch.setattr(r.pool, "_step_retire", boom)
        did = await r.pool.maintain_once()
        assert did["created"] and r.pool.errors == 1 and "step blew up" in r.pool.last_error


# -- lifecycle -------------------------------------------------------------------


class TestLifecycle:
    async def test_start_runs_the_maintainer_and_close_stops_it(self, make):
        r = make(warm_pool_size=2, warm_pool_auto=True)
        await r.pool.start()
        task = r.pool._task
        assert task is not None and not task.done()
        await r.pool.start()
        assert r.pool._task is task  # idempotent
        await spin(lambda: r.pool.status()["counts"]["ready"] == 2)
        assert r.slept  # the tick waits on the injected sleep
        await r.pool.close()
        assert task.done() and r.pool._task is None
        await r.pool.start()
        assert r.pool._task is None  # a closed pool stays closed

    async def test_start_is_a_no_op_without_auto(self, make):
        r = make(warm_pool_auto=False)
        await r.pool.start()
        assert r.pool._task is None

    async def test_close_flushes_every_browser_and_returns_leases(self, make):
        r = make(warm_pool_size=3)
        ids = await r.stock(3)
        held = await r.pool.acquire("shop.example")
        idle = await r.pool.acquire("shop.example")
        await r.pool.release(idle, "pass")
        assert len(r.pool._clients) == 2
        before = len(r.events)
        await r.pool.close()
        closed = r.events[before:]
        for sid in (held.session_id, idle.session_id):
            assert [k for k, s in closed if s == sid] == ["flush", "close"]
        assert held.client.closed and idle.client.closed
        # Read the rows back the way another process would.
        db = sqlite3.connect(str(r.pool.dir / "pool.sqlite3"))
        try:
            rows = db.execute("SELECT id, state, owner, hot_owner FROM sessions").fetchall()
        finally:
            db.close()
        assert sorted(rows) == sorted((i, "ready", "", "") for i in ids)
        assert await r.pool.acquire("shop.example") is None
        await r.pool.release(held, "pass")  # late, after the close: harmless
        await r.pool.close()
        assert r.pool.errors == 0

    async def test_close_cancels_a_warm_in_flight(self, make):
        r = make(warm_pool_size=1, warm_pool_auto=True)
        r.warm_gate = asyncio.Event()
        await r.pool.start()
        await spin(lambda: any(k == "warm" for k, _ in r.events))
        sid = r.events[0][1]
        await r.pool.close()
        assert r.of(sid, "flush", "close") == ["flush", "close"]
        db = sqlite3.connect(str(r.pool.dir / "pool.sqlite3"))
        try:
            assert db.execute("SELECT state, owner FROM sessions").fetchall() == [("new", "")]
        finally:
            db.close()


class TestRetire:
    async def test_retire_by_request(self, make):
        r = make()
        a, b = await r.stock(2)
        lease = await r.pool.acquire("shop.example")
        await r.pool.release(lease, "block")
        assert await r.pool.retire(a, reason="operator") is True
        s = r.row(a)
        assert (s.state, s.note) == ("retired", "operator") and not s.profile_dir.exists()
        assert all(row[0] != a for row in host_rows(r.pool))
        assert await r.pool.retire(a) is False
        assert await r.pool.retire("ws-ffffffff") is False
        assert r.row(b).state == "ready" and r.row(b).profile_dir.is_dir()

    async def test_only_a_directory_under_profiles_is_ever_deleted(self, make, tmp_path):
        r = make()
        (sid,) = await r.stock(1)
        precious = tmp_path / "precious"
        precious.mkdir()
        (precious / "keep.txt").write_text("x")
        r.set(sid, profile_dir=str(precious))
        assert await r.pool.retire(sid) is True
        assert (precious / "keep.txt").is_file()
        assert await r.pool._delete_profile(r.pool._profiles) is False
        assert r.pool._profiles.is_dir()


# -- status ----------------------------------------------------------------------


class TestStatus:
    async def test_shape_and_no_secret(self, make):
        r = make(warm_pool_size=2, warm_pool_max=3, warm_pool_proxies=[PROXY, PROXY2])
        a, b = await r.stock(2)
        lease = await r.pool.acquire("shop.example")
        await r.pool.release(lease, "block", vendor="datadome")
        r.now += 7200.0
        st = r.pool.status()
        assert set(st) == {"enabled", "available", "reason", "dir", "target", "max", "counts",
                           "hot", "misses", "leases", "passes", "blocks", "burned",
                           "sessions", "needs", "pace", "egress", "history",
                           "errors", "last_error"}
        assert (st["enabled"], st["available"], st["reason"]) == (True, True, "")
        assert st["dir"] == str(r.pool.dir) and (st["target"], st["max"]) == (2, 3)
        assert st["counts"] == {"new": 0, "warming": 0, "ready": 2, "leased": 0,
                                "quarantined": 0, "retired": 0}
        assert (st["hot"], st["misses"], st["leases"], st["passes"], st["blocks"]) == (1, 0, 1, 0, 1)
        assert [row["id"] for row in st["sessions"]] == [a, b]
        row = next(x for x in st["sessions"] if x["id"] == lease.session_id)
        assert set(row) == {"id", "state", "created", "warmed_at", "age_h", "warmed_h",
                            "warm_count", "uses", "passes", "blocks", "total_blocks", "cookies",
                            "cookie_domains", "sites_ok", "viewport", "proxy", "egress", "hot",
                            "walled_hosts", "note"}
        assert set(st["pace"]) == {"level", "wall_share", "note", "per_egress", "warms_per_hour",
                                   "warms_per_day", "gap_s", "burst", "parallel", "next_warm_s",
                                   "proxies", "primes_resting"}
        assert set(st["history"]) == {"today", "last_7d"}
        assert [e["sessions"] for e in st["egress"]] == [1, 1]
        assert {row["egress"] for row in st["sessions"]} == {e["egress"] for e in st["egress"]}
        stored = r.row(row["id"])
        assert (row["created"], row["warmed_at"]) == (stored.created, stored.warmed_at)
        assert T0 <= row["created"] <= row["warmed_at"] < r.now and row["total_blocks"] == 1
        assert row["proxy"] is True and row["hot"] is True and row["walled_hosts"] == 1
        assert (row["state"], row["uses"], row["blocks"], row["warm_count"]) == ("ready", 1, 1, 1)
        assert row["age_h"] == 2.0 and row["warmed_h"] == 2.0
        w, h = row["viewport"].split("x")
        assert (int(w), int(h)) in wp.VIEWPORTS
        text = json.dumps(st)
        for secret in ("s3cret", "pw2", "proxy.example", "egress.example", "user:"):
            assert secret not in text

    async def test_never_warmed_reads_as_none(self, make):
        r = make()
        r.reports = [Report(ok=False, error="x")]
        await r.pool.warm_session()
        (row,) = r.pool.status()["sessions"]
        assert row["warmed_h"] is None and row["state"] == "new" and row["proxy"] is False
        assert row["warmed_at"] == 0.0


# -- the store -------------------------------------------------------------------


class TestStoreFailure:
    async def test_an_unopenable_store_degrades_to_nothing_available(self, make, tmp_path):
        (tmp_path / "state" / "warm-pool" / "pool.sqlite3").mkdir(parents=True)
        r = make()
        pool = r.pool
        assert pool.enabled and pool.errors == 1 and pool.last_error
        assert await pool.acquire("shop.example") is None
        report = await pool.warm_session()
        assert isinstance(report, WarmSkipped) and "store" in report.error
        assert (await pool.maintain_once())["skipped"] == "store unavailable"
        assert await pool.retire("ws-00000000") is False
        await pool.release(WarmLease("ws-00000000", object()), "pass")
        st = pool.status()
        assert st["available"] is False and "store" in st["reason"] and st["sessions"] == []
        await pool.start()
        await pool.close()
        assert r.events == []

    async def test_a_store_that_fails_later_never_raises(self, make, monkeypatch):
        r = make()
        await r.stock(2)
        lease = await r.pool.acquire("shop.example")
        assert lease is not None

        def boom(sql, params=()):
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(r.pool._store._db, "execute", boom)
        assert await r.pool.acquire("shop.example") is None
        await r.pool.release(lease, "pass")
        report = await r.pool.warm_session()
        assert isinstance(report, WarmSkipped)
        assert isinstance(await r.pool.maintain_once(), dict)
        assert await r.pool.retire(lease.session_id) is False
        st = r.pool.status()
        assert st["sessions"] == [] and "disk I/O error" in st["last_error"]
        assert r.pool.errors >= 4
        # The row write failed, so the pool does not sit on that profile.
        assert lease.client.closed
        monkeypatch.undo()
        assert r.pool.status()["counts"]["ready"] >= 1

    async def test_the_maintainer_reopens_a_store_that_was_down(self, make, tmp_path):
        blocker = tmp_path / "state" / "warm-pool" / "pool.sqlite3"
        blocker.mkdir(parents=True)
        r = make(warm_pool_size=1)
        assert (await r.pool.maintain_once())["skipped"] == "store unavailable"
        blocker.rmdir()
        did = await r.pool.maintain_once()
        assert did["created"] and r.pool.status()["available"] is True


# -- the default seams -----------------------------------------------------------


class TestDefaultLauncher:
    def test_builds_a_sidecar_client_bound_to_the_session(self, tmp_path, monkeypatch):
        monkeypatch.delenv("SWARM_SIDECAR_MAX_CONCURRENCY", raising=False)
        script = tmp_path / "browser_sidecar.py"
        script.write_text("# placeholder")
        settings = make_settings(
            tmp_path, sidecar_script=str(script), sidecar_token="tok", sidecar_python="py-x",
            sidecar_boot_timeout_s=33.0, tier2_timeout_s=44.0, browser_proxy="http://shared:1",
            proxy="http://general:2")
        pool = WarmPool(settings)
        assert pool.unavailable_reason == ""
        s = WarmSession(id="ws-0000abcd", profile_dir=tmp_path / "p" / "ws-0000abcd",
                        viewport_w=1536, viewport_h=864, proxy=PROXY)
        client = pool._default_launcher(s)
        assert isinstance(client, SidecarClient)
        assert client.env == wp.session_env(s)
        assert client.script == script and client.autostart is True
        assert (client.token, client.python, client.proxy) == ("tok", "py-x", PROXY)
        assert (client.boot_timeout_s, client.request_timeout_s) == (33.0, 44.0)
        assert 0 < client.port < 65536 and client.port != pool._default_launcher(s).port
        s.proxy = ""
        assert pool._default_launcher(s).proxy == "http://shared:1"
        settings.browser_proxy = ""
        assert pool._default_launcher(s).proxy == "http://general:2"
        settings.warm_pool_visible = True
        assert pool._default_launcher(s).env["SWARM_BROWSER_WINDOW_MODE"] == "headful"
        assert client.env["SWARM_SIDECAR_MAX_CONCURRENCY"] == "8"
        settings.warm_pool_tabs = 10
        assert pool._default_launcher(s).env["SWARM_SIDECAR_MAX_CONCURRENCY"] == "12"

    async def test_no_sidecar_script_makes_the_pool_unavailable(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sidecar_mod, "default_script_path", lambda: None)
        pool = WarmPool(make_settings(tmp_path, warm_pool_auto=True))
        assert pool.enabled and "browser_sidecar.py" in pool.unavailable_reason
        assert await pool.acquire("shop.example") is None
        report = await pool.warm_session()
        assert isinstance(report, WarmSkipped) and report.error == pool.unavailable_reason
        assert (await pool.maintain_once())["skipped"] == pool.unavailable_reason
        await pool.start()
        assert pool._task is None
        st = pool.status()
        assert st["available"] is False and st["reason"] == pool.unavailable_reason
        assert st["misses"] == 0
        await pool.close()

    def test_a_configured_script_that_is_missing_counts_too(self, tmp_path):
        pool = WarmPool(make_settings(tmp_path, sidecar_script=str(tmp_path / "gone.py")))
        assert pool.unavailable_reason

    async def test_the_pool_client_reaps_its_process_off_the_loop(self, monkeypatch):
        seen: dict = {}
        monkeypatch.setattr(sidecar_mod, "_tree_pids", lambda pid: {pid})
        monkeypatch.setattr(sidecar_mod, "_kill_tree",
                            lambda proc: seen.__setitem__("thread", threading.get_ident()))
        monkeypatch.setattr(sidecar_mod, "_kill_listener_on_port",
                            lambda port, allowed=None: seen.__setitem__("port", port))

        class Proc:
            pid = 4243

            def poll(self):
                return None

        class Http:
            closed = False

            async def aclose(self):
                self.closed = True

        client = wp._PoolSidecar(script="x.py", port=45998)
        http = Http()
        client._proc, client._client = Proc(), http
        await client.close()
        assert http.closed and client._proc is None and client._client is None
        assert seen["port"] == 45998 and seen["thread"] != threading.get_ident()
        await client.close()  # nothing left to do


class TestWarmerSeam:
    async def test_the_default_warm_and_close_use_the_warmer(self, make, tmp_path, monkeypatch):
        calls: list = []
        fake = types.ModuleType("searchio.net.warmer")

        def build_plan(seed, *, mode="quick", sites=None, tabs=4, max_sites=0):
            calls.append(("plan", seed, mode, sites, tabs))
            return "PLAN"

        async def run_warm(client, plan, **kw):
            calls.append(("run", client.sid, plan, kw))
            return Report()

        async def graceful_close(client, *, timeout_s=30.0):
            calls.append(("close", client.sid, client.closed))
            return 7

        fake.build_plan, fake.run_warm, fake.graceful_close = build_plan, run_warm, graceful_close
        monkeypatch.setitem(sys.modules, "searchio.net.warmer", fake)
        monkeypatch.setattr(searchio.net, "warmer", fake, raising=False)

        r = make(warm_pool_mode="full", warm_pool_tabs=2, warm_pool_sites=["a.example", " "],
                 warm_pool_warm_budget_s=30.0)
        pool = WarmPool(r.settings, launcher=r.launch, clock=lambda: r.now, sleep=r.sleep)
        r.pools.append(pool)
        report = await pool.warm_session()
        assert report.ok
        sid = report.session_id
        seed = pool._get(sid).seed
        assert calls == [
            ("plan", seed, "full", ["a.example"], 2),
            ("run", sid, "PLAN", {"budget_s": 30.0}),
            ("close", sid, False),  # the graceful close reaches a browser still alive
        ]
        assert r.client_of(sid).closed

    async def test_no_sites_means_the_built_in_curriculum(self, make, monkeypatch):
        calls: list = []
        fake = types.ModuleType("searchio.net.warmer")
        fake.build_plan = lambda seed, **kw: calls.append(kw) or "PLAN"

        async def run_warm(client, plan, **kw):
            return Report()

        async def graceful_close(client, **kw):
            return 0

        fake.run_warm, fake.graceful_close = run_warm, graceful_close
        monkeypatch.setitem(sys.modules, "searchio.net.warmer", fake)
        monkeypatch.setattr(searchio.net, "warmer", fake, raising=False)
        r = make()
        pool = WarmPool(r.settings, launcher=r.launch, clock=lambda: r.now, sleep=r.sleep)
        r.pools.append(pool)
        assert (await pool.warm_session()).ok
        assert calls == [{"mode": "quick", "sites": None, "tabs": 4}]

    async def test_a_one_site_plan_needs_one_site(self, make, monkeypatch):
        seen: list = []
        fake = types.ModuleType("searchio.net.warmer")
        plans = [types.SimpleNamespace(steps=["only"]), types.SimpleNamespace(steps=["a", "b"])]
        fake.build_plan = lambda seed, **kw: plans.pop(0)

        async def run_warm(client, plan, **kw):
            seen.append(kw)
            return Report()

        async def graceful_close(client, **kw):
            return 0

        fake.run_warm, fake.graceful_close = run_warm, graceful_close
        monkeypatch.setitem(sys.modules, "searchio.net.warmer", fake)
        monkeypatch.setattr(searchio.net, "warmer", fake, raising=False)
        r = make()
        pool = WarmPool(r.settings, launcher=r.launch, clock=lambda: r.now, sleep=r.sleep)
        r.pools.append(pool)
        assert (await pool.warm_session()).ok and (await pool.warm_session()).ok
        assert seen == [{"budget_s": 0.0, "min_ok": 1}, {"budget_s": 0.0}]


# -- SidecarClient(env=...) ------------------------------------------------------


class _FakeProc:
    pid = 4242
    stderr = None
    returncode = None

    def poll(self):
        return None


async def _spawned_env(tmp_path, monkeypatch, **client_kw) -> dict:
    """The environment SidecarClient._spawn would hand the sidecar process."""
    script = tmp_path / "browser_sidecar.py"
    script.write_text("# placeholder")
    seen: dict = {}

    def fake_popen(argv, **kw):
        seen["argv"], seen["env"] = argv, kw["env"]
        return _FakeProc()

    monkeypatch.setattr(sidecar_mod.subprocess, "Popen", fake_popen)
    client = SidecarClient(script=str(script), port=45999, **client_kw)
    monkeypatch.setattr(client, "_interpreter", lambda: "python-with-patchright")

    async def healthy(url: str) -> bool:
        return True

    monkeypatch.setattr(client, "_healthy", healthy)
    try:
        await client._spawn(script, "http://127.0.0.1:45999")
    finally:
        client._proc = None  # a fake: nothing for close() to kill
    assert seen["argv"] == ["python-with-patchright", str(script)]
    return seen["env"]


class TestSidecarEnv:
    async def test_env_is_applied_after_the_client_s_own(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SWARM_BROWSER_HEADLESS", "1")
        monkeypatch.setenv("SWARM_BROWSER_IMPORT_STATE_FILE", "C:/somewhere/state.json")
        monkeypatch.setenv("SWARM_BROWSER_WINDOW_MODE", "headless")
        monkeypatch.setenv("SEARCHIO_LLM_API_KEY", "sk-not-for-the-browser")
        s = WarmSession(id="ws-0000abcd", profile_dir=tmp_path / "profiles" / "ws-0000abcd",
                        viewport_w=1600, viewport_h=900)
        env = await _spawned_env(tmp_path, monkeypatch, proxy="http://p.example:1",
                                 env=wp.session_env(s))
        assert env["SWARM_BROWSER_IDENTITY_DIR"] == str(s.profile_dir)
        assert env["SWARM_BROWSER_IDENTITY"] == "1" and env["SWARM_BROWSER_LOCK_STRICT"] == "1"
        assert env["SWARM_BROWSER_IMPORT_COOKIES"] == "0"
        assert (env["SWARM_BROWSER_VIEWPORT_W"], env["SWARM_BROWSER_VIEWPORT_H"]) == ("1600", "900")
        assert env["SWARM_BROWSER_WINDOW_MODE"] == "offscreen"
        # An empty value removes the variable.
        assert "SWARM_BROWSER_HEADLESS" not in env
        assert "SWARM_BROWSER_IMPORT_STATE_FILE" not in env
        # The client's own setup is still there, and secrets are still stripped.
        assert env["SWARM_SIDECAR_HTTP_PORT"] == "45999"
        assert env["SWARM_BROWSER_PROXY"] == "http://p.example:1"
        assert "SEARCHIO_LLM_API_KEY" not in env

    async def test_without_env_nothing_changes(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SWARM_BROWSER_HEADLESS", "1")
        monkeypatch.delenv("SWARM_BROWSER_IDENTITY_DIR", raising=False)
        env = await _spawned_env(tmp_path, monkeypatch)
        assert env["SWARM_BROWSER_HEADLESS"] == "1"
        assert "SWARM_BROWSER_IDENTITY_DIR" not in env
        assert SidecarClient(autostart=False).env == {}

    def test_the_client_keeps_its_own_copy(self):
        given = {"SWARM_BROWSER_IDENTITY": "1"}
        client = SidecarClient(autostart=False, env=given)
        given["SWARM_BROWSER_IDENTITY"] = "0"
        assert client.env == {"SWARM_BROWSER_IDENTITY": "1"}


async def _use(r: Rig, host: str, outcome: str) -> str:
    """One lease of ``host`` released with ``outcome``; returns the session."""
    lease = await r.pool.acquire(host)
    assert lease is not None, host
    await r.pool.release(lease, outcome, vendor="datadome" if outcome == "block" else "")
    r.now += 10.0
    return lease.session_id


class TestBurned:
    """warm_pool_burned=retire: a burned session is deleted and replaced."""

    def test_the_shipped_defaults(self):
        from searchio.config import Settings

        f = Settings.model_fields
        assert f["warm_pool_size"].default == 5
        assert f["warm_pool_burned"].default == "retire"
        assert (f["warm_pool_max_blocks"].default, f["warm_pool_parallel"].default) == (2, 3)

    async def test_blocks_in_a_row_retire_the_session_and_wake_the_maintainer(self, make):
        r = make(warm_pool_size=1, warm_pool_burned="retire", warm_pool_max_blocks=2)
        (sid,) = await r.stock(1)
        profile = Path(r.row(sid).profile_dir)
        assert await _use(r, "one.example", "block") == sid
        assert r.row(sid).state == "ready" and not r.pool._wake.is_set()
        assert await _use(r, "two.example", "block") == sid
        s = r.row(sid)
        assert s.state == "retired" and "burned" in s.note and s.quarantines == 0
        assert not profile.exists() and sid not in r.pool._clients
        assert r.client_of(sid).closed
        st = r.pool.status()
        assert (st["burned"], st["counts"]["retired"], st["counts"]["ready"]) == (1, 1, 0)
        assert r.pool._wake.is_set()
        # The maintainer warms one in its place.
        did = await r.pool.maintain_once()
        assert did["created"] and did["created"] != sid and did["warm_ok"] is True
        assert r.pool.status()["counts"]["ready"] == 1
        assert (await r.pool.acquire("two.example")).session_id == did["created"]

    async def test_a_peer_that_gets_through_proves_the_refused_session_burned(self, make):
        r = make(warm_pool_size=2, warm_pool_burned="retire", warm_pool_max_blocks=5)
        await r.stock(2)
        a = await _use(r, "shop.example", "block")
        b = await _use(r, "shop.example", "pass")
        assert a != b
        assert r.row(a).state == "retired" and "passed another" in r.row(a).note
        assert r.row(b).state == "ready" and r.pool.status()["burned"] == 1

    async def test_an_old_wall_is_not_proof(self, make):
        r = make(warm_pool_size=2, warm_pool_burned="retire", warm_pool_max_blocks=5)
        await r.stock(2)
        a = await _use(r, "shop.example", "block")
        r.now += wp._BURN_PROOF_S + 1.0
        assert await _use(r, "shop.example", "pass") != a
        assert r.row(a).state == "ready" and r.pool.status()["burned"] == 0

    async def test_a_burned_session_on_a_fetch_goes_when_the_fetch_ends(self, make):
        r = make(warm_pool_size=2, warm_pool_burned="retire", warm_pool_max_blocks=5)
        await r.stock(2)
        a = await _use(r, "shop.example", "block")
        held = await r.pool.acquire("other.example")
        if held.session_id != a:  # the other one came first: take the refused one too
            spare, held = held, await r.pool.acquire("other.example")
            await r.pool.release(spare, "neutral")
            r.now += 10.0
        assert held.session_id == a
        assert await _use(r, "shop.example", "pass") != a
        assert r.row(a).state == "leased" and a in r.pool._burn_pending
        await r.pool.release(held, "pass")
        assert r.row(a).state == "retired" and not r.pool._burn_pending
        assert r.pool.status()["burned"] == 1

    async def test_rest_mode_proves_nothing_and_quarantines(self, make):
        r = make(warm_pool_size=2, warm_pool_burned="rest", warm_pool_max_blocks=5)
        await r.stock(2)
        a = await _use(r, "shop.example", "block")
        await _use(r, "shop.example", "pass")
        assert r.row(a).state == "ready" and r.pool.status()["burned"] == 0


class TestHardHost:
    async def test_a_host_that_refuses_every_identity_burns_none(self, make):
        r = make(warm_pool_size=4, warm_pool_burned="retire", warm_pool_max_blocks=2)
        ids = await r.stock(4)
        walled = []
        for _ in range(2):
            walled.append(await _use(r, "wall.example", "block"))
            assert r.row(walled[-1]).blocks == 1 and not r.pool.refuses("wall.example")
        walled.append(await _use(r, "wall.example", "block"))
        assert len(set(walled)) == 3
        # The third wall proves the host hard: no wall of it counts.
        assert [r.row(sid).blocks for sid in ids] == [0, 0, 0, 0]
        assert r.pool.refuses("wall.example") and not r.pool.refuses("ok.example")
        misses = r.pool.status()["misses"]
        assert await r.pool.acquire("wall.example") is None
        st = r.pool.status()
        assert (st["misses"], st["burned"], st["counts"]["ready"]) == (misses, 0, 4)
        # Other hosts still get every session.
        assert await _use(r, "ok.example", "pass") in ids

    async def test_one_pass_and_the_host_is_not_hard(self, make):
        r = make(warm_pool_size=4, warm_pool_burned="rest", warm_pool_max_blocks=9)
        ids = await r.stock(4)
        await _use(r, "site.example", "pass")
        for _ in range(3):
            await _use(r, "site.example", "block")
        assert not r.pool.refuses("site.example")
        assert sorted(r.row(sid).blocks for sid in ids) == [0, 1, 1, 1]

    async def test_the_walls_age_out(self, make):
        r = make(warm_pool_size=3, warm_pool_burned="rest", warm_pool_max_blocks=9)
        await r.stock(3)
        for _ in range(3):
            await _use(r, "wall.example", "block")
        assert r.pool.refuses("wall.example")
        r.now += 21600.0 + 1.0
        assert not r.pool.refuses("wall.example")
        assert await r.pool.acquire("wall.example") is not None


class TestParallelWarm:
    async def test_new_sessions_warm_side_by_side(self, make, monkeypatch):
        monkeypatch.setattr(wp, "_WARM_STAGGER_S", 0.0)
        r = make(warm_pool_size=5, warm_pool_parallel=3)
        first = await r.pool.maintain_once()
        assert len(first["warms"]) == 3 and first["warm_ok"] is True
        assert r.pool.status()["counts"]["ready"] == 3
        second = await r.pool.maintain_once()
        assert len(second["warms"]) == 2 and not set(second["warms"]) & set(first["warms"])
        third = await r.pool.maintain_once()
        assert "warms" not in third and r.pool.status()["counts"]["ready"] == 5

    async def test_a_session_in_service_is_re_warmed_one_per_pass(self, make, monkeypatch):
        monkeypatch.setattr(wp, "_WARM_STAGGER_S", 0.0)
        r = make(warm_pool_size=3, warm_pool_parallel=3)
        await r.stock(3)
        r.now += 49 * 3600.0
        did = await r.pool.maintain_once()
        assert len(did["warms"]) == 1 and did["refreshed"] == did["warms"][0]

    async def test_a_wake_cuts_the_nap_short(self, make):
        r = make(warm_pool_size=1)
        r.pool._wake.set()
        await r.pool._nap(3600.0)
        assert r.slept == [] and not r.pool._wake.is_set()
        await r.pool._nap(7.0)
        assert r.slept == [7.0]


@pytest.mark.skipif(os.name != "posix", reason="Chromium's SingletonLock is a symlink on POSIX only")
class TestStaleSingleton:
    def _lock(self, tmp_path, target: str) -> Path:
        for name in ("SingletonCookie", "SingletonSocket"):
            (tmp_path / name).symlink_to("/tmp/nowhere")
        (tmp_path / "SingletonLock").symlink_to(target)
        return tmp_path

    def test_a_lock_from_another_host_is_removed(self, tmp_path):
        root = self._lock(tmp_path, f"old-container-{os.getpid()}")
        assert wp.clear_stale_singleton(root) is True
        assert not any((root / n).is_symlink() for n in
                       ("SingletonLock", "SingletonCookie", "SingletonSocket"))

    def test_a_lock_of_a_dead_process_is_removed(self, tmp_path):
        import socket

        root = self._lock(tmp_path, f"{socket.gethostname()}-{dead_pid()}")
        assert wp.clear_stale_singleton(root) is True and not (root / "SingletonLock").is_symlink()

    def test_a_live_lock_on_this_host_stays(self, tmp_path):
        import socket

        root = self._lock(tmp_path, f"{socket.gethostname()}-{os.getpid()}")
        assert wp.clear_stale_singleton(root) is False and (root / "SingletonLock").is_symlink()

    def test_no_lock_is_nothing_to_do(self, tmp_path):
        assert wp.clear_stale_singleton(tmp_path) is False


class TestOwnerIdentity:
    """A restarted container gives its server the same pid again."""

    def test_this_process_has_a_start_mark(self):
        assert wp.proc_start(os.getpid()) != "" and wp.proc_start(dead_pid()) == ""
        assert wp.proc_start(0) == "" and wp.proc_start("x") == ""

    async def test_the_same_pid_from_an_earlier_process_is_dead(self, make):
        import socket

        r = make(warm_pool_size=1)
        pool, host = r.pool, socket.gethostname().replace(":", "_")
        me = os.getpid()
        assert pool._owner_alive(pool._me)
        assert pool._owner_alive(f"{me}:aaaa:{host}:{wp.proc_start(me)}")
        assert not pool._owner_alive(f"{me}:aaaa:{host}:1")  # same pid, started at another time
        assert not pool._owner_alive(f"{me}:aaaa:some-other-container:{wp.proc_start(me)}")
        assert pool._owner_alive(f"{me}:aaaa") and not pool._owner_alive(f"{dead_pid()}:aaaa")

    async def test_a_lease_of_an_earlier_process_is_reclaimed_at_once(self, make):
        import socket

        r = make(warm_pool_size=1)
        (sid,) = await r.stock(1)
        ghost = f"{os.getpid()}:dead:{socket.gethostname().replace(':', '_')}:1"
        r.set(sid, state="leased", owner=ghost, hot_owner=ghost, state_since=r.now)
        did = await r.pool.maintain_once()
        assert did["reclaimed"] == 1
        s = r.row(sid)
        assert (s.state, s.owner, s.hot_owner) == ("ready", "", "")
        assert (await r.pool.acquire("shop.example")).session_id == sid


class TestLearnedHosts:
    """The list of hosts only a warm session got through, kept on disk."""

    async def test_a_noted_host_opens_on_the_pool_until_it_ages_out(self, make):
        r = make(warm_pool_size=1)
        assert not r.pool.needs("shop.example")
        r.pool.note_need("WWW.Shop.example", origin="https://www.shop.example/")
        r.pool.note_need("shop.example")
        assert r.pool.needs("shop.example") and not r.pool.needs("other.example")
        (row,) = r.pool.status()["needs"]
        assert (row["host"], row["hits"], row["origin"], row["opens_on_pool"]) == (
            "shop.example", 2, "https://www.shop.example/", True)
        r.now += 14 * DAY + 60.0
        assert not r.pool.needs("shop.example") and r.pool.status()["needs"] == []

    async def test_the_list_is_on_disk_for_the_next_process(self, make):
        r = make(warm_pool_size=1)
        r.pool.note_need("shop.example")
        again = r.make_pool()
        assert again.needs("shop.example")

    async def test_a_replayable_host_is_listed_but_opens_on_the_cheap_tiers(self, make):
        r = make(warm_pool_size=1)
        r.pool.note_need("cf.example", replay=True)
        assert not r.pool.needs("cf.example")
        assert r.pool.status()["needs"][0]["opens_on_pool"] is False
        r.pool.note_need("dd.example")
        r.pool.need_cheap("dd.example")
        assert not r.pool.needs("dd.example")
        assert [n["host"] for n in r.pool.status()["needs"]] == ["cf.example", "dd.example"]

    async def test_an_off_pool_learns_nothing(self, make):
        r = make(warm_pool_size=0)
        r.pool.note_need("shop.example")
        assert not r.pool.needs("shop.example") and r.pool.needed_hosts() == []


class TestPrime:
    """Sessions read a learned host's front page ahead of need."""

    def rig(self, make, **over):
        r = make(**{"warm_pool_size": 2, "warm_pool_prime": 8, **over})
        r.primed = []
        r.answers = []

        async def prime(client, url):
            r.primed.append((client.sid, url))
            return r.answers.pop(0) if r.answers else "pass"

        r.pool.prime_fn = prime
        return r

    async def test_each_session_visits_each_learned_host_once(self, make):
        r = self.rig(make)
        ids = await r.stock(2)
        r.pool.note_need("shop.example", origin="https://www.shop.example/")
        seen = []
        for _ in range(4):
            r.now += 10.0
            did = await r.pool.maintain_once()
            seen.append(did.get("primed"))
        assert [bool(x) for x in seen] == [True, True, False, False]
        assert sorted(sid for sid, _ in r.primed) == sorted(ids)
        assert {url for _, url in r.primed} == {"https://www.shop.example/"}
        assert r.pool.status()["needs"][0]["sessions_through"] == 2
        assert all(r.row(sid).state == "ready" and r.row(sid).passes == 1 for sid in ids)
        assert r.pool.status()["misses"] == 0

    async def test_a_refused_visit_is_a_wall_for_that_session_only(self, make):
        r = self.rig(make, warm_pool_max_blocks=5)
        await r.stock(2)
        r.pool.note_need("shop.example")
        r.answers = ["block", "pass"]
        for _ in range(3):
            r.now += 10.0
            await r.pool.maintain_once()
        assert len(r.primed) == 2 and r.primed[0][1] == "https://shop.example/"
        walled, through = r.primed[0][0], r.primed[1][0]
        assert (await r.pool.acquire("shop.example")).session_id == through
        assert r.pool.status()["needs"][0]["sessions_through"] == 1
        # The visit was nobody's request: its refusal is not a block.
        s = r.row(walled)
        assert (s.state, s.blocks, s.total_blocks, s.uses) == ("ready", 0, 0, 1)

    async def test_no_visits_without_a_prime_function_or_with_prime_zero(self, make):
        r = self.rig(make, warm_pool_prime=0)
        await r.stock(2)
        r.pool.note_need("shop.example")
        r.now += 10.0
        assert "primed" not in await r.pool.maintain_once() and r.primed == []
        r2 = make(warm_pool_size=1, warm_pool_prime=8)
        r2.pool.note_need("shop.example")
        assert "primed" not in await r2.pool.maintain_once()

    async def test_a_hard_host_is_not_visited(self, make):
        r = self.rig(make, warm_pool_size=4, warm_pool_max_blocks=9)
        await r.stock(4)
        r.pool.note_need("wall.example")
        for _ in range(3):
            await _use(r, "wall.example", "block")
        r.now += 10.0
        assert "primed" not in await r.pool.maintain_once() and r.primed == []


class TestReplayThatFails:
    async def test_a_second_rescue_inside_the_window_opens_the_host_on_the_pool(self, make):
        r = make(warm_pool_size=1)
        r.pool.note_need("dd.example", replay=True)
        assert not r.pool.needs("dd.example")
        r.now += 600.0
        r.pool.note_need("dd.example", replay=True)  # rescued again: the replay did not work
        assert r.pool.needs("dd.example") and r.make_pool().needs("dd.example")

    async def test_a_rescue_long_after_is_a_new_replay_chance(self, make):
        r = make(warm_pool_size=1)
        r.pool.note_need("cf.example", replay=True)
        r.now += 7200.0
        r.pool.note_need("cf.example", replay=True)
        assert not r.pool.needs("cf.example")


# -- pace, warm quality, curriculum spread, proxies ------------------------------

PACE = dict(warm_pool_warms_per_hour=8, warm_pool_warms_per_day=24, warm_pool_warm_gap_s=300.0,
            warm_pool_warm_burst=6, warm_pool_parallel=3)
WALLED = ("w1.example", "w2.example", "w3.example")
PROXY3 = "socks5://third.example:1080"


@pytest.fixture
def no_stagger(monkeypatch):
    monkeypatch.setattr(wp, "_WARM_STAGGER_S", 0.0)


async def _retire_one(r: Rig) -> None:
    """Take one ready session out, as a burn would."""
    sid = next(s.id for s in r.pool._sessions(("ready",)))
    assert await r.pool.retire(sid)


@pytest.mark.usefixtures("no_stagger")
class TestPace:
    """Background warms are paced per egress, from the store."""

    def test_the_shipped_defaults(self):
        from searchio.config import Settings

        f = Settings.model_fields
        assert (f["warm_pool_warms_per_hour"].default, f["warm_pool_warms_per_day"].default) == (8, 24)
        assert (f["warm_pool_warm_gap_s"].default, f["warm_pool_warm_burst"].default) == (300.0, 6)
        assert f["warm_pool_wall_share"].default == 0.34
        assert f["warm_pool_prime_gap_s"].default == 300.0

    async def test_no_pace_settings_means_no_pace(self, make):
        r = make(warm_pool_size=5, warm_pool_parallel=3)
        assert r.pool._pace("direct", r.now) == (0.0, "")
        await r.pool.maintain_once()
        assert r.pool._pace("direct", r.now, "refreshed", 2) == (0.0, "")

    async def test_the_first_fill_is_fast_and_then_warms_are_spaced(self, make):
        r = make(warm_pool_size=5, **PACE)
        first = await r.pool.maintain_once()
        second = await r.pool.maintain_once()
        assert (len(first["warms"]), len(second["warms"])) == (3, 2)
        assert r.pool.status()["counts"]["ready"] == 5
        # A burned session's replacement still comes at once: the sixth warm.
        r.now += 60.0
        await _retire_one(r)
        did = await r.pool.maintain_once()
        assert did["created"] and did["warm_ok"] is True
        # The seventh waits for the gap.
        r.now += 60.0
        await _retire_one(r)
        did = await r.pool.maintain_once()
        assert "warms" not in did and not did["created"]
        assert did["pace_wait_s"] == 240.0 and "gap" in did["pace"]
        assert r.pool.status()["counts"]["ready"] == 4
        r.now += 241.0
        did = await r.pool.maintain_once()
        assert len(did["warms"]) == 1 and r.pool.status()["counts"]["ready"] == 5

    async def test_a_refresh_always_waits_for_the_gap(self, make):
        r = make(warm_pool_size=2, **PACE)
        a, b = await r.stock(2)
        r.now += 99.0  # the last warm was 100 s ago
        r.set(a, warmed_at=r.now - 49 * 3600.0)
        r.set(b, warmed_at=r.now - 49 * 3600.0)
        did = await r.pool.maintain_once()
        assert "warms" not in did and did["pace_wait_s"] == 200.0  # 300 s after the last warm
        assert "gap" in did["pace"]
        r.now += 200.0
        did = await r.pool.maintain_once()
        assert did["refreshed"] == did["warms"][0]
        r.now += 60.0
        assert "warms" not in await r.pool.maintain_once()  # the second waits its turn
        r.now += 241.0
        assert (await r.pool.maintain_once())["refreshed"]

    async def test_the_hourly_budget(self, make):
        r = make(warm_pool_size=5, warm_pool_parallel=3, warm_pool_warms_per_hour=3)
        assert len((await r.pool.maintain_once())["warms"]) == 3
        r.now += 600.0
        did = await r.pool.maintain_once()
        assert "warms" not in did and did["pace"] == "direct: 3 warms an hour"
        assert did["pace_wait_s"] == 3000.0
        row = r.pool.status()["egress"][0]
        assert (row["egress"], row["warms_hour"], row["warms_day"]) == ("direct", 3, 3)
        assert row["next_warm_s"] == 3000.0 and row["waits_for"] == "3 warms an hour"
        r.now += 3001.0
        assert len((await r.pool.maintain_once())["warms"]) == 2

    async def test_the_daily_budget(self, make):
        r = make(warm_pool_size=6, warm_pool_parallel=3, warm_pool_warms_per_day=4)
        assert len((await r.pool.maintain_once())["warms"]) == 3
        assert len((await r.pool.maintain_once())["warms"]) == 1  # the batch stops at the budget
        r.now += 7200.0
        did = await r.pool.maintain_once()
        assert "warms" not in did and "4 warms a day" in did["pace"]
        r.now += 86400.0
        assert len((await r.pool.maintain_once())["warms"]) == 2

    async def test_the_budget_is_in_the_store_so_a_restart_keeps_it(self, make):
        r = make(warm_pool_size=5, warm_pool_parallel=3, warm_pool_warms_per_hour=3)
        await r.pool.maintain_once()
        again = r.make_pool()  # a new process on the same directory
        did = await again.maintain_once()
        assert "warms" not in did and "3 warms an hour" in did["pace"]
        assert again.status()["egress"][0]["warms_hour"] == 3

    async def test_a_warm_asked_for_by_name_is_counted_and_never_waits(self, make):
        r = make(warm_pool_size=4, warm_pool_parallel=3, warm_pool_warms_per_hour=2)
        await r.stock(3)  # warm_session(): the operator's own decision
        assert r.pool.status()["egress"][0]["warms_hour"] == 3
        did = await r.pool.maintain_once()
        assert "warms" not in did and "2 warms an hour" in did["pace"]

    async def test_a_warm_that_never_launched_is_not_in_the_budget(self, make):
        r = make(warm_pool_size=1, warm_pool_warms_per_hour=1)
        r.prepare = lambda c: setattr(c, "ensure_error", SidecarUnavailable("no interpreter"))
        report = await r.pool.warm_session()
        assert not report.ok
        assert r.pool.status()["egress"][0]["warms_hour"] == 0
        assert r.pool.history(1)[0]["warm_launch_failed"] == 1


@pytest.mark.usefixtures("no_stagger")
class TestWarmQuality:
    """Warms that come back walled slow the pool down."""

    async def test_one_walled_warm_is_not_enough_to_judge(self, make):
        r = make(warm_pool_size=3, **PACE)
        r.reports = [Report(walled=WALLED)]
        await r.pool.warm_session()
        st = r.pool.status()
        assert (st["pace"]["level"], st["pace"]["wall_share"], st["pace"]["note"]) == ("ok", 0.5, "")

    async def test_mostly_walled_warms_slow_the_pool(self, make):
        r = make(warm_pool_size=6, **PACE)
        r.reports = [Report(walled=WALLED) for _ in range(3)]
        assert len((await r.pool.maintain_once())["warms"]) == 3
        st = r.pool.status()
        assert (st["pace"]["level"], st["pace"]["wall_share"]) == ("slow", 0.5)
        assert "refusing this address" in st["pace"]["note"] and "15 min" in st["pace"]["note"]
        assert "50%" in st["pace"]["note"] and st["pace"]["parallel"] == 1
        # The burst no longer applies: the next warm waits three gaps.
        r.now += 60.0
        did = await r.pool.maintain_once()
        assert "warms" not in did and did["pace_wait_s"] == 840.0
        assert "refusing" in did["pace"]
        # Then one at a time, though three could run side by side.
        r.now += 841.0
        did = await r.pool.maintain_once()
        assert len(did["warms"]) == 1
        row = r.pool.history(1)[0]
        assert (row["sites_loaded"], row["sites_walled"], row["warm_wall_share"]) == (12, 9, 0.429)

    async def test_good_warms_bring_the_pace_back(self, make):
        r = make(warm_pool_size=8, **PACE)
        r.reports = [Report(walled=WALLED) for _ in range(2)]
        await r.stock(2)
        assert r.pool.status()["pace"]["level"] == "slow"
        await r.stock(3)  # three clean warms: 6 walled of 21 sites
        assert r.pool.status()["pace"]["level"] == "ok"

    async def test_old_evidence_runs_out(self, make):
        r = make(warm_pool_size=4, **PACE)
        r.reports = [Report(walled=WALLED) for _ in range(2)]
        await r.stock(2)
        r.now += wp._QUALITY_WINDOW_S + 1.0
        st = r.pool.status()["pace"]
        assert (st["level"], st["wall_share"]) == ("ok", None)

    async def test_a_refused_address_is_not_ground_further(self, make):
        r = make(warm_pool_size=2, **PACE)
        heavy = ("w1.example", "w2.example", "w3.example", "w4.example", "w5.example")
        r.reports = [Report(visited=("a.example",), walled=heavy) for _ in range(2)]
        a, b = await r.stock(2)
        st = r.pool.status()["pace"]
        assert st["level"] == "refused" and "60 min" in st["note"] and "not refreshed" in st["note"]
        # A stale session is left alone, however long ago the last warm was.
        r.now += 2 * 3600.0
        r.set(a, warmed_at=r.now - 49 * 3600.0)
        did = await r.pool.maintain_once()
        assert "warms" not in did and "no refresh" in did["pace"]
        # A missing session is still replaced, one at a time, an hour apart.
        assert await r.pool.retire(b)
        did = await r.pool.maintain_once()
        assert len(did["warms"]) == 1 and did["created"]

    async def test_the_share_line_is_a_setting_and_zero_turns_it_off(self, make):
        r = make(warm_pool_size=4, warm_pool_wall_share=0.0, **PACE)
        r.reports = [Report(walled=WALLED) for _ in range(3)]
        await r.stock(3)
        assert r.pool.status()["pace"]["level"] == "ok"
        r2 = make(warm_pool_dir=str(r.pool.dir) + "-2", warm_pool_size=4, warm_pool_wall_share=0.2,
                  **PACE)
        r2.reports = [Report(walled=("w1.example",)) for _ in range(3)]  # 3 of 12
        await r2.stock(3)
        assert r2.pool.status()["pace"]["level"] == "slow"


class TestSpread:
    """Sites that walled recent warms are left out of the next plans."""

    def rig(self, make, **over):
        r = make(**{"warm_pool_size": 4, **over})
        r.avoids = []

        async def warm(client, session, mode="", avoid=None):
            r.avoids.append(list(avoid or []))
            return r.reports.pop(0) if r.reports else Report()

        pool = WarmPool(r.settings, launcher=r.launch, warm_fn=warm, close_fn=r.flush,
                        clock=lambda: r.now, sleep=r.sleep)
        r.pools.append(pool)
        r.pool = pool
        return r

    async def test_a_site_that_walled_a_warm_is_avoided_for_a_while(self, make):
        r = self.rig(make)
        r.reports = [Report(walled=("www.Google.com", "cnn.com")),
                     Report(walled=("google.com",))]
        await r.stock(3)
        # Worst first: google walled two warms, cnn one.
        assert r.avoids == [[], ["cnn.com", "google.com"], ["google.com", "cnn.com"]]
        row = r.pool.status()["egress"][0]
        assert row["avoided_sites"] == ["google.com", "cnn.com"]
        r.now += wp._SITE_HALF_LIFE_S + 60.0  # one wall is forgotten after a half-life
        assert r.pool._avoid_sites("direct", r.now) == ["google.com"]
        r.now += wp._SITE_HALF_LIFE_S
        assert r.pool._avoid_sites("direct", r.now) == []

    async def test_a_site_that_loads_again_is_no_longer_avoided(self, make):
        r = self.rig(make)
        r.reports = [Report(walled=("cnn.com",)), Report(visited=("cnn.com", "b.example"))]
        await r.stock(2)
        assert r.pool._avoid_sites("direct", r.now) == []

    async def test_site_walls_are_kept_per_egress(self, make):
        r = self.rig(make, warm_pool_proxies=[PROXY, PROXY2])
        r.reports = [Report(walled=("cnn.com",))]
        await r.stock(3)  # PROXY, PROXY2, PROXY
        assert r.avoids == [[], [], ["cnn.com"]]
        assert r.pool._avoid_sites(wp.egress_label(PROXY2), r.now) == []

    async def test_the_list_is_on_disk_for_the_next_process(self, make):
        r = self.rig(make)
        r.reports = [Report(walled=("cnn.com",))]
        await r.stock(1)
        assert r.make_pool()._avoid_sites("direct", r.now) == ["cnn.com"]

    async def test_the_built_in_warm_hands_the_list_to_the_plan(self, make, monkeypatch):
        calls: list = []
        fake = types.ModuleType("searchio.net.warmer")
        fake.build_plan = lambda seed, **kw: calls.append(kw) or "PLAN"
        reports = [Report(walled=("cnn.com",))]

        async def run_warm(client, plan, **kw):
            return reports.pop(0) if reports else Report()

        async def graceful_close(client, **kw):
            return 0

        fake.run_warm, fake.graceful_close = run_warm, graceful_close
        monkeypatch.setitem(sys.modules, "searchio.net.warmer", fake)
        monkeypatch.setattr(searchio.net, "warmer", fake, raising=False)
        r = make()
        pool = WarmPool(r.settings, launcher=r.launch, clock=lambda: r.now, sleep=r.sleep)
        r.pools.append(pool)
        assert (await pool.warm_session()).ok and (await pool.warm_session()).ok
        assert calls == [{"mode": "quick", "sites": None, "tabs": 4},
                         {"mode": "quick", "sites": None, "tabs": 4, "avoid": ["cnn.com"]}]

    async def test_the_real_plan_leaves_the_walled_sites_out(self, make):
        from searchio.net import warmer

        r = self.rig(make)
        r.reports = [Report(walled=("google.com", "bing.com", "cnn.com", "reddit.com"))]
        await r.stock(1)
        avoid = r.pool._avoid_sites("direct", r.now)
        for seed in range(30):
            hosts = {warmer._host(s.url) for s in warmer.build_plan(seed, avoid=avoid).steps}
            assert not hosts & {"google.com", "bing.com", "cnn.com", "reddit.com"}


@pytest.mark.usefixtures("no_stagger")
class TestProxies:
    def test_what_a_proxy_url_is(self):
        for good in (PROXY, PROXY2, PROXY3, "https://p.example", "socks5h://u:p@p.example:9050",
                     "HTTP://198.51.100.7:8080"):
            assert wp.valid_proxy(good), good
        for bad in ("", " ", "p.example:8080", "ftp://p.example:21", "http://", "http://:8080",
                    "http://p.example:port", "http://p.example:8080 x", None, 8080):
            assert not wp.valid_proxy(bad), bad

    def test_the_label_is_stable_and_says_nothing(self):
        a, b = wp.egress_label(PROXY), wp.egress_label(PROXY2)
        assert a == wp.egress_label(" " + PROXY + " ") and a != b
        assert a.startswith("px-") and len(a) == 11
        assert wp.egress_label("") == "direct" and wp.egress_label(None) == "direct"
        for secret in ("s3cret", "user", "proxy", "example", "8080"):
            assert secret not in a

    def test_the_settings_take_the_list_and_never_show_it(self):
        from searchio.config import Settings

        s = Settings(warm_pool_proxies=[PROXY, PROXY3])
        assert s.warm_pool_proxies == [PROXY, PROXY3]
        assert "s3cret" not in repr(s) and "warm_pool_proxies" not in s.model_dump()

    async def test_a_new_session_takes_the_least_used_egress(self, make):
        r = make(warm_pool_size=6, warm_pool_proxies=[PROXY, PROXY2])
        a, b, c = await r.stock(3)
        assert [r.row(i).proxy for i in (a, b, c)] == [PROXY, PROXY2, PROXY]
        assert await r.pool.retire(a) and await r.pool.retire(c)
        # A counter would hand out PROXY2 again (three made so far).
        (d,) = await r.stock(1)
        assert r.row(d).proxy == PROXY
        st = r.pool.status()
        assert [(e["egress"], e["sessions"], e["configured"]) for e in st["egress"]] == [
            (wp.egress_label(PROXY), 1, True), (wp.egress_label(PROXY2), 1, True)]
        assert st["pace"]["per_egress"] is True
        assert st["pace"]["proxies"] == {"configured": 2, "invalid": 0, "resting": 0}

    async def test_an_entry_that_is_not_a_proxy_is_skipped_and_reported(self, make):
        r = make(warm_pool_size=3, warm_pool_proxies=["user:s3cret@proxy.example", PROXY2, PROXY2])
        ids = await r.stock(2)
        assert [r.row(i).proxy for i in ids] == [PROXY2, PROXY2]
        st = r.pool.status()
        assert st["pace"]["proxies"] == {"configured": 1, "invalid": 1, "resting": 0}
        assert "not a proxy URL" in st["pace"]["note"]
        assert "s3cret" not in json.dumps(st) and "egress.example" not in json.dumps(st)

    async def test_no_usable_proxy_never_means_the_machine_s_own_address(self, make):
        r = make(warm_pool_size=2, warm_pool_proxies=["nonsense"])
        report = await r.pool.warm_session()
        assert isinstance(report, WarmSkipped) and "proxy" in report.error
        did = await r.pool.maintain_once()
        assert "warms" not in did and did["pace"] == "no proxy can take a session"
        assert r.pool._sessions() == [] and r.events == []

    async def test_a_proxy_that_keeps_failing_gets_no_new_session(self, make):
        r = make(warm_pool_size=4, warm_pool_proxies=[PROXY, PROXY2])
        nothing = dict(ok=False, visited=(), error="0 of 6 site(s) loaded, need 2")
        r.reports = [Report(**nothing) for _ in range(3)]
        for _ in range(3):  # the same new session, on PROXY, three times
            assert not (await r.pool.warm_session()).ok
        dead = wp.egress_label(PROXY)
        st = r.pool.status()
        row = next(e for e in st["egress"] if e["egress"] == dead)
        assert (row["disabled"], row["fails"], row["disabled_h"]) == (True, 3, 6.0)
        assert row["note"] == "no site could be reached"
        assert st["pace"]["proxies"]["resting"] == 1 and dead in st["pace"]["note"]
        assert st["counts"]["retired"] == 1  # three failed warms
        # Every new session now goes out through the other proxy.
        ids = await r.stock(3)
        assert {r.row(i).proxy for i in ids} == {PROXY2}
        # After the rest it gets one more session; one more failure and it rests again.
        r.now += wp._EGRESS_REST_S + 1.0
        assert not next(e for e in r.pool.status()["egress"] if e["egress"] == dead)["disabled"]
        r.reports = [Report(**nothing)]
        report = await r.pool.warm_session()
        assert not report.ok and r.row(report.session_id).proxy == PROXY
        assert next(e for e in r.pool.status()["egress"] if e["egress"] == dead)["disabled"]

    async def test_a_warm_that_works_clears_the_failures(self, make):
        r = make(warm_pool_size=4, warm_pool_proxies=[PROXY])
        r.reports = [Report(ok=False, visited=()), Report(ok=False, visited=()), Report()]
        for _ in range(3):
            await r.pool.warm_session()
        row = r.pool.status()["egress"][0]
        assert (row["disabled"], row["fails"], row["total_fails"], row["note"]) == (False, 0, 2, "")

    async def test_a_launch_the_machine_failed_counts_against_the_proxy(self, make):
        r = make(warm_pool_size=2, warm_pool_proxies=[PROXY])
        r.prepare = lambda c: setattr(c, "ensure_error", SidecarUnavailable("proxy refused"))
        for _ in range(3):
            await r.pool.warm_session()
        row = r.pool.status()["egress"][0]
        assert row["disabled"] is True and row["note"] == "the browser did not start"

    async def test_walls_are_not_a_dead_proxy(self, make):
        r = make(warm_pool_size=2, warm_pool_proxies=[PROXY])
        r.reports = [Report(ok=False, visited=(), walled=WALLED) for _ in range(3)]
        for _ in range(3):
            await r.pool.warm_session()
        assert r.pool.status()["egress"][0]["fails"] == 0

    async def test_the_budget_is_per_egress(self, make):
        r = make(warm_pool_size=6, warm_pool_parallel=3, warm_pool_warms_per_hour=1,
                 warm_pool_proxies=[PROXY, PROXY2])
        did = await r.pool.maintain_once()
        assert len(did["warms"]) == 2  # one through each proxy, not three and not one
        assert sorted(r.row(i).proxy for i in did["warms"]) == sorted([PROXY, PROXY2])
        did = await r.pool.maintain_once()
        assert "warms" not in did and did["pace"] == "1 warms an hour"
        r.now += 3601.0
        assert len((await r.pool.maintain_once())["warms"]) == 2

    async def test_a_stored_egress_label_is_resolved_before_a_cold_lease(self, make):
        r = make(warm_pool_size=1, warm_pool_proxies=[PROXY])
        (sid,) = await r.stock(1)
        stored = r.pool._store.read("SELECT proxy FROM sessions WHERE id = ?", (sid,))
        assert stored[0][0] == wp.egress_label(PROXY)
        candidates = r.pool._candidates("shop.example", r.now)
        assert [s.id for s in candidates] == [sid]
        assert candidates[0].proxy == PROXY  # never the credential-free storage label

        first = r.clients[0]
        await r.pool._shut(sid, first, flush=False)
        lease = await r.pool.acquire("shop.example")
        assert lease is not None and lease.client is not first
        assert lease.client.proxy == PROXY
        await r.pool.release(lease, "neutral")

        # Removing the egress must not turn its old session into a direct read.
        r.settings.warm_pool_proxies = []
        assert r.pool._candidates("shop.example", r.now) == []

    async def test_a_session_on_a_proxy_no_longer_configured_is_still_shown(self, make):
        r = make(warm_pool_size=2, warm_pool_proxies=[PROXY])
        await r.stock(1)
        r.settings.warm_pool_proxies = [PROXY2]
        await r.stock(1)
        rows = r.pool.status()["egress"]
        assert [(e["egress"], e["configured"], e["sessions"]) for e in rows] == [
            (wp.egress_label(PROXY2), True, 1), (wp.egress_label(PROXY), False, 1)]


# -- visits ahead of need never cost a session -------------------------------------


async def _prime(r: Rig, sid: str, host: str, outcome: str) -> None:
    """What _step_prime does with one session and one host."""
    lease = await r.pool._acquire(host, only=sid)
    assert lease is not None and lease.session_id == sid
    await r.pool.release(lease, outcome, vendor="datadome", speculative=True)
    r.now += 10.0


class TestSpeculativeRelease:
    async def test_a_refused_visit_never_burns_the_session(self, make):
        # Tonight's case: refused on a prime, then a peer read the host.
        r = make(warm_pool_size=2, warm_pool_burned="retire", warm_pool_max_blocks=1)
        a, b = await r.stock(2)
        await _prime(r, a, "crunch.example", "block")
        s = r.row(a)
        assert (s.state, s.blocks, s.total_blocks, s.quarantines) == ("ready", 0, 0, 0)
        assert await _use(r, "crunch.example", "pass") == b  # the wall still steers the read
        st = r.pool.status()
        assert (st["burned"], st["counts"]["retired"], st["counts"]["ready"]) == (0, 0, 2)
        assert not r.pool._burn_pending and not r.pool._wake.is_set()
        assert next(x for x in st["sessions"] if x["id"] == a)["walled_hosts"] == 1

    async def test_the_same_refusal_on_a_real_read_does_burn(self, make):
        r = make(warm_pool_size=2, warm_pool_burned="retire", warm_pool_max_blocks=5)
        await r.stock(2)
        a = await _use(r, "crunch.example", "block")
        assert await _use(r, "crunch.example", "pass") != a
        assert r.row(a).state == "retired"

    async def test_visits_do_not_make_a_host_hard(self, make):
        r = make(warm_pool_size=4, warm_pool_burned="retire", warm_pool_max_blocks=2)
        ids = await r.stock(4)
        for sid in ids[:3]:
            await _prime(r, sid, "wall.example", "block")
        assert not r.pool.refuses("wall.example")
        lease = await r.pool.acquire("wall.example")
        assert lease is not None and lease.session_id == ids[3]
        # Its real refusal is the first real evidence: one block, not a hard host.
        await r.pool.release(lease, "block")
        assert r.row(ids[3]).blocks == 1 and not r.pool.refuses("wall.example")

    async def test_a_real_wall_replaces_a_speculative_one(self, make):
        r = make(warm_pool_size=1, warm_pool_max_blocks=9, warm_pool_wall_ttl_s=5.0)
        (a,) = await r.stock(1)
        await _prime(r, a, "shop.example", "block")
        assert r.pool._store.read("SELECT walls, wall_spec FROM hosts") == [(1, 1)]
        assert await _use(r, "shop.example", "block") == a  # the short wall has run out
        rows = r.pool._store.read(
            "SELECT walls, wall_spec FROM hosts WHERE session_id = ? AND host = ?",
            (a, "shop.example"))
        assert rows == [(2, 0)] and r.row(a).blocks == 1

    async def test_a_visit_that_got_through_is_a_pass_but_not_proof(self, make):
        r = make(warm_pool_size=2, warm_pool_burned="retire", warm_pool_max_blocks=5)
        await r.stock(2)
        a = await _use(r, "shop.example", "block")
        b = next(s.id for s in r.pool._sessions(("ready",)) if s.id != a)
        r.set(a, blocks=1)
        await _prime(r, b, "shop.example", "pass")
        assert r.row(a).state == "ready" and r.pool.status()["burned"] == 0
        s = r.row(b)
        assert (s.passes, s.uses) == (1, 1)
        # Affinity: the session the host let in is the first choice for it.
        assert (await r.pool.acquire("shop.example")).session_id == b

    async def test_a_visit_does_not_touch_the_block_run(self, make):
        r = make(warm_pool_size=1, warm_pool_max_blocks=9)
        (a,) = await r.stock(1)
        await _use(r, "one.example", "block")
        await _prime(r, a, "two.example", "pass")
        assert r.row(a).blocks == 1
        await _prime(r, a, "three.example", "block")
        assert (r.row(a).blocks, r.row(a).total_blocks) == (1, 1)

    async def test_visits_are_counted_as_primes_not_as_leases(self, make):
        r = make(warm_pool_size=2)
        a, b = await r.stock(2)
        await _prime(r, a, "shop.example", "block")
        await _prime(r, b, "shop.example", "pass")
        st = r.pool.status()
        assert (st["leases"], st["passes"], st["blocks"], st["misses"]) == (0, 0, 0, 0)

    async def test_an_error_or_neutral_visit_is_what_it_always_was(self, make):
        r = make(warm_pool_size=1, warm_pool_hot=1)
        (a,) = await r.stock(1)
        await _prime(r, a, "shop.example", "neutral")
        assert r.row(a).state == "ready" and a in r.pool._clients
        await _prime(r, a, "shop.example", "error")
        assert r.row(a).errors == 1 and a not in r.pool._clients

    async def test_release_keeps_its_old_signature(self, make):
        import inspect

        params = inspect.signature(WarmPool.release).parameters
        assert list(params) == ["self", "lease", "outcome", "vendor", "speculative"]
        assert params["vendor"].kind is params["speculative"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["speculative"].default is False


class TestPrimeCaps(TestPrime):
    """A prime cannot grind a site."""

    async def test_a_refused_prime_costs_no_session(self, make):
        r = self.rig(make, warm_pool_burned="retire", warm_pool_max_blocks=1)
        ids = await r.stock(2)
        r.pool.note_need("crunch.example")
        r.answers = ["block", "pass"]
        for _ in range(3):
            r.now += 10.0
            await r.pool.maintain_once()
        assert len(r.primed) == 2
        st = r.pool.status()
        assert (st["burned"], st["counts"]["ready"], st["counts"]["retired"]) == (0, 2, 0)
        assert all(r.row(sid).blocks == 0 for sid in ids)
        row = r.pool.history(1)[0]
        assert (row["prime_pass"], row["prime_block"], row["leases"], row["blocks"]) == (1, 1, 0, 0)

    async def test_one_visit_per_host_per_gap(self, make):
        r = self.rig(make, warm_pool_prime_gap_s=300.0)
        await r.stock(2)
        r.pool.note_need("shop.example")
        r.pool.note_need("other.example")
        for _ in range(4):
            r.now += 10.0
            await r.pool.maintain_once()
        # One visit to each host, then nothing until the gap has passed.
        assert sorted(url for _, url in r.primed) == ["https://other.example/",
                                                      "https://shop.example/"]
        r.now += 300.0
        await r.pool.maintain_once()
        assert len(r.primed) == 3

    async def test_a_host_that_refuses_visits_is_left_alone(self, make):
        r = self.rig(make, warm_pool_size=4, warm_pool_burned="retire", warm_pool_max_blocks=1)
        ids = await r.stock(4)
        r.pool.note_need("wall.example")
        r.answers = ["block", "block", "block", "block"]
        for _ in range(6):
            r.now += 10.0
            await r.pool.maintain_once()
        assert len(r.primed) == wp.PRIME_MAX_REFUSED == 2
        st = r.pool.status()
        assert st["pace"]["primes_resting"] == ["wall.example"]
        assert (st["burned"], st["counts"]["ready"]) == (0, 4)
        assert all(r.row(sid).blocks == 0 for sid in ids) and not r.pool.refuses("wall.example")
        # After a wall TTL it gets one more try; another refusal rests it again.
        r.now += 21600.0 + 1.0
        await r.pool.maintain_once()
        r.now += 10.0
        await r.pool.maintain_once()
        assert len(r.primed) == 3 and r.pool.status()["pace"]["primes_resting"] == ["wall.example"]

    async def test_a_visit_that_gets_through_clears_the_run(self, make):
        r = self.rig(make, warm_pool_size=4)
        await r.stock(4)
        r.pool.note_need("shop.example")
        r.answers = ["block", "pass", "block", "pass"]
        for _ in range(6):
            r.now += 10.0
            await r.pool.maintain_once()
        # Two refusals, never two in a row: the host is not rested.
        assert len(r.primed) == 4 and r.pool.status()["pace"]["primes_resting"] == []


# -- history -----------------------------------------------------------------------

OLD_SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY, profile_dir TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'new',
    created REAL NOT NULL DEFAULT 0, warmed_at REAL NOT NULL DEFAULT 0,
    warm_count INTEGER NOT NULL DEFAULT 0, last_used REAL NOT NULL DEFAULT 0,
    ready_at REAL NOT NULL DEFAULT 0, uses INTEGER NOT NULL DEFAULT 0,
    passes INTEGER NOT NULL DEFAULT 0, blocks INTEGER NOT NULL DEFAULT 0,
    total_blocks INTEGER NOT NULL DEFAULT 0, quarantines INTEGER NOT NULL DEFAULT 0,
    errors INTEGER NOT NULL DEFAULT 0, cookies INTEGER NOT NULL DEFAULT 0,
    cookie_domains INTEGER NOT NULL DEFAULT 0, sites_ok INTEGER NOT NULL DEFAULT 0,
    viewport_w INTEGER NOT NULL DEFAULT 0, viewport_h INTEGER NOT NULL DEFAULT 0,
    proxy TEXT NOT NULL DEFAULT '', seed INTEGER NOT NULL DEFAULT 0,
    curriculum INTEGER NOT NULL DEFAULT 0, note TEXT NOT NULL DEFAULT '',
    owner TEXT NOT NULL DEFAULT '', hot_owner TEXT NOT NULL DEFAULT '',
    state_since REAL NOT NULL DEFAULT 0, warm_fails INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE hosts (
    session_id TEXT NOT NULL, host TEXT NOT NULL, last_wall REAL NOT NULL DEFAULT 0,
    last_pass REAL NOT NULL DEFAULT 0, walls INTEGER NOT NULL DEFAULT 0,
    passes INTEGER NOT NULL DEFAULT 0, vendor TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (session_id, host)
);
CREATE TABLE needs (
    host TEXT PRIMARY KEY, origin TEXT NOT NULL DEFAULT '', replay INTEGER NOT NULL DEFAULT 0,
    first REAL NOT NULL DEFAULT 0, last REAL NOT NULL DEFAULT 0, hits INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE counters (name TEXT PRIMARY KEY, n INTEGER NOT NULL DEFAULT 0);
"""


def utc_day(ts: float) -> str:
    import time

    return time.strftime("%Y-%m-%d", time.gmtime(ts))


class TestHistory:
    async def test_one_row_per_day_with_the_metrics_and_the_rates(self, make):
        r = make(warm_pool_size=2, warm_pool_max=3, warm_pool_burned="retire",
                 warm_pool_max_blocks=5)
        rows = r.pool.history()
        assert len(rows) == 14 and rows[-1]["day"] == utc_day(T0)
        assert [x["day"] for x in rows] == sorted(x["day"] for x in rows)
        assert set(rows[-1]) == {"day", *wp.HISTORY_METRICS, "burns", "retired", "session_days",
                                 "burn_per_lease", "burn_per_session_day", "rescue_pass_rate",
                                 "warm_success_rate", "warm_wall_share"}
        assert all(rows[-1][m] == 0 for m in wp.HISTORY_METRICS)
        assert rows[-1]["burn_per_lease"] is None and rows[-1]["rescue_pass_rate"] is None

        r.reports = [Report(), Report(walled=("w.example",)), Report(ok=False, visited=("a.example",))]
        await r.stock(2)
        assert not (await r.pool.warm_session()).ok
        a = await _use(r, "shop.example", "block")
        await _use(r, "shop.example", "pass")  # proves ``a`` burned
        await _use(r, "ok.example", "pass")
        await _use(r, "ok.example", "pass")
        today = r.pool.history(1)[0]
        assert r.row(a).state == "retired"
        assert (today["created"], today["warm_ok"], today["warm_failed"]) == (3, 2, 1)
        assert (today["sites_loaded"], today["sites_walled"]) == (7, 1)
        assert (today["leases"], today["passes"], today["blocks"]) == (4, 3, 1)
        assert (today["burn_proof"], today["burn_streak"], today["burns"]) == (1, 0, 1)
        assert (today["retire_burn"], today["retired"], today["sessions_peak"]) == (1, 1, 3)
        assert today["burn_per_lease"] == 0.25 and today["burn_per_session_day"] == 0.333
        assert today["rescue_pass_rate"] == 0.75 and today["warm_success_rate"] == 0.667
        assert today["warm_wall_share"] == 0.125

    async def test_streak_burns_misses_hard_skips_and_errors(self, make):
        r = make(warm_pool_size=4, warm_pool_burned="retire", warm_pool_max_blocks=2)
        await r.stock(4)
        for _ in range(3):
            await _use(r, "wall.example", "block")
        assert await r.pool.acquire("wall.example") is None  # hard: not a miss
        lease = await r.pool.acquire("x.example")
        await r.pool.release(lease, "error")
        r.now += 10.0
        sid = await _use(r, "one.example", "block")
        r.set(sid, blocks=1)  # one more refusal ends its run
        lease = await r.pool._acquire("two.example", only=sid)
        await r.pool._release(lease, "block", "")
        held = [await r.pool.acquire("busy.example") for _ in range(3)]
        assert await r.pool.acquire("busy.example") is None  # nothing left: a miss
        for lease in held:
            await r.pool.release(lease, "neutral")
        today = r.pool.history(1)[0]
        assert (today["burn_streak"], today["burn_proof"], today["retire_burn"]) == (1, 0, 1)
        assert (today["hard_skips"], today["misses"], today["errors"]) == (1, 1, 1)

    async def test_retirements_are_filed_by_reason(self, make):
        r = make(warm_pool_size=4, warm_pool_max_uses=5)
        a, b, c, d = await r.stock(4)
        r.set(a, uses=5)
        r.set(b, created=r.now - 31 * DAY)
        r.set(c, quarantines=3)
        await r.pool.maintain_once()
        assert await r.pool.retire(d, reason="by hand")
        today = r.pool.history(1)[0]
        assert (today["retire_uses"], today["retire_age"], today["retire_quarantines"],
                today["retire_request"], today["retired"]) == (1, 1, 1, 1, 4)
        assert wp._retire_metric("3 failed warms") == "retire_warm_fails"
        assert wp._retire_metric("profile cannot be opened") == "retire_profile"
        assert wp._retire_metric("replaced while quarantined") == "retire_replaced"
        assert wp._retire_metric("burned: x refused it and passed another") == "retire_burn"

    async def test_days_are_utc_days_and_the_status_sums_a_week(self, make):
        r = make(warm_pool_size=3, warm_pool_max_blocks=9)
        await r.stock(2)
        await _use(r, "shop.example", "pass")
        r.now += DAY
        await _use(r, "shop.example", "block")
        await r.pool.maintain_once()  # the day's session gauge
        rows = r.pool.history(2)
        assert [x["day"] for x in rows] == [utc_day(T0), utc_day(T0 + DAY)]
        assert [(x["leases"], x["passes"], x["blocks"]) for x in rows] == [(1, 1, 0), (1, 0, 1)]
        hist = r.pool.status()["history"]
        assert hist["today"] == rows[-1]
        week = hist["last_7d"]
        assert (week["days"], week["from"], week["to"]) == (7, utc_day(T0 + DAY - 6 * DAY),
                                                            utc_day(T0 + DAY))
        # The maintainer made the third session on the second day.
        assert (week["leases"], week["passes"], week["blocks"], week["created"]) == (2, 1, 1, 3)
        assert [x["created"] for x in rows] == [2, 1]
        assert week["rescue_pass_rate"] == 0.5 and week["sessions_peak"] == 3
        assert week["session_days"] == rows[0]["sessions_peak"] + rows[1]["sessions_peak"]
        json.dumps(hist)

    async def test_the_log_is_on_disk_and_ninety_days_are_kept(self, make):
        r = make(warm_pool_size=1)
        await r.stock(1)
        old, edge = utc_day(r.now - 95 * DAY), utc_day(r.now - 89 * DAY)
        for day in (old, edge):
            r.pool._store.write("INSERT INTO daily (day, metric, n) VALUES (?, 'leases', 7)", (day,))
        again = r.make_pool()
        assert again.history(1)[0]["created"] == 1
        assert len(again.history(500)) == 90 and again.history(0) == again.history(1)
        await again.maintain_once()
        days = {d for (d,) in again._store.read("SELECT DISTINCT day FROM daily")}
        assert edge in days and old not in days
        assert again.history(90)[0]["leases"] == 7

    async def test_an_off_pool_has_no_history(self, make):
        r = make(warm_pool_size=0)
        st = r.pool.status()
        assert r.pool.history() == [] and st["history"] == {} and st["pace"] == {}
        assert st["egress"] == []

    async def test_a_store_made_by_the_earlier_schema_still_works(self, make, tmp_path):
        base = tmp_path / "state" / "warm-pool"
        (base / "profiles" / "ws-00000001").mkdir(parents=True)
        (base / "profiles" / "ws-00000002").mkdir(parents=True)
        db = sqlite3.connect(base / "pool.sqlite3")
        db.executescript(OLD_SCHEMA)
        for sid in ("ws-00000001", "ws-00000002"):
            db.execute(
                "INSERT INTO sessions (id, profile_dir, state, created, warmed_at, warm_count, "
                "viewport_w, viewport_h, seed) VALUES (?, ?, 'ready', ?, ?, 1, 1366, 768, 5)",
                (sid, str(base / "profiles" / sid), T0 - 100.0, T0 - 50.0))
        db.execute("INSERT INTO hosts (session_id, host, last_wall, walls) "
                   "VALUES ('ws-00000001', 'shop.example', ?, 1)", (T0 - 10.0,))
        db.execute("INSERT INTO counters (name, n) VALUES ('leases', 9)")
        db.execute("INSERT INTO needs (host, first, last, hits) VALUES ('shop.example', ?, ?, 2)",
                   (T0 - 10.0, T0 - 10.0))
        db.commit()
        db.close()

        r = make(warm_pool_size=2, warm_pool_burned="retire", warm_pool_max_blocks=5, **PACE)
        st = r.pool.status()
        assert st["available"] and st["counts"]["ready"] == 2 and st["leases"] == 9
        assert r.pool.needs("shop.example") and r.pool.errors == 0
        cols = [row[1] for row in r.pool._store.read("PRAGMA table_info(hosts)")]
        assert "wall_spec" in cols
        # The wall written before the column existed is a real one: it is proof.
        assert await _use(r, "shop.example", "pass") == "ws-00000002"
        assert r.row("ws-00000001").state == "retired"
        await _prime(r, "ws-00000002", "new.example", "block")
        did = await r.pool.maintain_once()
        assert did["created"] and did["warm_ok"] is True
        today = r.pool.history(1)[0]
        assert (today["leases"], today["burn_proof"], today["warm_ok"]) == (1, 1, 1)
        assert r.pool.errors == 0 and r.make_pool().status()["available"]
