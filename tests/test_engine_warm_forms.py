"""Engine wiring for the warm session pool and the form manager.

The pool and the form manager have their own suites. These tests pin the
thin layer between them and every surface: what the Engine answers when the
pool is off, how an operator's explicit warm fits under the pool's ceiling,
that a report keeps its session id, and that the form manager is built on
the ladder's real-browser client and the pool.

No browser and no network: the pool is a recorder.
"""

from __future__ import annotations

import dataclasses

import pytest

from searchio.config import Settings
from searchio.engine import Engine, _report
from searchio.errors import ConfigError
from searchio.forms import FormManager
from searchio.net.warmpool import WarmPool, WarmSkipped


@dataclasses.dataclass
class Report:
    ok: bool = True
    visited: list = dataclasses.field(default_factory=lambda: ["a.example", "b.example"])
    cookies: int = 12

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class RecorderPool:
    """The pool surface the Engine reads."""

    def __init__(self, settings, usable: int = 0) -> None:
        self.s = settings
        self.usable = usable
        self.warmed: list[tuple[str, str]] = []
        self.retired: list[tuple[str, str]] = []
        self.started = 0
        self.closed = 0
        self.live = 0
        self.peak = 0

    def _cap(self) -> int:
        return max(self.s.warm_pool_size, self.s.warm_pool_max)

    def status(self) -> dict:
        return {"enabled": True, "available": True, "reason": "", "target": self.s.warm_pool_size,
                "max": self._cap(), "counts": {"ready": self.usable}, "sessions": []}

    async def start(self) -> None:
        self.started += 1

    async def close(self) -> None:
        self.closed += 1

    async def warm_session(self, session_id: str = "", *, mode: str = ""):
        import asyncio

        self.live += 1
        self.peak = max(self.peak, self.live)
        try:
            await asyncio.sleep(0)
            if not session_id and self.usable >= self._cap():
                return WarmSkipped(error=f"the pool is full ({self.usable} usable, max {self._cap()})")
            if not session_id:
                self.usable += 1
            sid = session_id or f"ws-{self.usable}"
            self.warmed.append((sid, mode))
            rep = Report()
            rep.session_id = sid  # the pool stamps it; asdict() does not carry it
            return rep
        finally:
            self.live -= 1

    async def retire(self, session_id: str, *, reason: str = "") -> bool:
        self.retired.append((session_id, reason))
        return session_id == "ws-1"


def _engine(tmp_path, **kw) -> Engine:
    return Engine(Settings(state_dir=tmp_path, cache_enabled=False, **kw))


class TestPoolOff:
    async def test_off_is_the_default_and_says_how_to_turn_it_on(self, tmp_path):
        eng = _engine(tmp_path)
        try:
            assert eng.ladder.warmpool is None
            st = eng.pool_status()
            assert (st["enabled"], st["available"], st["sessions"]) == (False, False, [])
            assert "SEARCHIO_WARM_POOL_SIZE" in st["reason"]
            with pytest.raises(ConfigError, match="SEARCHIO_WARM_POOL_SIZE"):
                await eng.pool_warm(1)
            assert await eng.pool_retire("ws-1") is False
            await eng.start_pool()  # a no-op, never an error
            assert "warm_pool" not in eng.stats()["ladder"]
        finally:
            await eng.close()

    async def test_a_size_builds_a_real_pool_under_the_state_dir(self, tmp_path):
        eng = _engine(tmp_path, warm_pool_size=2, warm_pool_auto=False)
        try:
            assert isinstance(eng.ladder.warmpool, WarmPool)
            st = eng.pool_status()
            assert st["enabled"] is True and st["target"] == 2
            assert str(tmp_path) in st["dir"]
            assert eng.stats()["ladder"]["warm_pool"]["target"] == 2
        finally:
            await eng.close()


class TestPoolWarm:
    async def test_reports_keep_the_session_id_and_the_mode_is_passed(self, tmp_path):
        eng = _engine(tmp_path, warm_pool_size=3, warm_pool_auto=False)
        pool = eng.ladder.warmpool = RecorderPool(eng.s)
        try:
            out = await eng.pool_warm(2, mode="full")
            assert [r["session_id"] for r in out] == ["ws-1", "ws-2"]
            assert all(r["ok"] and r["cookies"] == 12 for r in out)
            assert pool.warmed == [("ws-1", "full"), ("ws-2", "full")]
        finally:
            await eng.close()

    async def test_one_named_session_is_warmed_again(self, tmp_path):
        eng = _engine(tmp_path, warm_pool_size=1, warm_pool_auto=False)
        pool = eng.ladder.warmpool = RecorderPool(eng.s, usable=1)
        try:
            out = await eng.pool_warm(5, session_id="ws-9")
            assert [r["session_id"] for r in out] == ["ws-9"]
            assert pool.warmed == [("ws-9", "")]
        finally:
            await eng.close()

    async def test_the_ceiling_bounds_a_caller_that_may_not_grow_the_pool(self, tmp_path):
        eng = _engine(tmp_path, warm_pool_size=1, warm_pool_auto=False)
        pool = eng.ladder.warmpool = RecorderPool(eng.s, usable=1)
        try:
            out = await eng.pool_warm(2)
            assert [r["ok"] for r in out] == [False, False]
            assert all(r["skipped"] and "pool is full" in r["error"] for r in out)
            assert pool.warmed == [] and eng.s.warm_pool_max == 0
        finally:
            await eng.close()

    async def test_grow_lifts_the_ceiling_to_fit_the_count(self, tmp_path):
        eng = _engine(tmp_path, warm_pool_size=1, warm_pool_auto=False)
        pool = eng.ladder.warmpool = RecorderPool(eng.s, usable=1)
        try:
            out = await eng.pool_warm(2, grow=True)
            assert [r["ok"] for r in out] == [True, True]
            assert eng.s.warm_pool_max == 3 and pool.usable == 3
        finally:
            await eng.close()

    async def test_warms_run_at_most_parallel_at_a_time(self, tmp_path):
        eng = _engine(tmp_path, warm_pool_size=8, warm_pool_auto=False)
        pool = eng.ladder.warmpool = RecorderPool(eng.s)
        try:
            out = await eng.pool_warm(6, parallel=2)
            assert len(out) == 6 and pool.peak <= 2
        finally:
            await eng.close()

    async def test_retire_and_start_reach_the_pool(self, tmp_path):
        eng = _engine(tmp_path, warm_pool_size=1, warm_pool_auto=False)
        pool = eng.ladder.warmpool = RecorderPool(eng.s)
        try:
            assert await eng.pool_retire("ws-1") is True
            assert await eng.pool_retire("ws-2") is False
            assert pool.retired == [("ws-1", "operator"), ("ws-2", "operator")]
            await eng.start_pool()
            assert pool.started == 1
        finally:
            await eng.close()
        assert pool.closed == 1


class TestReport:
    def test_a_plain_dict_passes_through(self):
        assert _report({"ok": True, "session_id": "ws-1"}) == {"ok": True, "session_id": "ws-1"}

    def test_a_skipped_warm_reads_as_a_failed_report(self):
        out = _report(WarmSkipped(error="no such session", session_id="ws-4"))
        assert out == {"ok": False, "error": "no such session", "session_id": "ws-4", "skipped": True}

    def test_the_stamped_session_id_survives_asdict(self):
        rep = Report()
        rep.session_id = "ws-7"
        assert _report(rep)["session_id"] == "ws-7"


class TestForms:
    async def test_the_manager_is_built_once_on_the_real_browser_and_the_pool(self, tmp_path):
        eng = _engine(tmp_path, warm_pool_size=1, warm_pool_auto=False, forms_mode="human",
                      forms_allow_domains=["shop.example"])
        try:
            assert "_forms" not in eng.__dict__  # nothing is built until a form call
            fm = eng.forms
            assert isinstance(fm, FormManager) and eng.forms is fm
            assert fm._pool is eng.ladder.warmpool
            assert fm._mode == "human" and fm._allow == ["shop.example"]
            assert fm._client_for == eng.ladder.fidelity_sidecar
        finally:
            await eng.close()
        assert "_forms" not in eng.__dict__

    async def test_a_refused_url_is_an_error_reply_and_opens_no_browser(self, tmp_path):
        eng = _engine(tmp_path, forms_allow_domains=["shop.example"])
        launched: list[str] = []
        eng.ladder.fidelity_sidecar = lambda: launched.append("x")  # type: ignore[method-assign]
        try:
            for url in ("file:///etc/passwd", "http://169.254.169.254/latest", "https://other.example/f"):
                for res in (await eng.form_inspect(url),
                            await eng.form_fill({"Email": "a@b.co"}, url=url),
                            await eng.form_fill_many(url, [{"Email": "a@b.co"}])):
                    assert res["ok"] is False and "refused" in res["error"], (url, res)
            assert launched == []
        finally:
            await eng.close()

    async def test_closing_an_unknown_tab_is_an_error_reply(self, tmp_path):
        eng = _engine(tmp_path)
        try:
            res = await eng.form_close("form-nope")
            assert res["ok"] is False and res["error"]
        finally:
            await eng.close()
