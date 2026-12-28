"""The warm-session pass: when every tier a fetch may use was refused by a
vendor, the ladder leases a pre-warmed browser identity and reads the page
once more on it. These tests script the pool and the browser pass; the pool
itself is covered in test_warmpool.py."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from searchio.config import Settings
from searchio.errors import Blocked, SidecarUnavailable, TransientError
from searchio.net.blocks import classify
from searchio.net.ladder import Ladder
from tests.test_ladder_router import GOOD, HTML, FakeLadder

DD_WALL = (403, {"content-type": HTML, "set-cookie": "datadome=x"}, "<html>no</html>")
BARE_403 = (403, {"content-type": HTML}, "<html>Forbidden</html>")
ALL_WALLED = {0: DD_WALL, 1: DD_WALL, 2: DD_WALL}
PAGE = (200, {"content-type": HTML}, GOOD, HTML)


class FakeClient:
    def __init__(self, name: str = "ws-1", proxy: str = "") -> None:
        self.name = name
        self.proxy = proxy


class FakePool:
    """The WarmPool surface the ladder uses, scripted."""

    enabled = True

    def __init__(self, clients=None, *, ready: int = 1) -> None:
        self.queue = list(clients if clients is not None else [FakeClient()])
        self.ready = ready
        self.acquired: list[str] = []
        self.released: list[tuple[str, str, str]] = []
        self.started = 0
        self.closed = 0
        self.noted: list[tuple[str, str, bool]] = []
        self.listed: set[str] = set()
        self.cheap: list[str] = []

    async def acquire(self, host):
        self.acquired.append(host)
        if not self.queue:
            return None
        client = self.queue.pop(0)
        if client is None:
            return None
        return SimpleNamespace(session_id=client.name, client=client, host=host)

    async def release(self, lease, outcome, *, vendor=""):
        self.released.append((lease.session_id, outcome, vendor))

    async def start(self):
        self.started += 1

    async def close(self):
        self.closed += 1

    def note_need(self, host, *, origin="", replay=False):
        self.noted.append((host, origin, replay))
        if not replay:
            self.listed.add(host)

    def need_cheap(self, host):
        if host in self.listed:
            self.listed.discard(host)
            self.cheap.append(host)

    def needs(self, host):
        return host in self.listed

    def status(self):
        return {"enabled": True, "available": True, "target": 2,
                "counts": {"ready": self.ready, "leased": 0}, "sessions": []}


class WarmLadder(FakeLadder):
    """FakeLadder whose browser pass on a leased client is scripted too."""

    def __init__(self, settings, responses, pool=None, warm=PAGE):
        super().__init__(settings, responses)
        self.warmpool = pool
        self.warm_page = warm
        self.warm_calls: list[tuple[str, str]] = []
        self.captures: list[str] = []

    async def _tier2_via(self, client, url, session=None):
        self.warm_calls.append((client.name, url))
        entry = self.warm_page
        if isinstance(entry, Exception):
            raise entry
        if callable(entry):
            return await entry(client, url)
        status, headers, body, ctype = entry
        return status, headers, body, ctype, url

    async def _capture_clearance(self, domain, client, *, phase="full"):
        self.captures.append(domain)
        return "empty"


class SupersededWallLadder(WarmLadder):
    """The first browser pass draws a vendor's 403; the fidelity pass
    launched over it answers a bare 401."""

    def _auto_render_active(self) -> bool:
        return True

    async def _try_tier(self, tier, url, *, referer="", rendered=False):
        self.attempts.append(tier)
        if rendered:
            return 401, {"content-type": HTML}, "<html>Unauthorized</html>", HTML, url
        return (403, {"content-type": HTML, "server": "cloudflare", "cf-ray": "8a1b2c3d4e5f-SEA"},
                "<html><title>Just a moment...</title></html>", HTML, url)


def _settings(tmp_path, **kw) -> Settings:
    base = dict(state_dir=tmp_path, cache_enabled=False, robots_policy="off", max_tier=2,
                per_domain_rps=1000.0, per_domain_burst=1000, sidecar_autostart=False,
                warm_pool_wait_s=0.0)
    base.update(kw)
    return Settings(**base)


class TestOffByDefault:
    async def test_no_pool_is_built_and_a_block_is_a_block(self, tmp_path):
        lad = FakeLadder(_settings(tmp_path), dict(ALL_WALLED))
        try:
            assert lad.warmpool is None
            with pytest.raises(Blocked) as ei:
                await lad.fetch("https://shop.example/p")
            assert ei.value.vendor == "datadome"
            assert "warm_pool" not in lad.stats()
            assert not any(k.startswith("warm_pool") for k in lad.stats()["tiers"])
        finally:
            await lad.close()


class TestRescue:
    async def test_a_vendor_block_is_read_on_a_warm_session(self, tmp_path):
        pool = FakePool()
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            res = await lad.fetch("https://shop.example/p")
            assert res.status == 200 and res.tier == 2 and res.rendered
            assert res.body == GOOD
            assert res.escalations[-1] == "tier2:warm_session"
            # The refused climb is still the history of this fetch.
            assert res.escalations[0].startswith("tier0:"), res.escalations
            assert lad.warm_calls == [("ws-1", "https://shop.example/p")]
            assert pool.acquired == ["shop.example"]
            assert pool.released == [("ws-1", "pass", "")]
            tiers = lad.stats()["tiers"]
            assert tiers["warm_pool_lease"] == 1 and tiers["warm_pool_pass"] == 1
        finally:
            await lad.close()

    async def test_the_warm_session_blocked_too_keeps_the_original_block(self, tmp_path):
        pool = FakePool()
        wall = (403, {"content-type": HTML, "x-datadome": "protected"}, "<html>no</html>", HTML)
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool, warm=wall)
        try:
            with pytest.raises(Blocked) as ei:
                await lad.fetch("https://shop.example/p")
            assert ei.value.vendor == "datadome"
            assert pool.released == [("ws-1", "block", "datadome")]
            assert "shop.example" not in lad._warm_first
            assert lad.stats()["tiers"]["warm_pool_block"] == 1
            # A second identity was asked for; none was free.
            assert pool.acquired == ["shop.example", "shop.example"]
        finally:
            await lad.close()

    async def test_a_second_identity_is_tried_when_the_first_is_refused(self, tmp_path):
        pool = FakePool(clients=[FakeClient("ws-1"), FakeClient("ws-2")])
        wall = (403, {"content-type": HTML, "x-datadome": "protected"}, "<html>no</html>", HTML)

        async def by_identity(client, url):
            status, headers, body, ctype = wall if client.name == "ws-1" else PAGE
            return status, headers, body, ctype, url

        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool, warm=by_identity)
        try:
            res = await lad.fetch("https://shop.example/p")
            assert res.body == GOOD
            assert res.escalations[-2:] == ["tier2:warm_session_blocked", "tier2:warm_session"]
            assert pool.released == [("ws-1", "block", "datadome"), ("ws-2", "pass", "")]
        finally:
            await lad.close()

    async def test_at_most_two_identities_are_spent_on_one_fetch(self, tmp_path):
        pool = FakePool(clients=[FakeClient("ws-1"), FakeClient("ws-2"), FakeClient("ws-3")])
        wall = (403, {"content-type": HTML, "x-datadome": "protected"}, "<html>no</html>", HTML)
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool, warm=wall)
        try:
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/p")
            assert [r[0] for r in pool.released] == ["ws-1", "ws-2"]
        finally:
            await lad.close()

    async def test_a_wall_answered_by_a_non_page_in_the_rescue_browser_is_rescued(self, tmp_path):
        # Live on indeed.com: the first browser pass drew Cloudflare's 403,
        # the fidelity pass launched over it a bare 401. That ends the climb
        # as "no usable content", not Blocked -- and the pool was never asked.
        pool = FakePool()
        lad = SupersededWallLadder(_settings(tmp_path), {}, pool)
        try:
            res = await lad.fetch("https://jobs.example/", force_tier=2)
            assert res.body == GOOD
            assert res.escalations == ["tier2:http_403", "tier2:auto_rendered",
                                       "tier2:auth_required_401", "tier2:warm_session"]
            assert pool.released == [("ws-1", "pass", "")]
            assert "jobs.example" in lad._warm_first
        finally:
            await lad.close()

    async def test_that_shape_without_a_usable_warm_page_keeps_its_own_error(self, tmp_path):
        login = (401, {"content-type": HTML}, "<html>Sign in</html>", HTML)
        for pool, warm in ((FakePool(), login), (FakePool(clients=[]), PAGE), (None, PAGE)):
            lad = SupersededWallLadder(_settings(tmp_path), {}, pool, warm=warm)
            try:
                with pytest.raises(TransientError, match="no usable content") as ei:
                    await lad.fetch("https://jobs.example/", force_tier=2)
                assert not isinstance(ei.value, Blocked)
            finally:
                await lad.close()

    async def test_no_content_without_a_wall_never_asks_the_pool(self, tmp_path):
        # A login page that no vendor guarded is the site's answer to
        # everybody: a second identity reads the same sign-in form.
        pool = FakePool()
        login = (401, {"content-type": HTML}, "<html>Sign in</html>")
        lad = WarmLadder(_settings(tmp_path), {0: login, 1: login, 2: login}, pool)
        try:
            with pytest.raises(TransientError):
                await lad.fetch("https://intranet.example/")
            assert pool.acquired == [] and lad.warm_calls == []
        finally:
            await lad.close()

    async def test_no_free_session_is_a_miss_and_the_block_stands(self, tmp_path):
        pool = FakePool(clients=[])
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/p")
            assert pool.acquired == ["shop.example"] and pool.released == []
            assert lad.warm_calls == []
            assert lad.stats()["tiers"]["warm_pool_miss"] == 1
        finally:
            await lad.close()

    async def test_a_page_that_is_not_a_wall_but_not_readable_is_not_served(self, tmp_path):
        pool = FakePool()
        shell = (200, {"content-type": HTML}, '<html><div id="root"></div></html>', HTML)
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool, warm=shell)
        try:
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/p")
            # The site did not refuse the identity: it keeps its standing.
            assert pool.released == [("ws-1", "pass", "")]
        finally:
            await lad.close()


class TestPolicy:
    async def test_an_unsigned_403_is_not_rescued_by_default(self, tmp_path):
        pool = FakePool()
        lad = WarmLadder(_settings(tmp_path), {0: BARE_403, 1: BARE_403, 2: BARE_403}, pool)
        try:
            with pytest.raises(Blocked):
                await lad.fetch("https://origin.example/p")
            assert pool.acquired == [], "a second browser draws the same origin refusal"
        finally:
            await lad.close()

    async def test_any_rescues_an_unsigned_403(self, tmp_path):
        pool = FakePool()
        lad = WarmLadder(_settings(tmp_path, warm_pool_rescue="any"),
                         {0: BARE_403, 1: BARE_403, 2: BARE_403}, pool)
        try:
            res = await lad.fetch("https://origin.example/p")
            assert res.escalations[-1] == "tier2:warm_session"
        finally:
            await lad.close()

    async def test_off_never_leases(self, tmp_path):
        pool = FakePool()
        lad = WarmLadder(_settings(tmp_path, warm_pool_rescue="off"), dict(ALL_WALLED), pool)
        try:
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/p")
            assert pool.acquired == []
        finally:
            await lad.close()

    async def test_a_challenge_page_without_a_vendor_name_is_rescued(self, tmp_path):
        pool = FakePool()
        chal = (200, {"content-type": HTML},
                "<html><head><title>Just a moment...</title></head><body></body></html>")
        lad = WarmLadder(_settings(tmp_path), {0: chal, 1: chal, 2: chal}, pool)
        try:
            res = await lad.fetch("https://chal.example/p")
            assert res.escalations[-1] == "tier2:warm_session"
        finally:
            await lad.close()

    async def test_robots_is_never_rescued(self, tmp_path):
        lad = WarmLadder(_settings(tmp_path, warm_pool_rescue="any"), {}, FakePool())
        try:
            blk = Blocked("disallowed_by_robots", vendor="robots")
            assert lad._warm_rescues(blk, 2, None) is False
        finally:
            await lad.close()

    async def test_a_ceiling_below_the_browser_is_respected(self, tmp_path):
        pool = FakePool()
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/p", max_tier=1)
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/p", force_tier=1)
            assert pool.acquired == []
        finally:
            await lad.close()


class TestOutcomes:
    async def test_a_dead_sidecar_is_an_error_release(self, tmp_path):
        pool = FakePool()
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool,
                         warm=SidecarUnavailable("gone"))
        try:
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/p")
            assert pool.released == [("ws-1", "error", "")]
        finally:
            await lad.close()

    async def test_a_dead_navigation_says_nothing_about_the_identity(self, tmp_path):
        pool = FakePool()
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool,
                         warm=TransientError("tier2: goto timed out"))
        try:
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/p")
            assert pool.released == [("ws-1", "neutral", "")]
        finally:
            await lad.close()

    async def test_a_cancelled_fetch_still_hands_the_session_back(self, tmp_path):
        pool = FakePool()
        entered = asyncio.Event()

        async def hang(client, url):
            entered.set()
            await asyncio.sleep(60)

        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool, warm=hang)
        try:
            task = asyncio.ensure_future(lad.fetch("https://shop.example/p"))
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0)
            assert pool.released == [("ws-1", "neutral", "")]
        finally:
            await lad.close()


class TestWarmFirst:
    async def test_the_next_read_of_the_host_opens_on_the_pool(self, tmp_path):
        pool = FakePool(clients=[FakeClient("ws-1"), FakeClient("ws-1")])
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            await lad.fetch("https://shop.example/a")
            lad.attempts.clear()
            res = await lad.fetch("https://shop.example/b")
            assert lad.attempts == [], "no refused climb before the warm pass"
            assert res.escalations == ["warm_first", "tier2:warm_session"]
            # Other hosts are untouched.
            lad.responses = {0: (200, {"content-type": HTML}, GOOD)}
            other = await lad.fetch("https://other.example/a")
            assert other.tier == 0
        finally:
            await lad.close()

    async def test_a_failed_opener_unlearns_and_climbs(self, tmp_path):
        pool = FakePool(clients=[FakeClient("ws-1")])  # one lease, then none
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            await lad.fetch("https://shop.example/a")
            assert "shop.example" in lad._warm_first
            lad.attempts.clear()
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/b")
            assert lad.attempts, "the normal climb ran after the opener missed"
            assert "shop.example" not in lad._warm_first
        finally:
            await lad.close()

    async def test_ttl_zero_never_learns(self, tmp_path):
        pool = FakePool(clients=[FakeClient(), FakeClient()])
        lad = WarmLadder(_settings(tmp_path, warm_pool_first_ttl_s=0.0), dict(ALL_WALLED), pool)
        try:
            await lad.fetch("https://shop.example/a")
            assert lad._warm_first == {}
        finally:
            await lad.close()

    async def test_a_tenant_fetch_is_rescued_but_never_opens_on_the_pool(self, tmp_path):
        pool = FakePool(clients=[FakeClient(), FakeClient(), FakeClient()])
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            await lad.fetch("https://shop.example/a")
            lad.attempts.clear()
            res = await lad.fetch("https://shop.example/b", session="tenant-a")
            assert lad.attempts and lad.attempts[0] == 0, "tenant reads open on the isolated tiers"
            assert res.escalations[-1] == "tier2:warm_session"
        finally:
            await lad.close()

    async def test_a_banked_challenge_cookie_gets_one_cheap_replay_first(self, tmp_path):
        pool = FakePool(clients=[FakeClient(), FakeClient()])
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)

        async def banks(domain, client, *, phase="full"):
            lad.clearance.put(domain, {"cf_clearance": "tok"}, "UA/1.0")
            return "banked"

        lad._capture_clearance = banks
        try:
            await lad.fetch("https://cf.example/a")
            assert "cf.example" not in lad._warm_first, "the cheap tiers try the cookie first"
            # Back at the rescue inside the window: the replay was refused.
            await lad.fetch("https://cf.example/b")
            assert "cf.example" in lad._warm_first
        finally:
            await lad.close()


class TestClearance:
    async def test_a_session_on_the_shared_egress_banks_its_clearance(self, tmp_path):
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), FakePool())
        try:
            await lad.fetch("https://shop.example/p")
            assert lad.captures == ["shop.example"]
        finally:
            await lad.close()

    async def test_a_session_with_its_own_egress_keeps_its_cookies(self, tmp_path):
        pool = FakePool(clients=[FakeClient(proxy="http://exit-2:8080")])
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            await lad.fetch("https://shop.example/p")
            assert lad.captures == [], "clearance is bound to the address that earned it"
        finally:
            await lad.close()


class TestWaiting:
    async def test_a_busy_pool_is_waited_for_briefly(self, tmp_path):
        pool = FakePool(clients=[None, FakeClient()])
        lad = WarmLadder(_settings(tmp_path, warm_pool_wait_s=3.0), dict(ALL_WALLED), pool)
        try:
            res = await lad.fetch("https://shop.example/p")
            assert res.escalations[-1] == "tier2:warm_session"
            assert len(pool.acquired) == 2
            assert lad.stats()["tiers"]["warm_pool_waited"] == 1
        finally:
            await lad.close()

    async def test_an_empty_pool_is_not_waited_for(self, tmp_path):
        pool = FakePool(clients=[None, FakeClient()], ready=0)
        lad = WarmLadder(_settings(tmp_path, warm_pool_wait_s=3.0), dict(ALL_WALLED), pool)
        try:
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/p")
            assert len(pool.acquired) == 1, "nothing warmed yet: waiting cannot produce a session"
        finally:
            await lad.close()


class TestLifecycle:
    async def test_warm_starts_the_pool_and_close_closes_it(self, tmp_path):
        pool = FakePool()
        lad = WarmLadder(_settings(tmp_path), {}, pool)
        await lad.warm([])
        assert pool.started == 1
        assert lad.stats()["warm_pool"]["counts"]["ready"] == 1
        await lad.close()
        assert pool.closed == 1


class TestLearnedList:
    """The pool's on-disk list: a host that only a warm session got through
    opens there from the first read of a new process."""

    async def test_a_rescue_is_noted_with_the_origin(self, tmp_path):
        pool = FakePool(clients=[FakeClient("ws-1")])
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            await lad.fetch("https://www.shop.example/a?q=1")
            assert pool.noted == [("shop.example", "https://www.shop.example/", False)]
        finally:
            await lad.close()

    async def test_a_listed_host_opens_on_the_pool_with_no_climb_first(self, tmp_path):
        pool = FakePool(clients=[FakeClient("ws-1")])
        pool.listed.add("shop.example")
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            assert lad._warm_first == {}  # a new process: nothing learned in memory
            res = await lad.fetch("https://shop.example/a")
            assert lad.attempts == [] and res.escalations == ["warm_first", "tier2:warm_session"]
        finally:
            await lad.close()

    async def test_a_cheap_read_takes_the_host_off_the_pool(self, tmp_path):
        pool = FakePool(clients=[])  # no session free: the opener misses, the climb runs
        pool.listed.add("shop.example")
        lad = WarmLadder(_settings(tmp_path), {0: (200, {"content-type": HTML}, GOOD)}, pool)
        try:
            res = await lad.fetch("https://shop.example/a")
            assert res.tier == 0 and pool.cheap == ["shop.example"]
            lad.attempts.clear()
            pool.queue.append(FakeClient("ws-1"))
            again = await lad.fetch("https://shop.example/b")
            assert again.tier == 0 and pool.acquired == ["shop.example"]  # only the first read asked
        finally:
            await lad.close()

    async def test_a_prime_reads_the_front_page_and_reports_what_the_site_said(self, tmp_path):
        lad = WarmLadder(_settings(tmp_path), {}, FakePool())
        try:
            assert await lad._warm_prime(FakeClient("ws-1"), "https://www.shop.example/") == "pass"
            assert lad.warm_calls == [("ws-1", "https://www.shop.example/")]
            assert lad.captures == ["shop.example"]
            lad.warm_page = (403, {"content-type": HTML, "set-cookie": "datadome=x"}, "<html>no</html>", HTML)
            assert await lad._warm_prime(FakeClient("ws-2"), "https://www.shop.example/") == "block"
        finally:
            await lad.close()

    async def test_a_listed_host_gets_no_new_replay_chance(self, tmp_path):
        pool = FakePool(clients=[FakeClient("ws-1"), FakeClient("ws-1")])
        pool.listed.add("dd.example")
        lad = WarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)

        async def banks(domain, client, *, phase="full"):
            lad.clearance.put(domain, {"cf_clearance": "tok"}, "UA/1.0")
            return "banked"

        lad._capture_clearance = banks
        try:
            for path in ("a", "b"):
                lad.attempts.clear()
                res = await lad.fetch(f"https://dd.example/{path}")
                assert lad.attempts == [] and res.escalations == ["warm_first", "tier2:warm_session"]
            assert "dd.example" in lad._warm_first and "dd.example" not in lad._warm_banked
        finally:
            await lad.close()


# ── what the browser sidecar says about a wall ───────────────────────────────
# Live on crunchbase.com (2026-12-04): Cloudflare refused one warm session. The
# patchright script answered ok/bot_detected with the challenge page, then
# answered every further navigation to the host from its negative cache with
# an empty page and no status. Read as "200, empty" that was a `pass` release
# and "no page" for the fetch, and no other identity was tried.

CF_CHALLENGE = ("<html><head><title>Just a moment...</title></head><body>"
                "<script>window._cf_chl_opt={cvId:'3'};</script>Verifying you are human. "
                "Ray ID: 8a1b2c3d4e5f</body></html>" + " " * 600)


class ScriptedBrowser:
    """A sidecar client driven through the real _tier2_via / _tier2_on_tab."""

    binary = None
    available = True

    def __init__(self, name, replies, *, cookies=(), proxy=""):
        self.name = name
        self.proxy = proxy
        self.replies = list(replies)
        self.jar = list(cookies)
        self.calls: list[tuple[str, str]] = []

    async def fetch(self, url, **kw):
        self.calls.append(("fetch", url))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return {"tab_id": kw.get("tab_id"), "url": url, **reply}

    async def goto(self, url, **kw):
        self.calls.append(("goto", url))
        return {"ok": True, "status": 200, "url": url}

    async def call(self, verb, params, **kw):
        self.calls.append((verb, ""))
        return {"ok": True}

    async def cookies(self):
        self.calls.append(("cookies", ""))
        return self.jar

    async def user_agent(self):
        return "ua"


class BrowserWarmLadder(FakeLadder):
    """The warm pass runs the real browser-reply handling; the climb is scripted."""

    def __init__(self, settings, responses, pool):
        super().__init__(settings, responses)
        self.warmpool = pool


def _walled(host="shop.example"):
    return {"ok": True, "status": 403, "title": "Just a moment...", "html": CF_CHALLENGE,
            "bot_detected": True, "bot_reason": "keyword:ray id", "block_class": "identity"}


def _negative_cache(host="shop.example"):
    return {"ok": True, "html": "", "bot_detected": True, "bot_reason": f"domain_blocked:{host}",
            "block_class": "identity", "blocked_domain": host}


def _served(status=200):
    return {"ok": True, "status": status, "title": "Shop", "html": GOOD + " " * 4096, "integrity": "ok"}


class TestSidecarWallReplies:
    async def test_a_wall_the_sidecar_flagged_releases_the_identity_as_blocked(self, tmp_path):
        first = ScriptedBrowser("ws-1", [_walled(), _negative_cache()])
        second = ScriptedBrowser("ws-2", [_served()])
        pool = FakePool(clients=[first, second])
        lad = BrowserWarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            res = await lad.fetch("https://shop.example/p")
            assert res.status == 200 and GOOD in res.body
            assert res.escalations[-2:] == ["tier2:warm_session_blocked", "tier2:warm_session"]
            # Refused, not passed -- and Cloudflare is named from the page.
            assert pool.released == [("ws-1", "block", "cloudflare"), ("ws-2", "pass", "")]
            # One navigation: the sidecar's negative cache makes an origin
            # visit and a second try pointless.
            assert [c for c in first.calls if c[0] in ("fetch", "goto")] == [
                ("fetch", "https://shop.example/p")]
            tiers = lad.stats()["tiers"]
            assert tiers["warm_pool_block"] == 1 and tiers["tier2_bot_wall"] == 1
            assert "warm_pool_unusable" not in tiers
        finally:
            await lad.close()

    async def test_a_reply_from_the_sidecars_negative_cache_is_a_block_too(self, tmp_path):
        pool = FakePool(clients=[ScriptedBrowser("ws-1", [_negative_cache()])])
        lad = BrowserWarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            with pytest.raises(Blocked) as ei:
                await lad.fetch("https://shop.example/p")
            assert ei.value.vendor == "datadome"  # the climb's own block stands
            assert pool.released == [("ws-1", "block", "")]
            # A second identity was asked for.
            assert pool.acquired == ["shop.example", "shop.example"]
        finally:
            await lad.close()

    async def test_a_flagged_page_that_still_rendered_is_the_page(self, tmp_path):
        # The script's own exception: a wall marker (a captcha widget in a
        # login modal) on a page with real content.
        reply = {**_served(), "bot_detected": True, "bot_reason": "selector:.g-recaptcha",
                 "block_class": "identity", "bot_content_usable": True}
        pool = FakePool(clients=[ScriptedBrowser("ws-1", [reply])])
        lad = BrowserWarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            res = await lad.fetch("https://shop.example/p")
            assert GOOD in res.body and pool.released == [("ws-1", "pass", "")]
        finally:
            await lad.close()

    async def test_a_crashed_browser_says_nothing_about_the_identity(self, tmp_path):
        crash = {"ok": True, "html": "", "bot_detected": True, "bot_reason": "browser_crash",
                 "block_class": "page", "blocked_domain": "shop.example"}
        pool = FakePool(clients=[ScriptedBrowser("ws-1", [crash])])
        lad = BrowserWarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            with pytest.raises(Blocked):
                await lad.fetch("https://shop.example/p")
            assert pool.released == [("ws-1", "neutral", "")]
            assert lad.stats()["tiers"]["warm_pool_error"] == 1
        finally:
            await lad.close()

    async def test_the_shared_browser_reports_a_flagged_wall_as_blocked(self, tmp_path):
        # Same reply handling on the climb's own tier-2 pass.
        lad = Ladder(_settings(tmp_path))
        try:
            got = await lad._tier2_on_tab(ScriptedBrowser("shared", [_walled()]),
                                          "https://shop.example/p", "tab-1")
            status, headers, body, _ctype, _final = got
            assert status == 403 and headers["x-searchio-sidecar"] == "keyword:ray id"
            v = classify(status, headers, body)
            assert v.blocked and v.vendor == "cloudflare"
        finally:
            await lad.close()


class TestClearedChallenge:
    """Cloudflare's challenge answers the first document 403, then the solved
    browser shows the real page: the sidecar reports that first status."""

    CLEARANCE = [{"name": "cf_clearance", "value": "tok", "domain": ".shop.example"}]

    async def test_a_403_over_a_page_the_browser_cleared_is_the_page(self, tmp_path):
        client = ScriptedBrowser("ws-1", [_served(403)], cookies=self.CLEARANCE)
        pool = FakePool(clients=[client])
        lad = BrowserWarmLadder(_settings(tmp_path), dict(ALL_WALLED), pool)
        try:
            res = await lad.fetch("https://shop.example/p")
            assert res.status == 200 and GOOD in res.body
            # No origin visit, no second navigation.
            assert [c for c in client.calls if c[0] in ("fetch", "goto")] == [
                ("fetch", "https://shop.example/p")]
            assert lad.stats()["tiers"]["tier2_challenge_cleared"] == 1
            assert pool.released == [("ws-1", "pass", "")]
        finally:
            await lad.close()

    async def test_a_cleared_403_over_an_item_not_found_stays_404(self, tmp_path):
        reply = _served(403)
        reply["html"] = (
            '<script>window.__errorInfo__={"type":"ERROR_CODE_NO_ITEM"}</script>'
            "<p>Sorry We can't find this Item. Please check your Item#.</p>"
            + "<p>store navigation recommendations " * 180
        )
        client = ScriptedBrowser("ws-1", [reply], cookies=self.CLEARANCE)
        lad = Ladder(_settings(tmp_path))
        try:
            status, *_ = await lad._tier2_on_tab(client, "https://shop.example/p/12345", "tab-1")
            assert status == 404
            assert lad.stats()["tiers"]["tier2_challenge_cleared"] == 1
        finally:
            await lad.close()

    @pytest.mark.parametrize("case", ["no_clearance", "no_integrity", "flagged", "thin", "off"])
    async def test_without_the_evidence_a_403_is_still_a_refusal(self, tmp_path, case):
        reply = _served(403)
        cookies = self.CLEARANCE
        kw = {}
        if case == "no_clearance":
            cookies = [{"name": "__cf_bm", "value": "x", "domain": ".shop.example"}]
        elif case == "no_integrity":
            reply.pop("integrity")
        elif case == "flagged":
            reply.update(bot_detected=True, bot_reason="keyword:x", bot_content_usable=True)
        elif case == "thin":
            reply["html"] = "<html><body>Forbidden</body></html>" + " " * 5000
        else:
            kw["tier2_cleared_challenge"] = False
        client = ScriptedBrowser("ws-1", [reply, reply], cookies=cookies)
        lad = Ladder(_settings(tmp_path, **kw))
        try:
            status, *_ = await lad._tier2_on_tab(client, "https://shop.example/p", "tab-1")
            assert status == 403
            # The origin warm-up and the second try ran as before.
            assert [c[0] for c in client.calls if c[0] in ("fetch", "goto")] == ["fetch", "goto", "fetch"]
        finally:
            await lad.close()
