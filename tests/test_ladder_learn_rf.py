"""learn_rendered_first: a host whose read got through only on the challenge
browser's rescue opens its next read there, skipping the tiers and the engine
pass that just failed; a failed opener unlearns it."""

from __future__ import annotations

import asyncio

import pytest

from searchio.config import Settings
from tests.test_ladder_router import GOOD, HTML
from tests.test_ladder_rendered_first import RecordingLadder

WALL = (403, {"content-type": HTML, "server": "AkamaiGHost"}, "<html>Access Denied</html>")


class EngineWalled(RecordingLadder):
    """Every tier walls except a rendered (challenge-browser) tier-2 pass."""

    browser_ok = True

    async def _try_tier(self, tier, url, *, referer="", rendered=False):
        self.passes.append((tier, rendered))
        status, headers, body = (200, {"content-type": HTML}, GOOD) if (
            tier == 2 and rendered and self.browser_ok) else WALL
        return status, headers, body, headers.get("content-type", HTML), url


def _settings(tmp_path, on: bool) -> Settings:
    return Settings(state_dir=tmp_path, cache_enabled=False, robots_policy="off", max_tier=2,
                    per_domain_rps=1000.0, per_domain_burst=1000, sidecar_autostart=False,
                    sidecar_engine=True, sidecar_challenge="patchright", sidecar_challenge_auto=True,
                    rendered_first_domains=[], learn_rendered_first=on, skip_dead_tier=False)


@pytest.mark.parametrize("on", [False, True])
async def test_second_read_opens_on_the_browser_only_when_on(tmp_path, on):
    lad = EngineWalled(_settings(tmp_path, on), {})
    try:
        await lad.fetch("https://walled.example/a")
        assert lad.passes[-1] == (2, True), lad.passes
        lad.passes.clear()
        res = await lad.fetch("https://walled.example/b")
        assert res.tier == 2
        assert (lad.passes == [(2, True)]) is on, lad.passes
    finally:
        await lad.close()


async def test_a_failed_opener_unlearns_and_climbs(tmp_path):
    lad = EngineWalled(_settings(tmp_path, True), {})
    try:
        await lad.fetch("https://walled.example/a")
        lad.browser_ok = False
        with pytest.raises(Exception):
            await lad.fetch("https://walled.example/b")
        assert lad.passes[-1] != (2, True) or len(lad.passes) > 3
        assert not lad.profiles.render_first("walled.example")
    finally:
        await lad.close()


async def test_other_hosts_are_not_affected(tmp_path):
    lad = EngineWalled(_settings(tmp_path, True), {})
    try:
        await lad.fetch("https://walled.example/a")
        lad.passes.clear()
        await lad.fetch("https://other.example/a")
        assert lad.passes[0][0] == 0, lad.passes
    finally:
        await lad.close()


# ── the memo is kept in the domain-profile store ─────────────────────────────

async def test_the_memo_outlasts_the_process(tmp_path):
    lad = EngineWalled(_settings(tmp_path, True), {})
    try:
        first = await lad.fetch("https://walled.example/a")
        assert first.escalations[-1] == "tier2:auto_rendered"
        assert lad.stats()["tiers"]["render_first_learned"] == 1
    finally:
        await lad.close()
    lad = EngineWalled(_settings(tmp_path, True), {})
    try:
        res = await lad.fetch("https://walled.example/b")
        # No tier 0, no tier 1, no engine pass: straight to the render.
        assert lad.passes == [(2, True)], lad.passes
        assert res.escalations == ["tier2:render_first"] and res.rendered
        assert lad.profiles.render_first_hosts() == ["walled.example"]
    finally:
        await lad.close()


async def test_a_failed_opener_unlearns_on_disk_too(tmp_path):
    lad = EngineWalled(_settings(tmp_path, True), {})
    try:
        await lad.fetch("https://walled.example/a")
        lad.browser_ok = False
        with pytest.raises(Exception):
            await lad.fetch("https://walled.example/b")
        assert lad.stats()["tiers"]["render_first_unlearned"] == 1
    finally:
        await lad.close()
    lad = EngineWalled(_settings(tmp_path, True), {})
    try:
        assert not lad.profiles.render_first("walled.example")
        assert lad.profiles.render_first_hosts() == []
    finally:
        await lad.close()


async def test_the_memo_expires(tmp_path):
    s = _settings(tmp_path, True)
    s.learn_rendered_first_ttl_s = 0.05
    lad = EngineWalled(s, {})
    try:
        await lad.fetch("https://walled.example/a")
        assert lad.profiles.render_first("walled.example")
        await asyncio.sleep(0.08)
        lad.passes.clear()
        res = await lad.fetch("https://walled.example/b")
        # One read pays the engine pass again -- and learns the host again.
        assert lad.passes[-2:] == [(2, False), (2, True)], lad.passes
        assert "tier2:render_first" not in res.escalations
    finally:
        await lad.close()


class CheapAgain(EngineWalled):
    """The host stops refusing the cheap tiers."""

    relaxed = False

    async def _try_tier(self, tier, url, *, referer="", rendered=False):
        if self.relaxed and not rendered:
            self.passes.append((tier, rendered))
            return 200, {"content-type": HTML}, GOOD, HTML, url
        return await super()._try_tier(tier, url, referer=referer, rendered=rendered)


async def test_a_cheaper_rung_that_reads_the_host_drops_the_memo(tmp_path):
    lad = CheapAgain(_settings(tmp_path, True), {})
    try:
        await lad.fetch("https://walled.example/a")
        assert lad.profiles.render_first("walled.example")
        lad.relaxed = True
        # A tenant's fetch never opens on the shared browser (bug 136): it
        # climbs from tier 0, and tier 0 serves it.
        res = await lad.fetch("https://walled.example/b", session="tenant-1")
        assert res.tier == 0
        assert not lad.profiles.render_first("walled.example")
        lad.passes.clear()
        await lad.fetch("https://walled.example/c")
        assert (2, True) not in lad.passes, lad.passes
    finally:
        await lad.close()


async def test_a_forced_tier_never_touches_the_memo(tmp_path):
    lad = CheapAgain(_settings(tmp_path, True), {})
    try:
        await lad.fetch("https://walled.example/a")
        lad.relaxed = True
        await lad.fetch("https://walled.example/b", force_tier=0)
        assert lad.profiles.render_first("walled.example")
    finally:
        await lad.close()


class BanksChallengeCookie(EngineWalled):
    """The render earns a replayable challenge cookie."""

    async def _bank_clearance(self, domain, client):
        self.clearance.put(domain, {"cf_clearance": "tok"}, "ua")
        return "banked"

    def _client_for(self, rendered):
        return object()


async def test_a_banked_challenge_cookie_gets_one_cheap_replay_first(tmp_path):
    s = _settings(tmp_path, True)
    s.clearance_start_tier = True
    lad = BanksChallengeCookie(s, {})
    lad.profiles.should_probe = lambda: False  # the 1-in-12 cheap probe is not under test
    try:
        await lad.fetch("https://walled.example/a")
        # The render banked cf_clearance: tier 1 may replay it once.
        assert not lad.profiles.render_first("walled.example")
        lad.passes.clear()
        await lad.fetch("https://walled.example/b")
        assert lad.passes[0] == (1, False), lad.passes
        # Tier 1 refused the replay and the render served again: learned.
        assert lad.profiles.render_first("walled.example")
        lad.passes.clear()
        await lad.fetch("https://walled.example/c")
        assert lad.passes == [(2, True)], lad.passes
    finally:
        await lad.close()


def test_store_survives_a_missing_database(tmp_path):
    from searchio.net.profiles import DomainStore

    store = DomainStore(tmp_path / "p.sqlite", enabled=False)
    assert not store.render_first("a.example")
    store.note_render_first("a.example", 60.0)
    assert store.render_first("a.example") and store.render_first_hosts() == ["a.example"]
    assert store.forget_render_first("a.example") and not store.render_first("a.example")
    store.note_render_first("b.example", 0.0)
    assert not store.render_first("b.example")


async def test_the_render_rescue_does_not_wait_out_the_blocks_backoff(tmp_path):
    # Live on yelp.com: 5.0 s between the engine's 403 and the render, spent
    # in the limiter on the backoff the cheap tiers' blocks had just set.
    lad = EngineWalled(_settings(tmp_path, True), {})
    permits = []
    acquire = lad.limiter.acquire

    async def counted(dom, *a):
        permits.append(dom)
        return await acquire(dom, *a)

    lad.limiter.acquire = counted
    try:
        await lad.fetch("https://walled.example/a")
        assert lad.passes == [(0, False), (1, False), (2, False), (2, True)]
        assert permits == ["walled.example"], "one logical request pays one permit"
    finally:
        await lad.close()
