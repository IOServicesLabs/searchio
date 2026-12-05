"""Organic profile warming (net/warmer.py).

No network, no browser, no real sleeping: a scripted ``FakeClient`` stands in
for the sidecar (it records every ``(verb, params)`` and answers from a small
table), and an injected ``sleep`` records the durations it was asked for.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from urllib.parse import quote_plus, urlsplit

import pytest

from searchio.errors import SidecarUnavailable
from searchio.net import warmer
from searchio.net.clearance import RETAINED_COOKIES
from searchio.net.warmer import (
    CURRICULUM,
    CURRICULUM_VERSION,
    QUERIES,
    WarmPlan,
    WarmReport,
    WarmSite,
    WarmStep,
    build_plan,
    census,
    graceful_close,
    run_warm,
)

SECRET = "v4lu3-ZX81-do-not-log"

JAR = [
    {"name": "cf_clearance", "value": SECRET + "-a", "domain": ".example.com", "path": "/"},
    {"name": "IDE", "value": SECRET + "-b", "domain": ".doubleclick.net", "path": "/"},
    {"name": "_ga", "value": SECRET + "-c", "domain": ".example.com", "path": "/"},
    {"name": "session-id", "value": SECRET + "-d", "domain": "www.example.org", "path": "/"},
    {"name": "prefs", "value": SECRET + "-e", "domain": "example.org", "path": "/"},
]

HEALTHY = {"ok": True, "engine": "patchright", "tabs": ["default"],
           "profile_locked_fallback": False}

SITES = ["https://a.example/", "https://b.example/", "https://c.example/",
         "https://d.example/", "https://e.example/", "https://f.example/"]


def host_of(url: str) -> str:
    return (urlsplit(url).hostname or "").removeprefix("www.")


def js_kind(js: str) -> str:
    if "onetrust-accept-btn-handler" in js:
        return "consent"
    if "setAttribute" in js:
        return "mark"
    if "scrollBy" in js:
        return "scroll"
    return "quiet"


class FakeClient:
    """Scripted sidecar. ``goto`` maps a host to a reply dict, an exception to
    raise, or an async callable; hosts not named load normally."""

    def __init__(self, *, goto=None, health=None, cookies=None, consent=(),
                 links=True, click_ok=True, eval_hook=None, yields=1):
        self.calls: list[tuple[str, dict]] = []
        self.timeouts: list[tuple[str, float | None]] = []
        self.goto = dict(goto or {})
        self.health = list(health) if isinstance(health, list) else [health or HEALTHY]
        self.cookies = JAR if cookies is None else cookies
        self.consent = set(consent)
        self.links = links
        self.click_ok = click_ok
        self.eval_hook = eval_hook
        self.yields = yields
        self.open: set[str] = set()
        self.opened: list[str] = []
        self.closed: list[str] = []
        self.max_open = 0
        self.tab_host: dict[str, str] = {}

    async def call(self, verb: str, params: dict, *, timeout: float | None = None) -> dict:
        self.calls.append((verb, dict(params)))
        self.timeouts.append((verb, timeout))
        for _ in range(self.yields):
            await asyncio.sleep(0)  # let the other tabs' steps interleave
        return await getattr(self, "_" + verb)(params)

    def verbs(self, verb: str) -> list[dict]:
        return [p for v, p in self.calls if v == verb]

    async def _health(self, _p):
        return self.health.pop(0) if len(self.health) > 1 else self.health[0]

    async def _new_tab(self, p):
        self.open.add(p["tab_id"])
        self.opened.append(p["tab_id"])
        self.max_open = max(self.max_open, len(self.open))
        return {"ok": True, "tab_id": p["tab_id"]}

    async def _close_tab(self, p):
        self.open.discard(p["tab_id"])
        self.closed.append(p["tab_id"])
        return {"ok": True, "tab_id": p["tab_id"], "remaining": sorted(self.open)}

    async def _goto(self, p):
        host = host_of(p["url"])
        self.tab_host[p["tab_id"]] = host
        scripted = self.goto.get(host)
        if isinstance(scripted, BaseException):
            raise scripted
        if callable(scripted):
            scripted = await scripted(p)
        if isinstance(scripted, dict):
            return scripted
        return {"ok": True, "tab_id": p["tab_id"], "url": p["url"], "status": 200,
                "title": host, "final_url": p["url"], "integrity": "ok"}

    async def _eval(self, p):
        host = self.tab_host.get(p["tab_id"], "")
        kind = js_kind(p["js"])
        if self.eval_hook is not None:
            hooked = self.eval_hook(host, kind, p)
            if hooked is not None:
                if isinstance(hooked, BaseException):
                    raise hooked
                return hooked
        if kind == "consent":
            result = host in self.consent
        elif kind == "mark":
            result = bool(self.links)
        elif kind == "scroll":
            result = 640
        else:
            result = True
        return {"ok": True, "tab_id": p["tab_id"], "result": result}

    async def _click(self, p):
        if not self.click_ok:
            return {"ok": False, "error": "TimeoutError: locator.click"}
        return {"ok": True, "tab_id": p["tab_id"], "url": "https://clicked.example/"}

    async def _cookies_get(self, _p):
        return {"ok": True, "cookies": self.cookies}

    async def _warmup_tabs(self, p):
        return {"ok": True, "urls": p["urls"], "tabs_opened": 1,
                "cookies_count": len(self.cookies)}


class Sleeper:
    """The injected ``sleep``: records, never waits; optionally moves a clock."""

    def __init__(self, clock=None):
        self.durations: list[float] = []
        self.clock = clock

    async def __call__(self, seconds: float) -> None:
        self.durations.append(seconds)
        if self.clock is not None:
            self.clock.t += seconds


class Clock:
    def __init__(self):
        self.t = 1000.0

    def now(self) -> float:
        return self.t


def custom_plan(seed=5, tabs=2, sites=None, **kw) -> WarmPlan:
    return build_plan(seed, sites=sites or SITES, tabs=tabs, **kw)


def plan_hosts(plan: WarmPlan) -> list[str]:
    return [host_of(s.url) for s in plan.steps]


# -- planning ---------------------------------------------------------------


def test_curriculum_is_versioned_data():
    assert CURRICULUM_VERSION == 2
    assert len(CURRICULUM) >= 60  # wide, so sessions on one address spread out
    assert all(isinstance(s, WarmSite) for s in CURRICULUM)
    kinds = {s.kind for s in CURRICULUM}
    assert kinds == {"search", "news", "social", "video", "commerce", "reference"}
    hosts = [host_of(s.url) for s in CURRICULUM]
    assert len(hosts) == len(set(hosts))
    for want in ("msn.com", "facebook.com", "cnn.com", "foxnews.com", "reddit.com",
                 "youtube.com"):
        assert want in hosts
    assert 38 <= len(QUERIES) <= 48 and len(set(QUERIES)) == len(QUERIES)


@pytest.mark.parametrize("kw", [
    {"mode": "quick"},
    {"mode": "full"},
    {"mode": "quick", "tabs": 2, "max_sites": 4},
    {"mode": "full", "sites": ["wikipedia.org", "bbc.com", "reddit.com", "example.org"]},
])
def test_plan_is_deterministic(kw):
    assert build_plan(41, **kw) == build_plan(41, **kw)
    assert build_plan(41, **kw).seed == 41


@pytest.mark.parametrize("mode", ["quick", "full"])
def test_seeds_diverge(mode):
    plans = [build_plan(seed, mode=mode) for seed in range(1, 13)]
    orders = {tuple(s.url for s in p.steps) for p in plans}
    assert len(orders) == len(plans)  # no two profiles share a history
    sets = {frozenset(plan_hosts(p)) for p in plans}
    assert len(sets) > len(plans) // 2  # and not merely the same sites reordered
    a, b = build_plan(1, mode=mode), build_plan(2, mode=mode)
    assert [s.url for s in a.steps] != [s.url for s in b.steps]
    assert [s.dwell_s for s in a.steps] != [s.dwell_s for s in b.steps]


def test_quick_shape():
    for seed in range(60):
        plan = build_plan(seed)
        assert plan.mode == "quick" and plan.tabs == 4
        assert 6 <= len(plan.steps) <= 8
        kinds = [s.kind for s in plan.steps]
        assert "search" in kinds and "news" in kinds
        assert "social" in kinds or "video" in kinds
        hosts = plan_hosts(plan)
        assert len(set(hosts)) == len(hosts)
        for s in plan.steps:
            assert 4.0 <= s.dwell_s <= 12.0
            assert 1 <= s.scrolls <= 3
            assert isinstance(s.click_internal, bool)


def test_full_shape():
    stage = {"search": 0, "news": 1, "social": 2, "video": 2, "commerce": 3, "reference": 4}
    for seed in range(60):
        plan = build_plan(seed, mode="full", tabs=8)
        assert plan.mode == "full" and plan.tabs == 3
        assert 18 <= len(plan.steps) <= 22
        hosts = plan_hosts(plan)
        firsts = [i for i, h in enumerate(hosts) if h not in hosts[:i]]
        revisits = [i for i in range(len(hosts)) if i not in firsts]
        assert 1 <= len(revisits) <= 2
        assert revisits == list(range(len(hosts) - len(revisits), len(hosts)))  # at the end
        order = [stage[plan.steps[i].kind] for i in firsts]
        assert order == sorted(order)  # search -> news -> social/video -> commerce -> reference
        assert set(order) == {0, 1, 2, 3, 4}
        for s in plan.steps:
            assert 8.0 <= s.dwell_s <= 35.0
            assert 2 <= s.scrolls <= 4
    assert build_plan(1, mode="full", tabs=2).tabs == 2


def test_revisit_never_follows_the_first_visit():
    for seed in range(120):
        hosts = plan_hosts(build_plan(seed, mode="full"))
        for i in range(1, len(hosts)):
            assert hosts[i] != hosts[i - 1]
        for i, h in enumerate(hosts):
            if h in hosts[:i]:
                assert i - hosts.index(h) >= 4
                assert h not in {host_of(s.url) for s in CURRICULUM
                                 if s.kind in ("search", "reference")}


def test_search_steps_open_the_results_url():
    seen = set()
    for seed in range(40):
        for s in build_plan(seed, mode="full").steps:
            if s.kind != "search":
                assert s.query == ""
                continue
            assert s.query in QUERIES
            assert s.url.endswith("q=" + quote_plus(s.query))
            assert " " not in s.url
            seen.add(host_of(s.url))
    assert seen == {"bing.com", "duckduckgo.com", "google.com", "search.brave.com",
                    "ecosia.org"}
    plan = build_plan(9, mode="full")
    queries = [s.query for s in plan.steps if s.kind == "search"]
    assert len(set(queries)) == len(queries)


def test_sites_override():
    sites = ["wikipedia.org", "https://example.org/a?b=1", "news.ycombinator.com",
             "bbc.co.uk", "example.com", "www.example.net", "example.com/path/x",
             "wikipedia.org", "", "not a host", "ftp://example.com/"]
    plan = build_plan(7, sites=sites, tabs=2)
    assert {s.kind for s in plan.steps} == {"custom"}
    assert sorted(s.url for s in plan.steps) == sorted([
        "https://en.wikipedia.org/wiki/Main_Page",  # the curriculum's landing URL
        "https://example.org/a?b=1",  # a full URL is kept as given
        "https://news.ycombinator.com/",  # already names a subdomain
        "https://www.bbc.co.uk/",
        "https://www.example.com/",
        "https://www.example.net/",
        "https://www.example.com/path/x",
    ])
    assert plan.tabs == 2
    hosts = plan_hosts(plan)
    assert all(hosts[i] != hosts[i - 1] for i in range(1, len(hosts)))  # example.com twice
    orders = {tuple(s.url for s in build_plan(seed, sites=sites).steps) for seed in range(10)}
    assert len(orders) > 1  # shuffled by the seed
    assert build_plan(7, sites=sites, tabs=2) == plan
    assert build_plan(7, sites=sites, mode="full", tabs=9).tabs == 3
    assert [s.url for s in build_plan(1, sites="bbc.com").steps] == ["https://www.bbc.com/"]


def test_max_sites_caps_the_steps():
    whole = build_plan(3)
    assert build_plan(3, max_sites=3).steps == whole.steps[:3]
    assert len(build_plan(3, mode="full", max_sites=5).steps) == 5
    assert len(build_plan(3, sites=SITES, max_sites=2).steps) == 2
    assert build_plan(3, max_sites=0).steps == whole.steps
    assert build_plan(3, max_sites=99).steps == whole.steps


def test_tabs_are_clamped():
    assert build_plan(1, tabs=0).tabs == 1
    assert build_plan(1, tabs=50).tabs == warmer._MAX_TABS
    assert build_plan(1, mode="full", tabs=50).tabs == 3


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        build_plan(1, mode="turbo")
    with pytest.raises(ValueError):
        build_plan(1, sites=["", "   ", "nothing here"])


# -- running ----------------------------------------------------------------


async def test_run_visits_every_site_and_reports():
    client, sleep, lines = FakeClient(), Sleeper(), []
    plan = custom_plan(tabs=2)
    report = await run_warm(client, plan, sleep=sleep, log=lines.append)

    assert isinstance(report, WarmReport)
    assert report.ok and report.error == ""
    assert report.mode == "quick" and report.seed == 5
    assert report.curriculum == CURRICULUM_VERSION
    assert sorted(report.visited) == sorted(plan_hosts(plan))
    assert report.walled == [] and report.failed == []
    assert report.cookies == 5 and report.cookie_domains == 3
    assert report.census == {"vendor": 1, "ad": 1, "analytics": 1, "first_party": 2}
    assert report.profile_locked is False
    assert report.started > 0 and report.elapsed_s >= 0

    assert client.calls[0] == ("health", {})
    gotos = client.verbs("goto")
    assert [g["url"] for g in gotos] == [s.url for s in plan.steps]
    for g in gotos:
        assert g["wait_until"] == "domcontentloaded"
        assert g["timeout_ms"] == 25_000
        # session escalation is opt-in on these; a warm pins them off
        assert g["escalation_sessions"] == {} and g["escalation_scope"] == ""
    assert all(t > 25.0 for v, t in client.timeouts if v == "goto")
    assert all(t is not None for _v, t in client.timeouts)

    tabs = [g["tab_id"] for g in gotos]
    assert len(set(tabs)) == len(tabs)
    for n, tab in enumerate(tabs):
        assert re.fullmatch(rf"warm-{n}-[0-9a-f]{{6}}", tab)
    assert client.opened == tabs
    assert sorted(client.closed) == sorted(tabs) and client.open == set()
    for verb, params in client.calls:  # new_tab precedes goto on the same tab
        if verb == "goto":
            assert params["tab_id"] in client.opened

    assert sleep.durations and all(d > 0 for d in sleep.durations)
    assert any(line.startswith("visited ") for line in lines)
    assert lines[0].startswith("warm start") and lines[-1].startswith("warm done")
    assert json.loads(json.dumps(report.to_dict()))["visited"] == report.visited
    assert set(report.to_dict()) == set(WarmReport.__dataclass_fields__)


async def test_a_page_gets_consent_scrolls_and_a_dwell():
    step = WarmStep(url="https://a.example/", kind="custom", dwell_s=5.0, scrolls=3,
                    click_internal=False)
    client, sleep = FakeClient(), Sleeper()
    report = await run_warm(client, WarmPlan(seed=1, mode="quick", tabs=1, steps=[step]),
                            sleep=sleep, min_ok=1)
    assert report.ok
    kinds = [js_kind(p["js"]) for p in client.verbs("eval")]
    assert kinds[0] == "consent"
    assert kinds.count("scroll") == 3
    assert kinds.count("consent") == 2  # a second look for a late banner
    assert "mark" not in kinds and client.verbs("click") == []
    for p in client.verbs("eval"):
        if js_kind(p["js"]) == "scroll":
            assert "behavior: 'smooth'" in p["js"]
    assert sum(sleep.durations) >= 5.0  # the dwell went through the injected sleep
    assert client.calls[-3][0] == "close_tab"  # then cookies_get, health


async def test_a_long_dwell_is_sliced_with_small_scrolls():
    step = WarmStep(url="https://a.example/", kind="custom", dwell_s=70.0, scrolls=0,
                    click_internal=False)
    client, sleep = FakeClient(), Sleeper()
    await run_warm(client, WarmPlan(seed=3, mode="full", tabs=1, steps=[step]),
                   sleep=sleep, min_ok=1)
    # The sidecar reaps a tab nobody touched for 60 s: no single wait gets near it.
    assert max(sleep.durations) <= 20.0
    assert [js_kind(p["js"]) for p in client.verbs("eval")].count("scroll") >= 3


async def test_timing_is_sampled_and_seeded():
    runs = []
    for seed in (11, 11, 12):
        sleep = Sleeper()
        await run_warm(FakeClient(), custom_plan(seed=seed, tabs=1), sleep=sleep)
        runs.append(sleep.durations)
    assert runs[0] == runs[1]  # same seed, same session
    assert runs[0] != runs[2]
    assert len({round(d, 3) for d in runs[0]}) > len(runs[0]) * 0.8  # no fixed interval


async def test_walled_site_is_skipped_and_never_clicked():
    plan = custom_plan(tabs=2)
    hosts = plan_hosts(plan)
    walled, refused = hosts[1], hosts[3]
    client = FakeClient(goto={
        walled: {"ok": True, "tab_id": "x", "url": "https://x/", "bot_detected": True,
                 "bot_reason": "keyword:verify you are human", "block_class": "identity"},
        refused: {"ok": True, "tab_id": "x", "url": "https://x/", "status": 403,
                  "title": "Access Denied", "final_url": "https://x/"},
    })
    report = await run_warm(client, plan, sleep=Sleeper())
    assert report.walled == [walled, refused]
    assert walled not in report.visited and refused not in report.visited
    assert report.failed == []
    assert len(report.visited) == len(hosts) - 2 and report.ok
    wall_tabs = {t for t, h in client.tab_host.items() if h in (walled, refused)}
    assert len(wall_tabs) == 2
    for verb, params in client.calls:
        if params.get("tab_id") in wall_tabs:
            assert verb in ("new_tab", "goto", "close_tab")  # no eval, no click, no retry
    assert wall_tabs <= set(client.closed)
    assert not any(v in ("solve_challenge", "solve_challenge_auto", "fill", "cookies_set",
                         "storage_state_set") for v, _ in client.calls)


async def test_failing_goto_does_not_end_the_run():
    plan = custom_plan(tabs=2)
    hosts = plan_hosts(plan)
    client = FakeClient(goto={
        hosts[0]: SidecarUnavailable("goto: ReadTimeout"),
        hosts[2]: {"ok": False, "error": "TimeoutError: Page.goto: Timeout 25000ms exceeded"},
        hosts[4]: RuntimeError("boom"),
    })
    report = await run_warm(client, plan, sleep=Sleeper())
    assert report.failed == [hosts[0], hosts[2], hosts[4]]
    assert report.visited == [hosts[1], hosts[3], hosts[5]]
    assert report.ok and report.error == ""
    assert len(client.verbs("goto")) == len(hosts)  # every site was still tried
    assert sorted(client.closed) == sorted(client.opened) and client.open == set()


async def test_tabs_are_closed_when_a_step_raises():
    plan = custom_plan(tabs=3)
    hosts = plan_hosts(plan)

    def eval_hook(host, kind, _p):
        return RuntimeError("renderer gone") if host == hosts[1] and kind == "scroll" else None

    class FlakySleep(Sleeper):
        async def __call__(self, seconds):
            await super().__call__(seconds)
            if len(self.durations) in (9, 23):
                raise OSError("sleep blew up")

    client = FakeClient(eval_hook=eval_hook)
    report = await run_warm(client, plan, sleep=FlakySleep())
    assert len(client.opened) >= len(hosts) - 2
    assert sorted(client.closed) == sorted(client.opened) and client.open == set()
    assert set(report.visited) | set(report.failed) == set(hosts)
    assert hosts[1] in report.visited  # it loaded; the broken script cost only the dwell


async def test_a_tab_that_comes_back_blank_is_left_alone():
    step = WarmStep(url="https://a.example/", kind="custom", dwell_s=300.0, scrolls=4,
                    click_internal=True)
    seen = []

    def eval_hook(_host, kind, p):
        seen.append(kind)
        if kind == "scroll":  # the browser relaunched under this tab
            return {"ok": False, "tab_id": p["tab_id"], "result": 0, "blank_page": True,
                    "error": "script ran against a blank tab"}
        return None

    client, sleep = FakeClient(eval_hook=eval_hook), Sleeper()
    report = await run_warm(client, WarmPlan(seed=2, mode="quick", tabs=1, steps=[step]),
                            sleep=sleep, min_ok=1)
    assert report.visited == ["a.example"] and report.ok
    assert seen == ["consent", "scroll"]  # nothing after the blank reply
    assert client.verbs("click") == [] and report.internal_clicks == 0
    assert client.closed == client.opened
    assert sum(sleep.durations) < 30.0  # and no five-minute dwell on a tab that is gone


async def test_a_return_visit_that_fails_is_still_recorded():
    steps = [WarmStep(url="https://a.example/", kind="news", dwell_s=4.0, scrolls=1,
                      click_internal=False),
             WarmStep(url="https://b.example/", kind="news", dwell_s=4.0, scrolls=1,
                      click_internal=False),
             WarmStep(url="https://a.example/", kind="news", dwell_s=4.0, scrolls=1,
                      click_internal=False)]
    visits = []

    async def second_time_fails(p):
        visits.append(p["tab_id"])
        return None if len(visits) == 1 else {"ok": False, "error": "net::ERR_TIMED_OUT"}

    class Flaky(FakeClient):
        async def _new_tab(self, p):
            if p["tab_id"].startswith("warm-2-") and self.refuse_tab:
                return {"ok": False, "error": "TargetClosedError: browser gone"}
            return await super()._new_tab(p)

    plan = WarmPlan(seed=9, mode="full", tabs=1, steps=steps)
    client = Flaky(goto={"a.example": second_time_fails})
    client.refuse_tab = False
    report = await run_warm(client, plan, sleep=Sleeper())
    assert report.visited == ["a.example", "b.example"]  # one entry per host
    assert report.failed == ["a.example"] and report.ok

    client = Flaky()
    client.refuse_tab = True  # the return visit never even gets a tab
    report = await run_warm(client, plan, sleep=Sleeper())
    assert report.visited == ["a.example", "b.example"] and report.failed == ["a.example"]
    assert len(client.verbs("goto")) == 2 and client.open == set()


async def test_concurrency_never_exceeds_plan_tabs():
    sites = [f"https://s{i}.example/" for i in range(11)]
    for tabs in (1, 2, 4):
        client = FakeClient(yields=3)
        plan = build_plan(8, sites=sites, tabs=tabs)
        report = await run_warm(client, plan, sleep=Sleeper())
        assert client.max_open == tabs  # the width is used, and never passed
        assert len(report.visited) == len(sites) and client.open == set()
    wide = WarmPlan(seed=1, mode="quick", tabs=40, steps=build_plan(8, sites=sites).steps)
    client = FakeClient(yields=3)
    await run_warm(client, wide, sleep=Sleeper())
    assert client.max_open <= warmer._MAX_TABS


async def test_consent_click_is_counted():
    plan = custom_plan(tabs=2)
    hosts = plan_hosts(plan)
    client = FakeClient(consent={hosts[0], hosts[3]})
    report = await run_warm(client, plan, sleep=Sleeper())
    assert report.consent_clicked == 2
    by_tab: dict[str, int] = {}
    for p in client.verbs("eval"):
        if js_kind(p["js"]) == "consent":
            by_tab[p["tab_id"]] = by_tab.get(p["tab_id"], 0) + 1
    for tab, n in by_tab.items():  # one look when it clicked, a second when it did not
        assert n == (1 if client.tab_host[tab] in client.consent else 2)


def test_consent_script_knows_the_banners():
    js = warmer._consent_js(90)
    for sel in ("#onetrust-accept-btn-handler",
                "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAllChoice",
                "#didomi-notice-agree-button",
                '.qc-cmp2-summary-buttons button[mode="primary"]',
                "#truste-consent-button",
                "button#L2AGLb",
                'form[action*="consent"] button'):
        assert sel in warmer._CONSENT_SELECTORS
        assert json.dumps(sel) in js
    for phrase in ("accept all", "accept all cookies", "i agree", "agree", "allow all",
                   "got it"):
        assert phrase in warmer._CONSENT_PHRASES
        assert json.dumps(phrase) in js
    assert all(p == p.lower().strip() for p in warmer._CONSENT_PHRASES)
    assert "return false" in js and "return true" in js  # it says whether it clicked
    assert "setTimeout" in js and ", 90);" in js  # the click fires after the script returned
    assert not any(w in " ".join(warmer._CONSENT_PHRASES)
                   for w in ("reject", "decline", "manage", "settings"))


def test_deny_regex_blocks_login_and_cart_links():
    deny = warmer._DENY_RE
    for bad in ("/login", "/accounts/login/?next=/", "/logout", "/users/sign_in", "/signin",
                "/signup?ref=nav", "/sign-up", "/register", "/account/settings",
                "/my-account", "/cart", "/gp/cart/view.html", "/checkout/start",
                "/subscribe", "/subscription/offers", "/newsletter/unsubscribe",
                "/download/app.dmg", "/files/report.pdf", "/delete-profile", "/pay/now",
                "/donate", "/sso/start", "/oauth/authorize", "/reset-password",
                "Log in", "Sign up", "Sign In", "Log Out", "Add to cart", "Subscribe",
                "Download the app", "Delete", "Unsubscribe", "Donate", "Create account",
                "Buy now", "Register", "Join now", "login.live.com/x"):
        assert deny.search(bad), bad
    for fine in ("/world/europe/a-long-headline-123", "/news/sports", "/wiki/Main_Page",
                 "/r/python/", "/watch?v=abc123", "/topics/science", "Top stories",
                 "Read more", "/weather/today", "/lesson-plans", "/blog/2024/essay"):
        assert not deny.search(fine), fine
    js = warmer._mark_js("data-abcdefg", "0011aabb", 0.5, results=False)
    assert json.dumps(warmer._DENY_SOURCE) in js  # the page runs this very source
    assert json.dumps(warmer._AD_URL_SOURCE) in js
    assert "new RegExp(" in js
    for token in ("login", "logout", "signin", "signup", "register", "account", "cart",
                  "checkout", "subscribe", "download", "delete", "unsubscribe", "pay",
                  "donate"):
        assert deny.search("/" + token), token
    # same-origin only, no new tabs, no fragments, http(s) only, visible only
    for needle in ("u.origin === location.origin", "'_self'", "charAt(0) === '#'",
                   "u.protocol !== 'http:'", "getBoundingClientRect", "elementFromPoint",
                   "hasAttribute('download')"):
        assert needle in js, needle
    assert "__" not in js.replace("__proto__", "")  # every slot was filled
    ad = warmer._AD_URL_RE
    for bad in ("https://www.bing.com/aclk?ld=e8", "https://ad.doubleclick.net/ddm/clk/1",
                "https://www.googleadservices.com/pagead/aclk?sa=L",
                "https://duckduckgo.com/y.js?ad_domain=x", "https://x.example/?utm_medium=cpc"):
        assert ad.search(bad), bad
    assert not ad.search("https://en.wikipedia.org/wiki/Banana_bread")


async def test_internal_click_goes_through_the_marked_selector():
    steps = [
        WarmStep(url="https://a.example/", kind="custom", dwell_s=4.0, scrolls=1,
                 click_internal=True),
        WarmStep(url="https://b.example/", kind="custom", dwell_s=4.0, scrolls=1,
                 click_internal=False),
    ]
    client = FakeClient()
    report = await run_warm(client, WarmPlan(seed=4, mode="quick", tabs=1, steps=steps),
                            sleep=Sleeper())
    assert report.internal_clicks == 1 and report.searches == 0
    marks = [p for p in client.verbs("eval") if js_kind(p["js"]) == "mark"]
    clicks = client.verbs("click")
    assert len(marks) == 1 and len(clicks) == 1
    assert client.tab_host[marks[0]["tab_id"]] == "a.example"
    m = re.search(r'pick\.setAttribute\("(data-[a-z]{7})", "([0-9a-f]{8})"\)', marks[0]["js"])
    assert m, "the mark script tags the chosen link with a one-off attribute"
    assert clicks[0]["selector"] == f'[{m.group(1)}="{m.group(2)}"]'
    assert clicks[0]["tab_id"] == marks[0]["tab_id"] and clicks[0]["timeout_ms"] == 8000
    assert "const results = false;" in marks[0]["js"]
    # The page the click landed on gets its media quieted, then the dwell.
    kinds = [js_kind(p["js"]) for p in client.verbs("eval") if p["tab_id"] == clicks[0]["tab_id"]]
    assert kinds[kinds.index("mark") + 1] == "quiet"


async def test_no_link_or_a_failed_click_counts_nothing():
    step = WarmStep(url="https://a.example/", kind="custom", dwell_s=4.0, scrolls=1,
                    click_internal=True)
    plan = WarmPlan(seed=4, mode="quick", tabs=1, steps=[step])
    nothing = FakeClient(links=False)
    report = await run_warm(nothing, plan, sleep=Sleeper(), min_ok=1)
    assert report.internal_clicks == 0 and nothing.verbs("click") == []
    missed = FakeClient(click_ok=False)
    report = await run_warm(missed, plan, sleep=Sleeper(), min_ok=1)
    assert report.internal_clicks == 0 and len(missed.verbs("click")) == 1
    assert report.visited == ["a.example"] and missed.closed == missed.opened


async def test_search_step_opens_results_and_follows_one():
    plan = build_plan(21, mode="full", max_sites=2)  # the two leading search steps
    assert [s.kind for s in plan.steps] == ["search", "search"]
    plan.steps[0].click_internal = True
    plan.steps[1].click_internal = False
    client = FakeClient()
    report = await run_warm(client, plan, sleep=Sleeper())
    assert report.searches == 2 and report.ok
    assert not any(v == "fill" for v, _ in client.calls)  # a search is a navigation
    marks = [p for p in client.verbs("eval") if js_kind(p["js"]) == "mark"]
    result_marks = [p for p in marks if "const results = true;" in p["js"]]
    assert len(result_marks) == 2  # every results page: one organic result
    assert len(marks) == 3  # plus one more link where the step asked for it
    assert len(client.verbs("click")) == 3
    assert report.internal_clicks == 1  # a result click is not an internal click
    for p in result_marks:
        assert json.dumps("#b_results") in p["js"] and json.dumps("#rso") in p["js"]
        assert json.dumps(warmer._AD_CONTAINERS) in p["js"]
        # Live finding: DuckDuckGo carries a landmark of the right name with no
        # link in it, so the first area that YIELDS a candidate must win.
        assert "if (pool.length) break;" in p["js"]
    areas = warmer._RESULT_AREAS
    assert areas.index(".react-results--main") < areas.index('[data-testid="mainline"]')
    assert areas.index("#rso") < areas.index("main")  # engine areas before generic landmarks


async def test_locked_profile_short_circuits():
    locked = dict(HEALTHY, profile_locked_fallback=True)
    client, lines = FakeClient(health=locked), []
    report = await run_warm(client, custom_plan(), sleep=Sleeper(), log=lines.append)
    assert client.calls == [("health", {})]  # nothing else was asked of the browser
    assert report.ok is False and report.profile_locked is True
    assert "lock" in report.error
    assert report.visited == [] and report.cookies == 0
    assert report.census == {"vendor": 0, "ad": 0, "analytics": 0, "first_party": 0}


async def test_unlaunched_browser_is_launched_before_the_lock_is_read():
    # health before the first launch cannot know about the lock: tabs is empty.
    cold = dict(HEALTHY, tabs=[])
    locked = dict(HEALTHY, profile_locked_fallback=True)
    client = FakeClient(health=[cold, locked])
    report = await run_warm(client, custom_plan(), sleep=Sleeper())
    assert [v for v, _ in client.calls] == ["health", "cookies_get", "health"]
    assert report.profile_locked and not report.ok and "lock" in report.error

    client = FakeClient(health=[cold, HEALTHY])
    report = await run_warm(client, custom_plan(), sleep=Sleeper())
    assert [v for v, _ in client.calls][:4] == ["health", "cookies_get", "health", "new_tab"]
    assert report.ok and not report.profile_locked


async def test_browser_that_cannot_start_is_reported():
    # The sidecar's own strict-lock refusal, with a profile path long enough
    # to push the word "locked" past any head-only truncation (live smoke).
    refusal = ("RuntimeError: persistent browser profile C:\\Users\\someone\\AppData\\Local\\"
               + "Temp\\pool\\" * 14 + "profile-07 is locked (or its launch hung) and "
               "SWARM_BROWSER_LOCK_STRICT=1 forbids the transient-context fallback; close "
               "the other browser/swarm instance holding the profile and retry")

    class NoBrowser(FakeClient):
        error = refusal

        async def _cookies_get(self, _p):
            return {"ok": False, "error": self.error}

    client = NoBrowser(health=dict(HEALTHY, tabs=[]))
    report = await run_warm(client, custom_plan(), sleep=Sleeper())
    assert [v for v, _ in client.calls] == ["health", "cookies_get"]
    assert not report.ok and report.profile_locked
    assert report.error.startswith("browser did not start: RuntimeError")
    assert report.error.endswith("holding the profile and retry") and len(report.error) < 260

    NoBrowser.error = "Error: BrowserType.launch_persistent_context: Executable doesn't exist"
    report = await run_warm(NoBrowser(health=dict(HEALTHY, tabs=[])), custom_plan(),
                            sleep=Sleeper())
    assert not report.ok and not report.profile_locked  # a dead binary is not a lock
    assert "browser did not start" in report.error


async def test_health_failure_is_a_report_not_a_raise():
    class Down(FakeClient):
        async def _health(self, _p):
            raise SidecarUnavailable("health: ConnectError")

    report = await run_warm(Down(), custom_plan(), sleep=Sleeper())
    assert not report.ok and report.error.startswith("health failed")
    assert report.visited == [] and not report.profile_locked


async def test_lock_lost_during_the_warm_fails_the_report():
    locked = dict(HEALTHY, profile_locked_fallback=True)
    client = FakeClient(health=[HEALTHY, locked])  # the closing health sees the fallback
    report = await run_warm(client, custom_plan(), sleep=Sleeper())
    assert len(report.visited) == len(SITES)
    assert report.profile_locked and not report.ok and "lock" in report.error


async def test_min_ok():
    plan = custom_plan(tabs=2)
    hosts = plan_hosts(plan)
    fails = {h: {"ok": False, "error": "net::ERR_NAME_NOT_RESOLVED"} for h in hosts[1:]}
    report = await run_warm(FakeClient(goto=fails), plan, sleep=Sleeper())
    assert report.visited == [hosts[0]] and not report.ok
    assert "1 of 6" in report.error and "need 2" in report.error
    report = await run_warm(FakeClient(goto=fails), plan, sleep=Sleeper(), min_ok=1)
    assert report.ok and report.error == ""


async def test_budget_stops_new_steps(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(warmer, "_monotonic", clock.now)
    sites = [f"https://s{i}.example/" for i in range(12)]
    plan = build_plan(6, sites=sites, tabs=1)

    async def slow(p):
        clock.t += 3.0
        return None  # falls through to a normal load

    client = FakeClient(goto={host_of(u): slow for u in sites})
    sleep, lines = Sleeper(clock), []
    report = await run_warm(client, plan, sleep=sleep, budget_s=30.0, log=lines.append)
    started = len(client.verbs("goto"))
    assert 1 <= started < len(plan.steps)  # it stopped starting steps
    assert report.visited == plan_hosts(plan)[:started]  # the report says what ran
    assert sum(sleep.durations) <= 30.0 + 1e-6  # waits are clipped to the budget
    assert client.open == set() and sorted(client.closed) == sorted(client.opened)
    assert report.cookies == 5  # the jar is still read
    assert "budget spent" in lines[-1]
    assert report.elapsed_s >= 30.0

    # A budget that is gone before the first tab opens runs nothing.
    clock.t = 5000.0
    client = FakeClient()
    report = await run_warm(client, plan, sleep=Sleeper(clock), budget_s=0.2)
    assert client.verbs("goto") == [] and client.opened == []
    assert not report.ok and "budget spent" in report.error


async def test_cancellation_propagates_and_closes_tabs():
    hang = asyncio.Event()

    async def never(_p):
        await hang.wait()

    sites = [f"https://s{i}.example/" for i in range(7)]
    client = FakeClient(goto={host_of(u): never for u in sites})
    task = asyncio.ensure_future(
        run_warm(client, build_plan(2, sites=sites, tabs=3), sleep=Sleeper()))
    for _ in range(500):
        if len(client.verbs("goto")) == 3:
            break
        await asyncio.sleep(0)
    assert len(client.open) == 3
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert client.open == set()
    assert sorted(client.closed) == sorted(client.opened) and len(client.opened) == 3
    assert len(client.verbs("goto")) == 3  # nothing new started on the way out


async def test_cancellation_during_a_dwell_closes_the_tab():
    parked = asyncio.Event()

    async def sleep(seconds):
        if seconds > 100:
            parked.set()
            await asyncio.Event().wait()

    step = WarmStep(url="https://a.example/", kind="custom", dwell_s=500.0, scrolls=0,
                    click_internal=False)
    monkey_slice = warmer._DWELL_SLICE_S
    warmer._DWELL_SLICE_S = (400.0, 400.0)
    try:
        client = FakeClient()
        task = asyncio.ensure_future(run_warm(
            client, WarmPlan(seed=1, mode="quick", tabs=1, steps=[step]), sleep=sleep))
        await asyncio.wait_for(parked.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        warmer._DWELL_SLICE_S = monkey_slice
    assert client.opened and client.closed == client.opened


async def test_a_broken_log_sink_never_costs_the_warm():
    def log(_line):
        raise ValueError("sink closed")

    report = await run_warm(FakeClient(), custom_plan(), sleep=Sleeper(), log=log)
    assert report.ok and len(report.visited) == len(SITES)


async def test_no_cookie_value_ever_leaves_the_jar(caplog):
    caplog.set_level(logging.DEBUG, logger="searchio.net.warmer")
    plan = custom_plan(tabs=2)
    hosts = plan_hosts(plan)
    client = FakeClient(
        goto={hosts[0]: {"ok": True, "bot_detected": True, "bot_reason": "selector:#px-captcha"},
              hosts[1]: {"ok": False, "error": "TimeoutError: navigation"}},
        consent={hosts[2]},
    )
    lines: list[str] = []
    report = await run_warm(client, plan, sleep=Sleeper(), log=lines.append)
    quiet = await run_warm(FakeClient(), plan, sleep=Sleeper())  # default logger path
    closed = await graceful_close(client)
    assert closed == 5 and report.cookies == 5 and quiet.cookies == 5
    blob = "\n".join([repr(report), str(report), json.dumps(report.to_dict()), repr(quiet),
                      "\n".join(lines), caplog.text])
    assert SECRET not in blob and "v4lu3" not in blob
    assert "value" not in json.dumps(report.to_dict())
    assert caplog.text  # the default logger did say something
    for line in lines:  # hosts and counts only
        assert not any(c["name"] in line for c in JAR)


# -- census -----------------------------------------------------------------


def test_census_classification():
    def jar(names, domain=".example.com"):
        return [{"name": n, "value": "x", "domain": domain} for n in names]

    vendor = ["cf_clearance", "__cf_bm", "_cfuvid", "datadome", "_px3", "_pxvid", "_pxhd",
              "px-cts", "pxcts", "_abck", "bm_sz", "bm_sv", "ak_bmsc", "incap_ses_1234_567",
              "visid_incap_2222", "nlbi_2222", "reese84", "KP_UIDz-ssn", "cf_chl_rc_m"]
    ad = ["IDE", "DSID", "TDID", "uuid2", "MUID", "ANONCHK", "fr", "_fbp", "cto_bundle",
          "cto_bidid", "demdex"]
    analytics = ["_ga", "_ga_4K2ABC", "_gid", "_gcl_au", "s_fid", "_chartbeat2", "_cb",
                 "_cb_svref", "_hjSessionUser_12", "_uetsid", "_uetvid", "amp_0a1b2c",
                 "mp_abc_mixpanel"]
    first = ["session-id", "datr", "VISITOR_INFO1_LIVE", "edgebucket", "prefs", "ga", "Fr"]
    assert census(jar(vendor)) == {"vendor": len(vendor), "ad": 0, "analytics": 0,
                                   "first_party": 0}
    assert census(jar(ad)) == {"vendor": 0, "ad": len(ad), "analytics": 0, "first_party": 0}
    assert census(jar(analytics)) == {"vendor": 0, "ad": 0, "analytics": len(analytics),
                                      "first_party": 0}
    assert census(jar(first)) == {"vendor": 0, "ad": 0, "analytics": 0,
                                  "first_party": len(first)}
    # every name the clearance store retains is a vendor name here too
    assert census(jar(sorted(RETAINED_COOKIES)))["vendor"] == len(RETAINED_COOKIES)
    # an unrecognised id is classed by the host that set it
    assert census(jar(["zz_unknown"], ".adsrvr.org"))["ad"] == 1
    assert census(jar(["UID"], ".scorecardresearch.com"))["analytics"] == 1
    assert census(jar(["zz_unknown"], "www.example.org"))["first_party"] == 1
    mixed = jar(vendor[:2]) + jar(ad[:3]) + jar(analytics[:4]) + jar(first[:5])
    counts = census(mixed + ["not a cookie", None, 7])
    assert counts == {"vendor": 2, "ad": 3, "analytics": 4, "first_party": 5}
    assert census([]) == census(None) == {"vendor": 0, "ad": 0, "analytics": 0,
                                          "first_party": 0}
    assert census([{"domain": ".example.com"}])["first_party"] == 1


# -- graceful close ---------------------------------------------------------


async def test_graceful_close_sends_the_exact_warmup_tabs_params():
    client = FakeClient()
    assert await graceful_close(client) == 5
    assert client.calls == [("warmup_tabs", {"urls": ["about:blank"], "timeout_secs": 0,
                                             "nav_timeout_ms": 5000})]
    assert client.timeouts == [("warmup_tabs", 30.0)]
    client = FakeClient()
    await graceful_close(client, timeout_s=7.5)
    assert client.timeouts == [("warmup_tabs", 7.5)]


async def test_graceful_close_never_raises():
    class Boom(FakeClient):
        def __init__(self, outcome):
            super().__init__()
            self.outcome = outcome

        async def _warmup_tabs(self, _p):
            if isinstance(self.outcome, BaseException):
                raise self.outcome
            return self.outcome

    for outcome in (SidecarUnavailable("warmup_tabs: ConnectError"), RuntimeError("x"),
                    {"ok": False, "error": "ValueError: nope"}, {"ok": True},
                    {"ok": True, "cookies_count": "12"}, {"ok": True, "cookies_count": None},
                    {"ok": True, "cookies_count": True}, "not a dict", None):
        assert await graceful_close(Boom(outcome)) == 0
    assert await graceful_close(Boom({"ok": True, "cookies_count": 41})) == 41

    class Hangs(FakeClient):
        async def _warmup_tabs(self, _p):
            await asyncio.Event().wait()

    assert await graceful_close(Hangs(), timeout_s=0.05) == 0  # bounded, still no raise

    task = asyncio.ensure_future(graceful_close(Hangs(), timeout_s=60))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# -- house rules ------------------------------------------------------------


def test_source_is_ascii_and_names_no_credentials_verb():
    source = Path(warmer.__file__).read_bytes()
    assert all(b < 128 for b in source)
    text = source.decode("ascii")
    for verb in ('"fill"', '"cookies_set"', '"storage_state_set"', '"login_form"',
                 '"account_login"', '"solve_challenge"', '"import_browser_cookies"'):
        assert verb not in text


# -- avoid: sites that walled recent warms are left out -------------------------


def test_avoid_leaves_sites_out_and_keeps_the_shape():
    avoid = ["google.com", "cnn.com", "youtube.com", "reddit.com", "amazon.com"]
    for mode, lo, hi in (("quick", 6, 8), ("full", 18, 22)):
        for seed in range(40):
            plan = build_plan(seed, mode=mode, avoid=avoid)
            hosts = plan_hosts(plan)
            assert not set(hosts) & set(avoid)
            assert lo <= len(plan.steps) <= hi
            kinds = {s.kind for s in plan.steps}
            assert "search" in kinds and "news" in kinds
            assert plan == build_plan(seed, mode=mode, avoid=list(avoid))  # deterministic


def test_avoid_is_part_of_the_inputs_and_empty_changes_nothing():
    for seed in range(20):
        assert build_plan(seed) == build_plan(seed, avoid=None) == build_plan(seed, avoid=[])
    assert any(build_plan(seed) != build_plan(seed, avoid=["google.com", "bing.com"])
               for seed in range(20))


def test_avoid_takes_hosts_and_urls_in_any_case():
    avoid = ["https://www.Google.com/search?q=x", "WWW.CNN.com", "bing.com/", " ", "", None]
    for seed in range(40):
        hosts = set(plan_hosts(build_plan(seed, avoid=avoid)))
        assert not hosts & {"google.com", "cnn.com", "bing.com"}
    assert warmer._avoid_list(avoid) == ["google.com", "cnn.com", "bing.com"]
    assert warmer._avoid_list("Google.com") == ["google.com"]


def test_avoiding_everything_still_makes_a_whole_plan():
    everything = [host_of(s.url) for s in CURRICULUM]
    for mode, lo in (("quick", 6), ("full", 18)):
        for seed in range(20):
            plan = build_plan(seed, mode=mode, avoid=everything)
            assert len(plan.steps) >= lo
            assert len(set(plan_hosts(plan))) >= lo - 2  # a full plan revisits one or two


def test_a_stage_that_runs_short_takes_the_least_bad_back():
    # Every search engine is avoided, worst first: the plan still opens with
    # a search, and it is the one at the end of the list.
    engines = ["google.com", "bing.com", "duckduckgo.com", "ecosia.org", "search.brave.com"]
    for seed in range(30):
        plan = build_plan(seed, avoid=engines)
        assert [host_of(s.url) for s in plan.steps if s.kind == "search"] == ["search.brave.com"]


def test_avoid_with_the_callers_own_sites_keeps_two():
    sites = ["wikipedia.org", "bbc.com", "reddit.com", "example.org"]
    plan = build_plan(3, sites=sites, avoid=["bbc.com"])
    assert sorted(plan_hosts(plan)) == ["en.wikipedia.org", "example.org", "reddit.com"]
    # Three of the four are avoided: the least bad of them comes back.
    plan = build_plan(3, sites=sites, avoid=["bbc.com", "reddit.com", "example.org"])
    assert sorted(plan_hosts(plan)) == ["en.wikipedia.org", "example.org"]
    plan = build_plan(3, sites=["bbc.com"], avoid=["bbc.com"])
    assert plan_hosts(plan) == ["bbc.com"]


def test_the_curriculum_spreads_ten_sessions():
    # Ten quick warms from one address: no site carries most of them.
    from collections import Counter

    seen = Counter(h for seed in range(100, 110) for h in plan_hosts(build_plan(seed)))
    assert len(seen) >= 35
    assert max(n for h, n in seen.items()) <= 6
