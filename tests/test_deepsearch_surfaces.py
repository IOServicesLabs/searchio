"""Deep search as callers reach it: Engine, the MCP tool, the HTTP route, the CLI.

Offline: the Engine test swaps the ladder's fetch for synthetic pages; the
other surfaces run against a stub engine.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

import searchio.mcp as mcp_mod
import searchio.server as server
from searchio import deepsearch as ds
from searchio.config import Settings, set_settings
from searchio.engine import Engine
from searchio.errors import Blocked

from ._deep_fixtures import detail_page, stay, stays_page

QUERY = {"place": "Chattanooga, TN", "checkin": "2026-12-12", "checkout": "2026-12-19",
         "guests": 4, "max_price": 2000}


def canned() -> dict:
    """A small real result, made by the real operation over synthetic pages."""
    import asyncio

    first = ds.build_search_url("airbnb", QUERY)["url"]
    pages = {first: stays_page([stay(i, f"Stay number {i} near the river", 600 + 10 * i, "4.51 (3)")
                                for i in range(1, 4)])}

    class Eng:
        s = SimpleNamespace(deep_search_page_delay_s=0, deep_search_detail_delay_s=0, max_tier=2)

        async def fetch(self, url, **kw):
            body = pages.get(url) or detail_page(rating=4.51, panel="$610 for 7 nights")
            return SimpleNamespace(body=body, final_url=url, via="http", tier=0, rendered=False)

    return asyncio.run(ds.deep_search(Eng(), site="airbnb", query=QUERY, detail=1, max_pages=1, render=False))


RESULT = canned()


class StubEngine:
    def __init__(self, settings=None):
        self.s = settings or Settings(sidecar_autostart=False)
        self.calls: list[dict] = []
        self.exc: Exception | None = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def deep_search(self, url="", **kw):
        self.calls.append({"url": url, **kw})
        if self.exc:
            raise self.exc
        if not url and ds.site_of(kw.get("site", "")) == "":
            return ds.no_builder(kw.get("site", ""))
        return json.loads(json.dumps(RESULT))

    def search_url(self, site, query=None):
        return ds.build_search_url(site, query)


class TestEngine:
    async def test_engine_deep_search_runs_through_its_own_fetch(self, tmp_path):
        eng = Engine(Settings(state_dir=tmp_path, sidecar_autostart=False, cache_enabled=False,
                              deep_search_page_delay_s=0, deep_search_detail_delay_s=0,
                              deep_search_max_pages=1, deep_search_detail=0))
        first = ds.build_search_url("airbnb", QUERY)["url"]
        seen: list[str] = []

        async def fetch(url, **kw):
            seen.append(url)
            return SimpleNamespace(body=stays_page([stay(1, "Stay number 1 near the river", 610),
                                                    stay(2, "Stay number 2 near the river", 620)]),
                                   final_url=url, via="http", tier=0, rendered=False)

        eng.ladder.fetch = fetch
        try:
            res = await eng.deep_search(site="airbnb", query=QUERY)
            assert seen == [first]  # the settings' page limit and detail count applied
            assert res["ok"] and [r["price"] for r in res["rows"]] == [610.0, 620.0]
            assert res["stopped"] == "page limit (1)"
            assert eng.search_url("airbnb", QUERY)["url"] == first
            assert eng.search_url("vrbo", QUERY)["error"] == "no_builder"
        finally:
            await eng.close()

    def test_settings_validate_the_render_mode(self, tmp_path):
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="deep_search_render"):
            Settings(state_dir=tmp_path, deep_search_render="sometimes")
        with pytest.raises(ValidationError, match="deep_search_max_pages"):
            Settings(state_dir=tmp_path, deep_search_max_pages=0)


class TestMcp:
    @pytest.fixture
    def stub(self, monkeypatch):
        eng = StubEngine()
        monkeypatch.setattr(mcp_mod, "_ENGINE", eng)
        return eng

    async def test_tool_returns_compact_rows_and_routes_arguments(self, stub):
        srv = mcp_mod.build_server()
        out = await srv.call_tool("deep_search", {
            "site": " airbnb ", "query": QUERY, "max_pages": 2, "detail": 1, "sort": "Rating"})
        payload = json.loads(out[0].text)
        assert stub.calls == [{"url": "", "site": "airbnb", "query": QUERY, "max_pages": 2,
                               "max_rows": 60, "detail": 1, "sort": "rating"}]
        assert payload["rows_read"] == 3
        assert payload["rows"][0].startswith("1. Stay number 1 near the river | $610 for 7 nights")
        assert payload["rows"][1].strip().startswith("confirmed: price $610")
        assert payload["filters"]["not_applied"] == []
        assert any(c.startswith("max_price=2000: applied") for c in payload["filters"]["checks"])

    async def test_full_returns_row_objects(self, stub):
        srv = mcp_mod.build_server()
        out = await srv.call_tool("deep_search", {"url": "https://www.airbnb.com/s/x/homes", "full": True})
        payload = json.loads(out[0].text)
        assert payload["rows"][0]["title"] == "Stay number 1 near the river"
        assert payload["rows"][0]["detail"]["confirmed"]["price"] == 610.0

    async def test_no_builder_is_an_answer(self, stub):
        srv = mcp_mod.build_server()
        out = await srv.call_tool("deep_search", {"site": "vrbo", "query": {"place": "X"}})
        payload = json.loads(out[0].text)
        assert payload["error"] == "no_builder" and "form_inspect" in payload["hint"]

    async def test_block_names_itself(self, stub):
        stub.exc = Blocked("http_403", vendor="perimeterx")
        srv = mcp_mod.build_server()
        with pytest.raises(Exception, match="perimeterx"):
            await srv.call_tool("deep_search", {"url": "https://www.zillow.com/austin-tx/"})


class TestHttp:
    @pytest.fixture
    async def api(self, monkeypatch):
        eng = StubEngine()
        monkeypatch.setattr(server, "_engine", eng)
        transport = httpx.ASGITransport(app=server.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            yield c, eng

    async def test_post_deep(self, api):
        c, eng = api
        r = await c.post("/deep", json={"site": "airbnb", "query": QUERY, "max_pages": 2, "detail": 1})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ok"] and body["rows"][0]["price"] == 610.0 and body["filters"]["applied"]
        assert eng.calls[0] == {"url": "", "site": "airbnb", "query": QUERY, "max_pages": 2,
                                "max_rows": 60, "detail": 1, "sort": "price", "render": None}

    async def test_compact_flag(self, api):
        c, _eng = api
        r = await c.post("/deep", json={"url": "https://www.airbnb.com/s/x/homes", "compact": True})
        assert r.status_code == 200 and isinstance(r.json()["rows"][0], str)

    async def test_no_builder_is_200_with_the_hint(self, api):
        c, _eng = api
        r = await c.post("/deep", json={"site": "vrbo", "query": {"place": "X"}})
        assert r.status_code == 200 and r.json()["error"] == "no_builder"

    async def test_bad_requests(self, api):
        c, eng = api
        assert (await c.post("/deep", json={})).status_code == 422
        assert (await c.post("/deep", json={"url": "https://x.example/", "sort": "cheapest"})).status_code == 422
        assert (await c.post("/deep", json={"url": "https://x.example/", "max_pages": 99})).status_code == 422
        eng.exc = Blocked("http_403", vendor="perimeterx")
        r = await c.post("/deep", json={"url": "https://www.zillow.com/austin-tx/"})
        assert r.status_code == 451 and "perimeterx" in r.json()["detail"]

    async def test_deep_url_builds_without_fetching(self, api):
        c, eng = api
        r = await c.get("/deep/url", params={"site": "zillow", "place": "Austin, TX", "max_price": "500000"})
        assert r.status_code == 200 and r.json()["url"].startswith("https://www.zillow.com/austin-tx/?searchQueryState=")
        assert eng.calls == []
        r = await c.get("/deep/url", params={"site": "airbnb", "place": "X", "checkin": "soon"})
        assert r.status_code == 400 and "checkin" in r.json()["detail"]


class TestCli:
    @pytest.fixture
    def cli(self, monkeypatch, tmp_path):
        from searchio import cli as cli_mod

        holder: dict = {}

        def make(settings):
            holder["eng"] = StubEngine(settings)
            return holder["eng"]

        monkeypatch.setattr(cli_mod, "Engine", make)
        set_settings(Settings(state_dir=tmp_path, cache_enabled=False, sidecar_autostart=False))
        yield cli_mod.app, holder
        set_settings(None)

    def test_site_and_options_become_a_query(self, cli):
        app, holder = cli
        res = CliRunner().invoke(app, [
            "deep", "airbnb", "--place", "Chattanooga, TN", "--checkin", "2026-12-12", "--checkout",
            "2026-12-19", "--guests", "4", "--max-price", "2000", "--param", "superhost=true",
            "--pages", "2", "--detail", "1", "--render", "never"])
        assert res.exit_code == 0, res.output[:400]
        call = holder["eng"].calls[0]
        assert call["url"] == "" and call["site"] == "airbnb"
        assert call["query"] == {**QUERY, "max_price": 2000.0, "superhost": "true"}
        assert (call["max_pages"], call["detail"], call["render"]) == (2, 1, False)
        assert "airbnb: 3 rows of 533 reported, sorted by price" in res.stdout
        assert "max_price=2000: applied [page state price_max]" in res.stdout
        assert "1. Stay number 1 near the river | $610 for 7 nights" in res.stdout

    def test_url_target_and_json(self, cli):
        app, holder = cli
        res = CliRunner().invoke(app, ["deep", "https://www.airbnb.com/s/x/homes?adults=4", "--json"])
        assert res.exit_code == 0
        assert json.loads(res.stdout)["rows"][0]["id"] == "1"
        assert holder["eng"].calls[0]["url"] == "https://www.airbnb.com/s/x/homes?adults=4"
        assert holder["eng"].calls[0]["site"] == ""

    def test_no_builder_exits_1_with_the_hint(self, cli):
        app, _holder = cli
        res = CliRunner().invoke(app, ["deep", "vrbo", "--place", "X"])
        assert res.exit_code == 1 and "no builder for vrbo" in res.stdout and "form_inspect" in res.stdout

    def test_url_only_prints_the_url(self, cli):
        app, holder = cli
        res = CliRunner().invoke(app, ["deep", "zillow", "--place", "Austin, TX", "--max-price", "500000",
                                       "--url-only"])
        assert res.exit_code == 0 and holder["eng"].calls == []
        assert res.stdout.strip().startswith("https://www.zillow.com/austin-tx/?searchQueryState=")

    def test_bad_options_are_usage_errors(self, cli):
        app, _holder = cli
        assert CliRunner().invoke(app, ["deep", "airbnb", "--render", "maybe"]).exit_code == 2
        assert CliRunner().invoke(app, ["deep", "airbnb", "--param", "novalue"]).exit_code == 2
        assert CliRunner().invoke(app, ["deep", "airbnb", "--place", "X", "--checkin", "soon",
                                        "--url-only"]).exit_code == 2
