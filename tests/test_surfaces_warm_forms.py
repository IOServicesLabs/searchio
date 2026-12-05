"""The warm pool and form tools as callers reach them: Settings, the MCP
tools, the HTTP routes and the CLI. Offline: every engine here is a stub.

The rule these pin: the pool reports and warms from every surface, but the
form tools reach a NETWORK surface only when the operator turned them on.
"""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import searchio.mcp as mcp_mod
import searchio.server as server
from searchio.config import Settings, set_settings
from searchio.errors import ConfigError

POOL_OFF = {"enabled": False, "available": False, "reason": "off", "target": 0,
            "counts": {}, "sessions": []}
POOL_ON = {"enabled": True, "available": True, "reason": "", "target": 2, "dir": "x",
           "counts": {"ready": 1, "warming": 1},
           "max": 4, "leases": 3, "passes": 2, "blocks": 1, "misses": 0,
           "sessions": [{"id": "ws-aaaa1111", "state": "ready", "age_h": 30.0,
                         "warmed_h": 0.5, "warm_count": 1, "uses": 3, "passes": 2, "blocks": 0,
                         "cookies": 140, "cookie_domains": 41, "sites_ok": 7,
                         "viewport": "1440x900", "proxy": False, "hot": True,
                         "walled_hosts": 1, "note": "warmed (quick): 7 sites"}]}
REPORT = {"ok": True, "session_id": "ws-bbbb2222", "visited": ["a", "b"], "walled": [],
          "cookies": 90, "cookie_domains": 31, "elapsed_s": 61.0}


class StubEngine:
    """The Engine surface the pool and form callers use."""

    def __init__(self, settings=None, *, pool=None):
        self.s = settings or Settings(sidecar_autostart=False)
        self.pool = dict(POOL_ON if pool is None else pool)
        self.calls: list[tuple] = []
        self.fill_result: dict = {"ok": True, "tab": "form-1", "filled": [{"ref": "f1", "label": "Email"}],
                                  "skipped": [], "errors": [], "missing_required": [],
                                  "submitted": False}
        from types import SimpleNamespace

        self.ladder = SimpleNamespace(
            warmpool=object() if self.pool.get("enabled") else None,
            profiles=SimpleNamespace(all=lambda: []))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def pool_status(self):
        return dict(self.pool)

    async def pool_warm(self, count=1, *, mode="", session_id="", parallel=2, grow=False):
        if not self.pool.get("enabled"):
            raise ConfigError("the warm pool is off")
        self.calls.append(("pool_warm", count, mode, session_id))
        self.grow = grow
        return [dict(REPORT) for _ in range(1 if session_id else count)]

    async def pool_retire(self, session_id):
        self.calls.append(("pool_retire", session_id))
        return session_id == "ws-aaaa1111"

    async def start_pool(self):
        self.calls.append(("start_pool",))

    async def form_inspect(self, url="", *, tab="", warm=False, form=None):
        self.calls.append(("form_inspect", url, tab, warm, form))
        return {"ok": True, "tab": "form-1", "url": url, "title": "Sign up",
                "forms": [{"form": 0, "id": "signup", "action": url, "method": "post",
                           "fields": [{"ref": "f1", "label": "Email", "type": "email",
                                       "required": True}],
                           "submits": [{"ref": "s1", "text": "Create account"}]}]}

    async def form_fill(self, fields, **kw):
        self.calls.append(("form_fill", fields, kw))
        return dict(self.fill_result)

    async def form_fill_many(self, url, records, **kw):
        self.calls.append(("form_fill_many", url, records, kw))
        return {"ok": True, "total": len(records), "submitted": len(records), "failed": 0,
                "rows": [{"index": i, "ok": True, "submitted": True, "url": url, "errors": []}
                         for i, _ in enumerate(records)], "elapsed_s": 1.2}

    async def form_close(self, tab):
        self.calls.append(("form_close", tab))
        return {"ok": True, "tab": tab}

    def stats(self):
        return {"ok": True}

    async def close(self):
        pass


class TestSettings:
    @pytest.mark.parametrize("kw", [
        {"warm_pool_size": -1}, {"warm_pool_max": -1}, {"warm_pool_hot": -1},
        {"warm_pool_tabs": 0}, {"warm_pool_max_uses": 0}, {"warm_pool_max_blocks": 0},
        {"warm_pool_interval_s": 0}, {"warm_pool_refresh_h": 0}, {"warm_pool_max_age_d": -1},
        {"warm_pool_cooldown_s": -1}, {"warm_pool_wait_s": -1}, {"warm_pool_first_ttl_s": -1},
        {"warm_pool_mode": "slow"}, {"warm_pool_rescue": "always"}, {"forms_mode": "turbo"},
    ])
    def test_bad_values_fail_at_construction_naming_the_field(self, kw, tmp_path):
        field = next(iter(kw))
        with pytest.raises(ValidationError) as exc:
            Settings(state_dir=tmp_path, **kw)
        assert field in str(exc.value), str(exc.value)[:200]

    def test_both_features_are_off_by_default(self, tmp_path):
        s = Settings(state_dir=tmp_path)
        assert s.warm_pool_size == 0 and s.forms_enabled is False
        assert s.warm_pool_rescue == "vendor" and s.forms_mode == "fast"

    def test_pool_proxies_never_echo(self, tmp_path):
        s = Settings(state_dir=tmp_path, warm_pool_proxies=["http://u:PWSECRET@exit-1:8080"])
        blob = repr(s) + str(s) + json.dumps(s.model_dump(), default=str)
        assert "SECRET" not in blob
        assert s.warm_pool_proxies[0].endswith("@exit-1:8080")


class TestMcp:
    @pytest.fixture
    def forms_on(self, monkeypatch, tmp_path):
        s = Settings(state_dir=tmp_path, sidecar_autostart=False, forms_enabled=True)
        monkeypatch.setattr(mcp_mod, "get_settings", lambda: s)
        return s

    async def test_form_tools_are_absent_by_default(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mcp_mod, "get_settings",
                            lambda: Settings(state_dir=tmp_path, sidecar_autostart=False))
        names = {t.name for t in await mcp_mod.build_server().list_tools()}
        assert "session_pool" in names
        assert not {n for n in names if n.startswith("form_")}

    async def test_form_tools_register_when_the_operator_opts_in(self, forms_on):
        tools = {t.name: t for t in await mcp_mod.build_server().list_tools()}
        assert {"form_inspect", "form_fill", "form_fill_many", "form_close"} <= set(tools)
        for name in ("form_inspect", "form_fill", "form_fill_many", "form_close"):
            assert tools[name].description.strip(), name
        # The fill contract a model reads: fields is the only required input.
        assert tools["form_fill"].inputSchema["required"] == ["fields"]

    async def test_form_fill_routes_its_arguments(self, forms_on, monkeypatch):
        eng = StubEngine(forms_on)
        monkeypatch.setattr(mcp_mod, "_ENGINE", eng)
        srv = mcp_mod.build_server()
        out = await srv.call_tool("form_fill", {
            "fields": {"Email": "a@b.co", "Subscribe": True}, "url": " https://qa.example/signup ",
            "submit": True, "expect": {"text_contains": ["Thanks"]}, "mode": "HUMAN"})
        payload = json.loads(out[0].text)
        assert payload["ok"] is True and payload["tab"] == "form-1"
        name, fields, kw = eng.calls[-1]
        assert name == "form_fill" and fields == {"Email": "a@b.co", "Subscribe": True}
        assert kw["url"] == "https://qa.example/signup" and kw["submit"] is True
        assert kw["mode"] == "human" and kw["expect"] == {"text_contains": ["Thanks"]}
        assert kw["form"] is None and kw["warm"] is False

    async def test_inspect_batch_and_close_route(self, forms_on, monkeypatch):
        eng = StubEngine(forms_on)
        monkeypatch.setattr(mcp_mod, "_ENGINE", eng)
        srv = mcp_mod.build_server()
        out = await srv.call_tool("form_inspect", {"url": "https://qa.example/signup", "warm": True})
        assert json.loads(out[0].text)["forms"][0]["fields"][0]["ref"] == "f1"
        assert eng.calls[-1] == ("form_inspect", "https://qa.example/signup", "", True, None)
        out = await srv.call_tool("form_fill_many", {
            "url": "https://qa.example/signup", "records": [{"Email": "a@b.co"}, {"Email": "c@d.co"}]})
        assert json.loads(out[0].text)["submitted"] == 2
        assert eng.calls[-1][3]["submit"] is True and eng.calls[-1][3]["stop_on_error"] is True
        await srv.call_tool("form_close", {"tab": "form-1"})
        assert eng.calls[-1] == ("form_close", "form-1")

    async def test_session_pool_reports_and_warms(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mcp_mod, "get_settings",
                            lambda: Settings(state_dir=tmp_path, sidecar_autostart=False))
        eng = StubEngine()
        monkeypatch.setattr(mcp_mod, "_ENGINE", eng)
        srv = mcp_mod.build_server()
        out = json.loads((await srv.call_tool("session_pool", {}))[0].text)
        assert out["counts"]["ready"] == 1 and "warmed" not in out and eng.calls == []
        out = json.loads((await srv.call_tool("session_pool", {"warm": 2, "mode": "Quick"}))[0].text)
        assert len(out["warmed"]) == 2 and eng.calls == [("pool_warm", 2, "quick", "")]

    async def test_session_pool_off_is_an_error_naming_the_setting(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mcp_mod, "get_settings",
                            lambda: Settings(state_dir=tmp_path, sidecar_autostart=False))
        monkeypatch.setattr(mcp_mod, "_ENGINE", StubEngine(pool=POOL_OFF))
        srv = mcp_mod.build_server()
        out = json.loads((await srv.call_tool("session_pool", {}))[0].text)
        assert out["enabled"] is False
        with pytest.raises(Exception) as exc:
            await srv.call_tool("session_pool", {"warm": 1})
        assert "warm pool is off" in str(exc.value)


@pytest.fixture
async def api(monkeypatch, tmp_path):
    made: dict = {}

    def build(*, forms: bool = False, pool: dict | None = None) -> StubEngine:
        s = Settings(state_dir=tmp_path, sidecar_autostart=False, forms_enabled=forms)
        eng = StubEngine(s, pool=pool)
        monkeypatch.setattr(server, "_engine", eng)
        made["eng"] = eng
        return eng

    transport = httpx.ASGITransport(app=server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, build


class TestHttp:
    async def test_form_routes_are_403_until_enabled(self, api):
        c, build = api
        eng = build(forms=False)
        for path, body in (("/form/inspect", {"url": "https://qa.example/"}),
                           ("/form/fill", {"fields": {"a": "b"}, "url": "https://qa.example/"}),
                           ("/form/batch", {"url": "https://qa.example/", "records": [{"a": "b"}]}),
                           ("/form/close", {"tab": "form-1"})):
            r = await c.post(path, json=body)
            assert r.status_code == 403, (path, r.text)
            assert "SEARCHIO_FORMS_ENABLED" in r.json()["detail"]
        assert eng.calls == [], "a disabled route must not reach the browser"

    async def test_fill_routes_its_body(self, api):
        c, build = api
        eng = build(forms=True)
        r = await c.post("/form/fill", json={
            "fields": {"Email": "a@b.co"}, "url": "https://qa.example/signup", "submit": True,
            "expect": {"no_errors": True}, "mode": "human", "wait_ms": 1500})
        assert r.status_code == 200, r.text
        assert r.json()["filled"][0]["ref"] == "f1"
        _, fields, kw = eng.calls[-1]
        assert fields == {"Email": "a@b.co"} and kw["submit"] is True and kw["mode"] == "human"
        assert kw["wait_ms"] == 1500 and kw["expect"] == {"no_errors": True}

    async def test_fill_takes_field_value_pairs(self, api):
        c, build = api
        eng = build(forms=True)
        r = await c.post("/form/fill", json={
            "fields": [{"field": "Email", "value": "a@b.co"}], "tab": "form-1"})
        assert r.status_code == 200, r.text
        assert eng.calls[-1][1] == [{"field": "Email", "value": "a@b.co"}]

    async def test_bad_bodies_are_422(self, api):
        c, build = api
        build(forms=True)
        assert (await c.post("/form/fill", json={"url": "https://qa.example/"})).status_code == 422
        assert (await c.post("/form/fill", json={"fields": {"a": "b"}, "mode": "warp"})).status_code == 422
        assert (await c.post("/form/batch", json={"url": "https://qa.example/", "records": []})).status_code == 422
        too_many = [{"a": str(i)} for i in range(51)]
        assert (await c.post("/form/batch", json={"url": "https://qa.example/",
                                                  "records": too_many})).status_code == 422

    async def test_inspect_batch_close(self, api):
        c, build = api
        eng = build(forms=True)
        r = await c.post("/form/inspect", json={"url": "https://qa.example/signup"})
        assert r.status_code == 200 and r.json()["forms"][0]["form"] == 0
        r = await c.post("/form/batch", json={"url": "https://qa.example/signup",
                                              "records": [{"Email": "a@b.co"}], "submit": False})
        assert r.status_code == 200 and r.json()["total"] == 1
        assert eng.calls[-1][3]["submit"] is False
        r = await c.post("/form/close", json={"tab": "form-1"})
        assert r.status_code == 200 and eng.calls[-1] == ("form_close", "form-1")

    async def test_pool_status_and_warm(self, api):
        c, build = api
        eng = build()
        r = await c.get("/pool")
        assert r.status_code == 200 and r.json()["counts"]["ready"] == 1
        r = await c.post("/pool/warm", params={"count": 2, "mode": "quick", "wait": "true"})
        assert r.status_code == 200, r.text
        assert len(r.json()["warmed"]) == 2 and eng.calls[-1] == ("pool_warm", 2, "quick", "")
        # The default answers at once and warms in the background.
        r = await c.post("/pool/warm", params={"count": 1})
        assert r.status_code == 200 and r.json()["scheduled"] == 1
        for job in list(server._pool_jobs):
            await job
        assert eng.calls[-1] == ("pool_warm", 1, "", "")

    async def test_pool_warm_with_the_pool_off_is_a_409(self, api):
        c, build = api
        build(pool=POOL_OFF)
        assert (await c.get("/pool")).json()["enabled"] is False
        r = await c.post("/pool/warm")
        assert r.status_code == 409 and "SEARCHIO_WARM_POOL_SIZE" in r.json()["detail"]
        assert (await c.post("/pool/warm", params={"count": 99})).status_code == 422


class TestCli:
    @pytest.fixture
    def cli(self, monkeypatch, tmp_path):
        from searchio import cli as cli_mod

        holder: dict = {}

        def make(settings):
            eng = StubEngine(settings, pool=holder.get("pool"))
            if "fill_result" in holder:
                eng.fill_result = holder["fill_result"]
            holder["eng"] = eng
            return eng

        monkeypatch.setattr(cli_mod, "Engine", make)
        set_settings(Settings(state_dir=tmp_path, cache_enabled=False, sidecar_autostart=False))
        yield cli_mod.app, holder
        set_settings(None)

    def test_warm_status_json_is_the_pool(self, cli):
        app, holder = cli
        res = CliRunner().invoke(app, ["warm", "--status", "--json"])
        assert res.exit_code == 0, res.output[:400]
        assert json.loads(res.stdout)["counts"]["ready"] == 1
        assert holder["eng"].calls == []

    def test_warm_status_table_names_each_session(self, cli):
        app, _ = cli
        res = CliRunner().invoke(app, ["warm", "--status"])
        assert res.exit_code == 0 and "ws-aaaa1111" in res.output and "ready" in res.output
        assert "browser running" in res.output

    def test_warm_count_warms_that_many(self, cli):
        app, holder = cli
        res = CliRunner().invoke(app, ["warm", "--count", "2", "--mode", "full", "--json"])
        assert res.exit_code == 0, res.output[:400]
        assert holder["eng"].calls == [("pool_warm", 2, "full", "")]
        assert holder["eng"].s.warm_pool_size == 2, "an explicit warm opts this run in"
        assert holder["eng"].grow is True, "an explicit count may lift the ceiling"
        assert len(json.loads(res.stdout)["warmed"]) == 2

    def test_warm_default_fills_to_the_target(self, cli):
        app, holder = cli
        res = CliRunner().invoke(app, ["warm"])
        assert res.exit_code == 0, res.output[:400]
        # target 2, one ready + one warming: nothing to add.
        assert holder["eng"].calls == []

    def test_warm_bad_mode_is_a_usage_error(self, cli):
        app, _ = cli
        assert CliRunner().invoke(app, ["warm", "--mode", "slow"]).exit_code == 2

    def test_retire(self, cli):
        app, holder = cli
        assert CliRunner().invoke(app, ["warm", "--retire", "ws-aaaa1111"]).exit_code == 0
        assert holder["eng"].calls == [("pool_retire", "ws-aaaa1111")]
        assert CliRunner().invoke(app, ["warm", "--retire", "ws-nope"]).exit_code == 1

    def test_form_fill_parses_set_pairs_and_checks(self, cli):
        app, holder = cli
        res = CliRunner().invoke(app, [
            "form", "fill", "https://qa.example/signup", "--set", "Email=a@b.co",
            "--set", "Note=x=y", "--submit", "--expect-text", "Thanks", "--no-errors", "--json"])
        assert res.exit_code == 0, res.output[:400]
        _, fields, kw = holder["eng"].calls[-1]
        assert fields == {"Email": "a@b.co", "Note": "x=y"}
        assert kw["submit"] is True and kw["url"] == "https://qa.example/signup"
        assert kw["expect"] == {"text_contains": ["Thanks"], "no_errors": True}
        assert json.loads(res.stdout)["ok"] is True

    def test_form_fill_exit_code_follows_the_checks(self, cli):
        app, holder = cli
        holder["fill_result"] = {"ok": True, "filled": [], "submitted": True,
                                 "result": {"url": "https://qa.example/err"}, "expect_ok": False}
        res = CliRunner().invoke(app, ["form", "fill", "https://qa.example/", "-s", "a=b"])
        assert res.exit_code == 1, "a failed QA check must fail the command"

    def test_form_fill_usage_errors(self, cli):
        app, _ = cli
        assert CliRunner().invoke(app, ["form", "fill", "https://qa.example/"]).exit_code == 2
        assert CliRunner().invoke(app, ["form", "fill", "https://qa.example/",
                                        "--set", "novalue"]).exit_code == 2

    def test_form_fill_reads_a_json_object_file(self, cli, tmp_path):
        app, holder = cli
        data = tmp_path / "fields.json"
        data.write_text(json.dumps({"Email": "a@b.co", "Subscribe": True}), encoding="utf-8")
        res = CliRunner().invoke(app, ["form", "fill", "https://qa.example/", "--data", str(data),
                                       "--set", "Email=z@z.co", "--json"])
        assert res.exit_code == 0, res.output[:400]
        assert holder["eng"].calls[-1][1] == {"Email": "z@z.co", "Subscribe": True}

    def test_form_batch_reads_csv_rows(self, cli, tmp_path):
        app, holder = cli
        rows = tmp_path / "rows.csv"
        rows.write_text("Email,Name\na@b.co,Ann\nc@d.co,Cy\n", encoding="utf-8")
        res = CliRunner().invoke(app, ["form", "batch", "https://qa.example/signup", str(rows),
                                       "--keep-going", "--json"])
        assert res.exit_code == 0, res.output[:400]
        _, url, records, kw = holder["eng"].calls[-1]
        assert records == [{"Email": "a@b.co", "Name": "Ann"}, {"Email": "c@d.co", "Name": "Cy"}]
        assert kw["submit"] is True and kw["stop_on_error"] is False
        assert json.loads(res.stdout)["submitted"] == 2

    def test_form_batch_rejects_a_file_that_is_not_rows(self, cli, tmp_path):
        app, _ = cli
        bad = tmp_path / "rows.json"
        bad.write_text('{"Email": "a@b.co"}', encoding="utf-8")
        assert CliRunner().invoke(app, ["form", "batch", "https://qa.example/", str(bad)]).exit_code == 2

    def test_form_inspect_lists_fields(self, cli):
        app, holder = cli
        res = CliRunner().invoke(app, ["form", "inspect", "https://qa.example/signup"])
        assert res.exit_code == 0, res.output[:400]
        assert "f1" in res.output and "Email" in res.output
        assert "s1" in res.output and "Create account" in res.output
