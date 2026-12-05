"""Recorded flows as callers reach them: Settings, Engine, CLI, MCP, HTTP.

Offline. The rule these pin: the library and the command line always have
the flows; a network surface has them only when the operator turned them
on; and no surface prints or returns a secret value.
"""

from __future__ import annotations

import inspect
import json

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import searchio.mcp as mcp_mod
import searchio.server as server
from searchio import flows as F
from searchio import flows_cli
from searchio.config import Settings, set_settings
from searchio.engine import Engine
from tests._recorder_fakes import CODE, PASSWORD, login_flow, search_flow

RUN_OK = {"ok": True, "name": "shop-search", "steps_run": 3, "steps_total": 3,
          "matched": [None, "name=q", "name=q"], "url": "https://shop.test/results?q=bolt",
          "title": "Results", "text": "3 results for bolt", "elapsed_ms": 1200}
RUN_STOPPED = {"ok": False, "name": "shop-search", "steps_run": 1, "steps_total": 3, "failed_step": 2,
               "reason": "target_missing", "error": "step 2 (type \"Search\"): none of its 3 locators matches",
               "expected": "an element like Search (search)", "url": "https://shop.test/search", "title": "Search",
               "page": {"text": "Find a part", "fields": [{"ref": "f1", "label": "Find a part", "type": "search"}],
                        "buttons": ["Go"]}, "elapsed_ms": 900}


def seed(root) -> None:
    store = F.FlowStore(root)
    for raw in (search_flow(), login_flow()):
        flow, problems = F.normalize(raw)
        assert flow is not None, problems
        assert store.save(flow) == ""


class TestSettings:
    def test_the_network_surfaces_are_off_by_default(self, tmp_path):
        s = Settings(state_dir=tmp_path)
        assert s.flows_enabled is False and s.flows_dir == ""
        assert s.flows_step_wait_ms == 8000 and s.flows_pace == 1.0 and s.flows_record_timeout_s == 1800.0

    @pytest.mark.parametrize("kw", [{"flows_pace": -1}, {"flows_step_wait_ms": 0}, {"flows_record_timeout_s": 0}])
    def test_bad_values_fail_at_construction_naming_the_field(self, kw, tmp_path):
        with pytest.raises(ValidationError) as exc:
            Settings(state_dir=tmp_path, **kw)
        assert next(iter(kw)) in str(exc.value)


class TestEngine:
    async def test_flows_live_under_the_state_dir_and_the_calls_work_without_a_browser(self, tmp_path):
        seed(tmp_path / "flows")
        async with Engine(Settings(state_dir=tmp_path, sidecar_autostart=False, cache_enabled=False)) as eng:
            assert [f["name"] for f in eng.flow_list()["flows"]] == ["shop-login", "shop-search"]
            assert eng.flow_show("shop-search")["steps"][1]["value"] == "{{query}}"
            assert eng.flow_patch("shop-search", 2, locators=["name=q"])["steps"][1]["locators"] == ["name=q"]
            assert eng.flow_rename("shop-search", "parts")["ok"] is True
            assert eng.flow_delete("parts")["ok"] is True
            assert [f["name"] for f in eng.flow_list()["flows"]] == ["shop-login"]

    async def test_flows_dir_moves_the_folder(self, tmp_path):
        seed(tmp_path / "elsewhere")
        s = Settings(state_dir=tmp_path / "state", flows_dir=str(tmp_path / "elsewhere"), sidecar_autostart=False)
        async with Engine(s) as eng:
            assert len(eng.flow_list()["flows"]) == 2

    async def test_flow_run_keeps_the_call_the_login_module_makes(self, tmp_path):
        seed(tmp_path / "flows")
        sig = inspect.signature(Engine.flow_run)
        assert list(sig.parameters)[:3] == ["self", "name", "values"]
        for kw in ("warm", "visible", "extract"):
            assert sig.parameters[kw].kind is inspect.Parameter.KEYWORD_ONLY
        async with Engine(Settings(state_dir=tmp_path, sidecar_autostart=False, cache_enabled=False)) as eng:
            # No browser is needed to learn that a value is missing.
            res = await getattr(eng, "flow_run")("shop-login", values={"username": "bob@x.test"})
            assert res["reason"] == "missing_parameters" and res["missing"] == ["password", "totp"]
            assert (await eng.flow_run("nope"))["reason"] == "not_found"

    async def test_flow_record_passes_the_store_and_the_settings(self, tmp_path, monkeypatch):
        import searchio.recorder as rec_mod

        seen: dict = {}

        async def fake_record(store, name, url, **kw):
            seen.update(store=store, name=name, url=url, **kw)
            return {"ok": True, "name": name}

        monkeypatch.setattr(rec_mod, "record", fake_record)
        s = Settings(state_dir=tmp_path, sidecar_autostart=False, flows_record_timeout_s=42)
        async with Engine(s) as eng:
            res = await eng.flow_record("x", "https://shop.test/", keep_values=True, overwrite=True)
            assert res == {"ok": True, "name": "x"}
            assert seen["store"] is eng.flows.store and seen["settings"] is s
            assert seen["keep_values"] is True and seen["overwrite"] is True and seen["timeout_s"] == 42

    async def test_close_stops_the_visible_browser(self, tmp_path):
        eng = Engine(Settings(state_dir=tmp_path, sidecar_autostart=False, cache_enabled=False))

        class Window:
            closed = False

            async def close(self):
                self.closed = True

        w = Window()
        eng.flows._visible = w
        await eng.close()
        assert w.closed is True


class StubEngine:
    def __init__(self, settings) -> None:
        self.s = settings
        self.calls: list[tuple] = []
        self.run_result = dict(RUN_OK)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def flow_list(self):
        return {"ok": True, "flows": [{"name": "shop-search", "start_url": "https://shop.test/search",
                                       "steps": 3, "parameters": ["query"], "created": "2026-01-01T00:00:00Z"}],
                "dir": "x"}

    def flow_show(self, name):
        if name != "shop-search":
            return {"ok": False, "name": name, "error": f"no flow named {name!r}"}
        return {"ok": True, "name": name, "parameters": [{"name": "query", "required": False, "default": "widget"}],
                "steps": [{"n": 1, "action": "goto", "url": "https://shop.test/search"}]}

    def flow_patch(self, name, step, **kw):
        self.calls.append(("flow_patch", name, step, kw))
        return {"ok": True, "name": name, "steps": []}

    async def flow_run(self, name, values=None, **kw):
        self.calls.append(("flow_run", name, values, kw))
        if name == "nope":
            return {"ok": False, "name": name, "reason": "not_found", "error": "no flow named 'nope'",
                    "steps_run": 0, "steps_total": 0}
        return dict(self.run_result)

    async def close(self):
        pass


class TestMcp:
    async def test_the_flow_tool_is_absent_by_default(self, monkeypatch, tmp_path):
        monkeypatch.setattr(mcp_mod, "get_settings", lambda: Settings(state_dir=tmp_path))
        names = {t.name for t in await mcp_mod.build_server().list_tools()}
        assert "flow" not in names

    @pytest.fixture
    def srv(self, monkeypatch, tmp_path):
        s = Settings(state_dir=tmp_path, flows_enabled=True)
        monkeypatch.setattr(mcp_mod, "get_settings", lambda: s)
        eng = StubEngine(s)
        monkeypatch.setattr(mcp_mod, "_ENGINE", eng)
        return mcp_mod.build_server(), eng

    @staticmethod
    async def call(server_, args: dict) -> dict:
        out = await server_.call_tool("flow", args)
        blocks = out[0] if isinstance(out, tuple) else out
        return json.loads(blocks[0].text)

    async def test_one_tool_is_added_and_recording_is_not_a_tool(self, srv, monkeypatch, tmp_path):
        server_, _eng = srv
        monkeypatch.setattr(mcp_mod, "get_settings", lambda: Settings(state_dir=tmp_path))
        base = {t.name for t in await mcp_mod.build_server().list_tools()}
        tools = {t.name: t for t in await server_.list_tools()}
        assert set(tools) - base == {"flow"}
        assert not any("record" in n for n in tools)
        assert "password" in tools["flow"].description     # the tool says to leave secrets out

    async def test_list_show_run_and_patch_route(self, srv):
        server_, eng = srv
        assert (await self.call(server_, {"action": "list"}))["flows"][0]["name"] == "shop-search"
        assert (await self.call(server_, {"action": "show", "name": "shop-search"}))["ok"] is True
        res = await self.call(server_, {"action": "run", "name": "shop-search", "values": {"query": "bolt"},
                                        "warm": True})
        assert res["ok"] is True and res["text"] == "3 results for bolt"
        assert eng.calls[-1] == ("flow_run", "shop-search", {"query": "bolt"}, {"warm": True, "keep_tab": False})
        await self.call(server_, {"action": "patch", "name": "shop-search", "step": 2,
                                  "patch": {"locators": ["name=q"], "expect": {"url": "https://shop.test/r"}}})
        assert eng.calls[-1] == ("flow_patch", "shop-search", 2, {
            "locators": ["name=q"], "value": None, "expect": {"url": "https://shop.test/r"},
            "insert": None, "delete": False})

    async def test_a_stopped_run_is_a_result_the_model_can_repair_from(self, srv):
        server_, eng = srv
        eng.run_result = dict(RUN_STOPPED)
        res = await self.call(server_, {"action": "run", "name": "shop-search"})
        assert res["ok"] is False and res["failed_step"] == 2 and res["page"]["buttons"] == ["Go"]

    async def test_an_unknown_action_is_an_answer_not_a_crash(self, srv):
        server_, _eng = srv
        res = await self.call(server_, {"action": "record", "name": "x"})
        assert res["ok"] is False and "list, show, run or patch" in res["error"]


@pytest.fixture
async def api(monkeypatch, tmp_path):
    def build(*, flows: bool = True) -> StubEngine:
        eng = StubEngine(Settings(state_dir=tmp_path, sidecar_autostart=False, flows_enabled=flows))
        monkeypatch.setattr(server, "_engine", eng)
        return eng

    transport = httpx.ASGITransport(app=server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, build


class TestHttp:
    async def test_the_routes_are_403_until_the_operator_turns_them_on(self, api):
        c, build = api
        build(flows=False)
        for res in (await c.get("/flows"), await c.get("/flows/shop-search"),
                    await c.post("/flows/shop-search/run", json={"values": {}})):
            assert res.status_code == 403 and "SEARCHIO_FLOWS_ENABLED" in res.text

    async def test_list_and_show(self, api):
        c, build = api
        build()
        assert (await c.get("/flows")).json()["flows"][0]["name"] == "shop-search"
        assert (await c.get("/flows/shop-search")).json()["steps"][0]["action"] == "goto"
        assert (await c.get("/flows/nope")).status_code == 404

    async def test_run_passes_the_values_and_returns_the_result(self, api):
        c, build = api
        eng = build()
        res = await c.post("/flows/shop-search/run", json={"values": {"query": "bolt"}, "warm": True})
        assert res.status_code == 200 and res.json()["text"] == "3 results for bolt"
        assert eng.calls[-1] == ("flow_run", "shop-search", {"query": "bolt"},
                                 {"warm": True, "extract": True, "keep_tab": False})
        # A body is optional: every parameter may have a default.
        assert (await c.post("/flows/shop-search/run")).status_code == 200
        assert (await c.post("/flows/nope/run", json={})).status_code == 404

    async def test_a_stopped_run_is_a_200_with_ok_false(self, api):
        c, build = api
        build().run_result = dict(RUN_STOPPED)
        res = await c.post("/flows/shop-search/run", json={})
        assert res.status_code == 200 and res.json()["failed_step"] == 2

    async def test_there_is_no_route_that_records(self, api):
        paths = {r.path for r in server.app.routes}
        assert {"/flows", "/flows/{name}", "/flows/{name}/run"} <= paths
        assert not any("record" in p for p in paths)


class TestCli:
    @pytest.fixture
    def cli(self, monkeypatch, tmp_path):
        from searchio import cli as cli_mod
        import searchio.engine as engine_mod

        seed(tmp_path / "flows")
        holder: dict = {"result": dict(RUN_OK), "runs": [], "records": []}

        async def fake_run(self, name, values=None, **kw):
            holder["runs"].append((name, dict(values or {}), kw))
            return dict(holder["result"])

        async def fake_record(self, name, url, **kw):
            holder["records"].append((name, url, {k: v for k, v in kw.items() if k != "stop"}))
            return holder.get("record_result") or {
                "ok": True, "name": name, "path": str(tmp_path / "flows" / f"{name}.json"), "steps": 3,
                "parameters": [{"name": "query", "default": "widget"}, {"name": "password", "secret": True}],
                "ended": "closed", "events": 5}

        monkeypatch.setattr(engine_mod.Engine, "flow_run", fake_run)
        monkeypatch.setattr(engine_mod.Engine, "flow_record", fake_record)
        set_settings(Settings(state_dir=tmp_path, cache_enabled=False, sidecar_autostart=False))
        yield cli_mod.app, holder
        set_settings(None)

    def test_list_and_show(self, cli):
        app, _h = cli
        res = CliRunner().invoke(app, ["flow", "list", "--json"])
        assert res.exit_code == 0 and [f["name"] for f in json.loads(res.stdout)["flows"]] == ["shop-login", "shop-search"]
        assert "shop-search" in CliRunner().invoke(app, ["flow", "list"]).stdout
        res = CliRunner().invoke(app, ["flow", "show", "shop-search"])
        assert res.exit_code == 0 and "{{query}}" in res.stdout and "name=q" in res.stdout
        assert CliRunner().invoke(app, ["flow", "show", "nope"]).exit_code == 1

    def test_run_takes_set_pairs(self, cli):
        app, h = cli
        res = CliRunner().invoke(app, ["flow", "run", "shop-search", "--set", "query=steel bolt", "--warm", "--json"])
        assert res.exit_code == 0 and json.loads(res.stdout)["ok"] is True
        assert h["runs"] == [("shop-search", {"query": "steel bolt"}, {"warm": True, "visible": False, "extract": True})]
        assert CliRunner().invoke(app, ["flow", "run", "shop-search", "--set", "novalue"]).exit_code == 2

    def test_a_stopped_run_is_exit_1_and_says_what_the_page_shows(self, cli):
        app, h = cli
        h["result"] = dict(RUN_STOPPED)
        res = CliRunner().invoke(app, ["flow", "run", "shop-search"])
        assert res.exit_code == 1
        assert "none of its 3 locators" in res.stdout and "Find a part" in res.stdout and "Go" in res.stdout

    def test_a_secret_comes_from_a_named_variable_and_is_never_printed(self, cli, monkeypatch):
        app, h = cli
        monkeypatch.setenv("SHOP_PW", PASSWORD)
        monkeypatch.setenv("SEARCHIO_FLOW_SECRET_TOTP", CODE)
        res = CliRunner().invoke(app, ["flow", "run", "shop-login", "--set", "username=bob@x.test",
                                       "--secret", "password=SHOP_PW"])
        assert res.exit_code == 0
        assert h["runs"][0][1] == {"username": "bob@x.test", "password": PASSWORD, "totp": CODE}
        assert PASSWORD not in res.output and CODE not in res.output

    def test_a_secret_put_on_the_command_line_by_mistake_is_not_echoed(self, cli):
        app, h = cli
        res = CliRunner().invoke(app, ["flow", "run", "shop-login", "--secret", f"password={PASSWORD}"])
        assert res.exit_code == 2 and PASSWORD not in res.output and h["runs"] == []

    def test_without_a_terminal_a_missing_secret_is_left_to_the_run_to_report(self, cli):
        app, h = cli
        res = CliRunner().invoke(app, ["flow", "run", "shop-login", "--set", "username=bob@x.test"])
        assert res.exit_code == 0 and h["runs"][0][1] == {"username": "bob@x.test"}

    def test_delete_and_rename(self, cli):
        app, _h = cli
        assert CliRunner().invoke(app, ["flow", "rename", "shop-search", "parts"]).exit_code == 0
        assert CliRunner().invoke(app, ["flow", "delete", "parts"]).exit_code == 0
        assert CliRunner().invoke(app, ["flow", "delete", "parts"]).exit_code == 1
        res = CliRunner().invoke(app, ["flow", "list", "--json"])
        assert [f["name"] for f in json.loads(res.stdout)["flows"]] == ["shop-login"]

    def test_record_runs_the_recorder_and_says_what_was_saved(self, cli):
        app, h = cli
        res = CliRunner().invoke(app, ["record", "shop-search", "https://shop.test/search", "--keep-values",
                                       "--overwrite", "--description", "Search the shop"])
        assert res.exit_code == 0, res.output
        assert h["records"] == [("shop-search", "https://shop.test/search",
                                 {"keep_values": True, "overwrite": True, "description": "Search the shop"})]
        assert "saved" in res.stdout and "query" in res.stdout and "secret" in res.stdout

    def test_record_failure_is_exit_1_with_the_reason(self, cli):
        app, h = cli
        h["record_result"] = {"ok": False, "name": "x", "reason": "no_display",
                              "error": "recording needs a display and this machine has none"}
        res = CliRunner().invoke(app, ["record", "x", "https://shop.test/"])
        assert res.exit_code == 1 and "needs a display" in res.output

    def test_the_secret_variable_name_follows_the_parameter(self):
        assert flows_cli._env_name("one-time code") == "SEARCHIO_FLOW_SECRET_ONE_TIME_CODE"
        assert flows_cli._env_name("password") == F.secret_env("password")
