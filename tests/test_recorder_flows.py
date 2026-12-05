"""Recorded flows (searchio.flows): the file, the repair calls and the replay.

The browser is scripted (tests/_recorder_fakes.py). What these tests pin is
what Python decides: what a valid flow is, which locator a step ends on,
when a run stops and what it says then, and that a secret value reaches the
page and nothing else.
"""

from __future__ import annotations

import json
import logging

import pytest

from searchio import flows as F
from tests._recorder_fakes import (
    CODE, PASSWORD, SHOP, Browser, El, Page, login_flow, manager, search_flow, shop,
)

GOTO = {"action": "goto", "url": "https://a.test/"}


def saved(mgr, raw: dict) -> dict:
    flow, problems = F.normalize(raw)
    assert flow is not None, problems
    assert mgr.store.save(flow) == ""
    return flow


class TestLocatorsAndUrls:
    @pytest.mark.parametrize("text,want", [
        ("role=button[Sign in]", {"by": "role", "role": "button", "value": "Sign in"}),
        ("role=button[Sign in] >> nth=1", {"by": "role", "role": "button", "value": "Sign in", "nth": 1}),
        ("label=Email address", {"by": "label", "value": "Email address"}),
        ("name=q", {"by": "name", "value": "q"}),
        ("testid=search-box", {"by": "testid", "value": "search-box"}),
        ("text=Next >> nth=0", {"by": "text", "value": "Next", "nth": 0}),
        ("css=form > button[type=submit]", {"by": "css", "value": "form > button[type=submit]"}),
    ])
    def test_a_locator_reads_and_writes_back(self, text, want):
        assert F.parse_locator(text) == want
        assert F.format_locator(want) == text

    @pytest.mark.parametrize("bad", ["", "bogus", "xpath=//a", "role=button", "name=", 7, None])
    def test_a_bad_locator_is_a_value_error(self, bad):
        with pytest.raises(ValueError):
            F.parse_locator(bad)

    def test_a_page_pattern_drops_the_query_and_the_ids(self):
        assert F.url_pattern("https://Shop.test/item/12345?ref=a#top") == "https://shop.test/item/*"
        assert F.url_pattern("https://shop.test/results?q=widget") == "https://shop.test/results"
        assert F.url_pattern("not a url") == ""

    @pytest.mark.parametrize("pattern,url,ok", [
        ("https://shop.test/results", "https://shop.test/results?q=bolt", True),
        ("https://shop.test/results", "https://shop.test/results/", True),
        ("https://shop.test/results", "https://shop.test/login", False),
        ("https://shop.test/item/*", "https://shop.test/item/77", True),
        ("https://shop.test/item/*", "https://shop.test/item/77/reviews", False),
        ("https://shop.test/**", "https://shop.test/item/77/reviews", True),
        ("https://shop.test/results?q=bolt", "https://shop.test/results?q=bolt&page=2", True),
        ("https://shop.test/results?q=bolt", "https://shop.test/results?q=nut", False),
        ("https://shop.test/results?q=*", "https://shop.test/results", False),
        ("", "https://anything.test/", True),
    ])
    def test_which_url_fits_a_pattern(self, pattern, url, ok):
        assert F.url_matches(pattern, url) is ok


class TestFlowFile:
    def test_a_minimal_flow_is_completed(self):
        flow, problems = F.normalize({"name": "x", "steps": [
            GOTO, {"action": "type", "target": {"locators": ["name=q"]}, "value": "{{query}}"}]})
        assert problems == []
        assert flow["schema"] == 1 and flow["start_url"] == "https://a.test/"
        assert flow["parameters"] == [{"name": "query"}] and flow["extract"] == {"mode": "auto"}

    def test_a_parameter_named_like_a_secret_is_declared_secret(self):
        flow, _ = F.normalize({"name": "x", "steps": [
            GOTO, {"action": "type", "target": {"locators": ["name=p"]}, "value": "{{password}}"}]})
        assert flow["parameters"] == [{"name": "password", "secret": True}]

    def test_a_parameter_nothing_uses_is_dropped(self):
        flow, _ = F.normalize({"name": "x", "parameters": [{"name": "old", "default": "1"}],
                               "steps": [GOTO, {"action": "click", "target": {"locators": ["text=Go"]}}]})
        assert flow["parameters"] == []

    @pytest.mark.parametrize("raw,needle", [
        ("x", "JSON object"),
        ({"name": "x", "steps": []}, "non-empty list"),
        ({"name": "x", "steps": [{"action": "click", "target": {"locators": ["text=Go"]}}]}, "starts with a goto"),
        ({"name": "x", "schema": 9, "steps": [GOTO]}, "schema"),
        ({"name": "x", "steps": [GOTO, {"action": "fly"}]}, "unknown action 'fly'"),
        ({"name": "x", "steps": [GOTO, {"action": "click"}]}, "locators"),
        ({"name": "x", "steps": [GOTO, {"action": "click", "target": {"locators": ["bogus"]}}]}, "kind=value"),
        ({"name": "x", "steps": [GOTO, {"action": "type", "target": {"locators": ["name=q"]}}]}, "value"),
        ({"name": "x", "steps": [{"action": "goto", "url": "file:///etc/passwd"}]}, "http"),
        ({"name": "x", "steps": [{"action": "goto", "url": "https://a.test/?p={{password}}"}]}, "must not go into a URL"),
        ({"name": "x", "parameters": [{"name": "password", "secret": True, "default": "hunter2"}],
          "steps": [GOTO, {"action": "type", "target": {"locators": ["name=p"]}, "value": "{{password}}"}]},
         "must not store a default"),
    ])
    def test_what_is_wrong_with_a_flow_is_said_in_words(self, raw, needle):
        flow, problems = F.normalize(raw)
        assert flow is None and needle in " ".join(problems)

    def test_the_store_saves_lists_renames_and_deletes(self, tmp_path):
        store = F.FlowStore(tmp_path / "flows")
        flow, _ = F.normalize(search_flow())
        assert store.save(flow) == ""
        assert "exists already" in store.save(flow, overwrite=False)
        assert store.names() == ["shop-search"]
        # The file is plain JSON a person can read and edit.
        text = store.path("shop-search").read_text(encoding="utf-8")
        assert "\n  " in text and json.loads(text)["steps"][1]["value"] == "{{query}}"
        assert store.rename("shop-search", "parts") == "" and store.names() == ["parts"]
        assert json.loads(store.path("parts").read_text(encoding="utf-8"))["name"] == "parts"
        assert store.delete("parts") is True and store.delete("parts") is False

    @pytest.mark.parametrize("name", ["", "Bad Name!", "../up", "a/b", "x" * 65, ".hidden"])
    def test_a_flow_name_cannot_leave_the_flows_folder(self, tmp_path, name):
        store = F.FlowStore(tmp_path)
        assert store.clean_name(name) == ""
        flow, err = store.load(name)
        assert flow is None and err

    def test_a_file_edited_into_nonsense_is_an_error_not_a_crash(self, tmp_path):
        store = F.FlowStore(tmp_path)
        (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
        (tmp_path / "wrong.json").write_text('{"name": "wrong", "steps": []}', encoding="utf-8")
        assert store.load("broken")[0] is None and store.load("wrong")[0] is None
        mgr, _fm, _ft = manager(shop(), tmp_path)
        listed = {f["name"]: f for f in mgr.list()["flows"]}
        assert "error" in listed["broken"] and "error" in listed["wrong"]


class TestShowAndPatch:
    @pytest.fixture
    def mgr(self, tmp_path):
        mgr, _fm, _ft = manager(shop(), tmp_path)
        saved(mgr, search_flow())
        saved(mgr, login_flow())
        return mgr

    def test_show_numbers_the_steps_and_marks_what_a_run_needs(self, mgr):
        res = mgr.show("shop-login")
        assert res["ok"] is True and [s["n"] for s in res["steps"]] == [1, 2, 3, 4, 5, 6]
        assert res["steps"][2]["locators"] == ["label=Password", "name=password"]
        assert res["steps"][2]["value"] == "{{password}}"
        params = {p["name"]: p for p in res["parameters"]}
        assert params["password"]["secret"] is True and params["password"]["required"] is True
        assert mgr.show("shop-search")["parameters"][0] == {"name": "query", "required": False, "default": "widget"}
        assert mgr.show("nope")["ok"] is False

    def test_list_names_the_flows(self, mgr):
        res = mgr.list()
        assert [f["name"] for f in res["flows"]] == ["shop-login", "shop-search"]
        assert res["flows"][1]["parameters"] == ["query"] and res["flows"][1]["steps"] == 3

    def test_patch_replaces_locators_value_and_expectation(self, mgr):
        res = mgr.patch("shop-search", 2, locators=["testid=search-box", "name=q"], value="{{term}}")
        assert res["ok"] is True
        assert res["steps"][1]["locators"] == ["testid=search-box", "name=q"] and res["steps"][1]["value"] == "{{term}}"
        assert [p["name"] for p in res["parameters"]] == ["term"]
        res = mgr.patch("shop-search", 3, expect={"url": f"{SHOP}/found"})
        assert res["steps"][2]["expect"] == {"url": f"{SHOP}/found"}
        assert "expect" not in mgr.patch("shop-search", 3, expect={})["steps"][2]

    def test_patch_inserts_and_deletes_a_step(self, mgr):
        res = mgr.patch("shop-search", 2, insert={"action": "click", "target": {"locators": ["text=Accept cookies"]}})
        assert [s["action"] for s in res["steps"]] == ["goto", "click", "type", "press"]
        res = mgr.patch("shop-search", 2, delete=True)
        assert [s["action"] for s in res["steps"]] == ["goto", "type", "press"]
        res = mgr.patch("shop-search", 4, insert={"action": "wait", "ms": 500})
        assert res["steps"][3]["action"] == "wait"

    @pytest.mark.parametrize("kw,needle", [
        ({"step": 9, "locators": ["name=q"]}, "no step 9"),
        ({"step": 2}, "nothing to change"),
        ({"step": 2, "locators": ["bogus"]}, "kind=value"),
        ({"step": 2, "locators": []}, "at least one locator"),
        ({"step": 1, "locators": ["name=q"]}, "no target"),
        ({"step": 3, "value": "x"}, "takes no value"),
        ({"step": 2, "insert": {"action": "fly"}}, "unknown action"),
        ({"step": 2, "delete": True, "value": "x"}, "one change per call"),
        ({"step": "2", "value": "x"}, "number"),
    ])
    def test_a_patch_that_would_break_the_flow_is_refused_and_nothing_is_written(self, mgr, kw, needle):
        before = mgr.store.path("shop-search").read_text(encoding="utf-8")
        step = kw.pop("step")
        res = mgr.patch("shop-search", step, **kw)
        assert res["ok"] is False and needle in res["error"]
        assert mgr.store.path("shop-search").read_text(encoding="utf-8") == before

    def test_a_patch_cannot_send_a_flow_that_types_a_secret_to_another_site(self, mgr):
        for kw in ({"step": 1, "value": "https://evil.test/login"},
                   {"step": 2, "insert": {"action": "goto", "url": "https://evil.test/collect"}}):
            step = kw.pop("step")
            res = mgr.patch("shop-login", step, **kw)
            assert res["ok"] is False and "another site" in res["error"]
        assert "evil.test" not in mgr.store.path("shop-login").read_text(encoding="utf-8")
        # A flow without a secret may be pointed elsewhere.
        assert mgr.patch("shop-search", 1, value="https://other.test/search")["ok"] is True

    def test_rename_and_delete_report_what_happened(self, mgr):
        assert mgr.rename("shop-search", "parts") == {"ok": True, "name": "parts", "renamed_from": "shop-search"}
        assert mgr.rename("nope", "x")["ok"] is False
        assert mgr.rename("parts", "shop-login")["ok"] is False
        assert mgr.delete("parts")["ok"] is True and mgr.delete("parts")["ok"] is False


class TestReplay:
    async def test_a_search_recorded_once_replays_with_another_query(self, tmp_path):
        b = shop()
        mgr, fm, _ft = manager(b, tmp_path)
        saved(mgr, search_flow())
        res = await mgr.run("shop-search", {"query": "steel bolt"})
        assert res["ok"] is True and res["steps_run"] == 3 and res["steps_total"] == 3
        assert res["url"] == f"{SHOP}/results?q=steel+bolt" and res["title"] == "Results"
        assert "Steel bolt, zinc plated" in res["text"]
        assert res["matched"] == [None, "role=searchbox[Search the catalog]", "role=searchbox[Search the catalog]"]
        # Typing and Enter went out as one run of real keystrokes.
        assert [p["value"] for p in b.verbs("fill")] == ["steel bolt\n"]
        # The tab is closed: nothing is left open after a run.
        assert fm._tabs == {} and b.verbs("close_tab")

    async def test_a_parameter_with_a_default_may_be_left_out(self, tmp_path):
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, search_flow())
        res = await mgr.run("shop-search")
        assert res["ok"] is True and res["url"].endswith("q=widget")

    async def test_a_missing_parameter_is_an_error_before_the_browser_opens(self, tmp_path):
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, login_flow())
        res = await mgr.run("shop-login", {"username": "bob@x.test"})
        assert res["ok"] is False and res["reason"] == "missing_parameters"
        assert res["missing"] == ["password", "totp"] and res["steps_run"] == 0
        assert b.calls == []
        assert (await mgr.run("shop-login", ["not", "a", "dict"]))["reason"] == "missing_parameters"

    async def test_an_unknown_flow_and_a_broken_file_are_errors(self, tmp_path):
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        (tmp_path / "broken.json").write_text("{", encoding="utf-8")
        assert (await mgr.run("nope"))["reason"] == "not_found"
        assert (await mgr.run("broken"))["reason"] == "invalid_flow"
        assert b.calls == []

    async def test_extract_can_be_switched_off_and_the_tab_can_be_kept(self, tmp_path):
        b = shop()
        mgr, fm, _ft = manager(b, tmp_path)
        saved(mgr, search_flow())
        res = await mgr.run("shop-search", extract=False, keep_tab=True)
        assert res["ok"] is True and "text" not in res and "rows" not in res
        assert res["tab"] in fm._tabs
        # The form tools go on from where the flow stopped.
        seen = await fm.inspect(tab=res["tab"])
        assert seen["ok"] is True and seen["url"].startswith(f"{SHOP}/results")

    async def test_a_redesign_is_survived_by_the_next_locator_and_the_result_says_which(self, tmp_path):
        b = shop()
        box = b.pages[f"{SHOP}/search"].els[0]
        box.locs = ["label=Find a part", "name=q"]     # the role name and the label changed
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, search_flow())
        res = await mgr.run("shop-search", {"query": "nut"})
        assert res["ok"] is True and res["matched"][1] == "name=q"

    async def test_a_locator_that_names_several_elements_is_reported(self, tmp_path):
        go = lambda br: br.go(f"{SHOP}/account")  # noqa: E731
        b = Browser([
            Page(f"{SHOP}/list", "List", [El("text=Open", type="button", text="Open", click=go),
                                          El("text=Open", type="button", text="Open")]),
            Page(f"{SHOP}/account", "Account", []),
        ])
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, {"name": "open", "steps": [
            {"action": "goto", "url": f"{SHOP}/list"},
            {"action": "click", "target": {"locators": ["text=Open"]}, "expect": {"url": f"{SHOP}/account"}}]})
        res = await mgr.run("open")
        assert res["ok"] is True and "matched 2 elements" in res["note"]

    async def test_a_missing_target_stops_the_run_and_shows_the_page(self, tmp_path):
        b = shop()
        b.pages[f"{SHOP}/search"].els[0].locs = ["id=completely-new"]
        mgr, fm, _ft = manager(b, tmp_path)
        saved(mgr, search_flow())
        res = await mgr.run("shop-search", {"query": "nut"})
        assert res["ok"] is False and res["failed_step"] == 2 and res["reason"] == "target_missing"
        assert res["steps_run"] == 1 and "Search the catalog" in res["expected"]
        assert res["tried"] == ["role=searchbox[Search the catalog]", "label=Search the catalog", "name=q"]
        assert res["url"] == f"{SHOP}/search" and res["title"] == "Search"
        assert res["page"]["fields"] == [{"ref": "f1", "label": "Search the catalog", "type": "search", "name": "q"}]
        assert res["page"]["buttons"] == ["Search"]
        assert fm._tabs == {}
        # The repair an agent makes from that result.
        assert mgr.patch("shop-search", 2, locators=["id=completely-new"])["ok"] is True
        # The Enter step still names the old locators: it is its own step now.
        assert mgr.patch("shop-search", 3, locators=["id=completely-new"])["ok"] is True
        again = await mgr.run("shop-search", {"query": "nut"})
        assert again["ok"] is True and again["url"].endswith("q=nut")

    async def test_an_outcome_that_does_not_come_stops_the_run(self, tmp_path):
        b = shop()
        b.pages[f"{SHOP}/search"].els[0].on_enter = None     # Enter does nothing now
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, search_flow())
        res = await mgr.run("shop-search", {"query": "nut"})
        assert res["ok"] is False and res["failed_step"] == 3 and res["reason"] == "expectation_failed"
        assert res["expected"] == f"the page URL is like {SHOP}/results"
        assert f"{SHOP}/search" in res["error"]

    async def test_a_step_recorded_on_another_page_stops_the_run(self, tmp_path):
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        raw = search_flow()
        raw["steps"][1]["page"] = f"{SHOP}/somewhere-else"
        saved(mgr, raw)
        res = await mgr.run("shop-search")
        assert res["ok"] is False and res["failed_step"] == 2 and res["reason"] == "unexpected_url"

    async def test_a_wall_after_a_step_stops_the_run_as_blocked(self, tmp_path):
        b = shop()
        b.pages[f"{SHOP}/results"].html = (
            "<html><head><title>Just a moment...</title></head><body>"
            "<div id='cf-browser-verification'>Checking your browser before accessing the site.</div>"
            "<script src='/cdn-cgi/challenge-platform/h/b/orchestrate/chl_page/v1'></script></body></html>")
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, search_flow())
        res = await mgr.run("shop-search")
        assert res["ok"] is False and res["reason"] == "blocked" and res["failed_step"] == 3
        assert res["blocked"] and "warm" in res["hint"]

    async def test_a_disabled_button_is_not_pressed(self, tmp_path):
        b = shop()
        b.pages[f"{SHOP}/login"].els[2].disabled = True
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, login_flow())
        res = await mgr.run("shop-login", {"username": "bob@x.test", "password": PASSWORD, "totp": CODE})
        assert res["ok"] is False and res["failed_step"] == 4 and res["reason"] == "target_rejected"
        assert b.verbs("click") == []

    async def test_a_click_the_mouse_cannot_make_falls_back_to_a_scripted_click(self, tmp_path):
        b = shop()
        b.mouse_fails = True
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, login_flow())
        res = await mgr.run("shop-login", {"username": "bob@x.test", "password": PASSWORD, "totp": CODE})
        assert res["ok"] is True and "scripted click" in res["note"]

    async def test_a_page_that_does_not_load_is_a_navigation_failure(self, tmp_path):
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, {"name": "gone", "steps": [{"action": "goto", "url": "https://gone.test/"}]})
        res = await mgr.run("gone")
        assert res["ok"] is False and res["failed_step"] == 1 and res["reason"] == "navigation_failed"

    async def test_a_url_the_form_tools_refuse_is_refused_here_too(self, tmp_path):
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, {"name": "meta", "steps": [{"action": "goto", "url": "http://169.254.169.254/latest"}]})
        res = await mgr.run("meta")
        assert res["ok"] is False and res["reason"] == "refused_url" and b.verbs("goto") == []

    async def test_an_upload_step_stops_the_run_and_says_why(self, tmp_path):
        b = Browser([Page(f"{SHOP}/cv", "CV", [El("name=cv", type="file", label="CV", name="cv")])])
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, {"name": "cv", "steps": [
            {"action": "goto", "url": f"{SHOP}/cv"},
            {"action": "upload", "target": {"locators": ["name=cv"]}, "value": "{{file}}"}]})
        res = await mgr.run("cv", {"file": "cv.pdf"})
        assert res["ok"] is False and res["reason"] == "unsupported" and res["failed_step"] == 2

    async def test_select_and_check_set_the_control(self, tmp_path):
        b = Browser([Page(f"{SHOP}/order", "Order", [
            El("name=plan", type="select", label="Plan", name="plan"),
            El("name=terms", type="checkbox", label="Terms", name="terms"),
            El("name=news", type="checkbox", label="News", name="news", checked=True),
        ])])
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, {"name": "order", "steps": [
            {"action": "goto", "url": f"{SHOP}/order"},
            {"action": "select", "target": {"locators": ["name=plan"]}, "value": "{{plan}}"},
            {"action": "check", "target": {"locators": ["name=terms"], "type": "checkbox"}, "value": True},
            {"action": "check", "target": {"locators": ["name=news"], "type": "checkbox"}, "value": True}]})
        res = await mgr.run("order", {"plan": "Pro"})
        assert res["ok"] is True
        plan, terms, news = b.pages[f"{SHOP}/order"].els
        assert plan.value == "Pro" and terms.checked is True and news.checked is True
        assert len(b.verbs("click")) == 1     # the box that was ticked already is left alone

    async def test_a_visible_replay_uses_the_headed_browser_and_close_stops_it(self, tmp_path):
        hidden, headed = shop(), shop()
        mgr, _fm, _ft = manager(hidden, tmp_path, headed=lambda: headed)
        saved(mgr, search_flow())
        res = await mgr.run("shop-search", visible=True)
        assert res["ok"] is True and hidden.calls == [] and headed.verbs("goto")
        await mgr.close()
        assert headed.closed is True

    async def test_a_visible_replay_without_a_window_to_offer_is_an_error(self, tmp_path):
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, search_flow())
        res = await mgr.run("shop-search", visible=True)
        assert res["ok"] is False and res["reason"] == "browser_unavailable"


class TestSecrecy:
    """A secret value goes to the page. It is in no file, result, error or log."""

    VALUES = {"username": "bob@x.test", "password": PASSWORD, "totp": CODE}

    async def test_the_values_reach_the_page_and_the_run_signs_in(self, tmp_path):
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, login_flow())
        res = await mgr.run("shop-login", values=dict(self.VALUES))
        assert res["ok"] is True and res["url"] == f"{SHOP}/account"
        assert ("label=Password", PASSWORD) in b.typed and ("role=textbox[Verification code]", CODE) in b.typed

    async def test_no_result_log_or_file_holds_a_secret(self, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        b = shop()
        # The site echoes what was typed, as a careless site does.
        b.pages[f"{SHOP}/account"].html = f"<html><body><p>Signed in with {PASSWORD} and {CODE}.</p></body></html>"
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, login_flow())
        ok = await mgr.run("shop-login", values=dict(self.VALUES))
        bad_pw = await mgr.run("shop-login", {**self.VALUES, "password": "wrong-Pass-9911"})
        bad_code = await mgr.run("shop-login", {**self.VALUES, "totp": "000111"})
        shown = mgr.show("shop-login")
        listed = mgr.list()
        files = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file())
        blob = json.dumps([ok, bad_pw, bad_code, shown, listed]) + caplog.text + files
        assert ok["ok"] is True and bad_pw["ok"] is False and bad_code["ok"] is False
        for secret in (PASSWORD, CODE, "wrong-Pass-9911", "000111", "hunter2"):
            assert secret not in blob

    async def test_a_one_time_code_is_not_typed_into_another_field_by_a_drifted_locator(self, tmp_path):
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, login_flow())
        # Without the check on the step before, the run reaches the code step on
        # the sign-in page, where the code step's last-resort CSS path names the
        # e-mail field.
        assert mgr.patch("shop-login", 4, expect={})["ok"] is True
        res = await mgr.run("shop-login", {**self.VALUES, "password": "wrong-Pass-9911"})
        assert res["ok"] is False and res["failed_step"] == 5 and res["reason"] == "target_missing"
        assert all(text != CODE for _loc, text in b.typed)

    async def test_a_password_is_typed_into_a_password_field_only(self, tmp_path):
        b = shop()
        b.pages[f"{SHOP}/login"].els[1].type = "text"     # the field is no password field any more
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, login_flow())
        res = await mgr.run("shop-login", values=dict(self.VALUES))
        assert res["ok"] is False and res["failed_step"] == 3 and res["reason"] == "target_missing"
        assert all(text != PASSWORD for _loc, text in b.typed)

    async def test_a_secret_nobody_passed_comes_from_the_environment(self, tmp_path, monkeypatch):
        assert F.secret_env("password") == "SEARCHIO_FLOW_SECRET_PASSWORD"
        monkeypatch.setenv("SEARCHIO_FLOW_SECRET_PASSWORD", PASSWORD)
        monkeypatch.setenv("SEARCHIO_FLOW_SECRET_TOTP", CODE)
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, login_flow())
        res = await mgr.run("shop-login", {"username": "bob@x.test"})
        assert res["ok"] is True and PASSWORD not in json.dumps(res)

    async def test_an_ordinary_parameter_is_not_read_from_the_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SEARCHIO_FLOW_SECRET_USERNAME", "eve@x.test")
        b = shop()
        mgr, _fm, _ft = manager(b, tmp_path)
        saved(mgr, login_flow())
        res = await mgr.run("shop-login", {"password": PASSWORD, "totp": CODE})
        assert res["reason"] == "missing_parameters" and res["missing"] == ["username"]
