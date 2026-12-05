"""Interactive recording (searchio.recorder): events to steps, and the session.

The page script only proves out in a real browser (the live run). These
tests pin what is decided in Python: which events become which steps, what
becomes a parameter, that a secret never reaches the flow file or a result,
and how a recording starts and ends. The browser and its DevTools
connection are scripted.
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest

from searchio import recorder as R
from searchio.flows import FlowStore, normalize

U = "https://shop.test/search"
PASSWORD = "hunter2-Zebra!"
CODE = "492817"

SEARCH_EL = {"tag": "input", "type": "search", "role": "searchbox", "name": "Search the catalog",
             "nm": "q", "id": "q", "label": "Search the catalog", "search": True}
SEARCH_LOC = ["role=searchbox[Search the catalog]", "label=Search the catalog", "name=q", "id=q"]
USER_EL = {"tag": "input", "type": "email", "nm": "username", "label": "Email", "login": True}
PW_EL = {"tag": "input", "type": "password", "nm": "password", "label": "Password", "login": True,
         "sec": "password"}
OTP_EL = {"tag": "input", "type": "text", "nm": "code", "label": "Verification code", "ac": "one-time-code",
          "sec": "totp"}
BTN_EL = {"tag": "button", "role": "button", "name": "Sign in"}


def ev(t: str, k: int, ts: int, *, el=None, loc=None, url: str = U, doc: str = "1000", **kw) -> dict:
    out = {"s": ts, "ts": ts, "t": t, "k": k, "doc": doc, "url": url,
           "el": el if el is not None else SEARCH_EL, "loc": loc if loc is not None else SEARCH_LOC}
    out.update(kw)
    return out


def built(events: list[dict], *, pages: list[tuple] = (), **kw) -> dict:
    """Feed events (and page arrivals ``(url, doc, ts)`` in time order) and finish."""
    b = R.FlowBuilder("t", U, **kw)
    b.feed(U, "1000", [], 1000)
    stream = [("e", e["ts"], e) for e in events] + [("p", p[2], p) for p in pages]
    for kind, _ts, item in sorted(stream, key=lambda x: x[1]):
        if kind == "e":
            b.feed("", None, [item])
        else:
            b.feed(item[0], item[1], [], item[2])
    flow, problems = normalize(b.finish())
    assert flow is not None, problems
    return flow


def actions(flow: dict) -> list[str]:
    return [s["action"] for s in flow["steps"]]


class TestBuilder:
    def test_keystrokes_into_one_field_are_one_step_with_the_final_text(self):
        flow = built([ev("type", 1, 2000, v="w"), ev("type", 1, 2100, v="wi"), ev("type", 1, 2200, v="widget")])
        assert actions(flow) == ["goto", "type"]
        step = flow["steps"][1]
        assert step["value"] == "{{query}}"
        assert step["target"]["locators"] == SEARCH_LOC
        assert step["target"]["label"] == "Search the catalog" and step["target"]["type"] == "search"
        assert flow["parameters"] == [{"name": "query", "default": "widget",
                                       "description": "Typed into Search the catalog."}]

    def test_enter_that_loads_a_page_expects_that_page(self):
        flow = built(
            [ev("type", 1, 2000, v="widget"), ev("press", 1, 2500, key="Enter"),
             ev("submit", 9, 2510, el={"tag": "form"}, loc=["css=form"])],
            pages=[("https://shop.test/results?q=widget", "2600", 2600)])
        assert actions(flow) == ["goto", "type", "press"]
        assert flow["steps"][2]["key"] == "Enter"
        assert flow["steps"][2]["expect"] == {"url": "https://shop.test/results"}

    def test_a_password_and_a_code_become_placeholders_and_are_never_kept(self):
        login = "https://shop.test/login"
        flow = built([
            ev("type", 1, 2000, el=USER_EL, loc=["name=username"], url=login, v="ada@example.com"),
            # The page sends no value for a secret. A page script that leaked one changes nothing.
            ev("type", 2, 3000, el=PW_EL, loc=["name=password"], url=login, v=PASSWORD),
            ev("click", 3, 4000, el=BTN_EL, loc=["role=button[Sign in]"], url=login),
            ev("type", 4, 6000, el=OTP_EL, loc=["name=code"], url=login, doc="5000", v=CODE),
        ], pages=[(login, "5000", 5000)], keep_values=True)
        text = json.dumps(flow)
        assert PASSWORD not in text and CODE not in text and "hunter2" not in text
        assert [s.get("value") for s in flow["steps"] if s["action"] == "type"] == [
            "ada@example.com", "{{password}}", "{{totp}}"]
        secret = {p["name"]: p for p in flow["parameters"]}
        assert set(secret) == {"password", "totp"}
        assert all(p["secret"] is True and "default" not in p for p in secret.values())

    def test_a_field_the_page_did_not_mark_is_still_a_secret_by_its_name(self):
        el = {"tag": "input", "type": "text", "nm": "otp", "label": "Code"}
        flow = built([ev("type", 1, 2000, el=el, loc=["name=otp"], v=CODE)])
        assert CODE not in json.dumps(flow)
        assert flow["steps"][1]["value"] == "{{totp}}"

    def test_a_user_name_on_a_sign_in_form_is_a_parameter_without_a_default(self):
        flow = built([ev("type", 1, 2000, el=USER_EL, loc=["name=username"], v="ada@example.com")])
        assert "ada@example.com" not in json.dumps(flow)
        assert flow["steps"][1]["value"] == "{{username}}"
        assert flow["parameters"][0]["name"] == "username" and "default" not in flow["parameters"][0]

    def test_keep_values_keeps_ordinary_text_as_a_literal(self):
        flow = built([ev("type", 1, 2000, v="widget")], keep_values=True)
        assert flow["steps"][1]["value"] == "widget" and flow["parameters"] == []

    def test_typed_text_that_looks_like_a_placeholder_is_not_kept_as_one(self):
        flow = built([ev("type", 1, 2000, v="{{password}}")], keep_values=True)
        assert flow["steps"][1]["value"] == "{{query}}"
        assert flow["parameters"] == [{"name": "query", "default": "{{password}}",
                                       "description": "Typed into Search the catalog."}]

    def test_two_fields_get_two_parameter_names(self):
        a = {"tag": "input", "type": "text", "nm": "note", "id": "a", "label": "Note"}
        b = {"tag": "input", "type": "text", "nm": "note", "id": "b", "label": "Note"}
        flow = built([ev("type", 1, 2000, el=a, loc=["id=a"], v="one"), ev("type", 2, 3000, el=b, loc=["id=b"], v="two")])
        assert [p["name"] for p in flow["parameters"]] == ["note", "note_2"]

    def test_text_typed_and_deleted_again_is_no_step(self):
        flow = built([ev("type", 1, 2000, v="w"), ev("type", 1, 2100, v=""),
                      ev("click", 2, 3000, el=BTN_EL, loc=["role=button[Sign in]"])])
        assert actions(flow) == ["goto", "click"]

    def test_select_check_and_a_toggle_that_was_undone(self):
        sel = {"tag": "select", "type": "select", "nm": "plan", "label": "Plan"}
        box = {"tag": "input", "type": "checkbox", "nm": "terms", "label": "I accept"}
        flow = built([
            ev("select", 1, 2000, el=sel, loc=["name=plan"], v="Pro"),
            ev("check", 2, 3000, el=box, loc=["name=terms"], on=True),
            ev("check", 2, 3500, el=box, loc=["name=terms"], on=False),
        ])
        assert actions(flow) == ["goto", "select", "check"]
        assert flow["steps"][1]["value"] == "Pro" and flow["steps"][2]["value"] is False

    def test_a_double_click_is_one_click_and_a_submit_after_a_click_is_its_echo(self):
        flow = built([
            ev("click", 3, 2000, el=BTN_EL, loc=["role=button[Sign in]"]),
            ev("click", 3, 2100, el=BTN_EL, loc=["role=button[Sign in]"]),
            ev("submit", 9, 2110, el={"tag": "form"}, loc=["css=form"]),
        ])
        assert actions(flow) == ["goto", "click"]

    def test_an_element_that_appeared_after_a_click_is_what_the_click_expects(self):
        promo = {"tag": "input", "type": "text", "nm": "promo", "label": "Promo code"}
        flow = built([
            ev("click", 3, 2000, el={"tag": "button", "role": "button", "name": "Add promo"}, loc=["text=Add promo"]),
            ev("type", 4, 3000, el=promo, loc=["label=Promo code", "name=promo"], v="SAVE10", born=True),
        ])
        assert flow["steps"][1]["expect"] == {"appears": ["label=Promo code", "name=promo"]}

    def test_a_file_chooser_is_a_placeholder_step(self):
        el = {"tag": "input", "type": "file", "nm": "cv", "label": "CV"}
        flow = built([ev("upload", 1, 2000, el=el, loc=["name=cv"])])
        assert flow["steps"][1]["action"] == "upload" and "file" in flow["steps"][1]["note"]

    def test_a_page_the_person_went_to_by_hand_is_a_goto(self):
        flow = built([ev("type", 1, 2000, v="widget")],
                     pages=[("https://shop.test/other", "9000", 9000)])
        assert actions(flow) == ["goto", "type", "goto"]
        assert flow["steps"][2]["url"] == "https://shop.test/other"

    def test_a_redirect_right_after_a_click_moves_the_expected_page(self):
        flow = built([ev("click", 3, 2000, el=BTN_EL, loc=["role=button[Sign in]"])],
                     pages=[("https://shop.test/hop", "2100", 2100), ("https://shop.test/account", "2300", 2300)])
        assert actions(flow) == ["goto", "click"]
        assert flow["steps"][1]["expect"]["url"] == "https://shop.test/account"

    def test_a_scroll_that_grew_the_page_is_kept_and_a_plain_scroll_is_not(self):
        grew = built([ev("click", 3, 2000, el=BTN_EL, loc=["role=button[Sign in]"], sc=[2400, 1])])
        plain = built([ev("click", 3, 2000, el=BTN_EL, loc=["role=button[Sign in]"], sc=[2400, 0])])
        assert actions(grew) == ["goto", "scroll", "click"] and grew["steps"][1]["to"] == 2400
        assert actions(plain) == ["goto", "click"]

    def test_the_person_s_pause_is_a_timing_hint(self):
        flow = built([ev("type", 1, 2000, v="a"), ev("click", 3, 4000, el=BTN_EL, loc=["role=button[Sign in]"])])
        assert flow["steps"][2]["pause_ms"] == 2000

    def test_events_without_a_usable_locator_or_of_an_unknown_kind_are_skipped(self):
        b = R.FlowBuilder("t", U)
        b.feed(U, "1000", [], 1000)
        b.feed("", None, [ev("click", 1, 2000, loc=[]), ev("click", 1, 2100, loc=["nonsense"]),
                          ev("hover", 1, 2200), "junk"])
        assert b.steps == 0 and b.skipped == 3


class TestSecretRules:
    @pytest.mark.parametrize("el,kind", [
        ({"type": "password"}, "password"),
        ({"type": "text", "nm": "passwd"}, "password"),
        ({"type": "text", "ac": "current-password"}, "password"),
        ({"type": "text", "ac": "one-time-code"}, "totp"),
        ({"type": "tel", "label": "Verification code"}, "totp"),
        ({"type": "text", "nm": "mfa_code"}, "totp"),
        ({"type": "text", "ac": "cc-number"}, "secret"),
        ({"type": "text", "nm": "cvv"}, "secret"),
        ({"type": "text", "nm": "q"}, ""),
        ({"type": "email", "nm": "email"}, ""),
        ({"type": "text", "label": "Postal code"}, ""),
    ])
    def test_which_field_is_a_secret(self, el, kind):
        assert R.secret_kind(el) == kind

    def test_the_page_script_carries_the_rules_and_talks_through_the_binding_only(self):
        js = R.install_script()
        args = json.loads(js.split("const ARGS = ", 1)[1].split(";\n", 1)[0])
        assert args["binding"] == R.BINDING and args["secret_re"] and args["otp_re"]
        assert "isTrusted" in js
        # Nothing is parked where the page's own scripts could read it.
        for store in ("sessionStorage", "localStorage", "document.cookie"):
            assert store not in js


# -- the session ----------------------------------------------------------------

class FakeSidecar:
    def __init__(self, kind: str = "patchright") -> None:
        self.kind = kind
        self.calls: list[tuple[str, dict]] = []
        self.closed = False
        self._unavailable_reason = ""

    async def backend_kind(self) -> str:
        return self.kind

    async def call(self, verb: str, params: dict, *, timeout: float | None = None) -> dict:
        self.calls.append((verb, params))
        return {"ok": True}

    async def close(self) -> None:
        self.closed = True


class FakeCdp:
    def __init__(self, nav_error: str = "") -> None:
        self.events: asyncio.Queue = asyncio.Queue()
        self.closed = asyncio.Event()
        self.sent: list[tuple[str, dict]] = []
        self.nav_error = nav_error
        self.shut = False

    async def send(self, method: str, params: dict | None = None, timeout: float = 0) -> dict:
        self.sent.append((method, params or {}))
        if method == "Page.navigate" and self.nav_error:
            return {"id": 1, "result": {"errorText": self.nav_error}}
        return {"id": 1, "result": {}}

    async def close(self) -> None:
        self.shut = True

    def say(self, obj, name: str = R.BINDING) -> None:
        payload = obj if isinstance(obj, str) else json.dumps(obj)
        self.events.put_nowait({"method": "Runtime.bindingCalled", "params": {"name": name, "payload": payload}})


class Rig:
    """One recording with a scripted browser."""

    def __init__(self, tmp_path, **kw) -> None:
        self.store = FlowStore(tmp_path / "flows")
        self.sidecar = FakeSidecar(kw.pop("kind", "patchright"))
        self.cdp = FakeCdp(kw.pop("nav_error", ""))
        self.launched: list[tuple[str, int]] = []
        self.attached: list[tuple[int, str]] = []
        self.kw = kw

    def launcher(self, profile: str, port: int):
        self.launched.append((profile, port))
        return self.sidecar

    async def attach(self, port: int, token: str):
        self.attached.append((port, token))
        return self.cdp

    async def record(self, name: str = "shop-login", url: str = "https://shop.test/login", **kw) -> dict:
        args = {"launcher": self.launcher, "attach": self.attach, "poll_s": 0.01, "platform": "win32"}
        args.update(self.kw)
        args.update(kw)
        return await R.record(self.store, name, url, **args)


def login_events(cdp: FakeCdp) -> None:
    login = "https://shop.test/login"
    cdp.say({"t": "page", "url": login, "doc": 1000, "ts": 1000})
    cdp.say(ev("type", 1, 2000, el=USER_EL, loc=["name=username"], url=login, v="ada@example.com"))
    pw = ev("type", 2, 3000, el=PW_EL, loc=["name=password"], url=login)
    cdp.say(pw)
    cdp.say(ev("click", 3, 4000, el=BTN_EL, loc=["role=button[Sign in]"], url=login))
    cdp.say({"t": "page", "url": "https://shop.test/account", "doc": 4200, "ts": 4200})


class TestSession:
    async def test_a_recording_becomes_a_flow_file_without_the_secret(self, tmp_path):
        rig = Rig(tmp_path)

        async def actor(session):
            assert session.client is rig.sidecar and session.debug_port == rig.launched[0][1]
            login_events(rig.cdp)

        res = await rig.record(actor=actor)
        assert res["ok"] is True and res["steps"] == 4 and res["ended"] == "actor"
        assert [p["name"] for p in res["parameters"]] == ["username", "password"]
        text = (tmp_path / "flows" / "shop-login.json").read_text(encoding="utf-8")
        flow = json.loads(text)
        assert [s["action"] for s in flow["steps"]] == ["goto", "type", "type", "click"]
        assert flow["steps"][3]["expect"] == {"url": "https://shop.test/account"}
        assert "ada@example.com" not in text and "ada@example.com" not in json.dumps(res)
        # The browser is gone and so is its throwaway profile.
        assert rig.sidecar.closed and rig.cdp.shut
        assert not os.path.exists(rig.launched[0][0])

    async def test_the_page_script_goes_into_its_own_world_before_the_page_opens(self, tmp_path):
        rig = Rig(tmp_path)

        async def actor(_session):
            login_events(rig.cdp)

        await rig.record(actor=actor)
        methods = [m for m, _p in rig.cdp.sent]
        assert methods == ["Page.enable", "Runtime.enable", "Runtime.addBinding",
                           "Page.addScriptToEvaluateOnNewDocument", "Page.bringToFront", "Page.navigate"]
        sent = dict(rig.cdp.sent)
        assert sent["Runtime.addBinding"] == {"name": R.BINDING, "executionContextName": R.WORLD}
        assert sent["Page.addScriptToEvaluateOnNewDocument"]["worldName"] == R.WORLD
        assert sent["Page.navigate"] == {"url": "https://shop.test/login"}
        # The tab the sidecar opened is the tab the recorder attached to.
        token = rig.attached[0][1]
        assert any(v == "eval" and token in p["js"] for v, p in rig.sidecar.calls)

    async def test_closing_the_window_ends_the_recording(self, tmp_path):
        rig = Rig(tmp_path)
        login_events(rig.cdp)
        rig.cdp.closed.set()
        res = await rig.record()
        assert res["ok"] is True and res["ended"] == "closed"

    async def test_a_closed_tab_reported_by_the_browser_ends_it_too(self, tmp_path):
        rig = Rig(tmp_path)
        login_events(rig.cdp)
        rig.cdp.events.put_nowait({"method": "Inspector.detached", "params": {"reason": "target_closed"}})
        res = await rig.record()
        assert res["ok"] is True and res["ended"] == "closed"

    async def test_the_stop_event_ends_the_recording(self, tmp_path):
        rig = Rig(tmp_path)
        login_events(rig.cdp)
        stop = asyncio.Event()
        stop.set()
        res = await rig.record(stop=stop)
        assert res["ok"] is True and res["ended"] == "stopped"

    async def test_a_recording_nobody_ends_stops_at_the_timeout_and_saves_nothing_when_empty(self, tmp_path):
        rig = Rig(tmp_path)
        rig.cdp.say({"t": "page", "url": "https://shop.test/login", "doc": 1000, "ts": 1000})
        t = iter(range(0, 10_000, 100))
        res = await rig.record(timeout_s=250, clock=lambda: next(t))
        assert res["ok"] is False and res["ended"] == "timeout" and "no step was recorded" in res["error"]
        assert rig.store.names() == []

    async def test_no_display_is_a_clear_error_before_any_browser(self, tmp_path):
        rig = Rig(tmp_path)
        res = await rig.record(platform="linux", environ={})
        assert res["ok"] is False and res["reason"] == "no_display"
        assert "display" in res["error"] and rig.launched == []
        assert R.no_display({"DISPLAY": ":0"}, "linux") == "" and R.no_display({}, "darwin") == ""
        assert R.no_display({"WAYLAND_DISPLAY": "wayland-0"}, "linux") == ""

    @pytest.mark.parametrize("name,url,needle", [
        ("Bad Name!", "https://shop.test/", "flow name"),
        ("ok", "file:///etc/passwd", "http"),
        ("ok", "", "url"),
    ])
    async def test_a_bad_name_or_url_is_refused_before_any_browser(self, tmp_path, name, url, needle):
        rig = Rig(tmp_path)
        res = await rig.record(name, url)
        assert res["ok"] is False and needle in res["error"].lower() and rig.launched == []

    async def test_an_existing_flow_is_kept_unless_overwrite(self, tmp_path):
        rig = Rig(tmp_path)
        login_events(rig.cdp)
        rig.cdp.closed.set()
        assert (await rig.record())["ok"] is True
        again = Rig(tmp_path)
        res = await again.record()
        assert res["ok"] is False and "exists already" in res["error"] and again.launched == []
        login_events(again.cdp)
        again.cdp.closed.set()
        assert (await again.record(overwrite=True))["ok"] is True

    async def test_a_browser_that_does_not_start_is_reported(self, tmp_path):
        rig = Rig(tmp_path, kind="")
        res = await rig.record()
        assert res["ok"] is False and res["reason"] == "browser_unavailable" and rig.sidecar.closed

    async def test_a_page_that_does_not_open_is_reported(self, tmp_path):
        rig = Rig(tmp_path, nav_error="net::ERR_NAME_NOT_RESOLVED")
        res = await rig.record()
        assert res["ok"] is False and "ERR_NAME_NOT_RESOLVED" in res["error"] and rig.sidecar.closed

    async def test_what_is_not_the_recorder_s_own_event_is_ignored(self, tmp_path):
        rig = Rig(tmp_path)
        login_events(rig.cdp)
        rig.cdp.say("not json")
        rig.cdp.say("x" * (R.MAX_PAYLOAD + 1))
        rig.cdp.say(ev("click", 7, 5000, el=BTN_EL, loc=["text=Evil"]), name="someOtherBinding")
        rig.cdp.events.put_nowait({"method": "Page.loadEventFired", "params": {}})
        rig.cdp.closed.set()
        res = await rig.record()
        assert res["ok"] is True and res["steps"] == 4
        assert "Evil" not in (tmp_path / "flows" / "shop-login.json").read_text(encoding="utf-8")

    async def test_an_actor_that_fails_is_an_error_and_the_browser_is_closed(self, tmp_path):
        rig = Rig(tmp_path)

        async def actor(_session):
            raise RuntimeError("the stand-in broke")

        res = await rig.record(actor=actor)
        assert res["ok"] is False and "actor failed" in res["error"] and rig.sidecar.closed

    async def test_cancellation_propagates_and_still_closes_the_browser(self, tmp_path):
        rig = Rig(tmp_path)
        task = asyncio.ensure_future(rig.record())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert rig.sidecar.closed and not os.path.exists(rig.launched[0][0])
