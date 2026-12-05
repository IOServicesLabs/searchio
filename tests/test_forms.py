"""Form tools (searchio.forms): matching, shaping, safety rules, tab lifecycle.

The browser is scripted. ``FakeClient`` records every ``(verb, params)``
and answers the module's page scripts from a ``FakePage``: a small state
machine that plays the page side of scan / fill / submit / probe / outcome.
The scripts themselves only prove out in a real browser (the live smoke
run); what these tests pin is everything decided in Python: which field a
key names, what is sent, what is refused, and what a result may carry.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time

import pytest

from searchio import forms as F
from searchio.errors import SidecarUnavailable
from searchio.forms import MASK, FormManager, match_fields, normalize_fields

URL = "http://app.test/signup"
NAV_ERR = {"ok": False, "error": "Error: Page.evaluate: Execution context was destroyed, "
                                 "most likely because of a navigation"}
_MARK = re.compile(r"^/\* sio:(\w+) \*/")
_ARGS = re.compile(r"^const ARGS = (.*);$", re.M)


def parse_script(js: str) -> tuple[str, dict]:
    """The kind and the arguments of a page script, read back from its text."""
    if js == "1":
        return "ping", {}
    m = _MARK.match(js)
    assert m, "every script starts with its marker comment"
    a = _ARGS.search(js)
    assert a, "every script carries its arguments on one line"
    return m.group(1), json.loads(a.group(1))


def fld(ref: str, label: str, type: str = "text", **kw) -> dict:
    """One field as the scan script reports it."""
    d = {"ref": ref, "label": label, "type": type, "empty": True}
    d.update(kw)
    return d


def signup_fields() -> list[dict]:
    return [
        fld("f0", "Full name", name="name", id="name"),
        fld("f1", "Email address", "email", name="email", id="email", required=True),
        fld("f2", "Password", "password", name="pw", secret=True, required=True),
        fld("f3", "Country", "select", name="country",
            options=[["United States", "US"], ["Canada", "CA"], ["Mexico", "MX"]]),
        fld("f4", "Subscribe to news", "checkbox", name="news"),
        fld("f5", "Plan", "radio", name="plan", options=[["Free", "free"], ["Pro", "pro"]]),
        fld("f6", "Notes", "textarea", name="notes"),
    ]


class FakePage:
    """The page side of the module's scripts."""

    def __init__(self, fields=None, *, url=URL, title="Sign up", submits=None, loose=None,
                 captcha=False, xo=0, forms=None, text="Create your account"):
        if forms is None:
            forms = [{
                "form": 0, "id": "signup", "name": "", "action": "/signup", "method": "post",
                "fields": signup_fields() if fields is None else fields,
                "submits": [{"ref": "s0", "text": "Sign up"}] if submits is None else submits,
            }]
        self.forms = forms
        self.loose = loose
        self.url, self.title, self.text = url, title, text
        self.captcha, self.xo = captcha, xo
        self.errors: list[dict] = []
        self.after_submit: dict | None = None
        self.native_block = False
        self.t0, self.sig = 1, "sig-a"
        self.submits_seen = 0
        self.navs = 0
        self.fill_result = None   # callable(item, field) -> result dict, in place of the default
        self.submit_reply = None  # a canned reply of the submit script
        self._loaded: dict | None = None

    _CONTENT = ("forms", "loose", "url", "title", "text", "errors")

    def snapshot(self) -> None:
        """The page as it is served: what a fresh load brings back."""
        if self._loaded is None:
            self._loaded = {k: copy.deepcopy(getattr(self, k)) for k in self._CONTENT}

    def reset(self) -> None:
        """A fresh load of the page: a new document, the served content."""
        self.snapshot()
        for k, v in self._loaded.items():
            setattr(self, k, copy.deepcopy(v))
        self.t0 += 1

    def fields(self):
        for fr in self.forms:
            yield from fr.get("fields", [])
        if self.loose:
            yield from self.loose.get("fields", [])

    def schema(self, args: dict) -> dict:
        # Like the real scan: a form with nothing to fill or press is not listed.
        forms = [fr for fr in copy.deepcopy(self.forms) if fr.get("fields") or fr.get("submits")]
        missing = False
        want = args.get("form")
        if want is not None:
            idx = want if isinstance(want, int) else next(
                (fr["form"] for fr in forms if want in (fr.get("id"), fr.get("name"))), -1)
            if not any(fr["form"] == idx for fr in forms):
                missing = True
            else:
                forms = [fr if fr["form"] == idx else {**{k: fr[k] for k in ("form", "id", "name")},
                                                       "stub": True, "n": len(fr["fields"])}
                         for fr in forms]
        nums = [int(f["ref"][1:]) for f in self.fields()]
        return {"url": self.url, "title": self.title, "forms": forms,
                "loose": None if (want is not None and not missing) else copy.deepcopy(self.loose),
                "captcha": self.captcha, "xo": self.xo, "truncated": False, "missing": missing,
                "hi_f": max(nums + [args.get("base_f", 0) - 1]) + 1, "hi_s": 1}

    def set(self, ref: str, value) -> dict | None:
        for f in self.fields():
            if f["ref"] != ref:
                continue
            f.pop("empty", None)
            f.pop("value", None)
            f.pop("checked", None)
            if f["type"] == "checkbox":
                if value:
                    f["checked"] = True
                else:
                    f["empty"] = True
            elif value in ("", [], None):
                f["empty"] = True
            elif not f.get("secret"):
                f["value"] = value
            return f
        return None

    def do_fill(self, args: dict) -> dict:
        results = []
        for it in args["items"]:
            f = next((x for x in self.fields() if x["ref"] == it["ref"]), None)
            if f is not None and not it.get("verify"):
                self.set(it["ref"], it["value"])
            if self.fill_result is not None:
                results.append(self.fill_result(it, f))
                continue
            if f is None:
                results.append({"ref": it["ref"], "ok": False, "error": "the field is gone from the page"})
                continue
            results.append({"ref": it["ref"], "ok": True,
                            "value": "***" if it.get("secret") else it["value"]})
        return {"results": results, "schema": self.schema(args), "errors": copy.deepcopy(self.errors)}

    def probe(self) -> dict:
        return {"url": self.url, "ready": "complete", "t0": self.t0, "sig": self.sig}

    def land(self) -> None:
        """What a submit does to the page."""
        self.submits_seen += 1
        if self.after_submit:
            for k, v in self.after_submit.items():
                setattr(self, k, copy.deepcopy(v))
            if "url" in self.after_submit:
                self.t0 += 1
            self.sig = f"sig-{self.submits_seen}-{self.t0}"

    def do_submit(self, args: dict) -> dict:
        if self.submit_reply is not None:
            return self.submit_reply
        probe = self.probe()
        if not args.get("dry") and not self.native_block:
            self.land()
        return {"ok": True, "how": "click" if args.get("click") else "requestSubmit",
                "blocked": self.native_block, "probe": probe}

    def outcome(self, args: dict) -> dict:
        low = self.text.lower()
        return {"url": self.url, "title": self.title, "text": self.text[: args["text_max"]],
                "errors": copy.deepcopy(self.errors), "captcha": self.captcha,
                "has": [n.lower() in low for n in args["needles"]]}


class FakeClient:
    """A scripted sidecar: records calls, answers from a FakePage or a queue."""

    def __init__(self, page: FakePage | None = None, kind: str = "patchright"):
        self.page = page or FakePage()
        self.kind = kind
        self.calls: list[tuple[str, dict]] = []
        self.queued: dict[str, list] = {}   # "goto" | "eval:scan" | ... -> replies or exceptions
        self.goto_reply = None              # callable(params) -> reply
        self.everything = None              # one reply (or exception) for every call
        self.blank = False

    def queue(self, key: str, *replies) -> None:
        self.queued.setdefault(key, []).extend(replies)

    def verbs(self, verb: str) -> list[dict]:
        return [p for v, p in self.calls if v == verb]

    def evals(self, kind: str) -> list[dict]:
        out = []
        for v, p in self.calls:
            if v == "eval":
                k, args = parse_script(p["js"])
                if k == kind:
                    out.append(args)
        return out

    async def backend_kind(self) -> str:
        if isinstance(self.everything, Exception):
            return ""
        return self.kind

    async def call(self, verb: str, params: dict, *, timeout: float | None = None):
        self.calls.append((verb, copy.deepcopy(params)))
        if self.everything is not None:
            if isinstance(self.everything, Exception):
                raise self.everything
            return self.everything
        key = verb
        kind, args = "", {}
        if verb == "eval":
            kind, args = parse_script(params["js"])
            key = "eval:" + kind
        q = self.queued.get(key)
        if q:
            item = q.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        tab = params.get("tab_id")
        if verb == "eval":
            if self.blank:
                return {"ok": False, "tab_id": tab, "result": None, "blank_page": True,
                        "error": "script ran against a blank tab"}
            if kind == "ping":
                return {"ok": True, "tab_id": tab, "result": 1}
            if kind == "nav":
                self.page.navs += 1
                self.page.reset()
                return {"ok": True, "tab_id": tab, "result": {"ok": True}}
            result = {"scan": self.page.schema, "fill": self.page.do_fill, "submit": self.page.do_submit,
                      "outcome": self.page.outcome, "probe": lambda _a: self.page.probe()}[kind](args)
            return {"ok": True, "tab_id": tab, "result": result}
        if verb == "goto":
            self.page.snapshot()
            if self.goto_reply is not None:
                return self.goto_reply(params)
            return {"ok": True, "tab_id": tab, "url": params["url"], "status": 200,
                    "title": self.page.title, "final_url": params["url"], "text": "x" * 4000}
        if verb == "fill":
            ref = re.search(r'data-sio-ref="(\w+)"', params["selector"]).group(1)
            self.page.set(ref, params["value"])
            return {"ok": True, "tab_id": tab, "url": self.page.url}
        if verb == "click":
            self.page.land()
            return {"ok": True, "tab_id": tab, "url": self.page.url}
        if verb == "screenshot":
            return {"ok": True, "tab_id": tab, "url": self.page.url, "path": params["path"]}
        if verb == "close_tab":
            return {"ok": True, "tab_id": tab, "remaining": []}
        return {"ok": False, "error": f"Unknown method: {verb}"}


class FakeTime:
    def __init__(self) -> None:
        self.t = 1000.0

    def clock(self) -> float:
        return self.t

    async def sleep(self, s: float) -> None:
        self.t += s


class Lease:
    def __init__(self, client, session_id: str = "warm-7") -> None:
        self.client = client
        self.session_id = session_id


class FakePool:
    def __init__(self, lease=None) -> None:
        self.lease = lease
        self.acquired: list[str] = []
        self.released: list[tuple[object, str]] = []

    async def acquire(self, host: str):
        self.acquired.append(host)
        return self.lease

    async def release(self, lease, outcome: str, *, vendor: str = "") -> None:
        self.released.append((lease, outcome))


def make(client: FakeClient | None = None, **kw) -> tuple[FormManager, FakeClient, FakeTime]:
    client = client or FakeClient()
    ft = FakeTime()
    kw.setdefault("keepalive_s", 0)
    fm = FormManager(client_for=lambda: client, clock=ft.clock, sleep=ft.sleep, **kw)
    return fm, client, ft


def dumps(result) -> str:
    """Every result must survive json.dumps as it is."""
    assert isinstance(result, dict)
    return json.dumps(result)


GOOD = {"Full name": "Ada Lovelace", "email": "ada@example.com", "Password": "s3cret-Pass!",
        "Country": "Canada", "Subscribe": True, "Plan": "Pro", "f6": "hello"}


# ---------------------------------------------------------------------------
# key matching (pure Python)
# ---------------------------------------------------------------------------

class TestMatching:
    FIELDS = [
        {"ref": "f0", "form": 0, "label": "Email address", "type": "email", "name": "user_email", "id": "em"},
        {"ref": "f1", "form": 0, "label": "Email", "type": "email", "name": "alt", "id": "alt-mail"},
        {"ref": "f2", "form": 0, "label": "Your phone number *", "type": "tel", "name": "phone"},
        {"ref": "f3", "form": 0, "label": "", "type": "text", "name": "q", "ph": "Search the catalogue"},
        {"ref": "f4", "form": 0, "label": "Label only", "type": "text", "name": "first_name", "aria": "Given name"},
        # A field whose NAME is another field's ref-shaped label, and whose name equals an id.
        {"ref": "f5", "form": 0, "label": "em", "type": "text", "name": "f1"},
    ]

    def one(self, key):
        plan, skipped = match_fields({key: "v"}, self.FIELDS)
        assert not skipped, skipped
        assert len(plan) == 1
        return plan[0].ref

    def test_ref_beats_everything(self):
        # "f1" is a ref AND the name of f5: the ref level comes first.
        assert self.one("f1") == "f1"

    def test_exact_name_beats_id_and_label(self):
        assert self.one("alt") == "f1"
        assert self.one("user_email") == "f0"

    def test_exact_id_beats_label(self):
        # "em" is the id of f0 and the label of f5.
        assert self.one("em") == "f0"

    def test_label_exact_beats_prefix(self):
        # "Email" is f1's whole label and only the start of f0's.
        assert self.one("email") == "f1"
        assert self.one("  EMAIL  ") == "f1"

    def test_label_prefix_then_contains(self):
        assert self.one("Email addr") == "f0"
        assert self.one("your phone") == "f2"
        assert self.one("phone number") == "f2"   # contains
        assert self.one("Your phone number") == "f2"  # decoration (" *") ignored

    def test_placeholder_and_aria_label_come_after_labels(self):
        assert self.one("catalogue") == "f3"
        assert self.one("given name") == "f4"

    def test_identifier_form_of_a_name_is_the_last_resort(self):
        assert self.one("First Name") == "f4"
        assert self.one("firstName") == "f4"

    def test_no_match_is_skipped_with_a_reason(self):
        plan, skipped = match_fields({"Fax": "1"}, self.FIELDS)
        assert plan == []
        assert skipped == [{"key": "Fax", "why": "no field matches"}]

    def test_unknown_ref_says_inspect_again(self):
        plan, skipped = match_fields({"f99": "1"}, self.FIELDS)
        assert plan == [] and "inspect again" in skipped[0]["why"]

    def test_ambiguous_key_lists_candidates(self):
        fields = [
            {"ref": "f0", "form": 0, "label": "Email", "type": "email", "name": "a"},
            {"ref": "f1", "form": 1, "label": "Email", "type": "email", "name": "b"},
            {"ref": "f2", "form": -1, "label": "Email (work)", "type": "email", "name": "c"},
        ]
        plan, skipped = match_fields({"Email": "x@y.z"}, fields)
        assert plan == []
        assert skipped[0]["key"] == "Email" and skipped[0]["why"].startswith("ambiguous")
        # Only the two that tie at the exact-label level; the form index rides along.
        assert skipped[0]["candidates"] == [
            {"ref": "f0", "label": "Email", "form": 0}, {"ref": "f1", "label": "Email", "form": 1}]

    def test_two_keys_for_one_field(self):
        plan, skipped = match_fields({"alt": "1", "f1": "2"}, self.FIELDS)
        assert [a.ref for a in plan] == ["f1"]
        assert "same field" in skipped[0]["why"] and skipped[0]["key"] == "f1"

    def test_checkbox_group_takes_a_list(self):
        boxes = [
            {"ref": "f0", "form": 0, "label": "Music", "type": "checkbox", "name": "likes", "opt": "m"},
            {"ref": "f1", "form": 0, "label": "Sports", "type": "checkbox", "name": "likes", "opt": "s"},
            {"ref": "f2", "form": 0, "label": "Films", "type": "checkbox", "name": "likes", "opt": "f"},
        ]
        plan, skipped = match_fields({"likes": ["music", "f"]}, boxes)
        assert not skipped
        assert {a.ref: a.value for a in plan} == {"f0": True, "f1": False, "f2": True}
        # The same from a caller that can only send strings.
        plan, skipped = match_fields({"likes": "Sports, Films"}, boxes)
        assert {a.ref: a.value for a in plan} == {"f0": False, "f1": True, "f2": True}
        plan, skipped = match_fields({"likes": ["Music", "Chess"]}, boxes)
        assert skipped and "chess" in skipped[0]["why"]
        # A boolean for the whole group is not a list: it stays ambiguous.
        plan, skipped = match_fields({"likes": True}, boxes)
        assert plan == [] and skipped[0]["why"].startswith("ambiguous")

    def test_plan_prefers_the_form_the_keys_fit_best(self):
        schema = F._clean_schema({"url": URL, "forms": [
            {"form": 0, "fields": [fld("f0", "Email", "email", name="nl")], "submits": []},
            {"form": 1, "fields": [fld("f1", "Email", "email", name="login"),
                                   fld("f2", "Password", "password", name="pw")], "submits": []},
        ]})
        plan, skipped, scope = F._plan({"Email": "a@b.c", "Password": "x"}, schema, None)
        assert scope == 1 and not skipped
        assert [a.ref for a in plan] == ["f1", "f2"]
        # One key, two equal forms: nothing to prefer.
        plan, skipped, scope = F._plan({"Email": "a@b.c"}, schema, None)
        assert scope is None and plan == [] and skipped[0]["candidates"]
        # An explicit form wins outright.
        plan, skipped, scope = F._plan({"Email": "a@b.c"}, schema, 0)
        assert scope == 0 and [a.ref for a in plan] == ["f0"]


class TestNormalizeFields:
    def test_dict_passes_through(self):
        assert normalize_fields({"a": 1, 2: "b"}) == ({"a": 1, "2": "b"}, "")

    def test_list_of_pairs_with_alias_and_duplicates(self):
        got, err = normalize_fields([
            {"field": "Email", "value": "a@b.c"},
            {"key": "Plan", "value": "Pro"},
            {"field": "Email", "value": "z@b.c"},
            ["Notes", "hi"],
        ])
        assert err == ""
        assert got == {"Email": "z@b.c", "Plan": "Pro", "Notes": "hi"}

    @pytest.mark.parametrize("bad", [None, "Email=a", 7, [{"field": "x"}], [{"value": 1}], ["x"], [["a", "b", "c"]]])
    def test_anything_else_is_an_error_message(self, bad):
        got, err = normalize_fields(bad)
        assert got == {} and err

    async def test_fill_takes_the_list_form(self):
        fm, client, _ = make()
        r = await fm.fill([{"field": "email", "value": "a@b.c"}, {"key": "Plan", "value": "Pro"}], url=URL)
        dumps(r)
        assert r["ok"] and [e["ref"] for e in r["filled"]] == ["f1", "f5"]

    @pytest.mark.parametrize("bad", [None, "x", 3, [1]])
    async def test_fill_refuses_other_shapes_without_touching_the_browser(self, bad):
        fm, client, _ = make()
        r = await fm.fill(bad, url=URL)
        assert r["ok"] is False and "fields" in r["error"]
        assert client.calls == []


class TestCoerce:
    @pytest.mark.parametrize("text,want", [
        ("true", True), ("TRUE", True), (" yes ", True), ("on", True), ("1", True), ("checked", True),
        ("false", False), ("No", False), ("off", False), ("0", False), ("unchecked", False),
        (True, True), (False, False), (1, True), (0, False),
    ])
    def test_checkbox_strings_mean_booleans(self, text, want):
        assert F._coerce({"type": "checkbox", "label": "News"}, text) == (want, "")

    def test_checkbox_named_by_its_own_label_or_value(self):
        f = {"type": "checkbox", "label": "Music", "opt": "m"}
        assert F._coerce(f, "music") == (True, "")
        assert F._coerce(f, "M") == (True, "")
        assert F._coerce(f, "maybe")[1] == "a checkbox takes true or false"

    def test_yes_no_radio_takes_a_boolean_string(self):
        f = {"type": "radio", "label": "Remote?", "options": [["Yes", "y"], ["No", "n"]]}
        assert F._coerce(f, "true") == ("Yes", "")
        assert F._coerce(f, "off") == ("No", "")
        assert F._coerce(f, True) == ("Yes", "")
        assert F._coerce(f, "no") == ("no", "")       # names an option outright
        # A group that is not yes/no keeps the text: the page reports the options.
        g = {"type": "radio", "label": "Plan", "options": [["Free"], ["Pro"]]}
        assert F._coerce(g, "true") == ("true", "")

    def test_single_radio_button(self):
        f = {"type": "radio", "label": "Agree", "options": [["I agree", "1"]]}
        assert F._coerce(f, "yes") == (True, "")
        assert F._coerce(f, "1") == ("1", "")          # its value: a direct hit
        assert "cannot be switched off" in F._coerce(f, "false")[1]

    def test_multi_select_splits_a_comma_string_only_when_it_is_no_option(self):
        f = {"type": "select", "multiple": True, "label": "Cities",
             "options": [["Portland, OR", "pdx"], ["Austin"], ["Boston", "bos"]]}
        assert F._coerce(f, "Austin, bos") == (["Austin", "bos"], "")
        assert F._coerce(f, "Portland, OR") == (["Portland, OR"], "")   # one option's own text
        assert F._coerce(f, ["Austin", "Boston"]) == (["Austin", "Boston"], "")
        assert F._coerce(f, "Austin") == (["Austin"], "")
        assert F._coerce(f, "") == ([], "")
        # A part that is no option: left whole, the page script reports it.
        assert F._coerce(f, "Austin, Nowhere") == (["Austin, Nowhere"], "")
        # Options cut off by the cap: Python cannot rule a match out, so it does not split.
        g = dict(f, more=12)
        assert F._coerce(g, "Austin, bos") == (["Austin, bos"], "")

    def test_single_select_and_scalars(self):
        f = {"type": "select", "label": "Country", "options": [["Canada", "CA"]]}
        assert F._coerce(f, "Canada") == ("Canada", "")
        assert F._coerce(f, ["Canada"]) == ("Canada", "")
        assert F._coerce(f, ["a", "b"])[1]
        # Numbers arrive as strings and are set as given; real numbers become text.
        assert F._coerce({"type": "number", "label": "Age"}, "42") == ("42", "")
        assert F._coerce({"type": "number", "label": "Age"}, 42) == ("42", "")
        assert F._coerce({"type": "text", "label": "Zip"}, "00501") == ("00501", "")
        assert F._coerce({"type": "text", "label": "x"}, None) == ("", "")
        assert F._coerce({"type": "text", "label": "x"}, {"a": 1})[1] == "the field takes text"

    def test_file_and_readonly_are_refused(self):
        assert F._coerce({"type": "file", "label": "CV"}, "C:/cv.pdf")[1] == "file inputs are not supported"
        assert F._coerce({"type": "text", "label": "Id", "readonly": True}, "x")[1] == "the field is read-only"


# ---------------------------------------------------------------------------
# schema shaping and caps
# ---------------------------------------------------------------------------

class TestSchema:
    async def test_inspect_shapes_a_compact_schema(self):
        page = FakePage()
        page.forms[0]["fields"][0]["value"] = "Ada"
        page.forms[0]["fields"][0].pop("empty")
        page.forms[0]["fields"][4]["checked"] = True
        fm, client, _ = make(FakeClient(page))
        r = await fm.inspect(URL)
        dumps(r)
        assert r["ok"] and re.fullmatch(r"form-[0-9a-f]{10}", r["tab"])
        assert r["url"] == URL and r["title"] == "Sign up"
        assert r["captcha"] is False and r["iframes_cross_origin"] == 0 and r["loose_fields"] == []
        assert "truncated" not in r and "loose_submits" not in r and "note" not in r
        form = r["forms"][0]
        assert form["form"] == 0 and form["id"] == "signup" and "name" not in form
        assert form["action"] == "/signup" and form["method"] == "post"
        assert form["submits"] == [{"ref": "s0", "text": "Sign up"}]
        by = {f["ref"]: f for f in form["fields"]}
        assert by["f0"] == {"ref": "f0", "label": "Full name", "name": "name", "type": "text", "value": "Ada"}
        assert by["f1"] == {"ref": "f1", "label": "Email address", "name": "email", "type": "email",
                            "required": True}
        assert by["f3"]["options"] == ["United States", "Canada", "Mexico"]
        assert by["f4"]["checked"] is True
        assert by["f5"] == {"ref": "f5", "label": "Plan", "name": "plan", "type": "radio",
                            "options": ["Free", "Pro"]}
        # No internal key leaks into what an agent reads.
        assert not {"empty", "secret", "form", "ph", "aria", "frame", "opt"} & set().union(*by.values())

    def test_caps_hold_whatever_the_page_returns(self):
        raw = {"url": URL, "title": "t" * 900, "forms": [{
            "form": 0, "action": "/a" * 400, "method": "post",
            "fields": [fld(f"f{i}", "L" * 500, "select", options=[[f"opt{j}", f"v{j}"] for j in range(90)],
                           more=50) for i in range(400)],
            "submits": [{"ref": f"s{i}", "text": "B" * 300} for i in range(60)],
        }]}
        s = F._clean_schema(raw)
        assert len(s["title"]) == 200 and len(s["forms"][0]["action"]) == 200
        assert len(s["forms"][0]["fields"]) <= F.MAX_FIELDS * 2
        f = s["forms"][0]["fields"][0]
        assert len(f["label"]) == F.LABEL_CHARS == 120
        assert len(f["options"]) == F.MAX_OPTIONS == 40 and f["more"] == 50
        assert len(s["forms"][0]["submits"]) <= 16 and len(s["forms"][0]["submits"][0]["text"]) == 60
        shaped = F._shape_field(f)
        assert len(shaped["options"]) == 40 and shaped["more"] == 50

    def test_scan_is_asked_for_the_caps(self):
        async def run():
            fm, client, _ = make()
            await fm.inspect(URL, form=0)
            return client.evals("scan")[0]
        args = asyncio.run(run())
        assert args["max_fields"] == 80 and args["max_options"] == 40 and args["label_max"] == 120
        assert args["form"] == 0

    @pytest.mark.parametrize("raw", [None, "x", 3, [], {"forms": "no"}, {"forms": [1, None, {"fields": 7}]},
                                     {"forms": [{"fields": [{"ref": "zz"}, {"ref": 5}, "x"]}]},
                                     {"loose": [], "forms": [{"form": "a", "submits": [{"ref": "f1"}, 1]}]}])
    def test_garbage_schema_is_dropped_not_trusted(self, raw):
        s = F._clean_schema(raw)
        if not isinstance(raw, dict):
            assert s is None
            return
        assert F._all_fields(s) == [] and F._all_submits(s) == []
        json.dumps(s)

    async def test_truncated_and_extras_are_reported(self):
        page = FakePage(captcha=True, xo=2, loose={"fields": [fld("f9", "Search", "search", name="q")],
                                                   "submits": [{"ref": "s4", "text": "Go"}]})
        fm, client, _ = make(FakeClient(page))
        r = await fm.inspect(URL)
        assert r["captcha"] is True and r["iframes_cross_origin"] == 2
        assert r["loose_fields"] == [{"ref": "f9", "label": "Search", "name": "q", "type": "search"}]
        assert r["loose_submits"] == [{"ref": "s4", "text": "Go"}]

    async def test_form_filter_returns_one_form_or_says_what_exists(self):
        forms = [
            {"form": 0, "id": "search", "name": "", "action": "/s", "method": "get",
             "fields": [fld("f0", "Query", name="q")], "submits": []},
            {"form": 1, "id": "login", "name": "auth", "action": "/login", "method": "post",
             "fields": [fld("f1", "User", name="u")], "submits": [{"ref": "s0", "text": "Log in"}]},
        ]
        fm, client, _ = make(FakeClient(FakePage(forms=forms)))
        r = await fm.inspect(URL, form="login")
        assert [f["form"] for f in r["forms"]] == [1]
        assert client.evals("scan")[-1]["form"] == "login"
        r = await fm.inspect(tab=r["tab"], form="3")
        assert client.evals("scan")[-1]["form"] == 3          # numeric text is an index
        assert r["ok"] is False and "0 (search), 1 (login)" in r["error"] and r["tab"]
        r = await fm.inspect(URL, form=-1)
        assert r["ok"] is False

    async def test_empty_page_says_so(self):
        fm, client, ft = make(FakeClient(FakePage(fields=[], submits=[], xo=1)))
        r = await fm.inspect(URL)
        assert r["ok"] and r["forms"] == []
        assert "no fillable field" in r["note"] and "cross-origin" in r["note"]
        # A just-loaded page with nothing on it is read again before giving up.
        assert len(client.evals("scan")) == F.SCAN_RETRIES + 1


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

class TestRefusals:
    @pytest.mark.parametrize("url", [
        "file:///C:/Windows/win.ini", "javascript:alert(1)", "http://169.254.169.254/latest/meta-data/",
        "ftp://example.com/x", "about:blank", "http://[fe80::1]/", "http://0.0.0.0/", "example.com/form",
        "http://[::ffff:169.254.169.254]/",
    ])
    async def test_refused_urls_never_reach_the_browser(self, url):
        fm, client, _ = make()
        for r in (await fm.inspect(url), await fm.fill({"a": 1}, url=url),
                  await fm.fill_many(url, [{"a": 1}])):
            dumps(r)
            assert r["ok"] is False and "refused url" in r["error"]
        assert client.calls == []

    @pytest.mark.parametrize("url", ["http://127.0.0.1:8080/form", "http://localhost:3000/", "http://10.0.0.5/admin"])
    async def test_loopback_and_private_hosts_are_allowed(self, url):
        fm, client, _ = make(FakeClient(FakePage(url=url)))
        r = await fm.inspect(url)
        assert r["ok"] is True

    @pytest.mark.parametrize("url,ok", [
        ("https://example.com/f", True), ("https://app.example.com/f", True),
        ("https://a.b.example.com/f", True), ("https://EXAMPLE.com/f", True),
        ("https://evilexample.com/f", False), ("https://example.com.evil.test/f", False),
        ("https://other.test/f", False), ("http://127.0.0.1/f", False),
    ])
    async def test_allow_domains(self, url, ok):
        fm, client, _ = make(FakeClient(FakePage(url=url)), allow_domains=["Example.com", " "])
        r = await fm.inspect(url)
        assert r["ok"] is ok
        if not ok:
            assert "allowed form domains" in r["error"] and client.calls == []

    async def test_tab_that_left_the_allowed_domains_is_refused(self):
        page = FakePage(url="https://example.com/f")
        fm, client, _ = make(FakeClient(page), allow_domains=["example.com"])
        r = await fm.inspect("https://example.com/f")
        page.url = "https://elsewhere.test/landing"       # the site redirected the tab away
        r2 = await fm.fill({"email": "a@b.c"}, tab=r["tab"])
        assert r2["ok"] is False and "allowed form domains" in r2["error"]
        assert client.evals("fill") == []

    async def test_neither_url_nor_tab(self):
        fm, client, _ = make()
        r = await fm.inspect()
        assert r["ok"] is False and "url" in r["error"] and "tab" in r["error"]
        r = await fm.fill({"a": 1})
        assert r["ok"] is False

    @pytest.mark.parametrize("kind", ["engine", ""])
    async def test_other_backends_are_refused(self, kind):
        fm, client, _ = make(FakeClient(kind=kind))
        for r in (await fm.inspect(URL), await fm.fill({"email": "a@b.c"}, url=URL),
                  await fm.fill_many(URL, [{"email": "a@b.c"}])):
            dumps(r)
            assert r["ok"] is False
            assert r["error"].startswith("form tools need the patchright browser backend")
        assert client.calls == []

    async def test_bad_mode_is_a_result_and_a_bad_default_is_a_bug(self):
        fm, client, _ = make()
        r = await fm.fill({"email": "a@b.c"}, url=URL, mode="turbo")
        assert r["ok"] is False and "mode" in r["error"] and client.calls == []
        with pytest.raises(ValueError):
            FormManager(client_for=lambda: client, mode="turbo")


class TestBotWall:
    def wall(self, reason="keyword:just a moment"):
        def reply(params):
            return {"ok": True, "tab_id": params["tab_id"], "url": params["url"],
                    "bot_detected": True, "bot_reason": reason, "block_class": "identity"}
        return reply

    async def test_wall_is_reported_with_the_warm_hint(self):
        client = FakeClient(FakePage(fields=[], submits=[]))
        client.goto_reply = self.wall()
        fm, _, _ = make(client)
        r = await fm.fill({"email": "a@b.c"}, url=URL, submit=True)
        dumps(r)
        assert r == {"ok": False, "blocked": True, "reason": "keyword:just a moment",
                     "hint": "retry with warm=true to use a pre-warmed browser session"}
        assert client.evals("fill") == [] and client.evals("submit") == []
        assert len(client.verbs("close_tab")) == 1          # the tab is not left open on a wall
        r = await fm.inspect(URL)
        assert r["blocked"] is True

    @pytest.mark.parametrize("reason", ["domain_blocked:app.test", "browser_crash"])
    async def test_hard_verdicts_are_not_second_guessed(self, reason):
        client = FakeClient()           # the page has a form, but nothing was loaded
        client.goto_reply = self.wall(reason)
        fm, _, _ = make(client)
        r = await fm.inspect(URL)
        assert r["blocked"] is True and r["reason"] == reason
        assert client.evals("scan") == []

    async def test_a_flagged_page_that_has_a_form_is_read_as_a_page(self):
        client = FakeClient(FakePage(captcha=True))
        client.goto_reply = self.wall("selector:.g-recaptcha")
        fm, _, _ = make(client)
        r = await fm.fill({"email": "a@b.c"}, url=URL)
        dumps(r)
        assert r["ok"] is True and r["captcha"] is True
        assert "selector:.g-recaptcha" in r["note"] and "never solved" in r["note"]
        # The sidecar now refuses goto for that host; the tab loads it from inside.
        client.goto_reply = self.wall("domain_blocked:app.test")
        r2 = await fm.inspect(URL)
        assert r2["ok"] is True and client.page.navs == 1
        assert client.evals("nav") == [{"url": URL}]


# ---------------------------------------------------------------------------
# fill
# ---------------------------------------------------------------------------

class TestFill:
    async def test_fast_mode_is_one_fill_script_with_refs_and_values(self):
        fm, client, _ = make()
        r = await fm.fill(GOOD, url=URL)
        dumps(r)
        fills = client.evals("fill")
        assert len(fills) == 1, "one script sets every field"
        assert client.verbs("fill") == [] and client.verbs("click") == []
        assert fills[0]["items"] == [
            {"ref": "f0", "value": "Ada Lovelace"},
            {"ref": "f1", "value": "ada@example.com"},
            {"ref": "f2", "value": "s3cret-Pass!", "secret": True},
            {"ref": "f3", "value": "Canada"},
            {"ref": "f4", "value": True},
            {"ref": "f5", "value": "Pro"},
            {"ref": "f6", "value": "hello"},
        ]
        # goto, one scan, one fill: nothing else touched the browser.
        assert [v for v, _ in client.calls] == ["goto", "eval", "eval"]
        assert r["ok"] and r["submitted"] is False and r["form"] == 0
        assert r["skipped"] == [] and r["errors"] == [] and r["missing_required"] == []
        assert [e["ref"] for e in r["filled"]] == ["f0", "f1", "f2", "f3", "f4", "f5", "f6"]
        assert r["filled"][0] == {"ref": "f0", "label": "Full name", "value": "Ada Lovelace"}
        assert r["filled"][4]["value"] is True
        assert "result" not in r and client.evals("submit") == []

    async def test_script_arguments_stay_ascii(self):
        fm, client, _ = make()
        name = "Zo" + chr(0xEB) + " " + chr(0x4E2D) + chr(0x2028)
        await fm.fill({"Full name": name}, url=URL)
        js = [p["js"] for v, p in client.calls if v == "eval"][-1]
        assert js.isascii()
        assert parse_script(js)[1]["items"][0]["value"] == name

    async def test_fill_without_submit_reports_what_is_missing(self):
        fm, client, _ = make()
        r = await fm.fill({"Full name": "Ada"}, url=URL)
        assert r["submitted"] is False
        assert r["missing_required"] == ["Email address", "Password"]
        assert "submit=false" in r["note"]

    async def test_skipped_keys_carry_reasons(self):
        page = FakePage(fields=signup_fields() + [fld("f7", "CV", "file", name="cv"),
                                                  fld("f8", "Member id", name="mid", readonly=True)])
        fm, client, _ = make(FakeClient(page))
        r = await fm.fill({"Fax": "1", "CV": "C:/cv.pdf", "Member id": "9", "Subscribe": "perhaps",
                           "email": "a@b.c"}, url=URL)
        dumps(r)
        why = {s["key"]: s["why"] for s in r["skipped"]}
        assert why == {"Fax": "no field matches", "CV": "file inputs are not supported",
                       "Member id": "the field is read-only", "Subscribe": "a checkbox takes true or false"}
        assert [e["ref"] for e in r["filled"]] == ["f1"]
        assert client.evals("fill")[0]["items"] == [{"ref": "f1", "value": "a@b.c"}]
        types = {f["label"]: f["type"] for f in (await fm.inspect(tab=r["tab"]))["forms"][0]["fields"]}
        assert types["CV"] == "file"

    async def test_human_mode_types_text_fields_and_scripts_the_rest(self):
        fm, client, _ = make(mode="human")
        r = await fm.fill(GOOD, url=URL)
        dumps(r)
        typed = client.verbs("fill")
        assert [(p["selector"], p["value"]) for p in typed] == [
            ('[data-sio-ref="f0"]', "Ada Lovelace"),
            ('[data-sio-ref="f1"]', "ada@example.com"),
            ('[data-sio-ref="f2"]', "s3cret-Pass!"),
            ('[data-sio-ref="f6"]', "hello"),
        ]
        assert all(p["tab_id"] == r["tab"] for p in typed)
        items = client.evals("fill")[0]["items"]
        assert {i["ref"]: i.get("verify", False) for i in items} == {
            "f0": True, "f1": True, "f2": True, "f3": False, "f4": False, "f5": False, "f6": True}
        assert len(r["filled"]) == 7 and "note" not in r

    async def test_human_mode_is_per_call_too_and_falls_back_when_typing_fails(self):
        fm, client, _ = make()
        client.queue("fill", {"ok": False, "error": "TimeoutError: locator.fill: Timeout 8000ms exceeded"})
        r = await fm.fill({"Full name": "Ada", "email": "a@b.c"}, url=URL, mode="human")
        assert len(client.verbs("fill")) == 2
        items = client.evals("fill")[0]["items"]
        assert items == [{"ref": "f0", "value": "Ada"}, {"ref": "f1", "value": "a@b.c", "verify": True}]
        assert "1 field(s) could not be typed" in r["note"]

    async def test_fields_inside_frames_are_never_typed(self):
        page = FakePage(fields=[fld("f0", "Card holder", name="holder", frame=True)])
        fm, client, _ = make(FakeClient(page), mode="human")
        await fm.fill({"holder": "Ada"}, url=URL)
        assert client.verbs("fill") == []
        assert client.evals("fill")[0]["items"] == [{"ref": "f0", "value": "Ada"}]

    async def test_a_value_the_page_refused_is_an_error_not_a_fill(self):
        page = FakePage()
        page.fill_result = lambda it, f: (
            {"ref": it["ref"], "ok": False, "error": "no option \"Narnia\"; options: United States | Canada"}
            if it["ref"] == "f3" else {"ref": it["ref"], "ok": True, "value": it["value"], "differs": True})
        fm, client, _ = make(FakeClient(page))
        r = await fm.fill({"Country": "Narnia", "Full name": "ada"}, url=URL)
        assert r["ok"] is True
        assert r["errors"] == [{"ref": "f3", "label": "Country",
                                "message": "no option \"Narnia\"; options: United States | Canada"}]
        assert r["filled"] == [{"ref": "f0", "label": "Full name", "value": "ada", "differs": True}]

    async def test_page_validation_after_the_fill_is_reported(self):
        page = FakePage()
        page.errors = [{"ref": "f1", "label": "Email address", "message": "Please include an '@'."},
                       {"message": "  "}, "junk", {"message": "Please include an '@'.", "ref": "f1"}]
        fm, client, _ = make(FakeClient(page))
        r = await fm.fill({"email": "nope"}, url=URL)
        assert r["errors"] == [{"ref": "f1", "label": "Email address", "message": "Please include an '@'."}]

    async def test_a_fill_script_that_dies_on_navigation_is_explained(self):
        fm, client, _ = make()
        client.queue("eval:fill", NAV_ERR)
        r = await fm.fill({"email": "a@b.c"}, url=URL)
        dumps(r)
        assert r["ok"] is False and "navigated while fields were being set" in r["error"]
        assert r["tab"]                     # the tab is still there to inspect


class TestSubmit:
    async def test_submit_needs_the_flag(self):
        fm, client, _ = make()
        r = await fm.fill(GOOD, url=URL)
        assert r["submitted"] is False and client.page.submits_seen == 0

    async def test_submit_clicks_waits_and_reads_the_outcome(self):
        page = FakePage()
        page.after_submit = {"url": "http://app.test/welcome", "title": "Welcome",
                             "text": "Thank you, Ada. Your account is ready."}
        fm, client, ft = make(FakeClient(page))
        t = ft.t
        r = await fm.fill(GOOD, url=URL, submit=True)
        dumps(r)
        assert client.evals("submit") == [{"click": "s0", "form_of": "", "dry": False}]
        assert r["ok"] and r["submitted"] is True and r["errors"] == []
        assert r["url"] == "http://app.test/welcome"
        assert r["result"] == {"url": "http://app.test/welcome", "title": "Welcome", "url_changed": True,
                               "text": "Thank you, Ada. Your account is ready.", "errors": []}
        assert ft.t - t < 1.0, "a page that loaded is not waited on for the whole budget"

    async def test_submit_is_refused_while_required_fields_are_empty(self):
        fm, client, _ = make()
        r = await fm.fill({"Full name": "Ada", "email": "a@b.c"}, url=URL, submit=True)
        dumps(r)
        assert r["ok"] is False and r["submitted"] is False
        assert r["error"] == "missing_required_fields"
        assert r["missing_required"] == ["Password"]
        assert client.evals("submit") == [] and client.page.submits_seen == 0
        assert r["filled"] and r["tab"]           # the work so far is kept; the tab continues
        r2 = await fm.fill({"Password": "pw-123456"}, tab=r["tab"], submit=True)
        assert r2["submitted"] is True and client.page.submits_seen == 1

    async def test_a_required_field_emptied_on_purpose_may_be_submitted(self):
        fm, client, _ = make()
        r = await fm.fill({"email": "", "Password": "pw-123456"}, url=URL, submit=True)
        assert r["submitted"] is True and r["missing_required"] == ["Email address"]
        assert "emptied on purpose" in r["note"]

    async def test_submit_is_refused_when_a_named_field_was_not_set(self):
        fm, client, _ = make()
        r = await fm.fill(dict(GOOD, Fax="555"), url=URL, submit=True)
        assert r["ok"] is False and r["error"] == "fields_not_filled" and r["submitted"] is False
        assert r["skipped"] == [{"key": "Fax", "why": "no field matches"}]
        assert client.evals("submit") == []

    async def test_settle_survives_an_eval_that_dies_mid_navigation(self):
        page = FakePage()
        page.after_submit = {"url": "http://app.test/done", "text": "Saved"}
        fm, client, ft = make(FakeClient(page))
        client.queue("eval:probe", NAV_ERR)
        client.queue("eval:outcome", NAV_ERR)
        r = await fm.fill(GOOD, url=URL, submit=True)
        dumps(r)
        assert r["ok"] and r["submitted"] is True
        assert r["result"]["url"] == "http://app.test/done" and r["result"]["text"] == "Saved"
        assert len(client.evals("probe")) >= 3 and len(client.evals("outcome")) == 2

    async def test_a_submit_script_killed_by_the_navigation_still_counts(self):
        page = FakePage()
        fm, client, _ = make(FakeClient(page))
        client.queue("eval:submit", NAV_ERR)
        page.text = "Order received"
        r = await fm.fill(GOOD, url=URL, submit=True)
        assert r["submitted"] is True and r["result"]["text"] == "Order received"

    async def test_in_page_change_must_hold_still(self):
        page = FakePage()
        page.after_submit = {"text": "Saved!"}           # same URL, same document
        fm, client, ft = make(FakeClient(page))
        t = ft.t
        r = await fm.fill(GOOD, url=URL, submit=True)
        assert r["submitted"] and r["result"]["url_changed"] is False and r["result"]["text"] == "Saved!"
        assert F.SETTLE_STABLE_S <= ft.t - t < 1.5

    async def test_nothing_happening_ends_at_wait_ms(self):
        fm, client, ft = make()
        t = ft.t
        r = await fm.fill(GOOD, url=URL, submit=True, wait_ms=300)
        assert r["submitted"] is True and r["result"]["url_changed"] is False
        assert 0.3 <= ft.t - t < 0.6

    async def test_native_validation_block_is_not_a_submit(self):
        page = FakePage()
        page.native_block = True
        page.errors = [{"ref": "f1", "label": "Email address", "message": "Please enter an email address."}]
        fm, client, ft = make(FakeClient(page))
        t = ft.t
        r = await fm.fill(GOOD, url=URL, submit=True)
        dumps(r)
        assert r["ok"] is False and r["submitted"] is False and r["error"] == "blocked_by_validation"
        assert r["result"]["errors"][0]["message"] == "Please enter an email address."
        assert client.evals("outcome")[0]["missing"] is True
        assert ft.t - t <= 1.0, "nothing will load: the wait is short"

    async def test_submit_ref_and_its_errors(self):
        subs = [{"ref": "s0", "text": "Save draft"}, {"ref": "s1", "text": "Publish"}]
        fm, client, _ = make(FakeClient(FakePage(submits=subs)))
        r = await fm.fill(GOOD, url=URL, submit=True, submit_ref="s1")
        assert client.evals("submit")[0]["click"] == "s1" and r["submitted"] is True
        r = await fm.fill({}, tab=r["tab"], submit=True, submit_ref="s9")
        assert r["ok"] is False and "unknown submit_ref" in r["error"] and "s1 'Publish'" in r["error"]

    async def test_form_without_a_submit_control_uses_request_submit(self):
        fm, client, _ = make(FakeClient(FakePage(submits=[])))
        r = await fm.fill(GOOD, url=URL, submit=True)
        assert client.evals("submit") == [{"click": "", "form_of": "f0", "dry": False}]
        assert r["submitted"] is True

    async def test_plain_buttons_are_not_clicked_by_default(self):
        subs = [{"ref": "s0", "text": "Check availability", "kind": "button"}]
        fm, client, _ = make(FakeClient(FakePage(submits=subs)))
        await fm.fill(GOOD, url=URL, submit=True)
        assert client.evals("submit")[0] == {"click": "", "form_of": "f0", "dry": False}

    async def test_loose_fields_need_one_clear_button(self):
        loose = {"fields": [fld("f0", "Email", "email", name="email")],
                 "submits": [{"ref": "s0", "text": "Join", "kind": "button"},
                             {"ref": "s1", "text": "No thanks", "kind": "button"}]}
        fm, client, _ = make(FakeClient(FakePage(forms=[], loose=loose)))
        r = await fm.fill({"email": "a@b.c"}, url=URL, submit=True)
        dumps(r)
        assert r["submitted"] is False and "pass submit_ref" in r["error"] and "s0 'Join'" in r["error"]
        assert "form" not in r
        r = await fm.fill({}, tab=r["tab"], submit=True, submit_ref="s0")
        assert r["submitted"] is True
        loose["submits"] = loose["submits"][:1]
        fm, client, _ = make(FakeClient(FakePage(forms=[], loose=loose)))
        r = await fm.fill({"email": "a@b.c"}, url=URL, submit=True)
        assert r["submitted"] is True and client.evals("submit")[0]["click"] == "s0"

    async def test_fields_in_two_forms_do_not_pick_a_form_to_submit(self):
        forms = [
            {"form": 0, "id": "a", "name": "", "action": "", "method": "get",
             "fields": [fld("f0", "Query", name="q")], "submits": [{"ref": "s0", "text": "Search"}]},
            {"form": 1, "id": "b", "name": "", "action": "", "method": "post",
             "fields": [fld("f1", "Comment", name="c")], "submits": [{"ref": "s1", "text": "Post"}]},
        ]
        fm, client, _ = make(FakeClient(FakePage(forms=forms)))
        r = await fm.fill({"q": "x", "c": "y"}, url=URL, submit=True)
        assert r["submitted"] is False and "several forms (0, 1)" in r["error"]
        r = await fm.fill({"c": "y"}, tab=r["tab"], submit=True)
        assert r["submitted"] is True and client.evals("submit")[-1]["click"] == "s1"

    async def test_disabled_or_vanished_submit_control(self):
        page = FakePage()
        fm, client, _ = make(FakeClient(page))
        page.submit_reply = {"ok": False, "error": "disabled"}
        r = await fm.fill(GOOD, url=URL, submit=True)
        assert r["submitted"] is False and "disabled" in r["error"]
        page.submit_reply = {"ok": False, "error": "gone"}
        r = await fm.fill({}, tab=r["tab"], submit=True)
        assert r["submitted"] is False and "inspect again" in r["error"]

    async def test_human_submit_uses_the_real_click(self):
        page = FakePage()
        page.after_submit = {"url": "http://app.test/ok", "text": "Welcome"}
        fm, client, _ = make(FakeClient(page), mode="human")
        r = await fm.fill(GOOD, url=URL, submit=True)
        assert client.evals("submit") == [{"click": "s0", "form_of": "", "dry": True}]
        assert [p["selector"] for p in client.verbs("click")] == ['[data-sio-ref="s0"]']
        assert r["submitted"] is True and r["result"]["url_changed"] is True

    async def test_human_click_that_fails_falls_back_to_the_script(self):
        page = FakePage()
        fm, client, _ = make(FakeClient(page), mode="human")
        client.queue("click", {"ok": False, "error": "TimeoutError: locator.click: Timeout"})
        r = await fm.fill(GOOD, url=URL, submit=True)
        assert [a["dry"] for a in client.evals("submit")] == [True, False]
        assert r["submitted"] is True and "scripted click" in r["note"]

    async def test_captcha_is_reported_and_the_submit_still_goes(self):
        fm, client, _ = make(FakeClient(FakePage(captcha=True)))
        r = await fm.fill(GOOD, url=URL, submit=True)
        assert r["captcha"] is True and r["submitted"] is True
        assert "CAPTCHA" in r["note"] and "not solved" in r["note"]

    async def test_screenshot_path_is_checked_and_reported(self):
        fm, client, _ = make()
        r = await fm.fill({"email": "a@b.c"}, url=URL, screenshot="C:/tmp/shot.png")
        assert r["screenshot"] == "C:/tmp/shot.png"
        assert client.verbs("screenshot")[0] == {"tab_id": r["tab"], "path": "C:/tmp/shot.png", "full_page": True}
        r = await fm.fill({"email": "a@b.c"}, tab=r["tab"], screenshot="C:/Users/x/.bashrc")
        assert "screenshot" not in r and "no screenshot" in r["note"]
        assert len(client.verbs("screenshot")) == 1


class SavingPage(FakePage):
    """Answers a submit in two steps: an in-between state, then the answer.

    The answer shows ``after`` seconds (of the test's clock) after the
    submit. ``off`` / ``busy`` are the signs the page gives meanwhile.
    """

    def __init__(self, *, after=1.2, off=False, busy=0, busy_before=0, final="Saved order 7",
                 between="Saving...", stays_off=True, **kw):
        super().__init__(**kw)
        self.after, self.final, self.between = after, final, between
        self.sign_off, self.sign_busy, self.busy_before, self.stays_off = off, busy, busy_before, stays_off
        self.phase = 0
        self.clock = lambda: 0.0
        self.landed = 0.0

    def land(self) -> None:
        self.submits_seen += 1
        self.phase, self.landed = 1, self.clock()
        if self.between is None:           # one step: the answer is there at once
            self.phase, self.text, self.sig = 2, self.final, "sig-final"
        else:
            self.text, self.sig = self.between, "sig-between"

    def tick(self) -> None:
        if self.phase == 1 and self.clock() - self.landed >= self.after:
            self.phase, self.text, self.sig = 2, self.final, "sig-final"

    def outcome(self, args: dict) -> dict:
        self.tick()
        return super().outcome(args)

    def probe(self) -> dict:
        self.tick()
        d = super().probe()
        working = self.phase == 1
        d["off"] = self.sign_off and (working or (self.phase == 2 and self.stays_off))
        d["busy"] = self.busy_before + (self.sign_busy if working else 0)
        return d


class TestWaiting:
    """A page that holds still is not always done."""

    async def run(self, page, **kw):
        fm, client, ft = make(FakeClient(page))
        page.clock = ft.clock
        t = ft.t
        r = await fm.fill(GOOD, url=URL, submit=True, **kw)
        dumps(r)
        return r, ft.t - t

    async def test_without_a_sign_the_in_between_state_is_what_gets_read(self):
        r, dt = await self.run(SavingPage())
        assert r["submitted"] is True and r["result"]["text"] == "Saving..."
        assert dt < 1.0 and "note" not in r

    async def test_a_switched_off_control_holds_the_wait_until_the_page_changes_again(self):
        r, dt = await self.run(SavingPage(off=True))
        assert r["result"]["text"] == "Saved order 7" and "note" not in r
        assert 1.2 <= dt < 2.2, "about the answer's delay plus the quiet period, not the whole budget"

    async def test_aria_busy_holds_the_wait(self):
        r, dt = await self.run(SavingPage(busy=1))
        assert r["result"]["text"] == "Saved order 7" and "note" not in r and dt < 2.2

    async def test_aria_busy_that_was_there_before_the_submit_is_not_a_sign(self):
        r, dt = await self.run(SavingPage(busy=0, busy_before=2))
        assert r["result"]["text"] == "Saving..." and dt < 1.0

    async def test_a_wait_that_ends_while_the_page_is_busy_says_so(self):
        r, dt = await self.run(SavingPage(off=True), wait_ms=600)
        assert r["submitted"] is True and r["result"]["text"] == "Saving..."
        assert "still looked busy" in r["note"] and dt < 1.0

    async def test_an_expectation_waits_for_a_late_answer(self):
        r, dt = await self.run(SavingPage(), expect={"text": "saved order"})
        assert r["expect_ok"] is True and r["result"]["text"] == "Saved order 7"
        assert 1.2 <= dt < 2.2

    async def test_an_expectation_that_never_comes_true_ends_at_wait_ms(self):
        r, dt = await self.run(SavingPage(), expect={"text": "Refunded"}, wait_ms=3000)
        assert r["expect_ok"] is False and r["expect_failed"] == ["text: 'Refunded' not found"]
        assert r["result"]["text"] == "Saved order 7", "the last page read is what is returned"
        assert 3.0 <= dt < 3.6

    async def test_an_error_on_the_page_ends_the_wait_for_an_expectation(self):
        page = SavingPage(between=None, final="That email is taken")
        page.errors = [{"message": "That email is taken"}]
        r, dt = await self.run(page, expect={"text": "Welcome"})
        assert r["expect_ok"] is False and dt < 1.0
        assert r["result"]["errors"] == [{"message": "That email is taken"}]

    async def test_checks_time_cannot_satisfy_do_not_wait(self):
        r, dt = await self.run(SavingPage(between=None, final="Done"),
                               expect={"text_absent": "Done", "no_errors": True, "nonsense": 1})
        assert r["expect_ok"] is False and dt < 1.0

    async def test_an_expectation_ends_a_hold_early(self):
        # One step, and the control stays off for good: nothing else will change.
        page = SavingPage(off=True, between=None, final="Message sent")
        r, dt = await self.run(page, expect={"text": "message sent"})
        assert r["expect_ok"] is True and dt < 1.2 and "note" not in r
        # Without an expectation there is no telling: the whole budget is spent.
        r, dt = await self.run(SavingPage(off=True, between=None, final="Message sent"), wait_ms=2000)
        assert r["result"]["text"] == "Message sent" and 2.0 <= dt < 2.6

    def test_which_checks_wait(self):
        waits = F._expect_waits
        assert waits({"text": "a"}, url="", has={"a": False}) is True
        assert waits({"text": "a"}, url="", has={"a": True}) is False
        assert waits({"text_contains": ["a", "b"]}, url="", has={"a": True}) is True
        assert waits({"url_contains": "/done"}, url="http://x/form", has={}) is True
        assert waits({"url_contains": "/DONE"}, url="http://x/done", has={}) is False
        assert waits({"text_absent": "a", "no_errors": True}, url="", has={"a": True}) is False
        assert waits("text", url="", has={}) is False and waits({"text": 5}, url="", has={}) is False
        assert F._expect_positive({"text": "a"}) and F._expect_positive({"url_contains": ["x"]})
        assert not F._expect_positive({"no_errors": True}) and not F._expect_positive({"text": []})
        assert not F._expect_positive(None)


class TestExpect:
    def check(self, expect, *, url="http://app.test/done?id=7", text="Thank you for signing up", errors=()):
        needles = F._expect_needles(expect)
        has = {n: n.lower() in text.lower() for n in needles}
        return F._check_expect(expect, url=url, has=has, errors=list(errors))

    def test_each_check(self):
        assert self.check({"text": "thank YOU"}) == (True, [])
        assert self.check({"text": "Sorry"})[0] is False
        assert self.check({"text_contains": ["Thank you", "signing"]}) == (True, [])
        assert self.check({"text_contains": ["Thank you", "refund"]}) == (False, ["text_contains: 'refund' not found"])
        assert self.check({"text_absent": ["error", "failed"]}) == (True, [])
        assert self.check({"text_absent": "thank you"})[1] == ["text_absent: 'thank you' is on the page"]
        assert self.check({"url_contains": "/done"}) == (True, [])
        assert self.check({"url_contains": ["/done", "id=8"]})[0] is False
        assert self.check({"no_errors": True}) == (True, [])
        assert self.check({"no_errors": True}, errors=[{"message": "bad"}])[1] == ["no_errors: the page shows 1 error(s)"]
        assert self.check({"no_errors": False}, errors=[{"message": "bad"}]) == (True, [])

    def test_combinations_report_every_failure(self):
        ok, failed = self.check({"text": "Sorry", "url_contains": "/nope", "no_errors": True},
                                errors=[{"message": "x"}])
        assert ok is False and len(failed) == 3

    @pytest.mark.parametrize("expect", [{"txt": "x"}, {"text": 5}, {"no_errors": "yes"}, "Thank you", ["a"]])
    def test_a_check_that_cannot_be_run_fails(self, expect):
        ok, failed = self.check(expect)
        assert ok is False and failed

    async def test_expect_after_a_submit(self):
        page = FakePage()
        page.after_submit = {"url": "http://app.test/done", "text": "Thank you for signing up"}
        fm, client, _ = make(FakeClient(page))
        r = await fm.fill(GOOD, url=URL, submit=True,
                          expect={"text": "thank you", "url_contains": "/done", "no_errors": True})
        dumps(r)
        assert r["expect_ok"] is True and "expect_failed" not in r
        assert client.evals("outcome")[0]["needles"] == ["thank you"]

    async def test_expect_failure_names_what_failed(self):
        page = FakePage()
        page.after_submit = {"text": "That email is taken", "errors": [{"message": "That email is taken"}]}
        fm, client, _ = make(FakeClient(page))
        r = await fm.fill(GOOD, url=URL, submit=True, expect={"text": "Thank you", "no_errors": True})
        assert r["ok"] is True and r["submitted"] is True and r["expect_ok"] is False
        assert r["expect_failed"] == ["text: 'Thank you' not found", "no_errors: the page shows 1 error(s)"]
        assert r["result"]["errors"] == [{"message": "That email is taken"}]

    async def test_expect_without_submit_reads_the_page_as_filled(self):
        page = FakePage(text="Step 1 of 3")
        fm, client, _ = make(FakeClient(page))
        r = await fm.fill({"email": "a@b.c"}, url=URL, expect={"text": "step 1", "text_absent": "error"})
        assert r["expect_ok"] is True and r["submitted"] is False and "result" not in r
        assert len(client.evals("outcome")) == 1


# ---------------------------------------------------------------------------
# secrets
# ---------------------------------------------------------------------------

class TestSecrets:
    PW = "Tr0ub4dor&3 horse"

    async def test_password_is_masked_everywhere(self, caplog):
        page = FakePage()
        # A hostile page: it echoes the password in every channel it has.
        leak = self.PW
        page.fill_result = lambda it, f: {"ref": it["ref"], "ok": True, "value": it["value"]}
        page.forms[0]["fields"][2]["value"] = "old-" + leak   # a script that reports it anyway
        page.forms[0]["fields"][2].pop("empty")
        page.after_submit = {
            "url": "http://app.test/echo?pw=" + F.quote_plus(leak) + "&alt=" + F.quote(leak, safe=""),
            "title": "Hello " + leak,
            "text": f"You sent password={leak} ok",
            "errors": [{"ref": "f2", "label": "Password", "message": f"'{leak}' is too common"}],
        }
        fm, client, _ = make(FakeClient(page))
        with caplog.at_level(logging.DEBUG):
            r0 = await fm.inspect(URL)
            r = await fm.fill(dict(GOOD, Password=leak), tab=r0["tab"], submit=True,
                              expect={"text": "ok"}, screenshot="x.png")
            r2 = await fm.inspect(tab=r["tab"])
        for res in (r0, r, r2):
            assert leak not in dumps(res)
            assert F.quote_plus(leak) not in dumps(res) and F.quote(leak, safe="") not in dumps(res)
        pw = next(e for e in r["filled"] if e["ref"] == "f2")
        assert pw == {"ref": "f2", "label": "Password", "value": MASK}
        assert r["result"]["text"] == f"You sent password={MASK} ok"
        assert r["result"]["url"] == f"http://app.test/echo?pw={MASK}&alt={MASK}"
        assert r["result"]["errors"][0]["message"] == f"'{MASK}' is too common"
        # The schema never shows a password's value, only that one is there.
        f2 = next(f for f in r0["forms"][0]["fields"] if f["ref"] == "f2")
        assert "value" not in f2 and f2["filled"] is True
        # Not in a log line at any level, not in a repr.
        assert caplog.records, "debug logging is on in this test"
        assert all(leak not in rec.getMessage() and leak not in str(rec.args) for rec in caplog.records)
        assert leak not in repr(fm) and leak not in repr(fm._tabs)
        plan, _ = match_fields({"Password": leak}, F._all_fields(F._clean_schema(page.schema({}))))
        assert leak not in repr(plan)
        # It did go to the page: that is the one place it belongs.
        assert client.evals("fill")[0]["items"][2] == {"ref": "f2", "value": leak, "secret": True}

    async def test_other_values_are_never_logged_either(self, caplog):
        fm, client, _ = make()
        with caplog.at_level(logging.DEBUG):
            await fm.fill({"Full name": "Zebedee Quixote", "email": "zq@example.com"}, url=URL, submit=False)
            await fm.close()
        text = " ".join(rec.getMessage() for rec in caplog.records)
        assert "Zebedee" not in text and "zq@example.com" not in text

    async def test_a_secret_by_name_is_masked_even_as_a_text_field(self):
        page = FakePage(fields=[fld("f0", "API key", name="api_key", value="sk-live-old"),
                                fld("f1", "Card", name="cc", secret=True)])
        fm, client, _ = make(FakeClient(page))
        r = await fm.fill({"API key": "sk-live-NEW-1234", "Card": "4111111111111111"}, url=URL)
        assert [e["value"] for e in r["filled"]] == [MASK, MASK]
        assert "sk-live" not in dumps(r) and "4111" not in dumps(r)
        assert "sk-live" not in dumps(await fm.inspect(tab=r["tab"]))

    def test_short_secrets_are_masked_as_whole_words_only(self):
        s = F._Scrubber(["abc"])
        assert s.text("abc is short; abcdef and xabc stay; (abc)") == f"{MASK} is short; abcdef and xabc stay; ({MASK})"
        long = F._Scrubber(["hunter2!"])
        assert long.text("xhunter2!y") == f"x{MASK}y"
        # Structure is never rewritten, whatever the secret is.
        out = F._Scrubber(["f2"]).walk({"ref": "f2", "tab": "f2", "label": "f2", "list": [{"ref": "f2", "text": "f2"}]})
        assert out == {"ref": "f2", "tab": "f2", "label": MASK, "list": [{"ref": "f2", "text": MASK}]}

    async def test_fill_many_rows_are_scrubbed(self):
        page = FakePage()
        page.after_submit = {"text": "bad", "errors": [{"message": "password hunter2-hunter2 rejected"}]}
        fm, client, _ = make(FakeClient(page))
        r = await fm.fill_many(URL, [dict(GOOD, Password="hunter2-hunter2")])
        assert "hunter2" not in dumps(r) and MASK in r["rows"][0]["errors"][0]


# ---------------------------------------------------------------------------
# tabs, leases, lifecycle
# ---------------------------------------------------------------------------

class TestTabs:
    async def test_url_opens_a_tab_and_tab_continues_on_it(self):
        fm, client, _ = make()
        r = await fm.inspect(URL)
        tab = r["tab"]
        assert client.verbs("goto") == [{"tab_id": tab, "url": URL, "timeout_ms": F.NAV_TIMEOUT_MS}]
        r2 = await fm.fill({"email": "a@b.c"}, tab=tab)
        assert r2["tab"] == tab and len(client.verbs("goto")) == 1, "a tab call does not navigate"
        assert all(p["tab_id"] == tab for v, p in client.calls)
        r3 = await fm.inspect(URL)
        assert r3["tab"] != tab and len(client.verbs("goto")) == 2
        # Both: navigate that tab.
        r4 = await fm.inspect(URL + "?step=2", tab=tab)
        assert r4["tab"] == tab and client.verbs("goto")[-1]["url"] == URL + "?step=2"

    async def test_wizard_keeps_refs_distinct_across_pages(self):
        fm, client, _ = make()
        r = await fm.inspect(URL)
        # The next scan on this tab starts numbering after what was seen.
        await fm.inspect(tab=r["tab"])
        assert client.evals("scan")[0]["base_f"] == 0
        assert client.evals("scan")[1]["base_f"] == 7

    async def test_unknown_tab(self):
        fm, client, _ = make()
        r = await fm.fill({"a": 1}, tab="form-0000000000")
        assert r["ok"] is False and "unknown tab" in r["error"] and client.calls == []
        r = await fm.close_tab("nope")
        assert r["ok"] is False

    async def test_close_tab(self):
        fm, client, _ = make()
        r = await fm.inspect(URL)
        c = await fm.close_tab(r["tab"])
        assert c == {"ok": True, "tab": r["tab"], "closed": True}
        assert client.verbs("close_tab") == [{"tab_id": r["tab"]}]
        assert (await fm.inspect(tab=r["tab"]))["ok"] is False

    async def test_idle_tabs_are_closed_at_the_next_call(self):
        fm, client, ft = make(idle_s=60)
        old = (await fm.inspect(URL))["tab"]
        ft.t += 30
        keep = (await fm.inspect(URL))["tab"]
        ft.t += 45                                   # old: 75 s idle, keep: 45 s
        r = await fm.inspect(tab=old)
        assert r["ok"] is False and "unknown tab" in r["error"]
        assert client.verbs("close_tab") == [{"tab_id": old}]
        assert (await fm.inspect(tab=keep))["ok"] is True

    async def test_opening_a_ninth_tab_closes_the_least_recently_used(self):
        fm, client, ft = make()
        tabs = []
        for _ in range(F.MAX_TABS):
            tabs.append((await fm.inspect(URL))["tab"])
            ft.t += 1
        await fm.inspect(tab=tabs[0])               # tabs[0] is fresh again; tabs[1] is the oldest
        ft.t += 1
        ninth = (await fm.inspect(URL))["tab"]
        assert len(fm._tabs) == F.MAX_TABS
        assert client.verbs("close_tab") == [{"tab_id": tabs[1]}]
        assert tabs[0] in fm._tabs and ninth in fm._tabs and tabs[1] not in fm._tabs

    async def test_close_closes_everything_and_can_be_called_twice(self):
        fm, client, _ = make()
        a = (await fm.inspect(URL))["tab"]
        b = (await fm.inspect(URL))["tab"]
        await fm.close()
        await fm.close()
        assert sorted(p["tab_id"] for p in client.verbs("close_tab")) == sorted([a, b])
        assert fm._tabs == {}

    async def test_a_tab_the_browser_lost_is_reported_and_dropped(self):
        fm, client, _ = make()
        tab = (await fm.inspect(URL))["tab"]
        client.blank = True                          # the sidecar reclaimed it: evals hit a blank page
        r = await fm.fill({"email": "a@b.c"}, tab=tab)
        dumps(r)
        assert r["ok"] is False and "blank" in r["error"] and "tab" not in r
        assert tab not in fm._tabs

    async def test_navigation_failure_closes_a_new_tab_and_keeps_an_old_one(self):
        fm, client, _ = make()
        client.queue("goto", {"ok": False, "error": "Error: net::ERR_NAME_NOT_RESOLVED"})
        r = await fm.inspect(URL)
        assert r["ok"] is False and "ERR_NAME_NOT_RESOLVED" in r["error"] and "tab" not in r
        assert fm._tabs == {} and len(client.verbs("close_tab")) == 1
        tab = (await fm.inspect(URL))["tab"]
        client.queue("goto", {"ok": False, "error": "Error: net::ERR_CONNECTION_REFUSED"})
        r = await fm.inspect(URL, tab=tab)
        assert r["ok"] is False and r["tab"] == tab and tab in fm._tabs

    async def test_client_for_may_be_async(self):
        client = FakeClient()

        async def later():
            return client
        fm = FormManager(client_for=later, keepalive_s=0)
        assert (await fm.inspect(URL))["ok"] is True

    async def test_keepalive_touches_open_tabs_and_reaps_idle_ones(self):
        client = FakeClient()
        fm = FormManager(client_for=lambda: client, keepalive_s=0.02, idle_s=0.15)
        tab = (await fm.inspect(URL))["tab"]
        await asyncio.sleep(0.1)
        assert client.evals("ping"), "an open tab is touched so the sidecar keeps it"
        assert tab in fm._tabs
        await asyncio.sleep(0.25)
        assert fm._tabs == {} and client.verbs("close_tab") == [{"tab_id": tab}]
        await asyncio.sleep(0.05)
        assert fm._keeper is None or fm._keeper.done(), "no tabs, no task"
        await fm.close()


class TestWarm:
    async def test_no_warm_session_falls_back_and_says_so(self):
        pool = FakePool(None)
        fm, client, _ = make(pool=pool)
        r = await fm.fill({"email": "a@b.c"}, url=URL, warm=True)
        dumps(r)
        assert r["ok"] is True and r["warm"] is False
        assert r["warm_note"] == "no warm session available"
        assert pool.acquired == ["app.test"] and pool.released == []
        assert client.verbs("goto"), "the normal client did the work"
        r = await fm.inspect(URL, warm=True)
        assert r["warm"] is False and r["warm_note"] == "no warm session available"

    async def test_no_pool_at_all(self):
        fm, client, _ = make()
        r = await fm.inspect(URL, warm=True)
        assert r["ok"] and r["warm"] is False and r["warm_note"] == "no warm session available"

    async def test_a_pool_that_raises_is_a_pool_with_no_session(self):
        class Broken(FakePool):
            async def acquire(self, host):
                raise RuntimeError("pool down")
        fm, client, _ = make(pool=Broken())
        r = await fm.inspect(URL, warm=True)
        assert r["ok"] and r["warm"] is False

    async def test_warm_tab_lives_on_the_lease_and_releases_pass_on_close(self):
        warm = FakeClient()
        pool = FakePool(Lease(warm))
        fm, base, _ = make(pool=pool)
        r = await fm.fill({"email": "a@b.c"}, url=URL, warm=True)
        assert r["ok"] and r["warm"] is True and "warm_note" not in r
        assert base.calls == [] and warm.verbs("goto")
        assert pool.released == [], "the lease is held while the tab is open"
        r2 = await fm.fill({"Password": "pw-123456"}, tab=r["tab"])
        assert warm.evals("fill")[-1]["items"][0]["ref"] == "f2" and base.calls == []
        await fm.close_tab(r["tab"])
        assert pool.released == [(pool.lease, "pass")]
        assert r2["ok"]

    async def test_without_warm_the_pool_is_not_asked(self):
        pool = FakePool(Lease(FakeClient()))
        fm, client, _ = make(pool=pool)
        await fm.inspect(URL)
        assert pool.acquired == []

    async def test_wall_on_a_warm_session_releases_block(self):
        warm = FakeClient(FakePage(fields=[], submits=[]))
        warm.goto_reply = lambda p: {"ok": True, "bot_detected": True, "bot_reason": "selector:#px-captcha"}
        pool = FakePool(Lease(warm))
        fm, _, _ = make(pool=pool)
        r = await fm.inspect(URL, warm=True)
        dumps(r)
        assert r["blocked"] is True and r["reason"] == "selector:#px-captcha"
        assert "warm session was refused" in r["hint"] and r["warm_session"] == "warm-7"
        assert pool.released == [(pool.lease, "block")]

    async def test_a_wall_met_later_on_the_tab_is_remembered_until_close(self):
        warm = FakeClient()
        pool = FakePool(Lease(warm))
        fm, _, _ = make(pool=pool)
        tab = (await fm.inspect(URL, warm=True))["tab"]
        warm.goto_reply = lambda p: {"ok": True, "bot_detected": True, "bot_reason": "browser_crash"}
        r = await fm.inspect(URL, tab=tab)
        assert r["blocked"] is True and r["tab"] == tab and pool.released == []
        await fm.close()
        assert pool.released == [(pool.lease, "block")]

    async def test_transport_failure_releases_error(self):
        warm = FakeClient()
        pool = FakePool(Lease(warm))
        fm, _, _ = make(pool=pool)
        warm.queue("goto", SidecarUnavailable("goto: ConnectError: refused"))
        r = await fm.inspect(URL, warm=True)
        dumps(r)
        assert r["ok"] is False and r["error"].startswith("browser unavailable")
        assert pool.released == [(pool.lease, "error")] and fm._tabs == {}

    async def test_idle_reaping_hands_the_lease_back(self):
        pool = FakePool(Lease(FakeClient()))
        fm, _, ft = make(pool=pool, idle_s=60)
        await fm.inspect(URL, warm=True)
        ft.t += 61
        await fm.inspect()                           # any later call, even a refused one
        assert pool.released == [(pool.lease, "pass")]

    async def test_engine_lease_is_refused_and_returned(self):
        pool = FakePool(Lease(FakeClient(kind="engine")))
        fm, _, _ = make(pool=pool)
        r = await fm.inspect(URL, warm=True)
        assert r["ok"] is False and "patchright" in r["error"]
        assert len(pool.released) == 1


# ---------------------------------------------------------------------------
# fill_many
# ---------------------------------------------------------------------------

def people(n: int) -> list[dict]:
    return [{"Full name": f"Person {i}", "email": f"p{i}@example.com", "Password": f"pw-{i}-secret",
             "Plan": "Free"} for i in range(n)]


class TestFillMany:
    async def test_three_records_one_goto(self):
        page = FakePage()
        page.after_submit = {"url": "http://app.test/thanks", "text": "Thank you"}
        fm, client, _ = make(FakeClient(page))
        r = await fm.fill_many(URL, people(3), expect={"text": "thank you"})
        dumps(r)
        assert r["ok"] is True and r["total"] == 3 and r["submitted"] == 3 and r["failed"] == 0
        assert r["rows"] == [
            {"index": i, "ok": True, "submitted": True, "url": "http://app.test/thanks", "errors": [],
             "expect_ok": True} for i in range(3)]
        assert isinstance(r["elapsed_s"], float)
        assert len(client.verbs("goto")) == 1, "the sidecar's same-host cooldown is paid once"
        assert client.evals("nav") == [{"url": URL}, {"url": URL}]
        assert page.submits_seen == 3 and len(client.evals("fill")) == 3
        assert [a["items"][0]["value"] for a in client.evals("fill")] == ["Person 0", "Person 1", "Person 2"]
        assert len(client.verbs("close_tab")) == 1 and fm._tabs == {}, "the run's tab is closed"
        assert "text" not in json.dumps(r["rows"]), "rows carry no page text"

    async def test_soft_navigation_failing_falls_back_to_goto(self):
        fm, client, ft = make()
        # The in-page navigation answers "cannot" (a same-URL fragment page).
        client.queue("eval:nav", {"ok": True, "result": {"ok": False}})
        r = await fm.fill_many(URL, people(2))
        assert r["ok"] is True and len(client.verbs("goto")) == 2

    async def test_stop_on_error_stops_at_the_first_failed_row(self):
        fm, client, _ = make()
        recs = people(4)
        recs[1]["Plan"] = "Platinum"
        client.page.fill_result = lambda it, f: (
            {"ref": it["ref"], "ok": False, "error": "no option \"Platinum\"; options: Free | Pro"}
            if it["value"] == "Platinum" else {"ref": it["ref"], "ok": True, "value": "x"})
        r = await fm.fill_many(URL, recs)
        dumps(r)
        assert r["ok"] is False and r["total"] == 4 and r["submitted"] == 1 and r["failed"] == 1
        assert [row["index"] for row in r["rows"]] == [0, 1] and r["stopped_at"] == 1
        bad = r["rows"][1]
        assert bad["ok"] is False and bad["submitted"] is False
        assert bad["errors"][0] == "fields_not_filled" and "Platinum" in bad["errors"][1]
        assert client.page.submits_seen == 1, "nothing after the failure was sent"

    async def test_without_stop_on_error_every_record_runs(self):
        fm, client, _ = make()
        recs = people(4)
        recs[1].pop("email")                          # a required field left empty
        recs[2] = "not a record"
        r = await fm.fill_many(URL, recs, stop_on_error=False)
        assert [row["ok"] for row in r["rows"]] == [True, False, False, True]
        assert r["submitted"] == 2 and r["failed"] == 2 and r["ok"] is False and "stopped_at" not in r
        assert r["rows"][1]["errors"] == ["missing_required_fields: Email address"]
        assert "fields" in r["rows"][2]["errors"][0]

    async def test_limit_caps_the_run_and_says_so(self):
        fm, client, _ = make()
        r = await fm.fill_many(URL, people(5), limit=2)
        assert r["total"] == 5 and len(r["rows"]) == 2 and r["submitted"] == 2 and r["not_run"] == 3
        assert r["ok"] is True and "limit 2" in r["note"]
        assert client.page.submits_seen == 2

    async def test_records_may_be_lists_of_pairs(self):
        fm, client, _ = make()
        rec = [{"field": k, "value": v} for k, v in people(1)[0].items()]
        r = await fm.fill_many(URL, [rec])
        assert r["ok"] is True and r["submitted"] == 1

    async def test_dry_run_fills_without_submitting(self):
        fm, client, _ = make()
        r = await fm.fill_many(URL, people(2), submit=False)
        assert r["ok"] is True and r["submitted"] == 0 and client.page.submits_seen == 0
        assert all(row["ok"] and not row["submitted"] for row in r["rows"])

    @pytest.mark.parametrize("records", [None, "x", {}, []])
    async def test_bad_records_argument(self, records):
        fm, client, _ = make()
        r = await fm.fill_many(URL, records)
        dumps(r)
        assert r["ok"] is False and r["rows"] == [] and r["submitted"] == 0 and client.calls == []

    async def test_page_errors_after_a_submit_fail_the_row(self):
        page = FakePage()
        page.after_submit = {"text": "Oops", "errors": [{"label": "Email address", "message": "already registered"}]}
        fm, client, _ = make(FakeClient(page))
        r = await fm.fill_many(URL, people(2))
        assert r["failed"] == 1 and r["submitted"] == 1 and len(r["rows"]) == 1
        assert r["rows"][0] == {"index": 0, "ok": False, "submitted": True, "url": URL,
                                "errors": ["Email address: already registered"]}

    async def test_a_wall_ends_the_run(self):
        client = FakeClient(FakePage(fields=[], submits=[]))
        client.goto_reply = lambda p: {"ok": True, "bot_detected": True, "bot_reason": "keyword:access denied"}
        fm, _, _ = make(client)
        r = await fm.fill_many(URL, people(3))
        dumps(r)
        assert r["ok"] is False and r["blocked"] is True and r["total"] == 3
        assert r["rows"] == [] and r["submitted"] == 0 and r["failed"] == 0


# ---------------------------------------------------------------------------
# nothing raises
# ---------------------------------------------------------------------------

GARBAGE = [None, "nonsense", 42, [], [1, 2], {"ok": True}, {"ok": True, "result": "text"},
           {"ok": True, "result": None}, {"ok": True, "result": []},
           {"ok": True, "result": {"forms": "x", "results": 3, "schema": [], "probe": 1, "errors": "e"}},
           {"ok": True, "result": {"forms": [{"fields": [{"ref": "f0", "label": None, "type": 9,
                                                         "options": [[1], None], "value": {"a": 1}}],
                                             "submits": [{"ref": "s0", "text": None}]}]}},
           {"ok": False}, {"ok": False, "error": None}, {"result": {"ok": "yes"}}]


class TestNothingRaises:
    async def everything(self, fm: FormManager) -> list[dict]:
        out = [
            await fm.inspect(URL),
            await fm.inspect(URL, form="login", warm=True),
            await fm.fill(GOOD, url=URL),
            await fm.fill(GOOD, url=URL, submit=True, mode="human", wait_ms=200,
                          expect={"text": "x", "no_errors": True}, screenshot="a.png"),
            await fm.fill({"f0": "x"}, url=URL, submit=True, submit_ref="s0", wait_ms=200),
            await fm.fill_many(URL, people(2), wait_ms=200),
            await fm.fill_many(URL, people(2), stop_on_error=False, submit=False),
            await fm.close_tab("form-0000000000"),
        ]
        for tab in list(fm._tabs):
            out.append(await fm.fill({"email": "a@b.c"}, tab=tab, submit=True, wait_ms=200))
            out.append(await fm.close_tab(tab))
        await fm.close()
        return out

    @pytest.mark.parametrize("reply", GARBAGE, ids=[str(i) for i in range(len(GARBAGE))])
    async def test_a_client_that_answers_garbage(self, reply):
        client = FakeClient()
        client.everything = reply
        fm, _, _ = make(client)
        for r in await self.everything(fm):
            dumps(r)
            assert isinstance(r.get("ok"), bool)

    async def test_a_client_that_is_gone(self):
        client = FakeClient()
        client.everything = SidecarUnavailable("eval: ConnectError: All connection attempts failed")
        fm, _, _ = make(client)
        for r in await self.everything(fm):
            dumps(r)
            assert r["ok"] is False
        assert fm._tabs == {}

    @pytest.mark.parametrize("key", ["goto", "eval:scan", "eval:fill", "eval:submit", "eval:probe",
                                     "eval:outcome", "fill", "click", "screenshot"])
    async def test_the_transport_dying_at_any_step(self, key):
        page = FakePage()
        page.after_submit = {"url": "http://app.test/done", "text": "ok"}
        client = FakeClient(page)
        client.queue(key, SidecarUnavailable(f"{key}: ReadTimeout"))
        fm, _, _ = make(client, mode="human")
        r = await fm.fill(GOOD, url=URL, submit=True, screenshot="s.png")
        dumps(r)
        assert r["ok"] is False and r["error"].startswith("browser unavailable")
        assert fm._tabs == {}, "a tab on a dead browser is not kept"
        assert (await fm.inspect(URL))["ok"] is True, "the next call starts clean"

    @pytest.mark.parametrize("key", ["goto", "eval:scan", "eval:fill", "eval:submit", "eval:probe",
                                     "eval:outcome", "eval:nav", "close_tab"])
    async def test_one_garbage_reply_at_any_step(self, key):
        page = FakePage()
        page.after_submit = {"url": "http://app.test/done", "text": "ok"}
        client = FakeClient(page)
        client.queue(key, "<<garbage>>", {"ok": True, "result": 7})
        fm, _, _ = make(client)
        for r in (await fm.fill(GOOD, url=URL, submit=True), await fm.fill_many(URL, people(2)),
                  await fm.inspect(URL)):
            dumps(r)
            assert isinstance(r["ok"], bool)
        await fm.close()

    async def test_an_unexpected_exception_becomes_a_result(self):
        class Odd(FakeClient):
            async def call(self, verb, params, *, timeout=None):
                if verb == "eval":
                    raise ZeroDivisionError("secret-ish detail s3cret-Pass!")
                return await super().call(verb, params, timeout=timeout)
        fm, _, _ = make(Odd())
        r = await fm.fill(GOOD, url=URL)
        dumps(r)
        assert r == {"ok": False, "error": "form tool failed: ZeroDivisionError"}

    async def test_cancellation_propagates(self):
        class Slow(FakeClient):
            async def call(self, verb, params, *, timeout=None):
                if verb == "goto":
                    await asyncio.sleep(30)
                return await super().call(verb, params, timeout=timeout)
        fm, _, _ = make(Slow())
        task = asyncio.ensure_future(fm.inspect(URL))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


class TestScripts:
    def test_every_script_names_itself_and_carries_parseable_arguments(self):
        js = F._script("fill", {"items": [{"ref": "f0", "value": "a\nb'\"</script>"}]}, F._JS_FILL, is_async=True)
        kind, args = parse_script(js)
        assert kind == "fill" and args["items"][0]["value"] == "a\nb'\"</script>"
        assert js.startswith("/* sio:fill */\n(async () => {\n") and js.endswith("})()")
        assert js.isascii()

    def test_module_source_is_ascii(self):
        import pathlib
        assert pathlib.Path(F.__file__).read_bytes().isascii()
        assert pathlib.Path(__file__).read_bytes().isascii()

    def test_real_clock_is_the_default(self):
        fm = FormManager(client_for=lambda: None)
        assert fm._clock is time.monotonic and fm._sleep is asyncio.sleep
