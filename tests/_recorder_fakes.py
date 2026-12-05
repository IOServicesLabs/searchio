"""A scripted browser for the recorded-flow tests.

``Browser`` plays the sidecar: it records every ``(verb, params)`` and
answers the page scripts of :mod:`searchio.flows` and :mod:`searchio.forms`
from a small site model (pages, elements, what a click does). The page
scripts themselves prove out only in a real browser (the live run); what
these fakes let the tests pin is everything decided in Python.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Callable

from searchio.flows import FlowManager, FlowStore, format_locator
from searchio.forms import FormManager

_MARK = re.compile(r"^/\* sio:([\w-]+) \*/")
_ARGS = re.compile(r"^const ARGS = (.*);$", re.M)
_SEL = re.compile(r'data-sio-flow="(\w+)"')
_NOT_TYPED = {"checkbox", "radio", "file", "select"}


def parse_script(js: str) -> tuple[str, dict]:
    if js == "1":
        return "ping", {}
    m = _MARK.match(js)
    assert m, "every script starts with its marker comment"
    a = _ARGS.search(js)
    assert a, "every script carries its arguments on one line"
    return m.group(1), json.loads(a.group(1))


class El:
    """One element: the locators it answers to and what acting on it does."""

    def __init__(self, *locs: str, type: str = "", label: str = "", name: str = "",
                 click: Callable[["Browser"], None] | None = None,
                 enter: Callable[["Browser"], None] | None = None,
                 disabled: bool = False, checked: bool = False, text: str = "") -> None:
        self.locs = list(locs)
        self.type = type
        self.label = label
        self.name = name
        self.on_click = click
        self.on_enter = enter
        self.disabled = disabled
        self.checked = checked
        self.text = text
        self.value = ""
        self.ref = ""

    def fits(self, kind: str) -> bool:
        t = self.type
        if not kind:
            return True
        if kind == "typable":
            return bool(t) and t not in _NOT_TYPED and t != "button"
        if kind == "text":
            return bool(t) and t != "password" and t not in _NOT_TYPED and t != "button"
        if kind.startswith("="):
            return t == kind[1:]
        return t == kind


class Page:
    def __init__(self, url: str, title: str, els: list[El], *, text: str = "", html: str = "") -> None:
        self.url, self.title, self.els = url, title, els
        self.text = text or title
        self.html = html or (f"<html><head><title>{title}</title></head><body><h1>{title}</h1>"
                             f"<p>{self.text}</p><p>{'Plain words about the page. ' * 12}</p></body></html>")
        self.errors: list[dict] = []
        self.captcha = False
        for i, el in enumerate(e for e in els if e.type and e.type != "button"):
            el.ref = f"f{i + 1}"


class Browser:
    """The sidecar side: verbs and page scripts, answered from the pages."""

    def __init__(self, pages: list[Page], kind: str = "patchright") -> None:
        self.pages = {p.url: p for p in pages}
        self.kind = kind
        self.page: Page | None = None
        self.t0 = 0
        self.calls: list[tuple[str, dict]] = []
        self.marked: El | None = None
        self.typed: list[tuple[str, str]] = []   # (the field's first locator, the text) per fill
        self.closed = False
        self.mouse_fails = False

    # -- what a test reads back ----------------------------------------------

    def verbs(self, verb: str) -> list[dict]:
        return [p for v, p in self.calls if v == verb]

    def evals(self, kind: str) -> list[dict]:
        return [parse_script(p["js"])[1] for v, p in self.calls
                if v == "eval" and parse_script(p["js"])[0] == kind]

    def sent(self) -> str:
        """Everything that went to the browser, as one string."""
        return json.dumps(self.calls, default=str)

    # -- the site ---------------------------------------------------------------

    def go(self, url: str) -> bool:
        base = url.split("?", 1)[0]
        page = self.pages.get(url) or self.pages.get(base)
        if page is None:
            return False
        self.page = page
        page.url = url
        self.t0 += 1
        self.marked = None
        return True

    def _locate(self, args: dict) -> dict:
        page = self.page
        out: dict[str, Any] = {"url": page.url, "title": page.title, "ready": "complete",
                               "t0": self.t0, "found": -1}
        first = None
        hit = None
        for i, loc in enumerate(args["locators"]):
            text = format_locator({k: v for k, v in loc.items() if k != "nth"})
            m = [e for e in page.els if text in e.locs and e.fits(args.get("kind") or "")]
            if not m:
                continue
            if "nth" in loc:
                if loc["nth"] < len(m):
                    hit = (i, m[loc["nth"]], len(m))
                    break
                continue
            if len(m) == 1:
                hit = (i, m[0], 1)
                break
            if first is None:
                first = (i, m[0], len(m))
        hit = hit or first
        if hit is None:
            return out
        i, el, n = hit
        out.update({"found": i, "n": n, "tag": "input" if el.type else "a", "type": "" if el.type == "button" else el.type,
                    "frame": False, "disabled": el.disabled})
        if not args.get("mark"):
            return out
        self.marked = el
        if el.ref:
            out["ref"] = el.ref
            out["hi_f"], out["hi_s"] = 50, 5
        if el.type in ("checkbox", "radio"):
            out["checked"] = el.checked
        return out

    def _press(self, el: El) -> None:
        if el.type in ("checkbox", "radio"):
            el.checked = True if el.type == "radio" else not el.checked
        if el.on_click is not None:
            el.on_click(self)

    def _schema(self) -> dict:
        page = self.page
        fields = [{"ref": e.ref, "label": e.label, "type": e.type, "name": e.name}
                  for e in page.els if e.ref]
        submits = [{"ref": f"s{i}", "text": e.text or e.label} for i, e in enumerate(page.els) if e.type == "button"]
        return {"url": page.url, "title": page.title,
                "forms": [{"form": 0, "id": "", "name": "", "action": page.url, "method": "post",
                           "fields": fields, "submits": submits}],
                "loose": None, "captcha": page.captcha, "xo": 0, "truncated": False, "missing": False,
                "hi_f": 50, "hi_s": 5}

    # -- the sidecar ----------------------------------------------------------

    async def backend_kind(self) -> str:
        return self.kind

    async def close(self) -> None:
        self.closed = True

    async def call(self, verb: str, params: dict, *, timeout: float | None = None) -> dict:
        self.calls.append((verb, copy.deepcopy(params)))
        tab = params.get("tab_id")
        if verb == "goto":
            if not self.go(params["url"]):
                return {"ok": False, "tab_id": tab, "error": "Error: Page.goto: net::ERR_NAME_NOT_RESOLVED"}
            return {"ok": True, "tab_id": tab, "url": self.page.url, "status": 200, "title": self.page.title,
                    "final_url": self.page.url, "text": "x" * 4000}
        if verb in ("new_tab", "close_tab", "screenshot"):
            return {"ok": True, "tab_id": tab}
        if self.page is None:
            return {"ok": False, "tab_id": tab, "result": None, "blank_page": True,
                    "error": "script ran against a blank tab"}
        page = self.page
        if verb == "read_html":
            return {"ok": True, "tab_id": tab, "html": page.html, "url": page.url}
        if verb == "click":
            if self.mouse_fails:
                return {"ok": False, "tab_id": tab, "error": "Timeout 8000ms exceeded"}
            assert _SEL.search(params["selector"]) and self.marked is not None
            self._press(self.marked)
            return {"ok": True, "tab_id": tab}
        if verb == "fill":
            assert _SEL.search(params["selector"]) and self.marked is not None
            el = self.marked
            value = params["value"]
            enter = value.endswith("\n")
            el.value = value[:-1] if enter else value
            self.typed.append((el.locs[0], el.value))
            if enter and el.on_enter is not None:
                el.on_enter(self)
            return {"ok": True, "tab_id": tab}
        assert verb == "eval", verb
        kind, args = parse_script(params["js"])
        if kind == "ping":
            result: Any = 1
        elif kind == "probe":
            result = {"url": page.url, "ready": "complete", "t0": self.t0, "sig": f"{page.url}|{self.t0}"}
        elif kind == "nav":
            self.go(args.get("url") or page.url)
            result = {"ok": True}
        elif kind == "outcome":
            low = page.text.lower()
            result = {"url": page.url, "title": page.title, "text": page.text[: args["text_max"]],
                      "errors": copy.deepcopy(page.errors), "captcha": page.captcha,
                      "has": [n.lower() in low for n in args["needles"]]}
        elif kind == "scan":
            result = self._schema()
        elif kind == "fill":
            item = args["items"][0]
            el = next(e for e in page.els if e.ref == item["ref"])
            el.value = item["value"]
            self.typed.append((el.locs[0], el.value))
            result = {"results": [{"ref": item["ref"], "ok": True, "value": "***"}],
                      "schema": self._schema(), "errors": []}
        elif kind == "flow-locate":
            result = self._locate(args)
        elif kind == "flow-act":
            el = self.marked
            if el is None:
                result = {"ok": False, "error": "gone"}
            elif args["op"] == "len":
                result = {"ok": True, "len": len(el.value)}
            else:
                if args["op"] == "click":
                    self._press(el)
                elif el.on_enter is not None:
                    el.on_enter(self)
                result = {"ok": True}
        elif kind == "flow-scroll":
            result = {"ok": True}
        else:
            raise AssertionError(f"a page script the fake does not know: {kind}")
        return {"ok": True, "tab_id": tab, "result": result}


class FakeTime:
    def __init__(self) -> None:
        self.t = 1000.0

    def clock(self) -> float:
        return self.t

    async def sleep(self, s: float) -> None:
        self.t += s


def manager(browser: Browser, root, **kw) -> tuple[FlowManager, FormManager, FakeTime]:
    """A flow manager on a scripted browser and a clock that does not wait."""
    ft = FakeTime()
    fm = FormManager(client_for=lambda: browser, clock=ft.clock, sleep=ft.sleep, keepalive_s=0)
    kw.setdefault("pace", 0.0)
    kw.setdefault("wait_ms", 1000)
    mgr = FlowManager(store=FlowStore(root), forms=lambda: fm, headed=kw.pop("headed", None),
                      clock=ft.clock, sleep=ft.sleep, rng=lambda: 0.5, **kw)
    return mgr, fm, ft


# -- a small shop: search, sign-in with a one-time code ---------------------------

SHOP = "https://shop.test"
PASSWORD = "hunter2-Zebra!"
CODE = "492817"

RESULTS_HTML = (
    "<html><head><title>Results</title></head><body><h1>Results</h1>"
    "<p>Three parts fit the words you typed into the search box of the shop.</p><ul>"
    "<li>Steel bolt, zinc plated, sold in boxes of fifty pieces for workshops.</li>"
    "<li>Brass bolt with a slotted head, for boats and for wet rooms.</li>"
    "<li>Bolt case with twelve trays and a lid that locks on both sides.</li></ul>"
    "<p>" + "The shop ships every part the next working day. " * 6 + "</p></body></html>")


def shop() -> Browser:
    box_locs = ("role=searchbox[Search the catalog]", "label=Search the catalog", "name=q", "id=q")

    def search(b: Browser) -> None:
        b.go(f"{SHOP}/results?q=" + b.pages[f"{SHOP}/search"].els[0].value.replace(" ", "+"))

    def sign_in(b: Browser) -> None:
        user, pw = b.pages[f"{SHOP}/login"].els[:2]
        if pw.value == PASSWORD and user.value:
            b.go(f"{SHOP}/login/code")
        else:
            page = b.pages[f"{SHOP}/login"]
            page.text = "Sign in. Wrong email or password"
            b.t0 += 1

    def verify(b: Browser) -> None:
        if b.pages[f"{SHOP}/login/code"].els[0].value == CODE:
            b.pages[f"{SHOP}/account"].text = "Welcome " + b.pages[f"{SHOP}/login"].els[0].value
            b.go(f"{SHOP}/account")

    return Browser([
        Page(f"{SHOP}/search", "Search", [
            El(*box_locs, type="search", label="Search the catalog", name="q", enter=search),
            El("role=button[Search]", "text=Search", type="button", text="Search", click=search),
        ]),
        Page(f"{SHOP}/results", "Results", [El(*box_locs, type="search", label="Search the catalog", name="q")],
             text="3 results", html=RESULTS_HTML),
        Page(f"{SHOP}/login", "Sign in", [
            El("role=textbox[Email]", "label=Email", "name=username", "css=form > p:nth-of-type(1) > input",
               type="email", label="Email", name="username"),
            El("label=Password", "name=password", type="password", label="Password", name="password"),
            El("role=button[Sign in]", "text=Sign in", type="button", text="Sign in", click=sign_in),
        ], text="Sign in"),
        Page(f"{SHOP}/login/code", "Enter your code", [
            El("role=textbox[Verification code]", "name=code", "css=form > p:nth-of-type(1) > input",
               type="text", label="Verification code", name="code"),
            El("role=button[Verify]", "text=Verify", type="button", text="Verify", click=verify),
        ], text="We sent you a code"),
        Page(f"{SHOP}/account", "Account", [], text="Welcome"),
    ])


def search_flow() -> dict:
    box = ["role=searchbox[Search the catalog]", "label=Search the catalog", "name=q"]
    return {
        "schema": 1, "name": "shop-search", "start_url": f"{SHOP}/search",
        "parameters": [{"name": "query", "default": "widget"}],
        "steps": [
            {"action": "goto", "url": f"{SHOP}/search"},
            {"action": "type", "target": {"label": "Search the catalog", "type": "search", "locators": box},
             "value": "{{query}}", "page": f"{SHOP}/search"},
            {"action": "press", "target": {"label": "Search the catalog", "type": "search", "locators": box},
             "key": "Enter", "page": f"{SHOP}/search", "expect": {"url": f"{SHOP}/results"}},
        ],
    }


def login_flow() -> dict:
    return {
        "schema": 1, "name": "shop-login", "start_url": f"{SHOP}/login",
        "parameters": [{"name": "username"}, {"name": "password", "secret": True},
                       {"name": "totp", "secret": True}],
        "steps": [
            {"action": "goto", "url": f"{SHOP}/login"},
            {"action": "type", "target": {"label": "Email", "type": "email",
                                          "locators": ["role=textbox[Email]", "name=username"]},
             "value": "{{username}}"},
            {"action": "type", "target": {"label": "Password", "type": "password",
                                          "locators": ["label=Password", "name=password"]},
             "value": "{{password}}"},
            {"action": "click", "target": {"label": "Sign in", "type": "button",
                                           "locators": ["role=button[Sign in]", "text=Sign in"]},
             "expect": {"url": f"{SHOP}/login/code"}},
            {"action": "type", "target": {"label": "Verification code", "type": "text",
                                          "locators": ["role=textbox[Verification code]", "name=code",
                                                       "css=form > p:nth-of-type(1) > input"]},
             "value": "{{totp}}"},
            {"action": "click", "target": {"label": "Verify", "type": "button",
                                           "locators": ["role=button[Verify]", "text=Verify"]},
             "expect": {"url": f"{SHOP}/account"}},
        ],
    }
