"""Scripted stand-ins for the browser and the form tools, for the site-login
tests. ``FakeSite`` is a site as a state machine; ``FakeClient`` and
``FakeForms`` are the two seams :class:`searchio.login.LoginManager` talks to.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from searchio.login import _LOGIN_LINK_JS
from searchio.net import credstore
from searchio.net.login_handoff import PAGE_FACTS_JS

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"


class FakeSite:
    def __init__(self, *, mode: str = "one", host: str = "club.test", user: str = "ann@club.test",
                 password: str = "pw-RIGHT-SECRET-0001", totp: str = "", pre_captcha: bool = False,
                 challenge: str = "", home_link: bool = True, login_redirects_when_in: bool = True) -> None:
        self.mode, self.host, self.user, self.password, self.totp = mode, host, user, password, totp
        self.pre_captcha, self.challenge, self.home_link = pre_captcha, challenge, home_link
        self.login_redirects_when_in = login_redirects_when_in
        self.base = f"https://{host}"
        self.page = "blank"
        self.signed_in = False       # the SERVER's view of the browser's session
        self.cookie = False          # the browser holds a session cookie (maybe a dead one)
        self.error = ""
        self.user_ok = False
        self.posts = self.user_posts = self.otp_posts = 0
        self.typed: list[str] = []   # every value a fill sent to the page
        self.gotos: list[str] = []
        self.closed = False
        self.fail_fill: Exception | None = None

    # -- the server -----------------------------------------------------------

    def expire(self) -> None:
        self.signed_in = False

    def goto(self, url: str) -> None:
        self.gotos.append(url)
        path = urlsplit(url).path.rstrip("/") or "/"
        self.error = ""
        if path == "/":
            self.page = "home"
        elif path in ("/login", "/members"):
            if self.signed_in and (path == "/members" or self.login_redirects_when_in):
                self.page = "members"
            else:
                self.page = "login"
        else:
            self.page = "home"

    def submit(self, values: dict[str, str]) -> None:
        self.typed.extend(values.values())
        if self.page == "login" and self.mode == "two":
            self.user_posts += 1
            self.user_ok = values.get("f1") == self.user
            self.page = "password"
        elif self.page in ("login", "password"):
            self.posts += 1
            ok = values.get("f2", values.get("f3")) == self.password and (
                self.user_ok if self.page == "password" else values.get("f1") == self.user)
            if not ok:
                self.error = "Invalid email or password."
            elif self.challenge:
                self.page = "challenge"
            elif self.mode == "totp":
                self.page = "otp"
            else:
                self.signed_in = self.cookie = True
                self.page = "members"
        elif self.page == "otp":
            self.otp_posts += 1
            if self.totp and values.get("f4") == credstore.totp(self.totp):
                self.signed_in = self.cookie = True
                self.page = "members"
            else:
                self.error = "That code is not right."

    def human_signs_in(self) -> None:
        self.signed_in = self.cookie = True
        self.page = "members"

    # -- what the browser shows -------------------------------------------------

    def url(self) -> str:
        return self.base + {"home": "/", "login": "/login", "password": "/login/password",
                            "otp": "/login/totp", "members": "/members", "challenge": "/login",
                            "blank": "/"}[self.page]

    def facts(self) -> dict[str, Any] | None:
        if self.page == "blank":
            return None
        text = {"home": "Welcome to the club. Sign in", "login": "Sign in", "password": "Enter your password",
                "otp": "Enter the code from your authenticator app.", "members": "Members area Sign out",
                "challenge": self.challenge}[self.page]
        return {"url": self.url(), "ready": "complete", "ua": UA,
                "password": self.page == "password" or (self.page == "login" and self.mode != "two"),
                "otp": self.page == "otp", "text": (text + " " + self.error).strip()}

    def cookies(self) -> list[dict]:
        out = [{"name": "prefs", "value": "x1", "domain": self.host, "path": "/", "expires": -1},
               {"name": "other", "value": "elsewhere", "domain": ".tracker.test", "path": "/", "expires": -1}]
        if self.cookie:
            out.append({"name": "sid", "value": "session-token-1", "domain": "." + self.host, "path": "/",
                        "expires": -1, "httpOnly": True})
        return out

    def schema(self) -> dict[str, Any]:
        forms: list[dict] = []
        if self.page == "login":
            fields = [{"ref": "f1", "label": "Email", "name": "username", "type": "email", "required": True}]
            if self.mode != "two":
                fields.append({"ref": "f2", "label": "Password", "name": "password", "type": "password",
                               "required": True})
            forms = [{"form": 0, "action": "/login", "method": "post", "fields": fields,
                      "submits": [{"ref": "s1", "text": "Next" if self.mode == "two" else "Sign in"}]}]
        elif self.page == "password":
            forms = [{"form": 0, "action": "/login/password", "method": "post",
                      "fields": [{"ref": "f3", "label": "Password", "name": "password", "type": "password"}],
                      "submits": [{"ref": "s2", "text": "Sign in"}]}]
        elif self.page == "otp":
            forms = [{"form": 0, "action": "/login/totp", "method": "post",
                      "fields": [{"ref": "f4", "label": "Code", "name": "otp", "type": "text"}],
                      "submits": [{"ref": "s3", "text": "Verify"}]}]
        elif self.page == "home":
            forms = [{"form": 0, "action": "/search", "method": "get",
                      "fields": [{"ref": "f9", "label": "Search", "name": "q", "type": "search"}],
                      "submits": [{"ref": "s9", "text": "Search"}]}]
        return {"ok": True, "tab": "form-1", "url": self.url(), "title": self.page, "forms": forms,
                "loose_fields": [], "captcha": bool(self.pre_captcha and self.page == "login"),
                "iframes_cross_origin": 0}


class FakeClient:
    """The sidecar client: the verbs a sign-in uses, answered by the site."""

    def __init__(self, site: FakeSite, *, kind: str = "patchright", boot_error: str = "") -> None:
        self.site, self.kind, self.boot_error = site, kind, boot_error
        self.verbs: list[str] = []
        self.autostart = True
        self.closed = False

    async def backend_kind(self) -> str:
        return self.kind

    async def user_agent(self) -> str:
        return UA

    async def call(self, verb: str, params: dict, *, timeout: float | None = None) -> dict:
        self.verbs.append(verb)
        site = self.site
        if verb == "new_tab":
            return {"ok": False, "error": self.boot_error} if self.boot_error else {"ok": True}
        if verb == "goto":
            site.goto(params["url"])
            return {"ok": True, "url": site.url()}
        if verb == "eval":
            if params["js"] == PAGE_FACTS_JS:
                facts = site.facts()
                if facts is None:
                    return {"ok": False, "blank_page": True, "error": "blank"}
                return {"ok": True, "result": facts}
            if params["js"] == _LOGIN_LINK_JS:
                return {"ok": True, "result": site.base + "/login" if site.home_link and site.page == "home" else ""}
            return {"ok": True, "result": None}
        if verb == "cookies_get":
            return {"ok": True, "cookies": site.cookies()}
        if verb == "storage_state_get":
            return {"ok": True, "storage_state": {
                "cookies": site.cookies(),
                "origins": [{"origin": site.base, "localStorage": [{"name": "k", "value": "v"}]},
                            {"origin": "https://tracker.test", "localStorage": [{"name": "t", "value": "1"}]}]}}
        if verb == "close_tab":
            site.page = "blank"
            return {"ok": True}
        return {"ok": True}

    async def close(self) -> None:
        self.closed = True
        self.site.closed = True


class FakeForms:
    """The form tools: ``inspect`` and ``fill`` on the site's current page."""

    def __init__(self, site: FakeSite) -> None:
        self.site = site
        self.fills: list[dict] = []
        self.closed = False

    async def inspect(self, url: str = "", *, tab: str = "", **_: Any) -> dict:
        if url:
            self.site.goto(url)
        return self.site.schema()

    async def fill(self, fields: dict, *, tab: str = "", submit: bool = False, submit_ref: str = "",
                   mode: str = "", wait_ms: int = 0, **_: Any) -> dict:
        self.fills.append({"keys": sorted(fields), "submit": submit, "submit_ref": submit_ref, "mode": mode})
        if self.site.fail_fill is not None:
            raise self.site.fail_fill
        if submit:
            self.site.submit(dict(fields))
        return {"ok": True, "tab": tab, "submitted": bool(submit), "filled": [],
                "captcha": self.site.page == "challenge" and "captcha" in self.site.challenge.lower()}

    async def close(self) -> None:
        self.closed = True
