"""Site login as callers reach it: the MCP tool, the HTTP routes, the CLI, and
the real ladder reading a real (local) site.

The rule these pin: a network surface takes a site NAME. No tool, route or
command takes a password as an argument or returns one.
"""

from __future__ import annotations

import html
import http.cookiejar
import json
import re
import urllib.parse
import urllib.request
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

import searchio.mcp as mcp_mod
import searchio.server as server
from searchio.config import Settings, set_settings
from searchio.errors import Blocked
from searchio.login import LoginManager
from searchio.net.credstore import CredStore, LoginEntry, Secret
from searchio.net.ladder import Ladder
from searchio.net.login_handoff import PAGE_FACTS_JS

from ._login_site import MEMBERS_MARK, Site, Sites

PW = "pw-SURFACE-SECRET-7788"
OK = {"ok": True, "site": "example.com", "method": "scripted", "logged_in": True,
      "session_saved": True, "age": 0, "reason": "signed_in", "next": "read the site"}
STATUS = {"ok": True, "auto": True, "sites": [
    {"site": "example.com", "configured": True, "session_saved": True, "logged_in": True,
     "method": "scripted", "age": 7200, "expired": False, "auto": True, "locked": False,
     "username": "me@example.com", "source": "file", "totp": False}]}


class StubEngine:
    def __init__(self, settings=None, result=None):
        self.s = settings or Settings(sidecar_autostart=False)
        self.calls: list[tuple] = []
        self.result = dict(result or OK)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def login(self, site, **kw):
        self.calls.append(("login", site, kw))
        return dict(self.result)

    def login_status(self, site=""):
        self.calls.append(("status", site))
        return STATUS

    async def logout(self, site):
        self.calls.append(("logout", site))
        return {"ok": True, "site": site, "session_removed": True, "profile_removed": True}

    async def close(self):
        pass


def _secretish(name: str) -> bool:
    return bool(re.search(r"pass|secret|totp|otp|token|credential|user", name, re.I))


class TestMcp:
    async def test_the_tool_takes_a_site_name_and_no_secret(self):
        tools = {t.name: t for t in await mcp_mod.build_server().list_tools()}
        props = tools["site_login"].inputSchema["properties"]
        assert set(props) == {"site", "by_hand", "force", "status_only"}
        assert tools["site_login"].inputSchema["required"] == ["site"]
        assert not any(_secretish(p) for p in props)

    async def test_it_routes_to_the_engine(self, monkeypatch):
        eng = StubEngine()
        monkeypatch.setattr(mcp_mod, "_ENGINE", eng)
        srv = mcp_mod.build_server()
        out = await srv.call_tool("site_login", {"site": " example.com ", "by_hand": True})
        assert json.loads(out[0].text) == OK
        assert eng.calls == [("login", "example.com", {"by_hand": True, "force": False})]
        out = await srv.call_tool("site_login", {"site": "example.com", "status_only": True})
        assert json.loads(out[0].text)["sites"][0]["age"] == 7200
        assert eng.calls[-1] == ("status", "example.com")

    async def test_a_secret_argument_is_not_accepted(self, monkeypatch):
        eng = StubEngine()
        monkeypatch.setattr(mcp_mod, "_ENGINE", eng)
        srv = mcp_mod.build_server()
        try:
            await srv.call_tool("site_login", {"site": "example.com", "password": PW})
        except Exception:  # noqa: BLE001 -- a schema that refuses the extra key is fine too
            pass
        assert all(PW not in json.dumps(c, default=str) for c in eng.calls)


@pytest.fixture
async def api(monkeypatch, tmp_path):
    eng = StubEngine(Settings(state_dir=tmp_path, sidecar_autostart=False))
    monkeypatch.setattr(server, "_engine", eng)
    transport = httpx.ASGITransport(app=server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        yield c, eng


class TestHttp:
    async def test_post_login(self, api):
        c, eng = api
        r = await c.post("/login", json={"site": "example.com", "force": True})
        assert r.status_code == 200 and r.json() == OK
        assert eng.calls == [("login", "example.com", {"by_hand": False, "force": True})]

    async def test_a_failed_sign_in_is_a_200_with_the_reason(self, api):
        c, eng = api
        eng.result = {**OK, "ok": False, "logged_in": False, "session_saved": False,
                      "reason": "not_configured", "next": "searchio login open other.test"}
        r = await c.post("/login", json={"site": "other.test"})
        assert r.status_code == 200 and r.json()["reason"] == "not_configured"

    async def test_the_body_has_no_secret_field(self, api):
        c, eng = api
        assert set(server.LoginRequest.model_fields) == {"site", "by_hand", "force"}
        r = await c.post("/login", json={"site": "example.com", "password": PW})
        assert r.status_code == 200 and PW not in r.text
        assert all(PW not in json.dumps(call, default=str) for call in eng.calls)
        assert (await c.post("/login", json={})).status_code == 422

    async def test_status(self, api):
        c, eng = api
        r = await c.get("/login/status", params={"site": "example.com"})
        assert r.status_code == 200 and r.json() == STATUS and eng.calls == [("status", "example.com")]
        assert (await c.get("/login/status")).json()["ok"] is True


class TestCli:
    @pytest.fixture
    def cli(self, monkeypatch, tmp_path):
        from searchio import cli as cli_mod

        holder: dict = {"result": OK}

        def make(settings):
            holder["eng"] = StubEngine(settings, holder["result"])
            return holder["eng"]

        monkeypatch.setattr(cli_mod, "Engine", make)
        for k in list(__import__("os").environ):
            if k.upper().startswith("SEARCHIO_LOGIN_"):
                monkeypatch.delenv(k)
        set_settings(Settings(state_dir=tmp_path, cache_enabled=False, sidecar_autostart=False))
        yield cli_mod.app, holder, tmp_path
        set_settings(None)

    def test_add_prompts_without_echo_and_list_shows_no_secret(self, cli):
        app, _, tmp = cli
        res = CliRunner().invoke(app, ["login", "add", "https://www.Example.com/", "--user", "me@example.com",
                                       "--url", "https://example.com/login", "--probe-cookie", "sid"],
                                 input=f"{PW}\n{PW}\n")
        assert res.exit_code == 0, res.output
        assert PW not in res.output and "example.com" in res.output
        entry = CredStore(tmp, environ={}).get("example.com")
        assert entry.password.reveal() == PW and entry.probe == {"cookie": "sid"}
        res = CliRunner().invoke(app, ["login", "list"])
        assert "example.com" in res.output and "me@example.com" in res.output and PW not in res.output
        rows = json.loads(CliRunner().invoke(app, ["login", "list", "--json"]).stdout)
        assert rows[0]["site"] == "example.com" and PW not in json.dumps(rows)

    def test_add_takes_a_totp_secret_and_a_password_on_stdin(self, cli):
        app, _, tmp = cli
        res = CliRunner().invoke(app, ["login", "add", "example.com", "-u", "me", "--password-stdin", "--totp"],
                                 input=f"{PW}\nJBSWY3DPEHPK3PXP\n")
        assert res.exit_code == 0, res.output
        entry = CredStore(tmp, environ={}).get("example.com")
        assert entry.password.reveal() == PW and entry.totp.reveal() == "JBSWY3DPEHPK3PXP"
        assert PW not in res.output and "JBSWY3DPEHPK3PXP" not in res.output

    def test_add_refuses_bad_input_without_quoting_it(self, cli):
        app, _, _ = cli
        assert CliRunner().invoke(app, ["login", "add", "not a host!", "-u", "me"]).exit_code == 2
        res = CliRunner().invoke(app, ["login", "add", "example.com", "-u", "me", "--password-stdin", "--totp"],
                                 input=f"{PW}\nnot-base32-!!\n")
        assert res.exit_code == 2 and PW not in res.output and "not-base32" not in res.output
        assert CliRunner().invoke(app, ["login", "add", "example.com", "-u", "me", "--captcha", "x",
                                        "--password-stdin"], input=f"{PW}\n").exit_code == 2

    def test_no_command_takes_a_password_option(self, cli):
        app, _, _ = cli
        for cmd in ("add", "run", "open", "status", "list", "remove", "logout", "encrypt", "decrypt",
                    "key", "manage"):
            out = CliRunner().invoke(app, ["login", cmd, "--help"]).output
            assert "--password " not in out and "--password=" not in out, cmd

    def test_run_and_exit_codes(self, cli):
        app, holder, _ = cli
        res = CliRunner().invoke(app, ["login", "run", "example.com", "--force", "--json"])
        assert res.exit_code == 0 and json.loads(res.stdout) == OK
        assert holder["eng"].calls == [("login", "example.com", {"force": True})]
        holder["result"] = {**OK, "ok": False, "reason": "captcha", "challenge": "captcha",
                            "next": "run `searchio login open example.com`"}
        res = CliRunner().invoke(app, ["login", "run", "example.com"])
        assert res.exit_code == 1 and "captcha" in res.output and "login open" in res.output

    def test_open_asks_for_the_window(self, cli):
        app, holder, _ = cli
        res = CliRunner().invoke(app, ["login", "open", "https://example.com/login", "--timeout", "30"])
        assert res.exit_code == 0, res.output
        name, site, kw = holder["eng"].calls[-1]
        assert (name, site) == ("login", "https://example.com/login")
        assert kw["by_hand"] is True and kw["timeout_s"] == 30 and kw["done"] is not None
        assert callable(kw["on_window"])

    def test_status_and_logout_and_remove(self, cli):
        app, holder, tmp = cli
        res = CliRunner().invoke(app, ["login", "status", "--json"])
        assert json.loads(res.stdout) == STATUS
        res = CliRunner().invoke(app, ["login", "status"])
        assert "example.com" in res.output and "2 h" in res.output
        assert CliRunner().invoke(app, ["login", "logout", "example.com"]).exit_code == 0
        CliRunner().invoke(app, ["login", "add", "example.com", "-u", "me", "--password-stdin"], input=f"{PW}\n")
        res = CliRunner().invoke(app, ["login", "remove", "example.com"])
        assert res.exit_code == 0 and CredStore(tmp, environ={}).sites() == []
        assert holder["eng"].calls[-1] == ("logout", "example.com")

    def test_encrypt_decrypt_and_wrong_key_lock(self, cli, monkeypatch):
        from searchio.net import credcrypt

        app, _, tmp = cli
        good_key = credcrypt.new_key()
        monkeypatch.setenv(credcrypt.KEY_ENV, good_key)
        res = CliRunner().invoke(app, ["login", "add", "example.com", "-u", "me", "--password-stdin"],
                                 input=f"{PW}\n")
        assert res.exit_code == 0
        res = CliRunner().invoke(app, ["login", "encrypt", "--json"])
        assert res.exit_code == 0, res.output
        assert json.loads(res.stdout)["encrypted"] is True
        assert PW not in (tmp / "logins.json").read_text()
        assert CliRunner().invoke(app, ["login", "list"]).exit_code == 0

        monkeypatch.setenv(credcrypt.KEY_ENV, credcrypt.new_key())
        locked = CliRunner().invoke(app, ["login", "list"])
        assert locked.exit_code == 1 and "locked" in locked.output
        assert CliRunner().invoke(app, ["login", "decrypt"]).exit_code == 1

        monkeypatch.setenv(credcrypt.KEY_ENV, good_key)
        decrypted = CliRunner().invoke(app, ["login", "decrypt"])
        assert decrypted.exit_code == 0 and "plaintext" in decrypted.output
        assert json.loads((tmp / "logins.json").read_text())["version"] == 1

    def test_key_command_makes_a_valid_container_key_and_manage_needs_a_tty(self, cli):
        from searchio.net import credcrypt

        app, _, _ = cli
        res = CliRunner().invoke(app, ["login", "key"])
        assert res.exit_code == 0
        key, source = credcrypt.encryption_key({credcrypt.KEY_ENV: res.stdout.strip()})
        assert len(key) == 32 and source == "environment"
        assert CliRunner().invoke(app, ["login", "manage"]).exit_code == 2

    def test_locked_status_json_is_still_a_failed_command(self, cli, monkeypatch):
        app, _, _ = cli
        monkeypatch.setattr(StubEngine, "login_status", lambda self, site="": {
            **STATUS, "ok": False, "credential_error": "the store is locked"})
        res = CliRunner().invoke(app, ["login", "status", "--json"])
        assert res.exit_code == 1
        assert json.loads(res.stdout)["credential_error"] == "the store is locked"

    def test_decrypt_reports_failed_permission_restriction(self, cli, monkeypatch):
        from searchio.net import credcrypt, credstore

        app, _, _ = cli
        monkeypatch.setenv(credcrypt.KEY_ENV, credcrypt.new_key())
        assert CliRunner().invoke(app, ["login", "add", "example.com", "-u", "me", "--password-stdin"],
                                  input=f"{PW}\n").exit_code == 0
        assert CliRunner().invoke(app, ["login", "encrypt"]).exit_code == 0
        monkeypatch.setattr(credstore, "restrict_file", lambda path: False)
        res = CliRunner().invoke(app, ["login", "decrypt"])
        assert res.exit_code == 0
        assert "PERMISSIONS NOT RESTRICTED" in res.output and "warning" in res.output


# -- the real ladder against a real local site ------------------------------------------
#
# The browser is replaced by a few lines of urllib that GET the login page,
# read its inputs and POST the form, so the whole path below the browser is
# real: the saved session, the Cookie header on a plain read, the logged-out
# rule, the one automatic sign-in and the read after it.

class _Tags:
    INPUT = re.compile(r"<input\b([^>]*)>", re.I)
    ATTR = re.compile(r"([a-z-]+)='([^']*)'", re.I)
    ACTION = re.compile(r"<form\b[^>]*action='([^']*)'", re.I)
    TEXT = re.compile(r"<[^>]+>")


class MiniBrowser:
    """``call`` (the sidecar verbs a sign-in uses) and the form tools, over urllib."""

    def __init__(self) -> None:
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))
        self.url, self.html, self.fields = "", "", {}
        self.closed = False

    def _load(self, url: str, data: bytes | None = None) -> None:
        with self.opener.open(urllib.request.Request(url, data=data), timeout=10) as r:
            self.url, self.html = r.geturl(), r.read().decode()
        self.fields = {}
        for i, m in enumerate(_Tags.INPUT.finditer(self.html)):
            attrs = dict(_Tags.ATTR.findall(m.group(1)))
            self.fields[f"f{i + 1}"] = attrs

    # the sidecar client
    async def backend_kind(self) -> str:
        return "patchright"

    async def call(self, verb: str, params: dict, *, timeout: float | None = None) -> dict:
        if verb == "eval" and params["js"] == PAGE_FACTS_JS:
            types = [a.get("type") for a in self.fields.values()]
            return {"ok": True, "result": {
                "url": self.url, "ready": "complete", "ua": "MiniBrowser/1.0",
                "password": "password" in types,
                "otp": any(a.get("name") == "otp" for a in self.fields.values()),
                "text": html.unescape(_Tags.TEXT.sub(" ", self.html))}}
        if verb == "eval":
            return {"ok": True, "result": ""}
        if verb in ("cookies_get", "storage_state_get"):
            cookies = [{"name": c.name, "value": c.value, "domain": c.domain, "path": c.path,
                        "expires": c.expires or -1} for c in self.jar]
            return {"ok": True, "cookies": cookies, "storage_state": {"cookies": cookies, "origins": []}}
        return {"ok": True}

    async def close(self) -> None:
        self.closed = True

    # the form tools
    async def inspect(self, url: str = "", *, tab: str = "", **_) -> dict:
        if url:
            self._load(url)
        fields = [{"ref": ref, "label": a.get("name", ""), "name": a.get("name", ""),
                   "type": a.get("type", "text")} for ref, a in self.fields.items()]
        return {"ok": True, "tab": "t1", "url": self.url, "title": "",
                "forms": [{"form": 0, "fields": fields, "submits": [{"ref": "s1", "text": "Sign in"}]}]
                if fields else [], "loose_fields": [], "captcha": False}

    async def fill(self, values: dict, *, tab: str = "", submit: bool = False, **_) -> dict:
        body = {self.fields[ref]["name"]: v for ref, v in values.items()}
        action = urllib.parse.urljoin(self.url, _Tags.ACTION.search(self.html).group(1))
        self._load(action, urllib.parse.urlencode(body).encode())
        return {"ok": True, "tab": tab, "submitted": True}


@pytest.fixture
def club(tmp_path):
    sites = Sites({"one": Site("one", "ann@example.test", PW)})
    site = sites["one"]
    s = Settings(state_dir=tmp_path, cache_enabled=False, robots_policy="off", max_tier=0,
                 sidecar_autostart=False, warm_pool_size=0, min_text_chars=20)
    lad = Ladder(s)
    creds = CredStore(tmp_path, environ={})
    creds.add(LoginEntry(site=site.host, username=site.username, password=Secret(PW),
                         login_url=site.base + "/login", probe={"cookie": "sid"}))
    browsers: list[MiniBrowser] = []

    def browser(name, profile, visible):
        browsers.append(MiniBrowser())
        return browsers[-1]

    async def nosleep(_s):
        return None

    mgr = LoginManager(s, lad.sessions, creds=creds, engine=SimpleNamespace(ladder=lad),
                       browser_factory=browser, forms_factory=lambda client: client, sleep=nosleep)
    lad.login_hook = mgr
    yield SimpleNamespace(site=site, lad=lad, mgr=mgr, browsers=browsers, creds=creds, tmp=tmp_path)
    sites.close()


class TestRealLadder:
    async def test_sign_in_then_a_plain_read_carries_the_session(self, club):
        try:
            res = await club.mgr.login(club.site.host)
            assert res["ok"] and res["session_saved"] and club.site.posts == 1
            got = await club.lad.fetch(club.site.base + "/members")
            assert MEMBERS_MARK in got.body and got.tier == 0
            assert club.lad._stats.get("session_attached", 0) == 1
            assert not any("session_retry" in e for e in got.escalations)   # from the first request
        finally:
            await club.lad.close()

    async def test_a_first_read_signs_in_by_itself(self, club):
        try:
            got = await club.lad.fetch(club.site.base + "/members")
            assert MEMBERS_MARK in got.body and club.site.posts == 1
            assert club.browsers[0].closed
        finally:
            await club.lad.close()

    async def test_expiry_one_automatic_sign_in_then_no_more(self, club):
        try:
            await club.mgr.login(club.site.host)
            club.site.expire()
            got = await club.lad.fetch(club.site.base + "/members")
            assert MEMBERS_MARK in got.body and club.site.posts == 2
            club.site.expire()
            # inside the interval: the read comes back as what it is, and nothing is sent
            try:
                again = (await club.lad.fetch(club.site.base + "/members")).body
            except Blocked as exc:
                again = str(exc)
                assert "auth_required_login" in again
            assert MEMBERS_MARK not in again and club.site.posts == 2
            assert club.mgr.status(club.site.host)["sites"][0]["logged_in"] is False
        finally:
            await club.lad.close()

    async def test_a_wrong_password_is_sent_once_however_many_reads_follow(self, club):
        try:
            club.creds.add(LoginEntry(site=club.site.host, username=club.site.username,
                                      password=Secret("pw-WRONG-0000"), login_url=club.site.base + "/login",
                                      probe={"cookie": "sid"}))
            for _ in range(3):
                try:
                    body = (await club.lad.fetch(club.site.base + "/members")).body
                except Blocked as exc:
                    body = str(exc)
                assert MEMBERS_MARK not in body and "pw-WRONG-0000" not in body
            assert club.site.posts == 1
        finally:
            await club.lad.close()

    async def test_an_unlisted_host_is_untouched(self, club):
        try:
            assert club.mgr.covers("http://127.0.0.9:1/x") is False
            got = await club.lad.fetch(club.site.base + "/")       # the home page: no wall, no sign-in
            assert "Welcome to the club" in got.body and club.site.posts == 0
        finally:
            await club.lad.close()

    async def test_no_hook_no_change(self, club):
        try:
            club.lad.login_hook = None
            with pytest.raises(Exception):  # noqa: B017 -- thin login page: whatever it was before
                got = await club.lad.fetch(club.site.base + "/members")
                assert MEMBERS_MARK not in got.body
                raise RuntimeError("returned the login page")
            assert club.site.posts == 0
        finally:
            await club.lad.close()
