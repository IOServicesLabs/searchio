"""Site login: the scripted sign-in, the by-hand window, the read hook.

No browser and no network: the browser and the form tools are the fakes in
``tests/_login_fakes.py``. The real browser path runs in the live script the
feature was verified with (see docs/LOGIN.md); these pin the decisions.
"""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from searchio.errors import Blocked, RateLimited, TransientError
from searchio.login import MAX_FAILS, LoginManager, login_fields, signed_in
from searchio.net.credstore import CredStore, LoginEntry, Secret
from searchio.net.sessions import SessionStore

from ._login_fakes import UA, FakeClient, FakeForms, FakeSite

PW = "pw-RIGHT-SECRET-0001"
BAD = "pw-WRONG-SECRET-9999"
TOTP = "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP"
RESULT_KEYS = {"ok", "site", "method", "logged_in", "session_saved", "age", "reason", "next"}


async def _nosleep(_s: float) -> None:
    await asyncio.sleep(0)


class Rig:
    """A LoginManager over a fake site, with everything a test looks at."""

    def __init__(self, tmp_path, site: FakeSite, entry: LoginEntry | None = None, *, engine=None,
                 display: bool = True, **settings) -> None:
        self.site = site
        self.now = [1_000_000.0]
        self.s = SimpleNamespace(state_dir=tmp_path, login_auto=True, login_relogin_interval_s=900.0,
                                 login_session_max_age_s=0.0, login_timeout_s=30.0, handoff_timeout_s=3.0)
        for k, v in settings.items():
            setattr(self.s, k, v)
        self.sessions = SessionStore("", tmp_path)
        self.creds = CredStore(tmp_path, environ={})
        if entry is not None:
            self.creds.add(entry)
        self.launched: list[tuple[str, bool]] = []
        self.clients: list[FakeClient] = []
        self.forms: list[FakeForms] = []
        self.boot_error = ""

        def browser(name, profile, visible):
            self.launched.append((name, visible))
            c = FakeClient(site, boot_error=self.boot_error)
            self.clients.append(c)
            return c

        def forms(client):
            f = FakeForms(site)
            self.forms.append(f)
            return f

        self.mgr = LoginManager(self.s, self.sessions, creds=self.creds, engine=engine,
                                browser_factory=browser, forms_factory=forms,
                                clock=lambda: self.now[0], sleep=_nosleep, display=lambda: display)
        self.mgr.poll_s = 0.01
        self.tmp = tmp_path

    def state_text(self) -> str:
        """Every file under the state dir except the secrets file itself."""
        out = []
        for p in self.tmp.rglob("*"):
            if p.is_file() and p.name != "logins.json":
                out.append(p.read_text(errors="replace"))
        return "\n".join(out)


def entry(site: FakeSite, password: str = PW, **kw) -> LoginEntry:
    kw.setdefault("login_url", site.base + "/login")
    kw.setdefault("probe", {"cookie": "sid"})
    return LoginEntry(site=site.host, username=site.user, password=Secret(password), **kw)


# -- pure rules -----------------------------------------------------------------

class TestLoginFields:
    def test_a_page_with_no_form(self):
        assert login_fields({"forms": [], "loose_fields": []}) == {
            "username": "", "password": "", "totp": "", "submit": ""}

    def test_user_and_password_are_found_by_type_and_name(self):
        site = FakeSite()
        site.goto(site.base + "/login")
        assert login_fields(site.schema()) == {"username": "f1", "password": "f2", "totp": "", "submit": ""}

    def test_a_search_box_is_not_a_user_name(self):
        site = FakeSite()
        site.goto(site.base + "/")
        got = login_fields(site.schema())
        assert got["username"] == "" and got["password"] == ""

    def test_a_code_field_is_the_totp_field_even_when_it_is_a_password_input(self):
        ins = {"forms": [{"form": 0, "fields": [
            {"ref": "f7", "label": "Verification code", "name": "otp", "type": "password"}], "submits": []}]}
        assert login_fields(ins) == {"username": "", "password": "", "totp": "f7", "submit": ""}

    def test_hints_win(self):
        ins = {"forms": [{"form": 0, "fields": [
            {"ref": "f1", "label": "Member number", "name": "m", "type": "text"},
            {"ref": "f2", "label": "Email", "name": "email", "type": "email"},
            {"ref": "f3", "label": "Secret word", "name": "w", "type": "text"}],
            "submits": [{"ref": "s1", "text": "Cancel"}, {"ref": "s2", "text": "Enter"}]}]}
        got = login_fields(ins, {"username": "Member number", "password": "Secret word", "submit": "Enter"})
        assert got == {"username": "f1", "password": "f3", "totp": "", "submit": "s2"}

    def test_readonly_fields_are_ignored(self):
        ins = {"forms": [{"form": 0, "fields": [
            {"ref": "f1", "label": "Email", "name": "email", "type": "email", "readonly": True},
            {"ref": "f2", "label": "Password", "name": "password", "type": "password"}], "submits": []}]}
        assert login_fields(ins)["username"] == ""


class TestSignedIn:
    F = {"url": "https://club.test/members", "text": "Members area Sign out", "password": False, "otp": False}
    SID = [{"name": "sid"}]

    def test_every_set_probe_must_hold(self):
        assert signed_in({"cookie": "sid"}, self.F, self.SID)
        assert not signed_in({"cookie": "sid"}, self.F, [{"name": "prefs"}])
        assert signed_in({"cookie": "sid", "url": "/members", "text": "sign out"}, self.F, self.SID)
        assert not signed_in({"cookie": "sid", "url": "/account"}, self.F, self.SID)

    def test_logged_out_probes_veto(self):
        assert not signed_in({"cookie": "sid", "logged_out_text": "members area"}, self.F, self.SID)
        assert not signed_in({"logged_out_url": "/members"}, self.F, self.SID)

    def test_the_general_rule(self):
        assert signed_in({}, self.F, self.SID, "/login")
        assert not signed_in({}, self.F, [], "/login")                       # no cookie at all
        assert not signed_in({}, {**self.F, "password": True}, self.SID)     # a password field
        assert not signed_in({}, {**self.F, "otp": True}, self.SID)          # a code field
        assert not signed_in({}, {**self.F, "url": "https://club.test/login"}, self.SID, "/login")
        assert not signed_in({}, {**self.F, "text": "Please confirm it's you"}, self.SID, "/login")

    def test_a_bad_regex_is_plain_text(self):
        assert signed_in({"url": "members("}, {**self.F, "url": "https://club.test/members(1)"}, self.SID)


# -- scripted sign-in -------------------------------------------------------------

class TestScripted:
    async def test_one_page_sign_in_saves_the_session(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.login(site.host)
        assert set(res) == RESULT_KEYS
        assert res["ok"] and res["method"] == "scripted" and res["reason"] == "signed_in"
        assert res["logged_in"] and res["session_saved"] and res["age"] == 0
        assert site.posts == 1
        sess = rig.sessions.local_session(site.host)
        assert sess is not None and sess.method == "scripted" and sess.eager
        assert sess.created_at == rig.now[0]
        assert sess.ua == UA and sess.login_url == site.base + "/login"
        # only the site's own cookies and origins were kept
        assert {c["name"] for c in sess.cookies} == {"prefs", "sid"}
        assert [o["origin"] for o in sess.origins] == [site.base]
        # typed like a person, in one submit, and the browser was closed
        assert rig.forms[0].fills == [{"keys": ["f1", "f2"], "submit": True, "submit_ref": "", "mode": "human"}]
        assert rig.launched == [(site.host, False)] and rig.clients[0].closed and rig.forms[0].closed
        assert "warmup_tabs" in rig.clients[0].verbs  # the clean close that writes the profile

    async def test_a_saved_session_is_reused_until_forced(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        await rig.mgr.login(site.host)
        rig.now[0] += 500
        res = await rig.mgr.login(site.host)
        assert res["ok"] and res["reason"] == "session_present" and res["session_saved"]
        assert len(rig.launched) == 1 and site.posts == 1
        site.expire()
        res = await rig.mgr.login(site.host, force=True)
        assert res["ok"] and res["reason"] == "signed_in" and site.posts == 2

    async def test_a_dead_cookie_left_in_the_profile_is_not_a_sign_in(self, tmp_path):
        # The site ended the session; the browser profile still holds the cookie.
        site = FakeSite()
        site.cookie = True
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.login(site.host)
        assert res["ok"] and res["reason"] == "signed_in" and site.posts == 1

    async def test_a_profile_that_is_still_signed_in_types_nothing(self, tmp_path):
        site = FakeSite()
        site.signed_in = site.cookie = True
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.login(site.host)
        assert res["ok"] and res["method"] == "profile" and res["reason"] == "already_signed_in"
        assert site.posts == 0 and site.typed == [] and res["session_saved"]

    async def test_two_step(self, tmp_path):
        site = FakeSite(mode="two")
        rig = Rig(tmp_path, site, entry(site, probe={}))   # no probe: the general rule
        res = await rig.mgr.login(site.host)
        assert res["ok"], res
        assert (site.user_posts, site.posts) == (1, 1)
        assert [f["keys"] for f in rig.forms[0].fills] == [["f1"], ["f3"]]

    async def test_totp_step(self, tmp_path):
        site = FakeSite(mode="totp", totp=TOTP)
        rig = Rig(tmp_path, site, entry(site, totp=Secret(TOTP)))
        res = await rig.mgr.login(site.host)
        assert res["ok"], res
        assert (site.posts, site.otp_posts) == (1, 1)
        assert rig.creds.get(site.host).public()["totp"] is True

    async def test_a_second_factor_without_a_secret_stops_and_offers_the_window(self, tmp_path):
        site = FakeSite(mode="totp", totp=TOTP)
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.login(site.host)
        assert not res["ok"] and res["reason"] == "two_factor" and res["challenge"] == "two_factor"
        assert "searchio login open club.test" in res["next"]
        assert site.posts == 1 and site.otp_posts == 0
        assert rig.sessions.local_session(site.host) is None

    async def test_the_login_page_is_found_from_the_home_page(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site, login_url=""))
        res = await rig.mgr.login(site.host)
        assert res["ok"], res
        assert site.gotos == [site.base + "/", site.base + "/login"]
        assert rig.sessions.local_session(site.host).login_url == site.base + "/login"

    async def test_no_form_and_no_link_is_form_not_found(self, tmp_path):
        site = FakeSite(home_link=False)
        rig = Rig(tmp_path, site, entry(site, login_url=""))
        res = await rig.mgr.login(site.host)
        assert not res["ok"] and res["reason"] == "form_not_found" and site.posts == 0
        assert "login_url" in res["next"]

    async def test_a_captcha_on_the_login_page_stops_before_anything_is_typed(self, tmp_path):
        site = FakeSite(pre_captcha=True)
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.login(site.host)
        assert not res["ok"] and res["challenge"] == "captcha" and "login open" in res["next"]
        assert site.typed == [] and site.posts == 0

    async def test_captcha_ignore_goes_on(self, tmp_path):
        site = FakeSite(pre_captcha=True)
        rig = Rig(tmp_path, site, entry(site, captcha="ignore"))
        assert (await rig.mgr.login(site.host))["ok"]

    @pytest.mark.parametrize("text,kind", [
        ("We noticed unusual activity. Please confirm it's you.", "suspicious_login"),
        ("Please complete the CAPTCHA to continue", "captcha"),
        ("We sent you a code by email. Check your inbox.", "two_factor"),
    ])
    async def test_an_interstitial_after_the_submit_stops(self, tmp_path, text, kind):
        site = FakeSite(challenge=text)
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.login(site.host)
        assert not res["ok"] and res["reason"] == kind and res["challenge"] == kind
        assert "by_hand=true" in res["next"] and site.posts == 1
        assert rig.clients[0].closed

    async def test_an_unlisted_site_is_refused_without_a_browser(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site)
        res = await rig.mgr.login("other.test")
        assert set(res) == RESULT_KEYS
        assert not res["ok"] and res["reason"] == "not_configured" and res["method"] == "none"
        assert "searchio login open other.test" in res["next"] and rig.launched == []

    async def test_a_subdomain_uses_the_listed_site(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.login("https://www.club.test/some/page")
        assert res["ok"] and res["site"] == "club.test"

    async def test_bad_site(self, tmp_path):
        rig = Rig(tmp_path, FakeSite())
        res = await rig.mgr.login("not a host!")
        assert not res["ok"] and res["reason"] == "bad_site"

    async def test_browser_failures_are_named(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        rig.boot_error = "Failed to create a ProcessSingleton for your profile directory"
        res = await rig.mgr.login(site.host)
        assert res["reason"] == "profile_busy" and rig.clients[0].closed
        rig.boot_error = "chromium executable not found"
        res = await rig.mgr.login(site.host)
        assert res["reason"] == "browser_unavailable"

    async def test_a_bad_totp_secret_is_named_and_never_echoed(self, tmp_path):
        site = FakeSite(mode="totp", totp=TOTP)
        rig = Rig(tmp_path, site, entry(site))
        # written around the store's own check, as a hand-edited file would be
        doc = json.loads(rig.creds.path.read_text())
        doc["sites"][site.host]["totp"] = "not base32 !!"
        rig.creds.path.write_text(json.dumps(doc))
        res = await rig.mgr.login(site.host)
        assert res["reason"] == "bad_totp_secret" and "not base32" not in json.dumps(res)


class TestNeverRetryAWrongPassword:
    async def test_one_attempt_then_lock_then_unlock_by_a_changed_entry(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site, BAD))
        r1 = await rig.mgr.login(site.host)
        assert not r1["ok"] and r1["reason"] == "rejected" and site.posts == 1
        assert "locked" not in r1 and "one more rejection locks" in r1["next"]
        r2 = await rig.mgr.login(site.host)
        assert r2["reason"] == "rejected" and r2["locked"] is True and site.posts == MAX_FAILS
        r3 = await rig.mgr.login(site.host, force=True)
        assert r3["reason"] == "locked" and r3["locked"] is True
        assert site.posts == MAX_FAILS and len(rig.launched) == MAX_FAILS   # no browser, nothing sent
        st = rig.mgr.status(site.host)["sites"][0]
        assert st["locked"] is True and "login add club.test" in st["next"]
        # a new manager (another process) still knows
        rig2 = Rig(tmp_path, site)
        assert (await rig2.mgr.login(site.host))["reason"] == "locked" and site.posts == MAX_FAILS
        # the entry changes: one more attempt is allowed, and it works
        rig.creds.add(entry(site, PW))
        r4 = await rig.mgr.login(site.host)
        assert r4["ok"] and site.posts == MAX_FAILS + 1
        assert rig.mgr.status(site.host)["sites"][0]["locked"] is False

    async def test_a_success_between_two_rejections_resets_the_count(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site, BAD))
        await rig.mgr.login(site.host)
        rig.creds.add(entry(site, PW))
        assert (await rig.mgr.login(site.host))["ok"]
        rig.creds.add(entry(site, BAD))
        site.expire()
        r = await rig.mgr.login(site.host, force=True)
        assert r["reason"] == "rejected" and "locked" not in r

    async def test_a_wrong_code_is_a_rejection_too(self, tmp_path):
        site = FakeSite(mode="totp", totp=TOTP)
        rig = Rig(tmp_path, site, entry(site, totp=Secret("GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ")))
        res = await rig.mgr.login(site.host)
        assert res["reason"] == "rejected" and site.otp_posts == 1

    async def test_the_fingerprint_on_disk_is_not_the_password(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site, BAD))
        await rig.mgr.login(site.host)
        state = json.loads((tmp_path / "logins_state.json").read_text())
        row = state["sites"][site.host]
        assert row["fails"] == 1 and len(row["fingerprint"]) == 48
        assert BAD not in json.dumps(state)


# -- secrets ----------------------------------------------------------------------

class TestSecretsStayInside:
    async def test_results_logs_state_and_session_never_hold_a_secret(self, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        site = FakeSite(mode="totp", totp=TOTP)
        rig = Rig(tmp_path, site, entry(site, totp=Secret(TOTP)))
        out = [await rig.mgr.login(site.host), rig.mgr.status(), rig.mgr.status(site.host)]
        site.expire()
        rig.creds.add(entry(site, BAD, totp=Secret(TOTP)))
        out.append(await rig.mgr.login(site.host, force=True))
        out.append(await rig.mgr.login(site.host, force=True))
        out.append(await rig.mgr.login(site.host, force=True))
        out.append(await rig.mgr.logout(site.host))
        text = json.dumps(out) + caplog.text + rig.state_text() + repr(rig.mgr) + repr(rig.creds) \
            + repr(rig.creds.get(site.host)) + str(rig.creds.get(site.host).password)
        for secret in (PW, BAD, TOTP):
            assert secret not in text
        # the page did get them: that is the one place they go
        assert PW in site.typed and BAD in site.typed

    async def test_an_exception_that_quotes_the_password_is_not_repeated(self, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        site = FakeSite()
        site.fail_fill = RuntimeError(f"locator.fill('{PW}') timed out")
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.login(site.host)
        assert not res["ok"] and res["reason"] == "failed"
        assert PW not in json.dumps(res) and PW not in caplog.text
        assert rig.clients[0].closed   # the browser does not stay behind

    async def test_a_cancelled_sign_in_closes_its_browser(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        gate = asyncio.Event()

        async def slow(_s):
            await gate.wait()

        rig.mgr._sleep = slow
        task = asyncio.create_task(rig.mgr.login(site.host))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
        assert rig.clients and rig.clients[0].closed

    async def test_a_timeout_is_a_result_and_stops_automatic_sign_in(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))

        async def hang(_s):
            await asyncio.sleep(3600)

        rig.mgr._sleep = hang
        # (the budget is floored at one second)
        res = await asyncio.wait_for(
            rig.mgr._scripted_entry(site.host, rig.creds.get(site.host), False, 0.2, False), 10)
        assert res["reason"] == "timeout" and rig.clients[0].closed
        assert await rig.mgr._auto_login(rig.creds.get(site.host), "login_wall") is False


# -- the by-hand window -------------------------------------------------------------

class TestByHand:
    async def test_any_site_with_a_probe(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))

        async def human(client, tab):
            await asyncio.sleep(0.03)
            site.human_signs_in()

        res = await rig.mgr.login(site.host, by_hand=True, on_window=human)
        assert set(res) == RESULT_KEYS
        assert res["ok"] and res["method"] == "by_hand" and res["session_saved"]
        assert rig.launched == [(site.host, True)]          # a visible window
        assert site.typed == [] and site.posts == 0         # the script typed nothing
        sess = rig.sessions.local_session(site.host)
        assert sess.method == "by_hand" and sess.ua == UA and rig.clients[0].closed

    async def test_an_unlisted_site_by_url_with_the_general_rule(self, tmp_path):
        site = FakeSite(mode="totp", totp=TOTP, host="shop.test")
        rig = Rig(tmp_path, site)
        seen = []

        async def human(client, tab):
            # the code page is up for a while: it must not count as signed in
            site.page = "otp"
            site.cookie = False
            await asyncio.sleep(0.08)
            seen.append(rig.sessions.local_session("shop.test"))
            site.human_signs_in()

        res = await rig.mgr.login("https://shop.test/login", by_hand=True, on_window=human)
        assert res["ok"] and res["site"] == "shop.test" and seen == [None]
        assert site.gotos == ["https://shop.test/login"]
        # a later read of the site is covered by nothing automatic: it is not listed
        assert rig.mgr.covers("https://shop.test/members") is False

    async def test_enter_ends_the_wait(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site, probe={"text": "never shown"}))
        done = asyncio.Event()

        async def human(client, tab):
            await asyncio.sleep(0.03)
            site.cookie = True
            done.set()

        res = await rig.mgr.login(site.host, by_hand=True, on_window=human, done=done)
        assert res["ok"] and res["method"] == "by_hand"

    async def test_a_closed_window_is_a_clear_result(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))

        async def human(client, tab):
            await asyncio.sleep(0.03)
            site.page = "blank"

        res = await rig.mgr.login(site.host, by_hand=True, on_window=human)
        assert not res["ok"] and res["reason"] == "window_closed" and rig.clients[0].closed

    async def test_timeout_and_cancel(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.login(site.host, by_hand=True, timeout_s=0.15)
        assert res["reason"] == "timeout" and rig.clients[0].closed
        cancel = asyncio.Event()
        cancel.set()
        res = await rig.mgr.login(site.host, by_hand=True, cancel=cancel)
        assert res["reason"] == "cancelled"

    async def test_no_display_is_a_clear_error(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site), display=False)
        res = await rig.mgr.login(site.host, by_hand=True)
        assert not res["ok"] and res["reason"] == "no_display" and "display" in res["next"]
        assert rig.launched == []

    async def test_a_hand_sign_in_ends_a_lock(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site, BAD))
        await rig.mgr.login(site.host)
        await rig.mgr.login(site.host)
        assert rig.mgr.status(site.host)["sites"][0]["locked"]

        async def human(client, tab):
            site.human_signs_in()

        assert (await rig.mgr.login(site.host, by_hand=True, on_window=human))["ok"]
        assert not rig.mgr.status(site.host)["sites"][0]["locked"]


# -- the read hook --------------------------------------------------------------------

def page(site: FakeSite, url: str, *, from_cache: bool = False):
    inside = site.signed_in
    return SimpleNamespace(url=url, final_url=url if inside else site.base + "/login", status=200,
                           body="Members area" if inside else "Sign in", from_cache=from_cache)


class TestReadHook:
    def fetcher(self, site, calls):
        async def fetch(url, **kw):
            calls.append(kw)
            return page(site, url)
        return fetch

    async def test_a_logged_out_read_signs_in_once_and_reads_again(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        await rig.mgr.login(site.host)
        site.expire()
        calls: list = []
        res = await rig.mgr.read(self.fetcher(site, calls), site.base + "/members", use_cache=True)
        assert res.body == "Members area" and site.posts == 2
        assert [c["use_cache"] for c in calls] == [True, False]

    async def test_bounded_one_automatic_sign_in_per_interval(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        await rig.mgr.login(site.host)
        calls: list = []
        fetch = self.fetcher(site, calls)
        site.expire()
        await rig.mgr.read(fetch, site.base + "/members")
        site.expire()
        rig.now[0] += 100
        res = await rig.mgr.read(fetch, site.base + "/members")
        assert res.body == "Sign in" and site.posts == 2          # inside the interval: no sign-in
        assert rig.mgr.status(site.host)["sites"][0]["logged_in"] is False
        rig.now[0] += 900
        res = await rig.mgr.read(fetch, site.base + "/members")
        assert res.body == "Members area" and site.posts == 3      # the interval passed

    async def test_no_automatic_sign_in_after_a_failed_one(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site, BAD))
        calls: list = []
        fetch = self.fetcher(site, calls)
        res = await rig.mgr.read(fetch, site.base + "/members")
        assert res.body == "Sign in" and site.posts == 1           # the first wall: one attempt
        rig.now[0] += 5000
        await rig.mgr.read(fetch, site.base + "/members")
        await rig.mgr.read(fetch, site.base + "/members")
        assert site.posts == 1                                     # never again by itself

    async def test_a_first_read_of_a_listed_site_signs_in(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.read(self.fetcher(site, []), site.base + "/members")
        assert res.body == "Members area" and site.posts == 1

    async def test_a_cached_login_page_is_asked_again_before_any_sign_in(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        await rig.mgr.login(site.host)
        n = [0]

        async def fetch(url, **kw):
            n[0] += 1
            if n[0] == 1:   # an old copy of the login page, from before the session
                return SimpleNamespace(url=url, final_url=site.base + "/login", status=200, body="Sign in",
                                       from_cache=True)
            return page(site, url)

        res = await rig.mgr.read(fetch, site.base + "/members")
        assert res.body == "Members area" and n[0] == 2 and site.posts == 1

    async def test_the_login_page_itself_is_not_a_wall(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        res = await rig.mgr.read(self.fetcher(site, []), site.base + "/login")
        assert res.body == "Sign in" and site.posts == 0

    async def test_probes_refine_the_wall(self, tmp_path):
        site = FakeSite()
        e = entry(site, probe={"cookie": "sid", "logged_out_text": "please sign in to continue"})
        rig = Rig(tmp_path, site, e)

        async def fetch(url, **kw):
            body = "Members area" if site.signed_in else "Please sign in to continue"
            return SimpleNamespace(url=url, final_url=url, status=200, body=body, from_cache=False)

        res = await rig.mgr.read(fetch, site.base + "/report")
        assert res.body == "Members area" and site.posts == 1

    async def test_an_auth_error_signs_in_and_other_errors_pass_through(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))

        async def fetch(url, **kw):
            if not site.signed_in:
                raise Blocked("auth_required_401", status=401)
            return page(site, url)

        assert (await rig.mgr.read(fetch, site.base + "/members")).body == "Members area"

        async def flaky(url, **kw):
            raise TransientError("connection reset")

        with pytest.raises(TransientError):
            await rig.mgr.read(flaky, site.base + "/members")

        async def limited(url, **kw):
            raise RateLimited("429")

        with pytest.raises(RateLimited):
            await rig.mgr.read(limited, site.base + "/members")
        assert site.posts == 1

    async def test_a_wall_that_cannot_be_signed_in_says_so(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site, BAD))

        async def fetch(url, **kw):
            raise Blocked("auth_required_401", status=401)

        with pytest.raises(Blocked) as exc:
            await rig.mgr.read(fetch, site.base + "/members")
        assert "auth_required_login" in str(exc.value) and "site_login" in str(exc.value)
        assert BAD not in str(exc.value)

    async def test_an_old_session_is_renewed_before_the_read(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site), login_session_max_age_s=3600.0)
        await rig.mgr.login(site.host)
        made = rig.sessions.local_session(site.host).created_at
        rig.mgr._clock = lambda: made + 4000
        calls: list = []
        site.expire()
        res = await rig.mgr.read(self.fetcher(site, calls), site.base + "/members")
        assert res.body == "Members area" and site.posts == 2
        assert len(calls) == 1 and calls[0]["use_cache"] is False   # signed in BEFORE the read

    async def test_auto_off_covers_nothing(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site), login_auto=False)
        assert rig.mgr.covers(site.base + "/members") is False
        assert rig.mgr.status()["sites"][0]["auto"] is False

    async def test_covers_is_the_listed_sites_only(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        assert rig.mgr.covers("https://club.test/a") and rig.mgr.covers("https://www.club.test/a")
        assert rig.mgr.covers("https://app.club.test/a")
        assert not rig.mgr.covers("https://notclub.test/a") and not rig.mgr.covers("https://club.test.evil/a")

    async def test_concurrent_walled_reads_share_one_sign_in(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        fetch = self.fetcher(site, [])
        got = await asyncio.gather(*(rig.mgr.read(fetch, site.base + f"/members?p={i}") for i in range(5)))
        assert site.posts == 1 and len(rig.launched) == 1
        assert sum(r.body == "Members area" for r in got) >= 1


# -- a recorded flow instead of the form ------------------------------------------------

class TestFlow:
    async def test_without_the_recorder_the_result_says_so(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site, flow="club-login"), engine=SimpleNamespace())
        res = await rig.mgr.login(site.host)
        assert not res["ok"] and res["reason"] == "flow_unavailable" and "flow" in res["next"]
        assert rig.launched == []

    async def test_the_flow_gets_the_values_by_name_and_its_state_is_saved(self, tmp_path):
        site = FakeSite()
        seen = {}

        async def flow_run(name, values=None, **kw):
            seen["name"], seen["values"] = name, dict(values or {})
            return {"ok": True, "storage_state": {"cookies": [
                {"name": "sid", "value": "t", "domain": ".club.test", "path": "/", "expires": -1}]}}

        rig = Rig(tmp_path, site, entry(site, flow="club-login", totp=Secret(TOTP)),
                  engine=SimpleNamespace(flow_run=flow_run))
        res = await rig.mgr.login(site.host)
        assert res["ok"] and res["method"] == "flow" and res["session_saved"]
        assert seen["name"] == "club-login" and set(seen["values"]) == {"username", "password", "totp"}
        assert seen["values"]["password"] == PW and len(seen["values"]["totp"]) == 6
        assert PW not in json.dumps(res)

    async def test_a_flow_that_takes_a_client_runs_in_the_sites_profile(self, tmp_path):
        site = FakeSite()

        async def flow_run(name, values=None, *, client=None):
            site.human_signs_in()
            return {"ok": True}

        rig = Rig(tmp_path, site, entry(site, flow="club-login"), engine=SimpleNamespace(flow_run=flow_run))
        res = await rig.mgr.login(site.host)
        assert res["ok"] and res["method"] == "flow" and rig.launched == [(site.host, False)]
        assert rig.clients[0].closed

    async def test_the_recorders_flow_run_keeps_its_tab_and_the_session_is_read_from_it(self, tmp_path):
        # The shape of Engine.flow_run: no client, a kept form tab named in the result.
        site = FakeSite()
        client = FakeClient(site)
        closed: list[str] = []
        seen: dict = {}

        async def flow_run(name, values=None, *, warm=False, visible=False, extract=True, keep_tab=False):
            seen["keep_tab"] = keep_tab
            site.human_signs_in()
            return {"ok": True, "name": name, "steps_run": 4, "steps_total": 4, "tab": "form-7"}

        async def form_close(tab):
            closed.append(tab)
            return {"ok": True}

        eng = SimpleNamespace(flow_run=flow_run, form_close=form_close,
                              forms=SimpleNamespace(_tabs={"form-7": SimpleNamespace(client=client)}))
        rig = Rig(tmp_path, site, entry(site, flow="club-login"), engine=eng)
        res = await rig.mgr.login(site.host)
        assert res["ok"] and res["method"] == "flow" and res["session_saved"], res
        assert seen["keep_tab"] is True and closed == ["form-7"] and rig.launched == []
        sess = rig.sessions.local_session(site.host)
        assert sess.method == "flow" and sess.ua == UA and {c["name"] for c in sess.cookies} == {"prefs", "sid"}

    async def test_a_flow_that_never_started_is_not_a_rejection(self, tmp_path):
        site = FakeSite()

        async def flow_run(name, values=None, *, keep_tab=False):
            return {"ok": False, "name": name, "steps_run": 0, "steps_total": 3, "reason": "not_found"}

        rig = Rig(tmp_path, site, entry(site, flow="gone"), engine=SimpleNamespace(flow_run=flow_run))
        for _ in range(3):
            res = await rig.mgr.login(site.host)
            assert res["reason"] == "flow_failed" and "locked" not in res

    # With the real recorder (an engine that has ``flows.store``) the flow
    # replays in the site's own profile. The replay itself is verified live;
    # these pin what is decided before a browser opens.

    @staticmethod
    def _engine_with(flow):
        async def flow_run(name, values=None, *, keep_tab=False):
            raise AssertionError("the profile path does not call flow_run")

        store = SimpleNamespace(load=lambda name: (flow, "") if flow else (None, f"no flow named {name}"))
        return SimpleNamespace(flow_run=flow_run, flows=SimpleNamespace(store=store))

    async def test_a_missing_flow_opens_no_browser_and_is_not_a_rejection(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site, flow="gone"), engine=self._engine_with(None))
        for _ in range(3):
            res = await rig.mgr.login(site.host)
            assert res["reason"] == "flow_failed" and "locked" not in res
        assert rig.launched == []

    async def test_a_flow_that_types_a_code_needs_a_totp_secret(self, tmp_path):
        site = FakeSite()
        flow = {"start_url": site.base + "/login", "steps": [],
                "parameters": [{"name": "username"}, {"name": "password", "secret": True},
                               {"name": "totp", "secret": True}]}
        rig = Rig(tmp_path, site, entry(site, flow="club-login"), engine=self._engine_with(flow))
        res = await rig.mgr.login(site.host)
        assert res["reason"] == "two_factor" and res["challenge"] == "two_factor"
        assert rig.launched == [] and site.typed == []

    def test_the_engine_flow_run_has_the_shape_this_relies_on(self):
        import inspect

        from searchio.engine import Engine

        run = getattr(Engine, "flow_run", None)
        if run is None:
            pytest.skip("this build has no recorder")
        params = inspect.signature(run).parameters
        assert "values" in params and "keep_tab" in params

    async def test_a_failing_flow_never_leaks(self, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        site = FakeSite()

        async def flow_run(name, values=None, **kw):
            raise RuntimeError(f"step 3 failed typing {values['password']}")

        rig = Rig(tmp_path, site, entry(site, flow="club-login"), engine=SimpleNamespace(flow_run=flow_run))
        res = await rig.mgr.login(site.host)
        assert res["reason"] == "flow_failed" and PW not in json.dumps(res) + caplog.text


class TestStatusAndLogout:
    async def test_status_lists_entries_and_sessions(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        st = rig.mgr.status()
        assert st["ok"] and st["sites"][0] == {
            "site": "club.test", "configured": True, "session_saved": False, "logged_in": False,
            "method": "", "age": None, "expired": False, "auto": True, "locked": False,
            "username": site.user, "source": "file", "totp": False}
        await rig.mgr.login(site.host)
        row = rig.mgr.status("club.test")["sites"][0]
        assert row["session_saved"] and row["logged_in"] and row["method"] == "scripted" and "saved_at" in row
        assert rig.mgr.status("nowhere.test")["sites"][0]["configured"] is False

    async def test_logout_forgets_the_session_and_the_profile(self, tmp_path):
        site = FakeSite()
        rig = Rig(tmp_path, site, entry(site))
        await rig.mgr.login(site.host)
        profile = rig.mgr.profile_dir(site.host)
        (profile / "Cookies").write_text("x")
        out = await rig.mgr.logout(site.host)
        assert out == {"ok": True, "site": "club.test", "session_removed": True, "profile_removed": True}
        assert rig.sessions.local_session(site.host) is None and not profile.exists()
        assert rig.creds.get(site.host) is not None   # the entry stays
