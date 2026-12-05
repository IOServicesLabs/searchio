"""Site login: the credential store, TOTP, and the session store's local side."""

from __future__ import annotations

import json
import logging
import os
import stat
import time

import pytest

from searchio.net import credstore
from searchio.net.credstore import CredentialError, CredStore, LoginEntry, Secret, env_key, site_name, totp
from searchio.net.sessions import LOCAL_DIR, SessionStore
from searchio.net.sidecar import child_env

PW = "pw-STORE-SECRET-4411"
TOTP = "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP"
#: RFC 6238 appendix B: the ASCII seeds, base32-encoded.
SEED1 = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"
SEED256 = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQGEZA"
SEED512 = ("GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"
           "GEZDGNBVGY3TQOJQGEZDGNA")


class TestTotp:
    @pytest.mark.parametrize("at,code", [(59, "94287082"), (1111111109, "07081804"),
                                         (1234567890, "89005924"), (20000000000, "65353130")])
    def test_rfc6238_sha1_vectors(self, at, code):
        assert totp(f"otpauth://totp/x?secret={SEED1}&digits=8", at) == code

    @pytest.mark.parametrize("algo,seed,at,code", [
        ("SHA256", SEED256, 59, "46119246"), ("SHA256", SEED256, 1111111111, "67062674"),
        ("SHA512", SEED512, 59, "90693936"), ("SHA512", SEED512, 1234567890, "93441116")])
    def test_rfc6238_sha2_vectors(self, algo, seed, at, code):
        assert totp(f"otpauth://totp/x?secret={seed}&digits=8&algorithm={algo}", at) == code

    def test_plain_base32_is_six_digits_and_tolerates_spaces_and_case(self):
        assert totp(SEED1, 59) == "287082"
        assert totp("gezd gnbv gy3t qojq gezd gnbv gy3t qojq", 59) == "287082"

    def test_period(self):
        uri = f"otpauth://totp/x?secret={SEED1}&period=60"
        assert totp(uri, 60) == totp(uri, 119) != totp(uri, 120)
        assert credstore.totp_remaining(uri, 100) == 20

    @pytest.mark.parametrize("bad", ["", "not base32 !!", "otpauth://hotp/x?secret=" + SEED1,
                                     f"otpauth://totp/x?secret={SEED1}&algorithm=MD5",
                                     f"otpauth://totp/x?secret={SEED1}&digits=99"])
    def test_a_bad_secret_is_an_error_that_never_quotes_it(self, bad):
        with pytest.raises(CredentialError) as exc:
            totp(bad)
        if bad:
            assert bad not in str(exc.value)


class TestSecret:
    def test_it_does_not_print(self):
        s = Secret(PW)
        assert PW not in repr(s) + str(s) + f"{s}" + f"{s!r}" + "%s" % s
        assert s.reveal() == PW and bool(s) and not Secret("")
        assert PW not in repr(LoginEntry(site="a.test", username="u", password=s, totp=Secret(TOTP)))
        assert PW not in json.dumps(LoginEntry(site="a.test", username="u", password=s).public())
        with pytest.raises(TypeError):
            import pickle
            pickle.dumps(s)


class TestNames:
    @pytest.mark.parametrize("raw,want", [
        ("Example.com", "example.com"), ("https://www.example.com/login?x=1", "example.com"),
        ("example.com:8443", "example.com"), ("127.0.0.1:8080", "127.0.0.1"), ("localhost", "localhost"),
        ("www.com", "www.com"), ("", ""), ("not a host!", ""), ("a/b", "a")])
    def test_site_name(self, raw, want):
        assert site_name(raw) == want

    def test_env_key(self):
        assert env_key("my-site.example.com") == "MY_SITE_EXAMPLE_COM"


class TestFile:
    def test_round_trip_and_listing(self, tmp_path):
        store = CredStore(tmp_path, environ={})
        store.add(LoginEntry(site="https://www.Example.com/", username="me", password=Secret(PW),
                             totp=Secret(TOTP), login_url="https://example.com/login",
                             probe={"cookie": "sid"}, fields={"username": "Email"}, flow="f1",
                             captcha="ignore", max_age_s=60))
        again = CredStore(tmp_path, environ={})
        e = again.get("example.com")
        assert e.username == "me" and e.password.reveal() == PW and e.totp.reveal() == TOTP
        assert e.probe == {"cookie": "sid"} and e.fields == {"username": "Email"} and e.flow == "f1"
        assert e.captcha == "ignore" and e.max_age_s == 60 and e.source == "file"
        listing = again.listing()
        assert listing == [{"site": "example.com", "username": "me", "source": "file", "totp": True,
                            "login_url": "https://example.com/login", "flow": "f1", "probe": ["cookie"]}]
        assert PW not in json.dumps(listing) and TOTP not in json.dumps(listing)
        doc = json.loads(store.path.read_text())
        assert doc["version"] == 1 and doc["sites"]["example.com"]["password"] == PW

    def test_the_file_is_owner_only(self, tmp_path):
        store = CredStore(tmp_path, environ={})
        store.add(LoginEntry(site="example.com", username="me", password=Secret(PW)))
        if os.name == "nt":
            assert store.protected in (True, False)   # icacls decides; the CLI warns on False
        else:
            assert store.protected is True
            assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
        assert not list(tmp_path.glob("logins.json.tmp-*"))

    def test_host_lookup_covers_subdomains_and_the_longest_site_wins(self, tmp_path):
        store = CredStore(tmp_path, environ={})
        store.add(LoginEntry(site="example.com", username="top", password=Secret(PW)))
        store.add(LoginEntry(site="app.example.com", username="app", password=Secret(PW)))
        assert store.for_host("www.example.com").username == "top"
        assert store.for_host("x.app.example.com").username == "app"
        assert store.for_host("example.com:8443").username == "top"
        assert store.for_host("notexample.com") is None and store.for_host("example.com.evil.test") is None

    def test_remove(self, tmp_path):
        store = CredStore(tmp_path, environ={})
        store.add(LoginEntry(site="example.com", username="me", password=Secret(PW)))
        assert store.remove("www.example.com") is True and store.sites() == []
        assert store.remove("example.com") is False

    @pytest.mark.parametrize("kw,word", [
        ({"site": "not a host!"}, "host name"), ({"username": ""}, "required"),
        ({"password": Secret("")}, "required"), ({"totp": Secret("!!")}, "base32"),
        ({"login_url": "ftp://example.com/x"}, "http")])
    def test_a_bad_entry_is_refused_without_quoting_a_value(self, tmp_path, kw, word):
        base = {"site": "example.com", "username": "me", "password": Secret(PW)}
        with pytest.raises(CredentialError) as exc:
            CredStore(tmp_path, environ={}).add(LoginEntry(**{**base, **kw}))
        assert word in str(exc.value) and PW not in str(exc.value)

    def test_a_malformed_file_is_skipped_and_its_text_is_never_logged(self, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        (tmp_path / "logins.json").write_text('{"sites": {"example.com": {"username": "me", "password": "'
                                              + PW + '"}, "broken.test": {"password": "' + PW + '"}}')
        store = CredStore(tmp_path, environ={})
        assert store.sites() == [] and store.errors == 1          # not JSON: a brace is missing
        (tmp_path / "logins.json").write_text(json.dumps({"sites": {
            "example.com": {"username": "me", "password": PW}, "broken.test": {"password": PW}}}))
        store = CredStore(tmp_path, environ={})
        assert store.sites() == ["example.com"] and store.errors == 1
        assert PW not in caplog.text and "broken.test" in caplog.text

    def test_a_change_by_another_process_is_seen(self, tmp_path):
        a, b = CredStore(tmp_path, environ={}), CredStore(tmp_path, environ={})
        assert a.sites() == []
        b.add(LoginEntry(site="example.com", username="me", password=Secret(PW)))
        a.refresh()
        assert a.sites() == ["example.com"]


class TestEnvironment:
    ENV = {"SEARCHIO_LOGIN_EXAMPLE_COM_USER": "me@example.com",
           "SEARCHIO_LOGIN_EXAMPLE_COM_PASSWORD": PW,
           "SEARCHIO_LOGIN_EXAMPLE_COM_TOTP_SECRET": TOTP,
           "SEARCHIO_LOGIN_EXAMPLE_COM_URL": "https://example.com/signin",
           "SEARCHIO_LOGIN_SHOP_USER": "s", "SEARCHIO_LOGIN_SHOP_PASSWORD": "p2-secret-value",
           "SEARCHIO_LOGIN_SHOP_SITE": "my-shop.example.org",
           "SEARCHIO_LOGIN_HALF_USER": "only-a-user"}

    def test_entries_come_from_the_environment(self, tmp_path):
        store = CredStore(tmp_path, environ=self.ENV)
        assert store.sites() == ["example.com", "my-shop.example.org"]
        e = store.get("example.com")
        assert (e.username, e.password.reveal(), e.totp.reveal(), e.login_url, e.source) == (
            "me@example.com", PW, TOTP, "https://example.com/signin", "env")
        assert store.for_host("www.my-shop.example.org").username == "s"

    def test_the_environment_wins_over_the_file_and_cannot_be_removed(self, tmp_path):
        store = CredStore(tmp_path, environ=self.ENV)
        store.add(LoginEntry(site="example.com", username="from-file", password=Secret("x-file-pw")))
        assert store.get("example.com").username == "me@example.com"
        assert store.remove("example.com") is True
        assert store.get("example.com").source == "env"

    def test_a_browser_process_never_inherits_the_secrets(self):
        env = child_env({**self.ENV, "PATH": "/bin"})
        assert "SEARCHIO_LOGIN_EXAMPLE_COM_PASSWORD" not in env
        assert "SEARCHIO_LOGIN_EXAMPLE_COM_TOTP_SECRET" not in env
        assert PW not in env.values() and TOTP not in env.values() and env["PATH"] == "/bin"

    def test_no_secret_is_a_settings_field(self):
        # A validation error prints its input: a password must never be one.
        from searchio.config import Settings

        names = [n for n in Settings.model_fields if n.startswith("login_")]
        assert sorted(names) == ["login_auto", "login_relogin_interval_s", "login_session_max_age_s",
                                 "login_timeout_s"]

    def test_fingerprint_changes_with_the_entry_and_is_not_the_password(self):
        salt = b"0123456789abcdef"
        a = LoginEntry(site="a.test", username="u", password=Secret(PW))
        b = LoginEntry(site="a.test", username="u", password=Secret(PW + "x"))
        assert a.fingerprint(salt) == a.fingerprint(salt) != b.fingerprint(salt)
        assert a.fingerprint(salt) != a.fingerprint(b"another-salt-000")
        assert PW not in a.fingerprint(salt)


# -- the session store's local side ---------------------------------------------------

def state(*cookies, origins=()):
    return {"cookies": list(cookies), "origins": list(origins)}


def ck(name, domain, value="v", **kw):
    return {"name": name, "value": value, "domain": domain, "path": "/", "expires": -1, **kw}


class TestLocalSessions:
    def test_nothing_changes_until_a_sign_in_is_saved(self, tmp_path):
        store = SessionStore("", tmp_path)
        assert store.enabled is False and store.for_host("example.com") is None
        assert store.local_sites() == [] and not (tmp_path / LOCAL_DIR).exists()

    def test_save_keeps_only_the_sites_own_cookies_and_origins(self, tmp_path):
        store = SessionStore("", tmp_path)
        sess = store.save_login("www.Example.com", state(
            ck("sid", ".example.com", "tok", httpOnly=True, secure=True), ck("pref", "app.example.com"),
            ck("ga", ".tracker.test"), ck("old", ".example.com", expires=5),
            origins=[{"origin": "https://app.example.com", "localStorage": [{"name": "k", "value": "v"}]},
                     {"origin": "https://tracker.test", "localStorage": [{"name": "t", "value": "1"}]}]),
            method="scripted", login_url="https://example.com/login", user_agent="UA-1")
        assert sess.key == "example.com" and sess.local and sess.eager and sess.method == "scripted"
        assert sorted(c["name"] for c in sess.cookies) == ["pref", "sid"]
        assert [o["origin"] for o in sess.origins] == ["https://app.example.com"]
        assert store.for_host("www.example.com") is sess and store.for_host("app.example.com") is sess
        assert store.local_sites() == ["example.com"] and store.enabled

    def test_it_survives_a_restart_with_its_scope_method_time_and_user_agent(self, tmp_path):
        SessionStore("", tmp_path).save_login("example.com", state(
            ck("sid", ".example.com", "tok"), ck("host", "example.com", "h")),
            method="by_hand", user_agent="UA-1", created_at=1234.5)
        store = SessionStore("", tmp_path)
        sess = store.local_session("example.com")
        assert sess.method == "by_hand" and sess.created_at == 1234.5 and sess.eager
        assert store.pinned_ua(sess) == "UA-1"            # the browser that signed in, not a persona
        by = {c["name"]: c for c in sess.cookies}
        assert by["sid"]["host_only"] is False and by["host"]["host_only"] is True
        assert store.cookie_header(sess, "www.example.com", "https") == "sid=tok; host=h"
        assert store.cookie_header(sess, "app.example.com", "https") == "sid=tok"
        assert store.playwright_origins(sess) == []

    def test_a_state_without_a_cookie_for_the_site_is_not_saved(self, tmp_path):
        store = SessionStore("", tmp_path)
        assert store.save_login("example.com", state(ck("ga", ".tracker.test")), method="scripted") is None
        assert store.save_login("example.com", {"cookies": "nope"}, method="scripted") is None
        assert store.local_session("example.com") is None

    def test_a_new_sign_in_replaces_the_old_session(self, tmp_path):
        store = SessionStore("", tmp_path)
        store.save_login("example.com", state(ck("sid", ".example.com", "one")), method="scripted")
        store.save_login("example.com", state(ck("sid", ".example.com", "two")), method="by_hand")
        sess = store.for_host("example.com")
        assert sess.method == "by_hand" and store.cookie_header(sess, "example.com", "https") == "sid=two"
        assert len(list((tmp_path / LOCAL_DIR).glob("*.json"))) == 1

    def test_drop(self, tmp_path):
        store = SessionStore("", tmp_path)
        store.save_login("example.com", state(ck("sid", ".example.com")), method="scripted", user_agent="UA")
        assert store.drop_login("example.com") is True
        assert store.for_host("example.com") is None and store.drop_login("example.com") is False
        assert "example.com" not in json.loads((tmp_path / "session_pins.json").read_text())

    def test_a_rotation_goes_back_into_the_file(self, tmp_path):
        store = SessionStore("", tmp_path)
        sess = store.save_login("example.com", state(ck("sid", ".example.com", "one")), method="scripted")
        assert store.apply_response(sess, ["sid=two; Path=/; Domain=example.com"], "example.com", "https")
        assert store.request_writeback(sess) is True
        assert store.request_writeback(sess) is False            # unchanged: not written twice
        again = SessionStore("", tmp_path).local_session("example.com")
        assert again.cookies[0]["value"] == "two" and again.method == "scripted"
        assert not (tmp_path / LOCAL_DIR / "writeback").exists()
        # a jar the site logged out is not written over the good one
        store.apply_response(sess, ["sid=; Max-Age=0; Domain=example.com"], "example.com", "https")
        assert store.request_writeback(sess) is False

    def test_a_local_session_owns_the_site_over_a_cloud_file(self, tmp_path):
        cloud = tmp_path / "cloud"
        cloud.mkdir()
        (cloud / "example.com.json").write_text(json.dumps({
            "cookies": [ck("li", ".example.com", "cloud")],
            "swarmio": {"platform": "ex", "label": "a"},
            "searchio": {"site": "example.com", "method": "scripted"}}))   # a cloud file cannot claim to be ours
        store = SessionStore(str(cloud), tmp_path / "state")
        first = store.for_host("example.com")
        assert first.local is False and first.eager is False and first.platform == "ex"
        store.save_login("example.com", state(ck("sid", ".example.com", "mine")), method="scripted")
        assert store.for_host("example.com").local is True
        store.drop_login("example.com")
        assert store.for_host("example.com").platform == "ex"    # the cloud jar answers again

    def test_loopback_is_the_one_plaintext_exception(self, tmp_path):
        store = SessionStore("", tmp_path)
        sess = store.save_login("127.0.0.1", state(ck("sid", "127.0.0.1")), method="scripted")
        assert store.attachable(sess, "http://127.0.0.1:8080/members") is True
        assert store.for_host("127.0.0.1:8080") is sess
        other = store.save_login("example.com", state(ck("sid", ".example.com")), method="scripted")
        assert store.attachable(other, "http://example.com/x") is False
        assert store.attachable(other, "https://example.com/x") is True

    def test_no_value_is_logged(self, tmp_path, caplog):
        caplog.set_level(logging.DEBUG)
        store = SessionStore("", tmp_path)
        sess = store.save_login("example.com", state(ck("sid", ".example.com", "tok-SECRET-VALUE-77")),
                                method="scripted")
        store.request_writeback(sess)
        store.drop_login("example.com")
        assert "tok-SECRET-VALUE-77" not in caplog.text and "example.com" in caplog.text

    def test_the_session_file_is_owner_only_on_posix(self, tmp_path):
        store = SessionStore("", tmp_path)
        sess = store.save_login("example.com", state(ck("sid", ".example.com")), method="scripted")
        if os.name != "nt":
            assert stat.S_IMODE(sess.path.stat().st_mode) == 0o600
        assert time.time() - sess.created_at < 30
