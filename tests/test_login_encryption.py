"""Optional authenticated encryption for the site login store."""

from __future__ import annotations

import concurrent.futures
import json
import time
from pathlib import Path

import pytest

from searchio.net import credcrypt
from searchio.net.credcrypt import KEY_ENV, VaultError
from searchio.net.credstore import CredentialError, CredStore, LoginEntry, Secret
from searchio.net.sidecar import child_env

PW = "pw-ENCRYPTED-STORE-9981"
TOTP = "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP"


def entry(site: str = "example.com", user: str = "me") -> LoginEntry:
    return LoginEntry(site=site, username=user, password=Secret(PW), totp=Secret(TOTP),
                      login_url="https://example.com/login", probe={"cookie": "sid"})


def env_key() -> dict[str, str]:
    return {KEY_ENV: credcrypt.new_key()}


class TestEncryptedStore:
    def test_encrypt_round_trip_and_later_writes_stay_encrypted(self, tmp_path):
        env = env_key()
        store = CredStore(tmp_path, environ=env)
        store.add(entry())
        assert PW in store.path.read_text()

        state = store.encrypt()
        raw = store.path.read_text()
        doc = json.loads(raw)
        assert state["encrypted"] is True and state["key_source"] == "environment"
        assert doc["version"] == 2 and doc["cipher"] == "AES-256-GCM"
        assert "sites" not in doc
        assert PW not in raw and TOTP not in raw and "username" not in raw and "example.com" not in raw

        again = CredStore(tmp_path, environ=env)
        loaded = again.get("example.com")
        assert loaded.password.reveal() == PW and loaded.totp.reveal() == TOTP
        assert loaded.probe == {"cookie": "sid"}
        again.add(entry("other.test", "second"))
        assert PW not in again.path.read_text()
        assert again.storage()["encrypted"] is True
        assert sorted(again.sites()) == ["example.com", "other.test"]
        assert again.remove("example.com") is True
        assert CredStore(tmp_path, environ=env).sites() == ["other.test"]

    def test_decrypt_restores_the_version_one_document(self, tmp_path):
        env = env_key()
        store = CredStore(tmp_path, environ=env)
        store.add(entry())
        store.encrypt()
        first = json.loads(store.path.read_text())
        store.decrypt()
        store.encrypt()
        second = json.loads(store.path.read_text())
        assert first["nonce"] != second["nonce"]
        store.decrypt()
        doc = json.loads(store.path.read_text())
        assert doc["version"] == 1 and doc["sites"]["example.com"]["password"] == PW
        assert store.storage()["encrypted"] is False

    def test_encrypt_can_start_with_an_empty_store(self, tmp_path):
        store = CredStore(tmp_path, environ=env_key())
        state = store.encrypt()
        assert state["exists"] and state["encrypted"] and store.sites() == []
        store.add(entry())
        assert CredStore(tmp_path, environ=store._env()).get("example.com").password.reveal() == PW

    def test_wrong_key_locks_and_never_overwrites_the_file(self, tmp_path):
        good = env_key()
        store = CredStore(tmp_path, environ=good)
        store.add(entry())
        store.encrypt()
        ciphertext = store.path.read_bytes()

        bad = CredStore(tmp_path, environ=env_key())
        assert bad.sites() == []
        assert bad.storage()["encrypted"] is True
        assert "wrong" in bad.storage()["error"] or "changed" in bad.storage()["error"]
        with pytest.raises(CredentialError):
            bad.add(entry("new.test"))
        with pytest.raises(CredentialError):
            bad.remove("example.com")
        with pytest.raises(CredentialError):
            bad.decrypt()
        assert store.path.read_bytes() == ciphertext

    def test_tampering_is_not_a_plaintext_fallback(self, tmp_path):
        env = env_key()
        store = CredStore(tmp_path, environ=env)
        store.add(entry())
        store.encrypt()
        doc = json.loads(store.path.read_text())
        doc["ciphertext"] = doc["ciphertext"][:-8] + "AAAAAAAA"
        store.path.write_text(json.dumps(doc))
        locked = CredStore(tmp_path, environ=env)
        assert locked.sites() == [] and locked.last_error
        with pytest.raises(CredentialError):
            locked.add(entry("new.test"))

    def test_malformed_envelope_is_write_protected(self, tmp_path):
        store = CredStore(tmp_path, environ=env_key())
        store.path.write_text(json.dumps({"version": 2, "cipher": "AES-256-GCM", "nonce": "bad"}))
        assert store.sites() == [] and store.last_error
        with pytest.raises(CredentialError):
            store.add(entry())

    def test_storage_metadata_has_no_key_or_secret(self, tmp_path):
        env = env_key()
        store = CredStore(tmp_path, environ=env)
        store.add(entry())
        state = store.encrypt()
        rendered = json.dumps(state)
        assert PW not in rendered and TOTP not in rendered and env[KEY_ENV] not in rendered


class TestFailureSafety:
    def test_a_stat_error_cannot_replace_an_encrypted_store(self, tmp_path, monkeypatch):
        store = CredStore(tmp_path, environ=env_key())
        store.add(entry("original.test"))
        store.encrypt()
        before = store.path.read_bytes()
        original_stat = Path.stat
        failed = False

        def flaky_stat(path, *args, **kwargs):
            nonlocal failed
            if path == store.path and not failed:
                failed = True
                raise OSError("injected transient stat failure")
            return original_stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", flaky_stat)
        with pytest.raises(CredentialError, match="inspected"):
            store.add(entry("new.test"))
        assert failed and store.path.read_bytes() == before

    def test_malformed_entries_are_not_deleted_by_a_rewrite(self, tmp_path):
        store = CredStore(tmp_path, environ=env_key())
        store.path.write_text(json.dumps({"version": 1, "sites": {
            "good.test": {"username": "u", "password": PW},
            "broken.test": {"username": "u", "password": ""},
        }}))
        before = store.path.read_bytes()
        assert store.sites() == ["good.test"] and "malformed entry" in store.last_error
        operations = (store.encrypt, store.decrypt, lambda: store.add(entry("new.test")),
                      lambda: store.remove("good.test"))
        for operation in operations:
            with pytest.raises(CredentialError, match="malformed entry"):
                operation()
            assert store.path.read_bytes() == before

    def test_duplicate_normalized_sites_are_not_deleted_by_a_rewrite(self, tmp_path):
        store = CredStore(tmp_path, environ=env_key())
        store.path.write_text(json.dumps({"version": 1, "sites": {
            "www.example.com": {"username": "first", "password": PW},
            "example.com": {"username": "second", "password": PW + "-other"},
        }}))
        before = store.path.read_bytes()
        assert store.sites() == ["example.com"] and "duplicate entries" in store.last_error
        with pytest.raises(CredentialError, match="duplicate entries"):
            store.encrypt()
        assert store.path.read_bytes() == before

    def test_a_second_instance_waits_for_the_write_lock(self, tmp_path):
        first = CredStore(tmp_path, environ=env_key())
        second = CredStore(tmp_path, environ=first._env())
        first.add(entry("original.test"))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            with first._write_lock:
                pending = pool.submit(second.add, entry("new.test"))
                time.sleep(0.15)
                assert not pending.done()
            pending.result(timeout=10)
        first.refresh()
        second.refresh()
        assert first.sites() == ["new.test", "original.test"]
        assert second.sites() == ["new.test", "original.test"]


class TestKeys:
    @pytest.mark.parametrize("bad", ["short", "!!!!", "YWJjZA"])
    def test_bad_environment_key_is_a_safe_error(self, bad):
        with pytest.raises(VaultError) as exc:
            credcrypt.encryption_key({KEY_ENV: bad})
        assert KEY_ENV in str(exc.value) and bad not in str(exc.value)

    def test_key_never_reaches_a_browser_child(self):
        env = {KEY_ENV: credcrypt.new_key(), "PATH": "/bin"}
        child = child_env(env)
        assert KEY_ENV not in child and env[KEY_ENV] not in child.values()

    def test_os_vault_key_is_created_once_and_reused(self, tmp_path, monkeypatch):
        saved = {}

        class FakeKeyring:
            @staticmethod
            def get_password(service, user):
                assert service == credcrypt.KEYRING_SERVICE and user == credcrypt.KEYRING_USER
                return saved.get("key")

            @staticmethod
            def set_password(service, user, value):
                saved["key"] = value

        monkeypatch.setitem(__import__("sys").modules, "keyring", FakeKeyring)
        store = CredStore(tmp_path, environ={})
        store.add(entry())
        store.encrypt()
        assert saved["key"]
        assert CredStore(tmp_path, environ={}).get("example.com").password.reveal() == PW
        assert len(saved) == 1

    def test_vault_initialization_is_serialized_across_callers(self, tmp_path, monkeypatch):
        saved = {}
        writes = []

        class FakeKeyring:
            @staticmethod
            def get_password(service, user):
                value = saved.get("key")
                if value is None:
                    time.sleep(0.1)  # the old check/create race had a wide window here
                return value

            @staticmethod
            def set_password(service, user, value):
                writes.append(value)
                saved["key"] = value

        monkeypatch.setitem(__import__("sys").modules, "keyring", FakeKeyring)
        monkeypatch.setattr(credcrypt, "_vault_lock_path", lambda: tmp_path / "vault-init.lock")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            keys = list(pool.map(lambda _: credcrypt.encryption_key({}, create=True)[0], range(2)))
        assert keys[0] == keys[1] and len(keys[0]) == 32
        assert len(writes) == 1

    def test_vault_failure_leaves_plaintext_untouched(self, tmp_path, monkeypatch):
        def refuse(create):
            raise VaultError("vault is locked")

        monkeypatch.setattr(credcrypt, "_vault_key", refuse)
        store = CredStore(tmp_path, environ={})
        store.add(entry())
        before = store.path.read_bytes()
        with pytest.raises(CredentialError, match="vault is locked"):
            store.encrypt()
        assert store.path.read_bytes() == before
        assert store.get("example.com").password.reveal() == PW
