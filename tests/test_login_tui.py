"""Headless workflows for the interactive login table."""

from __future__ import annotations

import asyncio
import threading

import pytest

from textual.widgets import DataTable, Input

from searchio.login_tui import LoginController, LoginTUI
from searchio.net import credcrypt
from searchio.net.credstore import CredStore, LoginEntry, Secret

PW = "pw-TUI-SECRET-7120"
TOTP = "JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP"


class FakeController:
    """A real store with browser calls replaced by recording fakes."""

    def __init__(self, tmp_path):
        self.store = CredStore(tmp_path, environ={credcrypt.KEY_ENV: credcrypt.new_key()})
        self.calls = []

    def snapshot(self):
        rows = []
        for item in self.store.listing():
            rows.append({**item, "configured": True, "session_saved": False, "auto": True})
        return {"sites": rows, "storage": self.store.storage()}

    def get(self, site):
        return self.store.get(site)

    def save(self, values, existing=None):
        return LoginController.save(self, values, existing)

    def remove(self, site):
        self.store.remove(site)
        self.calls.append(("remove", site))

    def logout(self, site):
        self.calls.append(("logout", site))
        return {"ok": True}

    def sign_in(self, site):
        self.calls.append(("sign_in", site))
        return {"ok": True, "site": site}

    def open_window(self, site):
        self.calls.append(("open", site))
        return {"ok": True, "site": site}

    def finish_window(self):
        return True

    def set_encryption(self, enabled):
        return self.store.encrypt() if enabled else self.store.decrypt()


async def settle(pilot, rounds=8):
    for _ in range(rounds):
        await pilot.pause(0.03)
        await asyncio.sleep(0)


async def wait_until(pilot, predicate):
    for _ in range(150):
        await pilot.pause(0.02)
        if predicate():
            return
    raise AssertionError("timed out waiting for the TUI operation")


async def wait_for(pilot, selector):
    await wait_until(pilot, lambda: bool(pilot.app.screen.query(selector)))


def add_entry(controller, site="example.com", user="me"):
    controller.store.add(LoginEntry(site=site, username=user, password=Secret(PW), totp=Secret(TOTP),
                                    login_url="https://example.com/login", flow="site-login"))


async def test_table_shows_public_state_and_never_a_secret(tmp_path):
    controller = FakeController(tmp_path)
    add_entry(controller)
    app = LoginTUI(controller)
    async with app.run_test(size=(120, 36)) as pilot:
        await settle(pilot)
        table = app.screen.query_one("#logins", DataTable)
        assert table.row_count == 1
        rendered = " ".join(str(cell) for cell in table.get_row_at(0))
        assert "example.com" in rendered and "me" in rendered and "yes" in rendered
        assert PW not in rendered and TOTP not in rendered
        assert "PLAINTEXT" in str(app.screen.query_one("#storage").render())


async def test_add_edit_and_remove_from_the_table(tmp_path):
    controller = FakeController(tmp_path)
    app = LoginTUI(controller)
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(pilot)
        await pilot.press("a")
        await wait_for(pilot, "#site")
        app.screen.query_one("#site", Input).value = "Example.com"
        app.screen.query_one("#username", Input).value = "first-user"
        app.screen.query_one("#password", Input).value = PW
        app.screen.query_one("#totp", Input).value = TOTP
        assert app.screen.query_one("#password", Input).password is True
        assert app.screen.query_one("#totp", Input).password is True
        await pilot.click("#save")
        await wait_until(pilot, lambda: controller.store.get("example.com") is not None)
        saved = controller.store.get("example.com")
        assert saved.username == "first-user" and saved.password.reveal() == PW
        await wait_until(pilot, lambda: not app.busy)

        await pilot.press("e")
        await wait_for(pilot, "#site")
        assert app.screen.query_one("#site", Input).disabled is True
        assert app.screen.query_one("#password", Input).value == ""
        assert app.screen.query_one("#totp", Input).value == ""
        app.screen.query_one("#username", Input).value = "changed-user"
        await pilot.click("#save")
        await wait_until(pilot, lambda: (controller.store.get("example.com") is not None and
                                         controller.store.get("example.com").username == "changed-user"))
        changed = controller.store.get("example.com")
        assert changed.username == "changed-user"
        assert changed.password.reveal() == PW and changed.totp.reveal() == TOTP
        await wait_until(pilot, lambda: not app.busy)

        await pilot.press("d")
        await wait_for(pilot, "#confirm")
        await pilot.click("#confirm")
        await wait_until(pilot, lambda: controller.store.get("example.com") is None)
        assert controller.store.get("example.com") is None
        assert ("remove", "example.com") in controller.calls


async def test_sign_in_logout_and_encryption_actions_refresh_the_table(tmp_path):
    controller = FakeController(tmp_path)
    add_entry(controller)
    app = LoginTUI(controller)
    async with app.run_test(size=(120, 36)) as pilot:
        await settle(pilot)
        await pilot.press("s")
        await settle(pilot)
        await pilot.press("l")
        await settle(pilot)
        assert ("sign_in", "example.com") in controller.calls
        assert ("logout", "example.com") in controller.calls

        await pilot.press("x")
        await settle(pilot)
        assert controller.store.storage()["encrypted"] is True
        assert PW not in controller.store.path.read_text()
        assert "ENCRYPTED" in str(app.screen.query_one("#storage").render())

        await pilot.press("x")
        await wait_for(pilot, "#confirm")
        await pilot.click("#confirm")
        await settle(pilot)
        assert controller.store.storage()["encrypted"] is False


async def test_environment_entries_are_read_only(tmp_path):
    controller = FakeController(tmp_path)
    original = controller.snapshot

    def snapshot():
        result = original()
        result["sites"] = [{"site": "env.test", "username": "u", "source": "env",
                            "configured": True, "session_saved": False}]
        return result

    controller.snapshot = snapshot
    app = LoginTUI(controller)
    async with app.run_test(size=(100, 32)) as pilot:
        await settle(pilot)
        await pilot.press("e")
        await settle(pilot)
        assert not app.query("#form-box")
        await pilot.press("d")
        await settle(pilot)
        assert not app.query("#confirm-box")
        assert controller.calls == []


async def test_locked_store_is_visible_and_cannot_be_edited(tmp_path):
    controller = FakeController(tmp_path)
    add_entry(controller)
    controller.store.encrypt()
    wrong = CredStore(tmp_path, environ={credcrypt.KEY_ENV: credcrypt.new_key()})
    controller.store = wrong
    app = LoginTUI(controller)
    async with app.run_test(size=(120, 32)) as pilot:
        await settle(pilot)
        assert "LOCKED" in str(app.screen.query_one("#storage").render())
        assert app.rows == []
        before = wrong.path.read_bytes()
        await pilot.press("a")
        await wait_for(pilot, "#site")
        app.screen.query_one("#site", Input).value = "new.test"
        app.screen.query_one("#username", Input).value = "u"
        app.screen.query_one("#password", Input).value = PW
        await pilot.click("#save")
        await settle(pilot)
        assert wrong.path.read_bytes() == before


@pytest.mark.parametrize("height", [8, 6])
async def test_add_save_stays_visible_on_a_short_terminal(tmp_path, height):
    controller = FakeController(tmp_path)
    app = LoginTUI(controller)
    async with app.run_test(size=(80, height)) as pilot:
        await settle(pilot)
        await pilot.press("a")
        await wait_for(pilot, "#site")
        app.screen.query_one("#site", Input).value = "short.test"
        app.screen.query_one("#username", Input).value = "u"
        app.screen.query_one("#password", Input).value = PW
        assert await pilot.click("#save") is True
        await wait_until(pilot, lambda: controller.store.get("short.test") is not None)


async def test_refresh_cannot_unlock_busy_during_another_operation(tmp_path):
    class SlowRefreshController(FakeController):
        def __init__(self, path):
            super().__init__(path)
            self.snapshots = 0
            self.refresh_started = threading.Event()
            self.release_refresh = threading.Event()

        def snapshot(self):
            self.snapshots += 1
            if self.snapshots > 1:
                self.refresh_started.set()
                self.release_refresh.wait(5)
            return super().snapshot()

    controller = SlowRefreshController(tmp_path)
    add_entry(controller)
    app = LoginTUI(controller)
    async with app.run_test(size=(100, 32)) as pilot:
        await settle(pilot)
        try:
            await pilot.press("s")
            await wait_until(pilot, controller.refresh_started.is_set)
            assert app.busy is True
            await pilot.press("l")
            await settle(pilot)
            assert ("logout", "example.com") not in controller.calls
        finally:
            controller.release_refresh.set()
        await wait_until(pilot, lambda: not app.busy)
        await pilot.press("l")
        await wait_until(pilot, lambda: ("logout", "example.com") in controller.calls)
