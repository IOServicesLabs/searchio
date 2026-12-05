"""Interactive terminal UI for site logins and their saved sessions.

The table never contains a password or TOTP value. Browser work runs in worker
threads so the terminal stays responsive. Recording remains outside this UI:
it needs a person at a browser window from the start.
"""

from __future__ import annotations

import asyncio
from typing import Any

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, DataTable, Footer, Header, Input, Label, Static

from .net.credstore import CredentialError, CredStore, LoginEntry, Secret, site_name


def _age(seconds: Any) -> str:
    if seconds is None:
        return "—"
    value = max(0, int(seconds))
    if value < 120:
        return f"{value}s"
    if value < 7200:
        return f"{value // 60}m"
    if value < 172800:
        return f"{value // 3600}h"
    return f"{value // 86400}d"


def _safe_error(exc: Exception) -> str:
    if isinstance(exc, (CredentialError, OSError)):
        return str(exc)[:500]
    return f"the operation failed ({type(exc).__name__})"


class LoginController:
    """Synchronous operations for the TUI's worker threads."""

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.store = CredStore(settings.state_dir)
        self._hand_loop: asyncio.AbstractEventLoop | None = None
        self._hand_done: asyncio.Event | None = None

    def _call(self, method: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        from .engine import Engine

        async def go() -> dict[str, Any]:
            async with Engine(self.settings) as engine:
                return await getattr(engine, method)(*args, **kwargs)

        return asyncio.run(go())

    def snapshot(self) -> dict[str, Any]:
        from .engine import Engine

        async def go() -> dict[str, Any]:
            async with Engine(self.settings) as engine:
                return engine.login_status()

        status = asyncio.run(go())
        status["storage"] = self.store.storage()
        return status

    def get(self, site: str) -> LoginEntry | None:
        self.store.refresh()
        return self.store.get(site)

    def save(self, values: dict[str, Any], existing: LoginEntry | None = None) -> None:
        password = values["password"] or (existing.password.reveal() if existing else "")
        totp = values["totp"] or (existing.totp.reveal() if existing else "")
        if values.get("clear_totp"):
            totp = ""
        entry = LoginEntry(
            site=values["site"],
            username=values["username"].strip(),
            password=Secret(password),
            totp=Secret(totp.strip()),
            login_url=values["login_url"].strip(),
            fields=dict(existing.fields) if existing else {},
            probe=dict(existing.probe) if existing else {},
            flow=values["flow"].strip(),
            captcha=existing.captcha if existing else "stop",
            max_age_s=existing.max_age_s if existing else 0.0,
        )
        self.store.add(entry)

    def remove(self, site: str) -> None:
        if not self.store.remove(site):
            entry = self.store.get(site)
            if entry is not None and entry.source == "env":
                raise CredentialError("this entry comes from the environment; unset its variables instead")
        self._call("logout", site)

    def logout(self, site: str) -> dict[str, Any]:
        return self._call("logout", site)

    def sign_in(self, site: str) -> dict[str, Any]:
        return self._call("login", site, force=True)

    def open_window(self, site: str) -> dict[str, Any]:
        from .engine import Engine

        async def go() -> dict[str, Any]:
            done = asyncio.Event()
            self._hand_loop = asyncio.get_running_loop()
            self._hand_done = done
            try:
                async with Engine(self.settings) as engine:
                    return await engine.login(site, by_hand=True, done=done)
            finally:
                self._hand_loop = None
                self._hand_done = None

        return asyncio.run(go())

    def finish_window(self) -> bool:
        loop, done = self._hand_loop, self._hand_done
        if loop is None or done is None:
            return False
        loop.call_soon_threadsafe(done.set)
        return True

    def set_encryption(self, enabled: bool) -> dict[str, Any]:
        return self.store.encrypt() if enabled else self.store.decrypt()


class ConfirmScreen(ModalScreen[bool]):
    """A small destructive-action confirmation."""

    CSS = """
    ConfirmScreen { align: center middle; }
    #confirm-box { width: 66; max-width: 90%; height: auto; padding: 1 2;
                   border: round $warning; background: $surface; }
    #confirm-title { text-style: bold; color: $warning; margin-bottom: 1; }
    #confirm-buttons { height: auto; align-horizontal: right; margin-top: 1; }
    #confirm-buttons Button { margin-left: 1; }
    """

    def __init__(self, title: str, message: str, confirm: str = "Confirm") -> None:
        super().__init__()
        self.title_text = title
        self.message = message
        self.confirm = confirm

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-box"):
            yield Label(self.title_text, id="confirm-title")
            yield Label(self.message)
            with Horizontal(id="confirm-buttons"):
                yield Button("Cancel", id="cancel")
                yield Button(self.confirm, id="confirm", variant="warning")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "confirm")


class LoginFormScreen(ModalScreen[dict[str, Any] | None]):
    """Add or edit public fields; secrets are write-only password inputs."""

    CSS = """
    LoginFormScreen { align: center middle; }
    #form-box { width: 76; max-width: 94%; height: 90%; max-height: 90%;
                padding: 1 2; border: round $accent; background: $surface; }
    #form-fields { height: 1fr; }
    #form-title { text-style: bold; color: $accent; margin-bottom: 1; }
    .field-label { margin-top: 1; color: $text-muted; }
    #form-buttons { height: auto; align-horizontal: right; margin-top: 1; }
    #form-buttons Button { margin-left: 1; }
    LoginFormScreen.short #form-box { height: 100%; max-height: 100%; padding: 0 1; border: none; }
    LoginFormScreen.short #form-title, LoginFormScreen.short .field-label { display: none; }
    LoginFormScreen.short #form-buttons { height: 3; margin-top: 0; }
    """

    def __init__(self, entry: LoginEntry | None = None) -> None:
        super().__init__()
        self.entry = entry

    def compose(self) -> ComposeResult:
        entry = self.entry
        with Vertical(id="form-box"):
            yield Label("Edit login" if entry else "Add login", id="form-title")
            with VerticalScroll(id="form-fields"):
                yield Label("Site host", classes="field-label")
                yield Input(entry.site if entry else "", placeholder="example.com", id="site",
                            disabled=entry is not None)
                yield Label("User name or e-mail", classes="field-label")
                yield Input(entry.username if entry else "", placeholder="me@example.com", id="username")
                yield Label("Password" + (" — leave blank to keep the saved value" if entry else ""),
                            classes="field-label")
                yield Input("", placeholder="••••••••", password=True, id="password")
                yield Label("TOTP secret" + (" — leave blank to keep the saved value" if entry else " — optional"),
                            classes="field-label")
                yield Input("", placeholder="Base32 or otpauth:// URI", password=True, id="totp")
                if entry and entry.totp:
                    yield Checkbox("Remove the saved TOTP secret", id="clear_totp")
                yield Label("Login page URL — optional", classes="field-label")
                yield Input(entry.login_url if entry else "", placeholder="https://example.com/login",
                            id="login_url")
                yield Label("Recorded flow — optional", classes="field-label")
                yield Input(entry.flow if entry else "", placeholder="flow name", id="flow")
            with Horizontal(id="form-buttons"):
                yield Button("Cancel", id="cancel")
                yield Button("Save", id="save", variant="primary")

    def on_resize(self, event) -> None:
        # Below sixteen rows, labels and chrome would push the action bar out
        # of the modal. Placeholders still name every field; the inputs scroll.
        self.set_class(event.size.height < 16, "short")

    def _save(self) -> None:
        values: dict[str, Any] = {
            key: self.query_one(f"#{key}", Input).value
            for key in ("site", "username", "password", "totp", "login_url", "flow")
        }
        clear = self.query("#clear_totp")
        values["clear_totp"] = bool(clear and clear.first(Checkbox).value)
        self.dismiss(values)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "save":
            self._save()
        else:
            self.dismiss(None)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "password" or not self.entry:
            self._save()


class LoginTUI(App[None]):
    """The login table. A controller is injectable for headless tests."""

    TITLE = "searchio logins"
    SUB_TITLE = "credentials & sessions"
    CSS = """
    #storage { height: 3; padding: 0 2; background: $boost; color: $text; }
    #table-wrap { height: 1fr; padding: 0 1; }
    DataTable { height: 1fr; border: round $primary; }
    DataTable > .datatable--header { text-style: bold; }
    #detail { height: 5; margin: 0 1 1 1; padding: 0 1; border: round $panel;
              background: $boost; }
    """
    BINDINGS = [
        Binding("a", "add", "Add"),
        Binding("e", "edit", "Edit"),
        Binding("s", "sign_in", "Sign in"),
        Binding("o", "open_window", "Open window"),
        Binding("f", "finish_window", "Finish window", show=False),
        Binding("l", "logout", "Logout"),
        Binding("d", "remove", "Remove"),
        Binding("x", "encryption", "Encrypt/decrypt"),
        Binding("r", "refresh", "Refresh"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, controller: Any) -> None:
        super().__init__()
        self.controller = controller
        self.rows: list[dict[str, Any]] = []
        self.storage: dict[str, Any] = {}
        self.busy = False
        self._opening = False

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("Loading login store…", id="storage")
        with Vertical(id="table-wrap"):
            table = DataTable(id="logins", zebra_stripes=True, cursor_type="row")
            table.add_columns("SITE", "USER", "SOURCE", "SESSION", "AGE", "2FA", "STATE")
            yield table
        yield Static("Select a row to see its state.", id="detail")
        yield Footer()

    def on_mount(self) -> None:
        self.busy = True
        self.refresh_data()

    def selected(self) -> dict[str, Any] | None:
        if not self.rows:
            return None
        index = self.query_one("#logins", DataTable).cursor_row
        return self.rows[index] if 0 <= index < len(self.rows) else None

    def _storage_text(self) -> Text:
        state = self.storage
        if state.get("error"):
            return Text(f" LOCKED  {state['error']}", style="bold white on red")
        if state.get("encrypted"):
            source = "environment" if state.get("key_source") == "environment" else "OS vault"
            return Text(f" ENCRYPTED  AES-256-GCM · key: {source} · {state.get('path', '')}",
                        style="black on green")
        protected = state.get("protected")
        if protected is False:
            return Text(f" PLAINTEXT  PERMISSIONS NOT RESTRICTED · {state.get('path', '')}",
                        style="bold white on red")
        if protected is True:
            return Text(f" PLAINTEXT  owner-only file · press x to encrypt · {state.get('path', '')}",
                        style="black on yellow")
        return Text(f" PLAINTEXT  permissions unverified · press x to encrypt · {state.get('path', '')}",
                    style="black on yellow")

    def _apply_snapshot(self, snapshot: dict[str, Any]) -> None:
        selected_site = (self.selected() or {}).get("site")
        self.rows = list(snapshot.get("sites") or [])
        self.storage = dict(snapshot.get("storage") or {})
        if snapshot.get("credential_error") and not self.storage.get("error"):
            self.storage["error"] = snapshot["credential_error"]
        self.query_one("#storage", Static).update(self._storage_text())
        table = self.query_one("#logins", DataTable)
        table.clear()
        for row in self.rows:
            if row.get("locked"):
                state = Text("locked", style="bold red")
            elif row.get("expired"):
                state = Text("expired", style="yellow")
            elif row.get("last_reason") and row.get("last_reason") != "ok":
                state = Text(str(row["last_reason"]), style="yellow")
            elif row.get("configured"):
                state = Text("auto" if row.get("auto") else "manual", style="green")
            else:
                state = Text("session only", style="dim")
            session = Text("saved", style="green") if row.get("session_saved") else Text("—", style="dim")
            table.add_row(
                str(row.get("site", "")), str(row.get("username", "") or "—"),
                str(row.get("source", "") or "—"), session, _age(row.get("age")),
                "yes" if row.get("totp") else "—", state, key=str(row.get("site", "")),
            )
        if selected_site:
            for index, row in enumerate(self.rows):
                if row.get("site") == selected_site:
                    table.move_cursor(row=index)
                    break
        self._show_detail()
        self.busy = False

    def _show_detail(self) -> None:
        row = self.selected()
        if row is None:
            message = "No logins or saved sessions. Press a to add a login."
            if self.storage.get("error"):
                message = "The store is locked. Fix its key before changing entries."
            self.query_one("#detail", Static).update(message)
            return
        lines = [f"{row.get('site')}  ·  {row.get('username') or 'saved session only'}"]
        if row.get("source") == "env":
            lines.append("Environment entry: edit or remove its SEARCHIO_LOGIN_* variables, not this table.")
        if row.get("next"):
            lines.append(str(row["next"]))
        elif row.get("session_saved"):
            lines.append(f"Session: {row.get('method') or 'saved'} · age {_age(row.get('age'))} · "
                         f"{'expired' if row.get('expired') else 'usable'}")
        else:
            lines.append("No saved session. Press s to sign in or o to use a visible browser.")
        self.query_one("#detail", Static).update("\n".join(lines)[:1600])

    def on_data_table_row_highlighted(self, _event: DataTable.RowHighlighted) -> None:
        self._show_detail()

    @work(thread=True)
    def refresh_data(self) -> None:
        try:
            snapshot = self.controller.snapshot()
        except Exception as exc:  # noqa: BLE001 -- shown without arbitrary exception text
            snapshot = {"sites": [], "storage": {"error": _safe_error(exc)}}
        self.call_from_thread(self._apply_snapshot, snapshot)

    def _start(self) -> bool:
        if self.busy:
            self.notify("Another operation is still running.", severity="warning")
            return False
        self.busy = True
        return True

    def _done(self, message: str, error: str = "") -> None:
        self._opening = False
        if error:
            self.notify(error, title="Login operation failed", severity="error", timeout=10)
        else:
            self.notify(message, timeout=5)
        self.refresh_data()

    @work(thread=True)
    def _save_worker(self, values: dict[str, Any], existing: LoginEntry | None = None) -> None:
        try:
            self.controller.save(values, existing)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._done, "", _safe_error(exc))
            return
        self.call_from_thread(self._done, f"Saved {site_name(values['site'])}.")

    @work
    async def action_add(self) -> None:
        values = await self.push_screen_wait(LoginFormScreen())
        if values and self._start():
            self._save_worker(values)

    @work
    async def action_edit(self) -> None:
        row = self.selected()
        if not row or not row.get("configured"):
            self.notify("Select a configured login.", severity="warning")
            return
        if row.get("source") == "env":
            self.notify("Environment entries are read-only here.", severity="warning")
            return
        if self.storage.get("error"):
            self.notify("Unlock the store before editing it.", severity="error")
            return
        entry = self.controller.get(str(row["site"]))
        if entry is None:
            self.notify("The entry changed. Refresh and try again.", severity="warning")
            return
        values = await self.push_screen_wait(LoginFormScreen(entry))
        if values and self._start():
            self._save_worker(values, entry)

    @work(thread=True)
    def _sign_in_worker(self, site: str) -> None:
        try:
            result = self.controller.sign_in(site)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._done, "", _safe_error(exc))
            return
        message = (f"Signed in to {site}." if result.get("ok") else
                   str(result.get("next") or result.get("reason") or "Sign-in failed."))
        self.call_from_thread(self._done, message, "" if result.get("ok") else message)

    def action_sign_in(self) -> None:
        row = self.selected()
        if not row or not row.get("configured"):
            self.notify("Select a configured login.", severity="warning")
            return
        if self._start():
            self._sign_in_worker(str(row["site"]))

    @work(thread=True)
    def _open_worker(self, site: str) -> None:
        try:
            result = self.controller.open_window(site)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._done, "", _safe_error(exc))
            return
        message = (f"Session saved for {site}." if result.get("ok") else
                   str(result.get("next") or result.get("reason") or "The window closed without a session."))
        self.call_from_thread(self._done, message, "" if result.get("ok") else message)

    def action_open_window(self) -> None:
        row = self.selected()
        if not row:
            self.notify("Add or select a site first.", severity="warning")
            return
        if self._start():
            self._opening = True
            self.notify("A browser window is opening. Sign in there, then press f here if it stays open.",
                        timeout=10)
            self._open_worker(str(row["site"]))

    def action_finish_window(self) -> None:
        if not self._opening or not self.controller.finish_window():
            self.notify("No by-hand sign-in window is waiting.", severity="warning")

    @work(thread=True)
    def _logout_worker(self, site: str) -> None:
        try:
            self.controller.logout(site)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._done, "", _safe_error(exc))
            return
        self.call_from_thread(self._done, f"Removed the saved session and browser profile for {site}.")

    def action_logout(self) -> None:
        row = self.selected()
        if row and self._start():
            self._logout_worker(str(row["site"]))

    @work(thread=True)
    def _remove_worker(self, site: str) -> None:
        try:
            self.controller.remove(site)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._done, "", _safe_error(exc))
            return
        self.call_from_thread(self._done, f"Removed {site}, its session and its browser profile.")

    @work
    async def action_remove(self) -> None:
        row = self.selected()
        if not row or not row.get("configured"):
            self.notify("Select a configured login.", severity="warning")
            return
        if row.get("source") == "env":
            self.notify("Environment entries are read-only here.", severity="warning")
            return
        site = str(row["site"])
        yes = await self.push_screen_wait(ConfirmScreen(
            "Remove login", f"Remove {site}, its saved session and its browser profile?", "Remove"))
        if yes and self._start():
            self._remove_worker(site)

    @work(thread=True)
    def _encryption_worker(self, enabled: bool) -> None:
        try:
            self.controller.set_encryption(enabled)
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self._done, "", _safe_error(exc))
            return
        self.call_from_thread(self._done, "Login store encrypted." if enabled else "Login store decrypted.")

    @work
    async def action_encryption(self) -> None:
        enabled = not self.storage.get("encrypted")
        if not enabled:
            yes = await self.push_screen_wait(ConfirmScreen(
                "Decrypt login store", "Passwords will be readable in logins.json by your OS account. Continue?",
                "Decrypt"))
            if not yes:
                return
        if self._start():
            self._encryption_worker(enabled)

    def action_refresh(self) -> None:
        if self._start():
            self.refresh_data()


def run_login_tui(settings: Any) -> None:
    LoginTUI(LoginController(settings)).run()
