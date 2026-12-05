"""``searchio login ...``: list sites to sign in to, sign in, see the state.

Kept out of ``cli.py`` so the command group is one import there. A password
or a TOTP secret is read from a prompt that does not echo (or from standard
input with ``--password-stdin``); it is never a command-line argument, never
printed, and never part of an error message.
"""

from __future__ import annotations

import asyncio
import json as jsonlib
import sys
import threading

import typer
from rich.markup import escape as _esc
from rich.table import Table

from .net.credstore import CredentialError, CredStore, LoginEntry, Secret, site_name

login_app = typer.Typer(
    no_args_is_help=True,
    help="Sign in to sites: list a site's sign-in details, sign in, open a window to sign in by hand.",
)


def _cli():
    from . import cli  # late: cli imports this module

    return cli


def _store() -> CredStore:
    c = _cli()
    s = c._settings(None, False)
    s.ensure_state_dir()
    return CredStore(s.state_dir)


def _age(seconds) -> str:
    if seconds is None:
        return "-"
    s = int(seconds)
    if s < 120:
        return f"{s} s"
    if s < 7200:
        return f"{s // 60} min"
    if s < 172800:
        return f"{s // 3600} h"
    return f"{s // 86400} d"


def _print_result(res: dict, json_out: bool) -> None:
    c = _cli()
    if json_out:
        c._emit_json(jsonlib.dumps(res, default=str))
        return
    mark = "[green]signed in[/]" if res.get("ok") else "[red]not signed in[/]"
    c.console.print(f"{mark} [bold]{_esc(str(res.get('site', '')))}[/] "
                    f"[dim]{_esc(str(res.get('method', '')))} · {_esc(str(res.get('reason', '')))}"
                    + (f" · session {_age(res.get('age'))} old" if res.get("session_saved") else "") + "[/]")
    if res.get("challenge"):
        c.console.print(f"  [yellow]the site asked for: {_esc(str(res['challenge']))}[/]")
    if res.get("next"):
        c.console.print(f"  [dim]next: {_esc(str(res['next'])[:400])}[/]")


@login_app.command("add")
def login_add(
    site: str = typer.Argument(..., help="The site, as a host name: example.com."),
    user: str = typer.Option("", "--user", "-u", help="User name or e-mail. Asked for when absent."),
    url: str = typer.Option("", "--url", help="The login page. Found from the home page when absent."),
    totp: bool = typer.Option(False, "--totp", help="Ask for a TOTP secret (base32 or otpauth:// URI)."),
    password_stdin: bool = typer.Option(False, "--password-stdin",
                                        help="Read the password from standard input (one line)."),
    probe_cookie: str = typer.Option("", "--probe-cookie", help="Signed in when this cookie exists."),
    probe_url: str = typer.Option("", "--probe-url", help="Signed in when the URL matches this."),
    probe_text: str = typer.Option("", "--probe-text", help="Signed in when the page shows this text."),
    logged_out_text: str = typer.Option("", "--logged-out-text",
                                        help="A read is logged out when the page shows this text."),
    logged_out_url: str = typer.Option("", "--logged-out-url",
                                       help="A read is logged out when its final URL matches this."),
    field_user: str = typer.Option("", "--field-user", help="The user-name field: label, name or ref."),
    field_password: str = typer.Option("", "--field-password", help="The password field."),
    field_totp: str = typer.Option("", "--field-totp", help="The one-time-code field."),
    submit: str = typer.Option("", "--submit", help="The submit button: its text or ref."),
    flow: str = typer.Option("", "--flow", help="A recorded flow to replay instead of filling the form."),
    captcha: str = typer.Option("stop", "--captcha", help="stop | ignore: a CAPTCHA on the login page."),
    max_age: float = typer.Option(0.0, "--max-age", min=0.0,
                                  help="Sign in again when the session is older than this (seconds)."),
) -> None:
    """Add or replace a site's sign-in details. The password is asked for
    without echo and stored in the secrets file."""
    c = _cli()
    name = site_name(site)
    if not name:
        c.err_console.print("[bold red]invalid:[/] the site must be a host name such as example.com")
        raise typer.Exit(2)
    if captcha.strip().lower() not in ("stop", "ignore"):
        c.err_console.print("[bold red]invalid:[/] --captcha must be stop or ignore")
        raise typer.Exit(2)
    store = _store()
    username = user.strip() or typer.prompt("User name")
    if password_stdin:
        password = sys.stdin.readline().rstrip("\r\n")
    else:
        password = typer.prompt("Password", hide_input=True, confirmation_prompt=True)
    secret = typer.prompt("TOTP secret", hide_input=True) if totp else ""
    entry = LoginEntry(
        site=name, username=username, password=Secret(password), totp=Secret(secret.strip()),
        login_url=url.strip(),
        fields={k: v.strip() for k, v in (("username", field_user), ("password", field_password),
                                          ("totp", field_totp), ("submit", submit)) if v.strip()},
        probe={k: v.strip() for k, v in (("cookie", probe_cookie), ("url", probe_url), ("text", probe_text),
                                         ("logged_out_text", logged_out_text),
                                         ("logged_out_url", logged_out_url)) if v.strip()},
        flow=flow.strip(), captcha=captcha.strip().lower(), max_age_s=max_age)
    try:
        store.add(entry)
    except CredentialError as exc:
        c.err_console.print(f"[bold red]invalid:[/] {_esc(str(exc))}")
        raise typer.Exit(2)
    except OSError as exc:
        c.err_console.print(f"[bold red]error:[/] the secrets file could not be written "
                            f"({type(exc).__name__})")
        raise typer.Exit(1)
    state = store.storage()
    protection = ("encrypted" if state.get("encrypted") else
                  "owner-only plaintext" if state.get("protected") is True else "plaintext")
    c.console.print(f"[green]saved[/] [bold]{_esc(name)}[/] [dim]user {_esc(username)} · "
                    f"{_esc(str(store.path))} · {protection}[/]")
    if store.protected is False:
        c.err_console.print("[yellow]warning:[/] the file's permissions could not be restricted; "
                            "check who can read it")


@login_app.command("list")
def login_list(json_out: bool = typer.Option(False, "--json")) -> None:
    """List the sites with sign-in details: site and user name, never a secret."""
    c = _cli()
    store = _store()
    rows = store.listing()
    if store.last_error:
        c.err_console.print(f"[bold red]locked:[/] {_esc(store.last_error)}")
        raise typer.Exit(1)
    if json_out:
        c._emit_json(jsonlib.dumps(rows))
        return
    if not rows:
        c.console.print("[yellow]No site is listed.[/] Add one: searchio login add example.com")
        return
    table = Table(show_header=True, header_style="bold")
    for col in ("site", "user", "source", "totp", "login page"):
        table.add_column(col)
    for r in rows:
        table.add_row(_esc(r["site"]), _esc(r["username"]), r["source"],
                      "yes" if r.get("totp") else "", _esc(r.get("login_url", "")[:60]))
    c.console.print(table)


def _print_storage(store: CredStore, state: dict, json_out: bool) -> None:
    c = _cli()
    if json_out:
        c._emit_json(jsonlib.dumps(state))
        return
    if state.get("error"):
        c.console.print(f"[bold red]locked[/] {_esc(str(state['error']))} · "
                        f"[dim]{_esc(str(store.path))}[/]")
    elif state.get("encrypted"):
        source = "environment key" if state.get("key_source") == "environment" else "OS credential vault"
        c.console.print(f"[green]encrypted[/] AES-256-GCM · [dim]{_esc(source)} · "
                        f"{_esc(str(store.path))}[/]")
    else:
        protected = state.get("protected")
        label = ("owner-only plaintext" if protected is True else
                 "plaintext · PERMISSIONS NOT RESTRICTED" if protected is False else
                 "plaintext · permissions unverified")
        c.console.print(f"[yellow]{label}[/] · [dim]{_esc(str(store.path))}[/]")


@login_app.command("encrypt")
def login_encrypt(json_out: bool = typer.Option(False, "--json")) -> None:
    """Encrypt logins.json. Keep its key in the OS vault or SEARCHIO_LOGIN_KEY."""
    c = _cli()
    store = _store()
    try:
        state = store.encrypt()
    except CredentialError as exc:
        c.err_console.print(f"[bold red]not encrypted:[/] {_esc(str(exc))}")
        raise typer.Exit(1)
    except OSError as exc:
        c.err_console.print(f"[bold red]error:[/] the secrets file could not be written "
                            f"({type(exc).__name__})")
        raise typer.Exit(1)
    _print_storage(store, state, json_out)
    if state.get("protected") is False:
        c.err_console.print("[yellow]warning:[/] the file's permissions could not be restricted")


@login_app.command("decrypt")
def login_decrypt(json_out: bool = typer.Option(False, "--json")) -> None:
    """Return logins.json to plaintext and apply owner-only permissions."""
    c = _cli()
    store = _store()
    try:
        state = store.decrypt()
    except CredentialError as exc:
        c.err_console.print(f"[bold red]still encrypted:[/] {_esc(str(exc))}")
        raise typer.Exit(1)
    except OSError as exc:
        c.err_console.print(f"[bold red]error:[/] the secrets file could not be written "
                            f"({type(exc).__name__})")
        raise typer.Exit(1)
    _print_storage(store, state, json_out)
    if state.get("protected") is False:
        c.err_console.print("[yellow]warning:[/] the file's permissions could not be restricted")


@login_app.command("key")
def login_key() -> None:
    """Print a new key for SEARCHIO_LOGIN_KEY (containers; anyone who sees it can decrypt)."""
    from .net.credcrypt import new_key

    _cli()._emit_json(new_key())


@login_app.command("manage")
def login_manage() -> None:
    """Open the interactive table to add, edit, sign in, remove and encrypt logins."""
    c = _cli()
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        c.err_console.print("[bold red]interactive terminal required:[/] use login list/status for output "
                            "and login add/remove/encrypt for changes")
        raise typer.Exit(2)
    s = c._settings(None, False)
    s.ensure_state_dir()
    from .login_tui import run_login_tui

    run_login_tui(s)


@login_app.command("remove")
def login_remove(
    site: str = typer.Argument(..., help="The site to remove."),
    keep_session: bool = typer.Option(False, "--keep-session",
                                      help="Keep the saved session and the browser profile."),
) -> None:
    """Remove a site's sign-in details, its saved session and its browser profile."""
    c = _cli()
    store = _store()
    gone = store.remove(site)
    if not gone and store.get(site) is not None:
        c.err_console.print("[yellow]this entry comes from the environment (SEARCHIO_LOGIN_...): "
                            "unset the variables to remove it[/]")
    s = c._settings(None, False)

    async def go():
        async with c.Engine(s) as eng:
            return await eng.logout(site)

    out = {"session_removed": False, "profile_removed": False} if keep_session else c._run(go())
    c.console.print(("[green]removed[/] " if gone else "[yellow]no file entry for[/] ")
                    + f"[bold]{_esc(site_name(site) or site)}[/]"
                    + (" [dim]· session removed[/]" if out.get("session_removed") else "")
                    + (" [dim]· profile removed[/]" if out.get("profile_removed") else ""))
    if not gone and not out.get("session_removed") and not out.get("profile_removed"):
        raise typer.Exit(1)


@login_app.command("run")
def login_run(
    site: str = typer.Argument(..., help="A listed site."),
    force: bool = typer.Option(False, "--force", help="Sign in even when a session is saved."),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Sign in to a listed site now and save the session. Exit code 1 when it fails."""
    c = _cli()
    s = c._settings(None, False)

    async def go():
        async with c.Engine(s) as eng:
            return await eng.login(site, force=force)

    res = c._run(go())
    _print_result(res, json_out)
    if not res.get("ok"):
        raise typer.Exit(1)


@login_app.command("open")
def login_open(
    site: str = typer.Argument(..., help="A site (example.com) or the URL of its login page."),
    timeout: float = typer.Option(0.0, "--timeout", min=0.0,
                                  help="Seconds to wait for the sign-in (default: handoff_timeout_s)."),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Open a browser window to sign in by hand (CAPTCHA, second factor), then
    save the session. Works for any site."""
    c = _cli()
    s = c._settings(None, False)

    async def go():
        done = asyncio.Event()
        loop = asyncio.get_running_loop()

        def wait_enter() -> None:
            try:
                if sys.stdin is not None and sys.stdin.isatty() and sys.stdin.readline():
                    loop.call_soon_threadsafe(done.set)
            except (OSError, ValueError, RuntimeError):
                pass

        async def ready(_client, _tab) -> None:
            c.err_console.print(
                "[bold]A browser window is open.[/] Sign in there. The session is saved when the "
                "sign-in is seen; press Enter here when you are done. Do not close the window.")
            threading.Thread(target=wait_enter, name="searchio-login-enter", daemon=True).start()

        async with c.Engine(s) as eng:
            return await eng.login(site, by_hand=True, timeout_s=timeout or None, done=done,
                                   on_window=ready)

    res = c._run(go())
    _print_result(res, json_out)
    if not res.get("ok"):
        raise typer.Exit(1)


@login_app.command("status")
def login_status(
    site: str = typer.Argument("", help="One site; every site when absent."),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Show the listed sites and the saved sessions."""
    c = _cli()
    s = c._settings(None, False)

    async def go():
        async with c.Engine(s) as eng:
            return eng.login_status(site)

    st = c._run(go())
    if json_out:
        c._emit_json(jsonlib.dumps(st, default=str))
        if st.get("credential_error"):
            raise typer.Exit(1)
        return
    store = CredStore(s.state_dir)
    _print_storage(store, store.storage(), False)
    rows = st.get("sites") or []
    if not rows:
        if st.get("credential_error"):
            raise typer.Exit(1)
        c.console.print("[yellow]No site is listed and no session is saved.[/]")
        return
    table = Table(show_header=True, header_style="bold")
    for col in ("site", "user", "session", "method", "age", "auto", "state"):
        table.add_column(col)
    for r in rows:
        state = "locked" if r.get("locked") else ("expired" if r.get("expired") else
                                                  str(r.get("last_reason") or ""))
        table.add_row(_esc(r["site"]), _esc(str(r.get("username", "")) or "-"),
                      "[green]saved[/]" if r.get("session_saved") else "[dim]none[/]",
                      _esc(str(r.get("method") or "-")), _age(r.get("age")),
                      "on" if r.get("auto") else "off", _esc(state))
    c.console.print(table)
    for r in rows:
        if r.get("next"):
            c.console.print(f"[dim]{_esc(r['site'])}: {_esc(str(r['next'])[:300])}[/]")
    if st.get("credential_error"):
        raise typer.Exit(1)


@login_app.command("logout")
def login_logout(site: str = typer.Argument(..., help="The site whose session to forget.")) -> None:
    """Forget a site's saved session and browser profile. The sign-in details stay."""
    c = _cli()
    s = c._settings(None, False)

    async def go():
        async with c.Engine(s) as eng:
            return await eng.logout(site)

    out = c._run(go())
    c.console.print(f"[bold]{_esc(str(out.get('site') or site))}[/] "
                    + ("session removed" if out.get("session_removed") else "no saved session")
                    + (" · profile removed" if out.get("profile_removed") else ""))
