"""``searchio record`` and ``searchio flow ...``: record a flow once, replay it.

Kept out of ``cli.py`` so the commands are one import there. A secret value
for a replay comes from a prompt that does not echo or from an environment
variable; it is never a command-line argument and never printed.
"""

from __future__ import annotations

import asyncio
import getpass
import json as jsonlib
import os
import re
import signal
import sys
import threading

import typer
from rich.markup import escape as _esc
from rich.table import Table

flow_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Recorded flows: list, show, replay with other values, delete.",
)

#: ``SEARCHIO_FLOW_SECRET_PASSWORD`` holds the value of the parameter ``password``.
SECRET_ENV = "SEARCHIO_FLOW_SECRET_"


def _cli():
    from . import cli  # late: cli imports this module

    return cli


def _emit(res: dict) -> None:
    _cli()._emit_json(jsonlib.dumps(res, default=str))


def _fail(res: dict, json_out: bool) -> None:
    c = _cli()
    if json_out:
        _emit(res)
    else:
        c.err_console.print(f"[bold red]error:[/] {_esc(str(res.get('error', 'failed')))}")
    raise typer.Exit(1)


def _env_name(key: str) -> str:
    return SECRET_ENV + re.sub(r"[^A-Za-z0-9]+", "_", key).upper()


def record_cmd(
    name: str = typer.Argument(..., help="Name of the flow: a-z, 0-9, dot, dash, underscore."),
    url: str = typer.Argument(..., help="Page the flow starts on."),
    keep_values: bool = typer.Option(False, "--keep-values",
                                     help="Keep ordinary typed text as it was typed, not as a parameter. "
                                          "Passwords and one-time codes are never kept."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace a flow of the same name."),
    description: str = typer.Option("", "--description", help="One line that says what the flow does."),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Open a browser window and record what you do in it as a replayable flow.

    Do the flow once in the window. Then close the window, or press Enter or
    Ctrl-C here. Passwords and one-time codes are not saved: the flow holds
    {{password}} and {{totp}} in their place.
    """
    c = _cli()
    s = c._settings(None, False)

    async def go():
        from .engine import Engine

        stop = asyncio.Event()
        loop = asyncio.get_running_loop()

        def on_enter() -> None:
            try:
                line = sys.stdin.readline()
            except Exception:  # noqa: BLE001 -- no usable stdin: the window ends the recording
                return
            if line:  # an empty read is end of input, not Enter
                loop.call_soon_threadsafe(stop.set)

        def on_sigint(*_args) -> None:
            loop.call_soon_threadsafe(stop.set)

        old = None
        try:
            old = signal.signal(signal.SIGINT, on_sigint)
        except (ValueError, OSError):  # not the main thread
            old = None
        threading.Thread(target=on_enter, daemon=True).start()
        if not json_out:
            c.err_console.print(f"[bold]Recording {_esc(name)}.[/] Do the flow in the browser window. "
                                "Then close the window, or press Enter here.")
        try:
            async with Engine(s) as eng:
                return await eng.flow_record(name, url, keep_values=keep_values, overwrite=overwrite,
                                             description=description, stop=stop)
        finally:
            if old is not None:
                try:
                    signal.signal(signal.SIGINT, old)
                except (ValueError, OSError):
                    pass

    res = c._run(go())
    if not res.get("ok"):
        _fail(res, json_out)
    if json_out:
        _emit(res)
        return
    c.console.print(f"[green]saved[/] [bold]{_esc(res['name'])}[/]: {res['steps']} steps "
                    f"[dim]{_esc(str(res['path']))}[/]")
    for p in res.get("parameters") or []:
        kind = "secret, asked for at replay" if p.get("secret") else f"default {p.get('default', '')!r}"
        c.console.print(f"  parameter [cyan]{_esc(p['name'])}[/] [dim]({_esc(kind)})[/]")
    c.console.print(f"[dim]replay: searchio flow run {_esc(res['name'])}[/]")


def _engine():
    c = _cli()
    from .engine import Engine

    return Engine(c._settings(None, False))


@flow_app.command("list")
def flow_list_cmd(json_out: bool = typer.Option(False, "--json")) -> None:
    """The recorded flows."""
    c = _cli()
    res = _engine().flow_list()
    if json_out:
        _emit(res)
        return
    flows = res.get("flows") or []
    if not flows:
        c.console.print(f"[yellow]No flows in {_esc(str(res.get('dir', '')))}.[/] "
                        "Record one: searchio record <name> <url>")
        return
    table = Table(show_lines=False)
    for col in ("name", "steps", "parameters", "starts at", "created"):
        table.add_column(col)
    for f in flows:
        table.add_row(_esc(f["name"]), str(f.get("steps", "")), _esc(", ".join(f.get("parameters") or [])),
                      _esc(str(f.get("start_url", ""))[:70]), _esc(str(f.get("created", ""))))
    c.console.print(table)


@flow_app.command("show")
def flow_show_cmd(
    name: str = typer.Argument(...),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """One flow: its parameters and its numbered steps."""
    c = _cli()
    res = _engine().flow_show(name)
    if not res.get("ok"):
        _fail(res, json_out)
    if json_out:
        _emit(res)
        return
    c.console.print(f"[bold]{_esc(res['name'])}[/] [dim]{_esc(str(res.get('path', '')))}[/]")
    if res.get("description"):
        c.console.print(_esc(str(res["description"])))
    for p in res.get("parameters") or []:
        what = "secret" if p.get("secret") else ("required" if p.get("required") else f"default {p.get('default', '')!r}")
        c.console.print(f"  parameter [cyan]{_esc(p['name'])}[/] [dim]({_esc(what)})[/]")
    for st in res.get("steps") or []:
        bits = [f"{st['n']:>3}  [bold]{_esc(st['action'])}[/]"]
        if st.get("url"):
            bits.append(_esc(str(st["url"])))
        if st.get("target"):
            bits.append(_esc(str(st["target"])))
        if "value" in st:
            bits.append("= " + _esc(str(st["value"])))
        if st.get("key"):
            bits.append(_esc(str(st["key"])))
        if st.get("expect"):
            bits.append("[dim]-> " + _esc(jsonlib.dumps(st["expect"])) + "[/]")
        c.console.print(" ".join(bits))
        locs = st.get("locators") or []
        if locs:
            c.console.print("       [dim]" + _esc(" | ".join(locs)) + "[/]")


@flow_app.command("run")
def flow_run_cmd(
    name: str = typer.Argument(...),
    sets: list[str] = typer.Option([], "--set", "-s", help='A parameter: "query=steel bolt". Repeat.'),
    secret: list[str] = typer.Option([], "--secret",
                                     help="A secret parameter: KEY asks for it without echo; "
                                          "KEY=ENVVAR reads that environment variable. Repeat."),
    warm_session: bool = typer.Option(False, "--warm", help="Use a pre-warmed browser session."),
    visible: bool = typer.Option(False, "--visible", help="Replay in a browser window you can see."),
    no_extract: bool = typer.Option(False, "--no-extract", help="Do not read the last page."),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Replay a flow. Exit code 1 when a step fails.

    A secret parameter that is not given is taken from SEARCHIO_FLOW_SECRET_<NAME>,
    or asked for at the terminal.
    """
    c = _cli()
    s = c._settings(None, False)
    values: dict[str, str] = {}
    for pair in sets:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            c.err_console.print(f"[bold red]invalid:[/] --set wants name=value, got {pair!r}")
            raise typer.Exit(2)
        values[key.strip()] = value
    ask: list[str] = []
    for item in secret:
        key, sep, var = item.partition("=")
        key = key.strip()
        if not key:
            c.err_console.print("[bold red]invalid:[/] --secret wants a parameter name")
            raise typer.Exit(2)
        if sep:
            got = os.environ.get(var.strip())
            if got is None:
                # The text after "=" is a variable name. It is not printed:
                # somebody may have put the secret itself there.
                c.err_console.print(f"[bold red]invalid:[/] --secret {key}=...: that environment variable is not set "
                                    "(give the NAME of a variable, not the value)")
                raise typer.Exit(2)
            values[key] = got
        else:
            ask.append(key)

    async def go():
        from .engine import Engine

        async with Engine(s) as eng:
            shown = eng.flow_show(name)
            if shown.get("ok"):
                for p in shown.get("parameters") or []:
                    if p.get("secret") and p["name"] not in values and p["name"] not in ask:
                        ask.append(p["name"])
            for key in ask:
                if key in values:
                    continue
                got = os.environ.get(_env_name(key))
                if got is None and sys.stdin is not None and sys.stdin.isatty():
                    got = await asyncio.to_thread(getpass.getpass, f"{key}: ")
                if got is not None:
                    values[key] = got
            return await eng.flow_run(name, values, warm=warm_session, visible=visible,
                                      extract=not no_extract)

    res = c._run(go())
    if json_out:
        _emit(res)
    else:
        _print_run(res)
    if not res.get("ok"):
        raise typer.Exit(1)


def _print_run(res: dict) -> None:
    c = _cli()
    head = (f"[bold]{_esc(str(res.get('name', '')))}[/] {res.get('steps_run', 0)}/{res.get('steps_total', 0)} steps "
            f"[dim]{res.get('elapsed_ms', 0)} ms[/]")
    if res.get("ok"):
        c.console.print("[green]ok[/] " + head)
    else:
        c.console.print("[red]stopped[/] " + head)
        c.console.print(f"  [red]{_esc(str(res.get('error', '')))}[/]")
        if res.get("expected"):
            c.console.print(f"  expected: {_esc(str(res['expected']))}")
        if res.get("missing"):
            c.console.print(f"  missing: {_esc(', '.join(res['missing']))}")
        page = res.get("page") or {}
        for e in page.get("errors") or []:
            c.console.print(f"  [yellow]page says: {_esc(str(e))}[/]")
        fields = [str(f.get("label") or f.get("name") or f.get("ref")) for f in page.get("fields") or []]
        if fields:
            c.console.print(f"  fields on the page: {_esc(', '.join(fields[:12]))}")
        if page.get("buttons"):
            c.console.print(f"  buttons on the page: {_esc(', '.join(map(str, page['buttons'][:12])))}")
        if res.get("hint"):
            c.console.print(f"  [dim]{_esc(str(res['hint']))}[/]")
    if res.get("url"):
        c.console.print(f"[dim]{_esc(str(res['url']))}[/] {_esc(str(res.get('title', '')))}")
    used = [(i + 1, m) for i, m in enumerate(res.get("matched") or []) if m]
    if used:
        c.console.print("[dim]matched: " + _esc("; ".join(f"{i} {m}" for i, m in used)) + "[/]")
    rows = res.get("rows") or []
    if rows:
        table = Table(show_lines=False)
        for col in ("title", "price", "url"):
            table.add_column(col)
        for r in rows[:40]:
            price = f"{r.get('price')} {r.get('currency') or ''}".strip() if r.get("price") is not None else ""
            table.add_row(_esc(str(r.get("title", ""))[:70]), _esc(price), _esc(str(r.get("url", ""))[:70]))
        c.console.print(table)
    elif res.get("text"):
        c.console.print(_esc(str(res["text"])[:4000]))


@flow_app.command("delete")
def flow_delete_cmd(
    name: str = typer.Argument(...),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Delete a flow."""
    res = _engine().flow_delete(name)
    if not res.get("ok"):
        _fail(res, json_out)
    if json_out:
        _emit(res)
    else:
        _cli().console.print(f"[green]deleted[/] {_esc(str(res.get('name', name)))}")


@flow_app.command("rename")
def flow_rename_cmd(
    name: str = typer.Argument(...),
    new_name: str = typer.Argument(...),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Give a flow another name."""
    res = _engine().flow_rename(name, new_name)
    if not res.get("ok"):
        _fail(res, json_out)
    if json_out:
        _emit(res)
    else:
        _cli().console.print(f"[green]renamed[/] {_esc(name)} -> {_esc(str(res.get('name', new_name)))}")
