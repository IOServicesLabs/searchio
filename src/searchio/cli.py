"""Command line interface.

The commands mirror the three price points in :mod:`searchio.engine`, and the
help text says which is which, because the most common way to misuse this tool
is to reach for ``research`` when ``search`` would have answered in a fifth of
a second for nothing.
"""

from __future__ import annotations

import asyncio
import json as jsonlib
import sys
import time

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.json import JSON
from rich.markup import escape as _esc
from rich.panel import Panel
from rich.table import Table

from .config import Settings, get_settings, set_settings
from .engine import Engine
from .errors import Blocked, ConfigError, SearchioError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="LLM-assisted search over a blocking-resistant acquisition ladder.",
)

# Windows terminals default to cp1252, which raises on the first em dash in a
# page title. Force UTF-8 rather than mangling output.
console = Console(legacy_windows=False)
#: Diagnostics and errors (bug 90): stdout is the payload when --json is
#: on, so everything that is not the payload goes here.
err_console = Console(stderr=True, legacy_windows=False)


def _emit_json(text: str) -> None:
    """Raw JSON on stdout: rich's JSON renderable wraps at the terminal
    width (80 in a pipe), which split a long URL across lines and left the
    consumer with a document that was not JSON (bug 90)."""
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _settings(max_tier: int | None, no_cache: bool) -> Settings:
    try:
        s = get_settings()
    except ValidationError as exc:
        # A bad SEARCHIO_* value is an operator error, one line (bug 89).
        err_console.print(f"[bold red]config:[/] {_one_line(exc)}")
        raise typer.Exit(2)
    if max_tier is not None:
        s.max_tier = max_tier
    if no_cache:
        s.cache_enabled = False
    set_settings(s)
    return s


def _one_line(exc: ValidationError) -> str:
    """'intent: Input should be ...' -- the field and the reason, nothing else."""
    try:
        e = exc.errors()[0]
        loc = ".".join(str(p) for p in e.get("loc", ())) or "input"
        return f"{loc}: {e.get('msg', '')}"[:300]
    except Exception:  # noqa: BLE001
        return str(exc).splitlines()[0][:300]


def _cooling(eng, intent: str) -> dict[str, str]:
    """Configured providers for ``intent`` whose breaker is open.

    An empty item result is honest ("no listings") only when providers were
    actually asked. When every provider that serves the intent sits
    circuit-open from earlier failures, the emptiness is a cooldown, not an
    absence -- the same story /search names as ``providers_skipped`` (bug 164)
    and the tool bridge names as a circuit note (bug 129). The CLI item
    commands used to print a calm "No listings found." and exit 0 on it (the
    CLI twin of bug 75/164): now they say so and exit 1 (bug 182).
    """
    # Delegates to the router's canonical breaker read (bug 164), so the CLI,
    # /search and /items all name a cooldown the same way rather than three
    # copies drifting apart.
    router = getattr(eng, "router", None)
    cooling = getattr(router, "_cooling", None)
    return cooling(intent) if callable(cooling) else {}


def _report_no_items(eng, intent: str) -> None:
    """Print the empty-item verdict and set the exit code (bug 182)."""
    cooling = _cooling(eng, intent)
    if cooling:
        err_console.print("[bold red]error:[/] all providers cooling down: "
                          + "; ".join(f"{n}: {e}" for n, e in cooling.items()))
        raise typer.Exit(1)
    console.print("[yellow]No listings found.[/]")


def _run(coro):
    try:
        from ._loop import run

        return run(coro)
    except ValidationError as exc:
        # An invalid argument (--intent bogus) used to escape as a rich
        # traceback -- exit 1 with forty frames for an expected input
        # error (bug 89). Usage errors are exit 2, one line.
        err_console.print(f"[bold red]invalid:[/] {_one_line(exc)}")
        raise typer.Exit(2)
    except ConfigError as exc:
        err_console.print(f"[bold red]config:[/] {exc}")
        raise typer.Exit(2)
    except SearchioError as exc:
        err_console.print(f"[bold red]error:[/] {exc}")
        raise typer.Exit(1)
    except KeyboardInterrupt:
        raise typer.Exit(130)


@app.command()
def search(
    query: str = typer.Argument(..., help="What to search for."),
    intent: str = typer.Option("web", "--intent", "-i",
                               help="web|news|video|shopping|academic|code|local|reference|forum"),
    k: int = typer.Option(10, "--k", "-k", help="Number of results."),
    domains: str = typer.Option("", "--domains", "-d", help="Comma-separated domain allowlist."),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON."),
    max_tier: int = typer.Option(None, "--max-tier", help="0=http 1=+TLS-impersonation 2=+browser"),
    no_cache: bool = typer.Option(False, "--no-cache"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show provider diagnostics."),
) -> None:
    """Fast multi-provider search. No model, no API key, no cost."""
    s = _settings(max_tier, no_cache)

    async def go():
        async with Engine(s) as eng:
            res = await eng.search(
                query, intent=intent, k=k,
                domains=[d.strip() for d in domains.split(",") if d.strip()],
            )
            if json_out:
                _emit_json(jsonlib.dumps(
                    {"query": query, "used": res.used, "failed": res.failed,
                     "skipped": dict(getattr(res, "skipped", None) or {}),
                     "elapsed_ms": res.elapsed_ms,
                     "results": [d.model_dump(exclude={"text"}) for d in res.docs]},
                    default=str))
                return
            skipped = dict(getattr(res, "skipped", None) or {})
            if not res.docs:
                if not res.used and (res.failed or skipped):
                    # Nobody answered: exit 1 with the reasons, not a calm
                    # "No results." and exit 0 (the CLI twin of bug 75); a
                    # fan-out where everyone sat circuit-open is the same
                    # story (bug 164).
                    reasons = {**res.failed, **skipped}
                    err_console.print("[bold red]error:[/] "
                                      + ("all providers failed: " if res.failed
                                         else "all providers cooling down: ")
                                      + "; ".join(f"{n}: {e}" for n, e in reasons.items()))
                    raise typer.Exit(1)
                console.print("[yellow]No results.[/]")
                for name, err in {**res.failed, **skipped}.items():
                    console.print(f"  [dim]{name}: {err}[/]")
                return
            table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
            table.add_column("#", width=3, style="dim")
            table.add_column("Result")
            for i, d in enumerate(res.docs, 1):
                agree = d.meta.get("agreement", 1)
                badge = f" [green]×{agree}[/]" if agree > 1 else ""
                srcs = ",".join(d.meta.get("sources", [d.source]))
                table.add_row(
                    str(i),
                    f"[bold]{d.title or '(untitled)'}[/]{badge}\n"
                    f"[blue]{d.url}[/]\n"
                    f"[dim]{d.snippet[:200]}[/]\n"
                    f"[dim italic]{srcs} · score {d.score:.4f}[/]",
                )
            console.print(table)
            foot = f"{len(res.docs)} results · {res.elapsed_ms}ms · providers: {', '.join(res.used)}"
            if res.failed:
                foot += f" · [red]failed: {', '.join(res.failed)}[/]"
            if skipped:
                foot += f" · [yellow]cooling down: {', '.join(skipped)}[/]"
            console.print(f"[dim]{foot}[/]")
            if verbose:
                for name, err in {**res.failed, **skipped}.items():
                    console.print(f"  [dim]{name}: {err}[/]")

    _run(go())


@app.command()
def items(
    query: str = typer.Argument(..., help="Product to look up."),
    k: int = typer.Option(10, "--k", "-k"),
    domains: str = typer.Option("", "--domains", "-d", help="Marketplace domains to restrict to."),
    browser: bool = typer.Option(False, "--browser", help="Allow the stealth browser tier."),
    json_out: bool = typer.Option(False, "--json"),
    no_cache: bool = typer.Option(False, "--no-cache"),
) -> None:
    """Look up a product across marketplaces, merged into one row per product."""
    s = _settings(2 if browser else 1, no_cache)

    async def go():
        async with Engine(s) as eng:
            found = await eng.find_items(
                query, k=k, use_browser=browser,
                domains=[d.strip() for d in domains.split(",") if d.strip()] or None,
            )
            if json_out:
                _emit_json(jsonlib.dumps([i.model_dump() for i in found], default=str))
                return
            if not found:
                _report_no_items(eng, "shopping")
                return
            table = Table(show_header=True, header_style="bold", box=None)
            table.add_column("Price", justify="right", style="green", width=12)
            table.add_column("Product")
            table.add_column("Seller", width=18)
            table.add_column("Rating", width=12)
            for it in found:
                offers = it.meta.get("offer_count")
                name = it.title[:70] + (f"\n[dim]+{offers - 1} other offers[/]" if offers else "")
                rating = f"{it.rating:.1f} ({it.reviews or 0})" if it.rating is not None else "—"
                table.add_row(
                    str(it.price) if it.price.amount is not None else "[dim]—[/]",
                    name,
                    it.seller or it.domain,
                    rating,
                )
            console.print(table)
            console.print(f"[dim]{len(found)} products[/]")

    _run(go())


@app.command()
def people(
    company: str = typer.Option("", "--company", "-c", help="Current employer to verify."),
    name: str = typer.Option("", "--name", "-n", help="Optional person's name."),
    location: str = typer.Option("", "--location", "-l", help="Optional public-profile location filter."),
    limit: int = typer.Option(10, "--limit", "-k", min=1, max=20),
    locale: str = typer.Option("", "--locale", help="Search locale, e.g. en-US or de-DE."),
    max_tier: int = typer.Option(None, "--max-tier", help="0=http 1=+TLS-impersonation 2=+browser"),
    no_cache: bool = typer.Option(False, "--no-cache"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Find public LinkedIn profiles and verify current roles on each profile."""
    if not company.strip() and not name.strip():
        err_console.print("[bold red]invalid:[/] give --company or --name")
        raise typer.Exit(2)
    s = _settings(max_tier, no_cache)

    async def go():
        async with Engine(s) as eng:
            found = await eng.find_people(
                company=company, name=name, location=location, limit=limit,
                locale=locale, fresh=no_cache,
            )
            if json_out:
                _emit_json(jsonlib.dumps(found.model_dump(), default=str))
                return
            if not found.people:
                reasons = {**found.providers_failed, **found.providers_skipped}
                if reasons and not found.providers_used:
                    err_console.print("[bold red]error:[/] all providers failed or cooling down: "
                                      + "; ".join(f"{n}: {e}" for n, e in reasons.items()))
                    raise typer.Exit(1)
                if found.failures and len(found.failures) == found.candidates_read:
                    err_console.print("[bold red]error:[/] all candidate profile reads failed")
                    raise typer.Exit(1)
                console.print("[yellow]No matching verified public profiles.[/]")
            else:
                table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
                table.add_column("Person")
                table.add_column("Current role")
                table.add_column("Location")
                for person in found.people:
                    role = " · ".join(v for v in (person.current_title, person.current_company) if v)
                    table.add_row(
                        f"[bold]{_esc(person.name)}[/]\n[blue]{person.profile_url}[/]",
                        _esc(role or "Not publicly stated"),
                        _esc(person.location or "—"),
                    )
                console.print(table)
            foot = (f"{found.count} verified profiles · {found.candidates_read} reads · "
                    f"{found.elapsed_ms}ms · providers: {', '.join(found.providers_used) or 'none'}")
            console.print(f"[dim]{foot}[/]")
            for note in found.omissions:
                console.print(f"[yellow]{_esc(note)}[/]")

    _run(go())


@app.command()
def marketplace(
    query: str = typer.Argument(..., help="What to look for."),
    city: str = typer.Option("", "--city", "-c",
                             help="Marketplace city slug, e.g. nyc, seattle, la. "
                                  "Without one, Facebook answers against your exit IP."),
    k: int = typer.Option(20, "--k", "-k"),
    json_out: bool = typer.Option(False, "--json"),
    no_cache: bool = typer.Option(False, "--no-cache"),
) -> None:
    """Search Facebook Marketplace classifieds. Browser-backed, ~15-30s."""
    s = _settings(2, no_cache)  # browser-only; there is no cheaper tier here

    async def go():
        async with Engine(s) as eng:
            found = await eng.find_local_items(query, city=city, k=k)
            if json_out:
                _emit_json(jsonlib.dumps([i.model_dump() for i in found], default=str))
                return
            if not found:
                _report_no_items(eng, "local")
                return
            table = Table(show_header=True, header_style="bold", box=None)
            table.add_column("Price", justify="right", style="green", width=11)
            table.add_column("Was", justify="right", style="dim", width=6)
            table.add_column("Listing")
            table.add_column("Where", width=22)
            for it in found:
                table.add_row(
                    str(it.price) if it.price.amount is not None else "[dim]-[/]",
                    it.attributes.get("was_price", ""),
                    it.title[:64],
                    it.attributes.get("location") or it.attributes.get("delivery") or "[dim]-[/]",
                )
            console.print(table)
            if any(it.meta.get("session_gate") == "empty_feed" for it in found):
                console.print(
                    "[yellow]The saved Facebook session silently returned an empty search "
                    "feed (account gate) -- these listings were fetched anonymously. "
                    "Log in with a real, established account for full results, or set "
                    "SEARCHIO_FACEBOOK_HEADED=1 for roughly triple the anonymous "
                    "volume.[/]"
                )
            where = f"city:{city}" if city else "[yellow]exit-IP location[/]"
            console.print(f"[dim]{len(found)} listings · {where}[/]")
            if not city:
                console.print(
                    "[dim]Pass --city to pin the metro; otherwise these are "
                    "wherever your traffic egresses.[/]"
                )

    _run(go())


@app.command()
def read(
    url: str = typer.Argument(..., help="URL to fetch and extract."),
    max_tier: int = typer.Option(None, "--max-tier"),
    chars: int = typer.Option(4000, "--chars", help="Characters of text to print."),
    profile_depth: str = typer.Option("summary", "--profile-depth",
                                      help="LinkedIn: summary | public_full."),
    profile_pages: int = typer.Option(None, "--profile-pages", min=1, max=20,
                                      help="Total pages for public_full, including the base profile."),
    profile_entries: int = typer.Option(None, "--profile-entries", min=1, max=200,
                                        help="Merged entries per section for public_full."),
) -> None:
    """Fetch one URL through the ladder and print its readable text."""
    s = _settings(max_tier, False)

    async def go():
        async with Engine(s) as eng:
            if getattr(s, "read_via_engine", False) or profile_depth.strip().lower() != "summary":
                # read_via_engine: the same Engine.read the MCP tool uses --
                # lean reads, markdown negotiation, the redirect memo, the
                # PDF budget -- instead of a bare ladder fetch + extraction.
                t0 = time.monotonic()
                try:
                    doc = await eng.read(
                        url, profile_depth=profile_depth,
                        max_pages=profile_pages, max_entries=profile_entries,
                    )
                except Blocked as exc:
                    err_console.print(f"[bold red]blocked[/] by {exc.vendor or 'unknown'}: {exc.reason}")
                    raise typer.Exit(1)
                text = doc.text
                console.print(Panel(
                    f"[bold]{_esc(doc.title or url)}[/]\n"
                    f"[dim]{_esc(doc.url)}\nvia {doc.fetched_via} · "
                    f"{int((time.monotonic() - t0) * 1000)}ms · {len(text):,} chars[/]",
                    expand=False))
                console.print(text[:chars], markup=False, highlight=False)
                if len(text) > chars:
                    console.print(f"[dim]... {len(text) - chars:,} more characters[/]")
                return
            try:
                res = await eng.ladder.fetch(url)
            except Blocked as exc:
                err_console.print(f"[bold red]blocked[/] by {exc.vendor or 'unknown'}: {exc.reason}")
                raise typer.Exit(1)
            from .extract import doc_from_fetch

            doc = doc_from_fetch(res.final_url or url, res.body)
            text = doc.text
            console.print(Panel(
                f"[bold]{_esc(doc.title or url)}[/]\n"
                f"[dim]{_esc(res.final_url)}\ntier {res.tier} ({res.via}) · {res.status} · "
                f"{res.elapsed_ms}ms · {len(text):,} chars"
                + (f"\nescalations: {res.escalations}" if res.escalations else "") + "[/]",
                expand=False))
            console.print(text[:chars], markup=False, highlight=False)
            if len(text) > chars:
                console.print(f"[dim]... {len(text) - chars:,} more characters[/]")

    _run(go())


@app.command()
def transcript(
    url: str = typer.Argument(..., help="YouTube watch/youtu.be/shorts URL or bare video id."),
    lang: str = typer.Option("en", "--lang", help="Preferred caption language."),
    chars: int = typer.Option(4000, "--chars", help="Characters of text to print."),
) -> None:
    """Pull one YouTube video's caption transcript."""
    s = _settings(None, False)

    async def go():
        async with Engine(s) as eng:
            try:
                t = await eng.transcript(url, lang=lang)
            except SearchioError as exc:
                err_console.print(f"[bold red]{type(exc).__name__}:[/] {exc}")
                raise typer.Exit(1)
        console.print(Panel(
            f"[bold]{t.url}[/]\n"
            f"[dim]{t.language or t.lang} · {t.segment_count} segments · "
            f"{t.duration_sec:.0f}s · {len(t.text):,} chars[/]",
            expand=False))
        console.print(t.text[:chars])
        if len(t.text) > chars:
            console.print(f"[dim]... {len(t.text) - chars:,} more characters[/]")

    _run(go())


@app.command()
def deep(
    target: str = typer.Argument(..., help="A search URL, or a site that has a query builder: airbnb | zillow."),
    place: str = typer.Option("", "--place", help='Where, like "Chattanooga, TN".'),
    checkin: str = typer.Option("", "--checkin", help="Arrival date, 2026-12-12."),
    checkout: str = typer.Option("", "--checkout", help="Departure date."),
    guests: int = typer.Option(None, "--guests", min=1),
    min_price: float = typer.Option(None, "--min-price", min=0),
    max_price: float = typer.Option(None, "--max-price", min=0,
                                    help="Highest price (the stay's total when dates are given)."),
    bedrooms: int = typer.Option(None, "--bedrooms", min=0, help="At least this many bedrooms."),
    beds: int = typer.Option(None, "--beds", min=0),
    baths: float = typer.Option(None, "--baths", min=0),
    param: list[str] = typer.Option([], "--param", help='A raw site filter: "superhost=true". Repeat.'),
    pages: int = typer.Option(None, "--pages", min=1, max=20, help="Result pages to read (default 3)."),
    rows: int = typer.Option(None, "--rows", min=1, max=500, help="Stop after this many rows (default 60)."),
    detail: int = typer.Option(None, "--detail", min=0, max=10,
                               help="Top rows whose own page is opened and compared (default 3; 0: none)."),
    sort: str = typer.Option("price", "--sort", help="price | rating | relevance"),
    render: str = typer.Option("", "--render", help="Detail pages in the browser: auto | always | never."),
    url_only: bool = typer.Option(False, "--url-only", help="Print the search URL the builder makes; fetch nothing."),
    max_tier: int = typer.Option(None, "--max-tier"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Deep search: page a listing search, verify its filters, check the top rows.

    Reads the result list page by page, checks against the page's own
    state which filters the site applied, opens the top rows' own pages,
    and prints the rows ranked with a confidence note. Exit code 1 when no
    rows were found or the site has no builder.
    """
    from .deepsearch import render_text

    s = _settings(max_tier, False)
    mode = render.strip().lower()
    if mode not in ("", "auto", "always", "never"):
        err_console.print(f"[bold red]invalid:[/] --render must be auto|always|never, got {render!r}")
        raise typer.Exit(2)
    query: dict = {k: v for k, v in (
        ("place", place.strip()), ("checkin", checkin.strip()), ("checkout", checkout.strip()),
        ("guests", guests), ("min_price", min_price), ("max_price", max_price),
        ("bedrooms", bedrooms), ("beds", beds), ("baths", baths)) if v not in (None, "")}
    for pair in param:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            err_console.print(f"[bold red]invalid:[/] --param wants key=value, got {pair!r}")
            raise typer.Exit(2)
        query[key.strip()] = value.strip()
    is_url = target.strip().lower().startswith(("http://", "https://"))

    async def go():
        async with Engine(s) as eng:
            if url_only:
                res = eng.search_url(target, query)
            else:
                res = await eng.deep_search(
                    target.strip() if is_url else "", site="" if is_url else target.strip(),
                    query=query, max_pages=pages, max_rows=rows, detail=detail,
                    sort=sort.strip().lower(), render={"always": True, "never": False}.get(mode))
            if json_out:
                _emit_json(jsonlib.dumps(res, default=str))
            elif url_only and res.get("ok"):
                console.print(res["url"], markup=False, highlight=False, soft_wrap=True)
                for note in res.get("notes", []) + [f"not a filter on this site: {u}" for u in res["unsupported"]]:
                    err_console.print(f"[dim]{_esc(note)}[/]")
            else:
                console.print(render_text(res), markup=False, highlight=False, soft_wrap=True)
            if not res.get("ok"):
                raise typer.Exit(1)

    _run(go())


@app.command()
def research(
    question: str = typer.Argument(..., help="The research question."),
    json_out: bool = typer.Option(False, "--json"),
    max_tier: int = typer.Option(None, "--max-tier"),
) -> None:
    """Run the research swarm. Costs real money; needs ANTHROPIC_API_KEY."""
    s = _settings(max_tier, False)

    async def go():
        async with Engine(s) as eng:
            out = err_console if json_out else console

            def progress(event: str, data: dict) -> None:
                if event == "planning":
                    out.print("[dim]planning…[/]")
                elif event == "planned":
                    out.print(Panel(
                        f"[italic]{data['interpretation']}[/]\n\n"
                        + "\n".join(f"[cyan]{s_['id']}[/] {s_['objective']}"
                                    for s_ in data["subtasks"]),
                        title=f"plan · {len(data['subtasks'])} parallel workers", expand=False))
                elif event == "worker_start":
                    out.print(f"  [dim]▸ {data['id']} started[/]")
                elif event == "worker_done":
                    mark = "[red]✗[/]" if data["error"] else "[green]✓[/]"
                    out.print(
                        f"  {mark} [bold]{data['id']}[/] {data['findings']} findings, "
                        f"{data['sources']} sources, {data['tool_calls']} tool calls"
                        + (f" [red]{data['error']}[/]" if data["error"] else ""))
                elif event == "synthesising":
                    out.print("[dim]synthesising…[/]")

            result = await eng.research(question, progress=progress)
            if json_out:
                _emit_json(result.model_dump_json())
                return
            console.print()
            console.print(Panel(result.answer, title="answer", expand=False))
            if result.sources:
                console.print("\n[bold]Sources[/]")
                for d in result.sources[:20]:
                    console.print(f"  [blue]{d.url}[/] [dim]{d.title[:60]}[/]")
            # The cost comes from the run's own budget, which knows which
            # backend it used. Recomputing it here with Claude's list price
            # printed a confident, wrong dollar figure for every other backend.
            cost = (
                f" · ~${result.estimated_cost_usd:.3f}"
                if result.estimated_cost_usd is not None
                else " · cost not priced for this backend"
            )
            console.print(
                f"\n[dim]{result.model or 'model'} · {result.elapsed_s:.1f}s · "
                f"{result.input_tokens:,} in / {result.output_tokens:,} out{cost}"
                + (f" · stopped early: {result.stopped_early}" if result.stopped_early else "")
                + "[/]")

    _run(go())


@app.command()
def providers() -> None:
    """List providers, their capabilities, and whether they are configured."""
    s = _settings(None, False)  # guarded: a bad SEARCHIO_* value is a one-line exit 2

    async def go():
        async with Engine(s) as eng:
            table = Table(show_header=True, header_style="bold", box=None)
            table.add_column("Provider", width=18)
            table.add_column("Ready", width=6)
            table.add_column("Capabilities")
            table.add_column("Breaker", width=8)
            for row in eng.router.health_report():
                table.add_row(
                    row["provider"],
                    "[green]yes[/]" if row["configured"] else "[yellow]no[/]",
                    ", ".join(row["capabilities"]),
                    row["breaker"],
                )
            console.print(table)

    _run(go())


@app.command()
def doctor() -> None:
    """Check the environment: tiers, sidecar, keys, cache."""
    s = _settings(None, False)  # guarded: a bad SEARCHIO_* value is a one-line exit 2

    async def go():
        console.print(f"[bold]state dir[/]      {s.state_dir}")
        console.print(f"[bold]max tier[/]       {s.max_tier}")
        console.print(f"[bold]robots policy[/]  {s.robots_policy}")

        ok_key = bool(s.anthropic_key())
        console.print(
            f"[bold]anthropic key[/]  " + ("[green]set[/]" if ok_key else
                                           "[yellow]missing (research disabled)[/]"))

        try:
            from curl_cffi import requests  # noqa: F401
            console.print("[bold]tier 1[/]         [green]curl_cffi available[/]")
        except ImportError:
            console.print("[bold]tier 1[/]         [red]curl_cffi missing[/]")

        async with Engine(s) as eng:
            from .net.sidecar import default_script_path

            script = default_script_path()
            console.print(f"[bold]sidecar script[/]  {script or '[yellow]not found[/]'}")
            try:
                url = await eng.ladder.sidecar.ensure()
                console.print(f"[bold]tier 2[/]         [green]sidecar live at {url}[/]")
            except Exception as exc:
                console.print(f"[bold]tier 2[/]         [yellow]unavailable: {exc}[/]")

            st = eng.pool_status()
            if not st.get("enabled"):
                console.print("[bold]warm pool[/]      [dim]off (SEARCHIO_WARM_POOL_SIZE=0)[/]")
            elif not st.get("available", True):
                console.print(f"[bold]warm pool[/]      [yellow]unavailable: "
                              f"{_esc(str(st.get('reason') or ''))}[/]")
            else:
                counts = st.get("counts") or {}
                ready = int(counts.get("ready", 0) or 0)
                colour = "green" if ready else "yellow"
                console.print(
                    f"[bold]warm pool[/]      [{colour}]{ready} ready[/] of target "
                    f"{st.get('target', 0)}"
                    + ("" if ready else " [dim](run: searchio warm)[/]"))
            console.print("[bold]form tools[/]     "
                          + ("[green]on[/] (MCP + HTTP)" if s.forms_enabled
                             else "[dim]CLI only (SEARCHIO_FORMS_ENABLED=0)[/]"))

            console.print("\n[bold]probing tiers[/]")
            for url in ("https://example.com", "https://www.indeed.com/"):
                try:
                    r = await eng.ladder.fetch(url, use_cache=False)
                    console.print(f"  [green]ok[/]  tier {r.tier} ({r.via}) {r.elapsed_ms:5}ms  {url}")
                except Exception as exc:
                    console.print(f"  [red]fail[/] {type(exc).__name__}: {str(exc)[:60]}  {url}")

            profiles = eng.ladder.profiles.all()[:10]
            if profiles:
                console.print("\n[bold]learned domain tiers[/]")
                for p in profiles:
                    console.print(
                        f"  tier {p.min_tier}  {p.domain:24} "
                        f"[dim]{p.successes} ok / {p.blocks} blocked"
                        + (f" · {p.last_block_vendor}" if p.last_block_vendor else "") + "[/]")

    _run(go())


def _pool_table(st: dict) -> None:
    """Print the warm pool: one summary line, one row per session."""
    counts = st.get("counts") or {}
    summary = ", ".join(f"{n} {k}" for k, n in counts.items() if n) or "no sessions"
    state = "[green]on[/]" if st.get("available") else (
        f"[yellow]unavailable: {_esc(str(st.get('reason') or ''))}[/]" if st.get("enabled")
        else "[dim]off[/]")
    console.print(f"[bold]warm pool[/]  {state} · target {st.get('target', 0)}"
                  f" (max {st.get('max', st.get('target', 0))}) · {summary}")
    if st.get("leases") or st.get("misses"):
        console.print(f"[dim]{st.get('leases', 0)} leases · {st.get('passes', 0)} passed · "
                      f"{st.get('blocks', 0)} blocked · {st.get('misses', 0)} misses[/]")
    if st.get("dir"):
        console.print(f"[dim]{_esc(str(st['dir']))}[/]")
    rows = st.get("sessions") or []
    if not rows:
        return
    table = Table(show_header=True, header_style="bold", box=None)
    table.add_column("Session", no_wrap=True)
    for col in ("State", "Age", "Warmed", "Uses", "Pass", "Walled", "Cookies", "Sites"):
        table.add_column(col, no_wrap=True)

    now = time.time()

    def since(stamp, hours) -> str:
        """How long ago, as a person reads it. ``stamp`` (epoch seconds) is
        exact; ``hours`` is the rounded figure a status without it carries."""
        try:
            secs = now - float(stamp) if stamp else float(hours) * 3600.0
        except (TypeError, ValueError):
            return "-"
        secs = max(0.0, secs)
        if secs < 3600:
            return f"{int(secs // 60)}m"
        h = secs / 3600.0
        return f"{h:.1f}h" if h < 48 else f"{h / 24:.1f}d"

    for r in rows:
        state = str(r.get("state", "")) + (" *" if r.get("hot") else "")
        table.add_row(
            str(r.get("id", "")), state, since(r.get("created"), r.get("age_h")),
            since(r.get("warmed_at"), r.get("warmed_h")),
            str(r.get("uses", 0)), str(r.get("passes", 0)), str(r.get("walled_hosts", 0)),
            str(r.get("cookies", 0)), str(r.get("sites_ok", 0)))
    console.print(table)
    if any(r.get("hot") for r in rows):
        console.print("[dim]* browser running[/]")
    needs = st.get("needs") or []
    if needs:
        console.print("[bold]learned hosts[/] [dim](read on a warm session; sessions visit them ahead of need)[/]")
        for n in needs[:12]:
            where = "opens on the pool" if n.get("opens_on_pool") else "cheap tiers replay the clearance"
            console.print(f"  {_esc(str(n.get('host', '')))}  [dim]{n.get('hits', 0)} reads · "
                          f"{n.get('sessions_through', 0)} sessions through · {where}[/]")
    pace = st.get("pace") or {}
    if pace.get("note"):
        console.print(f"[yellow]pace:[/] {_esc(str(pace['note']))}")

    def pct(v) -> str:
        return "-" if v is None else f"{float(v) * 100:.0f}%"

    egress = st.get("egress") or []
    if len(egress) > 1 or any(e.get("level") not in (None, "", "ok") or e.get("disabled") for e in egress):
        console.print("[bold]egress[/] [dim](the address a session leaves from)[/]")
        for e in egress:
            extra = " · resting" if e.get("disabled") else ""
            console.print(
                f"  {_esc(str(e.get('egress', '')))}  [dim]{e.get('sessions', 0)} sessions · "
                f"{e.get('warms_hour', 0)}/h {e.get('warms_day', 0)}/d warms · "
                f"walled {pct(e.get('wall_share'))} · {e.get('level', 'ok')}{extra}[/]")
    hist = st.get("history") or {}
    for label, key in (("today", "today"), ("7 days", "last_7d")):
        h = hist.get(key) or {}
        if not (h.get("leases") or h.get("burns") or h.get("warm_ok") or h.get("warm_failed")):
            continue
        console.print(
            f"[bold]{label}[/]  [dim]{h.get('leases', 0)} leases · {h.get('burns', 0)} burned "
            f"({pct(h.get('burn_per_lease'))} of leases) · rescue pass {pct(h.get('rescue_pass_rate'))} · "
            f"warms ok {pct(h.get('warm_success_rate'))} · warm sites walled {pct(h.get('warm_wall_share'))}[/]")
    for r in rows:
        # A session that is not simply ready says why on its own line.
        if r.get("state") != "ready" and r.get("note"):
            console.print(f"[dim]{r.get('id', '')}: {_esc(str(r['note'])[:120])}[/]")
    if st.get("last_error"):
        console.print(f"[dim]last error: {_esc(str(st['last_error'])[:200])}[/]")


@app.command()
def warm(
    count: int = typer.Option(0, "--count", "-n", min=0, max=32,
                              help="New sessions to create and warm (default: fill the pool)."),
    mode: str = typer.Option("", "--mode", help="quick | full (default: the configured mode)."),
    status: bool = typer.Option(False, "--status", help="Show the pool and exit."),
    session: str = typer.Option("", "--session", help="Warm this existing session again."),
    retire: str = typer.Option("", "--retire", help="Retire this session and delete its profile."),
    visible: bool = typer.Option(False, "--visible", help="Show the browser windows on screen."),
    watch: bool = typer.Option(False, "--watch",
                               help="Keep the pool full in the foreground until Ctrl-C."),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Build warm browser sessions: profiles with their own ids and history.

    Each session is a separate browser profile that visits ordinary sites
    (news, search, video, shopping) the way a person does. A read that an
    anti-bot vendor refuses is then retried on one of them. The servers keep
    five (SEARCHIO_WARM_POOL_SIZE) and replace a burned one on their own.
    """
    s = _settings(None, False)
    m = mode.strip().lower()
    if m not in ("", "quick", "full"):
        err_console.print("[bold red]invalid:[/] --mode must be quick or full")
        raise typer.Exit(2)
    acting = not status and not retire
    if acting and s.warm_pool_size <= 0:
        # An explicit `searchio warm` is the opt-in for this run; the pool
        # stays off for every other command until the setting says otherwise.
        s.warm_pool_size = max(count, 1)
    if visible:
        s.warm_pool_visible = True
    set_settings(s)

    async def go():
        async with Engine(s) as eng:
            if retire:
                ok = await eng.pool_retire(retire.strip())
                if not ok:
                    err_console.print(f"[bold red]error:[/] no session {_esc(retire)}")
                    raise typer.Exit(1)
                console.print(f"retired {_esc(retire)}")
                return
            st = eng.pool_status()
            if status:
                if json_out:
                    _emit_json(jsonlib.dumps(st, default=str))
                else:
                    _pool_table(st)
                return
            if st.get("enabled") and not st.get("available", True):
                err_console.print(f"[bold red]error:[/] warm pool unavailable: {st.get('reason')}")
                raise typer.Exit(1)
            if session:
                n, kw = 1, {"session_id": session.strip()}
            else:
                counts = st.get("counts") or {}
                have = sum(int(counts.get(k, 0) or 0) for k in ("ready", "leased", "warming"))
                # A session made but never warmed (an earlier warm failed) is
                # picked up before a new one is created.
                waiting = int(counts.get("new", 0) or 0)
                n = count or max(int(st.get("target", 0) or 0) - have, waiting, 0)
                kw = {}
            reports: list[dict] = []
            if n or session:
                out = err_console if json_out else console
                out.print(f"[dim]warming {n} session{'s' if n != 1 else ''} "
                          f"({m or s.warm_pool_mode})…[/]")
                # An explicit --count is the operator's own ask: it may lift
                # the pool's ceiling. A fill-to-target run stays inside it.
                reports = await eng.pool_warm(n, mode=m, grow=bool(count), **kw)
            if watch:
                await eng.start_pool()
                (err_console if json_out else console).print(
                    "[dim]keeping the pool full; Ctrl-C to stop[/]")
                try:
                    while True:
                        await asyncio.sleep(3600)
                except (KeyboardInterrupt, asyncio.CancelledError):
                    pass
            st = eng.pool_status()
            if json_out:
                _emit_json(jsonlib.dumps({"warmed": reports, **st}, default=str))
                return
            for r in reports:
                mark = "[green]ok[/]" if r.get("ok") else "[red]failed[/]"
                console.print(
                    f"  {mark} {r.get('session_id', '')} "
                    + ("skipped" if r.get("skipped") else
                       f"{len(r.get('visited') or [])} sites, {len(r.get('walled') or [])} walled, "
                       f"{r.get('cookies', 0)} cookies on {r.get('cookie_domains', 0)} domains, "
                       f"{float(r.get('elapsed_s', 0) or 0):.0f}s")
                    + (f" [red]{_esc(str(r.get('error'))[:120])}[/]" if r.get("error") else ""))
            _pool_table(st)
            if reports and not any(r.get("ok") for r in reports):
                raise typer.Exit(1)

    _run(go())


form_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Fill and submit web forms through the browser tier (QA, data entry).",
)
app.add_typer(form_app, name="form")


def _field_pairs(sets: list[str], data: str) -> dict:
    """--set "Label=value" pairs over an optional JSON object file."""
    fields: dict = {}
    if data:
        try:
            with open(data, encoding="utf-8-sig") as fh:
                loaded = jsonlib.load(fh)
        except (OSError, ValueError) as exc:
            err_console.print(f"[bold red]invalid:[/] --data {data}: {exc}")
            raise typer.Exit(2)
        if not isinstance(loaded, dict):
            err_console.print("[bold red]invalid:[/] --data must hold one JSON object")
            raise typer.Exit(2)
        fields.update(loaded)
    for pair in sets:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            err_console.print(f"[bold red]invalid:[/] --set wants Field=value, got {pair!r}")
            raise typer.Exit(2)
        fields[key.strip()] = value
    return fields


def _expect(text: list[str], absent: list[str], url: str, no_errors: bool) -> dict | None:
    exp: dict = {}
    if text:
        exp["text_contains"] = list(text)
    if absent:
        exp["text_absent"] = list(absent)
    if url:
        exp["url_contains"] = url
    if no_errors:
        exp["no_errors"] = True
    return exp or None


def _records(path: str) -> list[dict]:
    """Rows for data entry: a JSON array of objects, or a CSV with a header."""
    import csv

    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            if path.lower().endswith(".csv"):
                rows = [dict(r) for r in csv.DictReader(fh)]
            else:
                rows = jsonlib.load(fh)
    except (OSError, ValueError) as exc:
        err_console.print(f"[bold red]invalid:[/] {path}: {exc}")
        raise typer.Exit(2)
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        err_console.print("[bold red]invalid:[/] records must be a non-empty list of objects")
        raise typer.Exit(2)
    return rows


def _label(field: dict, *keys: str) -> str:
    """A field's name as a person reads it: the page's own ``*`` or ``:``
    decoration is dropped (the listing marks a required field itself)."""
    for k in keys or ("label", "name", "key", "ref"):
        text = str(field.get(k) or "").strip()
        if text:
            return _esc(text.rstrip(" *:").strip() or text)
    return ""


def _print_fill(res: dict) -> None:
    """One fill result, as a person reads it."""
    filled = res.get("filled") or []
    console.print(f"[bold]filled[/] {len(filled)} field{'s' if len(filled) != 1 else ''}"
                  + (f" · tab {res['tab']}" if res.get("tab") else ""))
    for f in filled:
        if isinstance(f, dict):
            console.print(f"  [green]✓[/] {_label(f, 'label', 'key')}"
                          f" [dim]{_esc(str(f.get('ref', '')))}[/]")
    for f in res.get("skipped") or []:
        if isinstance(f, dict):
            console.print(f"  [yellow]![/] not set: {_esc(str(f.get('key', '')))}"
                          f" [dim]{_esc(str(f.get('why', ''))[:200])}[/]")
    for f in res.get("errors") or []:
        if isinstance(f, dict):
            console.print(f"  [red]✗[/] {_label(f, 'label', 'ref')}"
                          f" [dim]{_esc(str(f.get('message', ''))[:200])}[/]")
    if res.get("missing_required"):
        console.print("  [yellow]required and empty:[/] "
                      + _esc(", ".join(str(x) for x in res["missing_required"])[:300]))
    if res.get("captcha"):
        console.print("  [yellow]the page shows a CAPTCHA: a person must solve it[/]")
    if res.get("submitted"):
        r = res.get("result") or {}
        console.print(f"[bold]submitted[/] -> {_esc(str(r.get('url', '')))}"
                      f" [dim]{_esc(str(r.get('title', ''))[:80])}[/]")
        for e in r.get("errors") or []:
            msg = e.get("message") if isinstance(e, dict) else e
            console.print(f"  [red]page error:[/] {_esc(str(msg)[:200])}")
    if res.get("expect_ok") is not None:
        console.print("[bold]checks[/] " + ("[green]pass[/]" if res["expect_ok"] else "[red]fail[/]"))
        for x in res.get("expect_failed") or []:
            console.print(f"  [red]✗[/] {_esc(str(x)[:200])}")
    if res.get("screenshot"):
        console.print(f"[dim]screenshot: {_esc(str(res['screenshot']))}[/]")
    if res.get("note"):
        console.print(f"[dim]{_esc(str(res['note'])[:400])}[/]")
    if res.get("error"):
        err_console.print(f"[bold red]error:[/] {_esc(str(res['error'])[:300])}")


def _fill_failed(res: dict) -> bool:
    return (not res.get("ok", True)) or res.get("expect_ok") is False


@form_app.command("inspect")
def form_inspect_cmd(
    url: str = typer.Argument(..., help="Page that holds the form."),
    warm_session: bool = typer.Option(False, "--warm", help="Use a pre-warmed browser session."),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List the forms on a page and every field in them."""
    s = _settings(None, False)

    async def go():
        async with Engine(s) as eng:
            res = await eng.form_inspect(url, warm=warm_session)
            if json_out:
                _emit_json(jsonlib.dumps(res, default=str))
            else:
                if res.get("error"):
                    err_console.print(f"[bold red]error:[/] {_esc(str(res['error'])[:300])}")
                console.print(f"[bold]{_esc(str(res.get('title') or url))}[/] "
                              f"[dim]{_esc(str(res.get('url') or ''))}[/]")
                def show(fields: list, submits: list) -> None:
                    for f in fields or []:
                        opts = f.get("options") or []
                        console.print(
                            f"  [cyan]{_esc(str(f.get('ref', '')))}[/] "
                            f"{_label(f, 'label', 'name')}"
                            f"{' *' if f.get('required') else ''} "
                            f"[dim]{_esc(str(f.get('type', '')))}"
                            + (f" = {_esc(str(f.get('value'))[:40])}" if f.get("value") else "")
                            + (f" [{len(opts)} options]" if opts else "") + "[/]")
                    for b in submits or []:
                        console.print(f"  [magenta]{_esc(str(b.get('ref', '')))}[/] "
                                      f"[dim]button[/] {_esc(str(b.get('text', ''))[:60])}")

                for fm in res.get("forms") or []:
                    console.print(f"\n[bold]form {fm.get('form', '')}[/] "
                                  f"[dim]{_esc(str(fm.get('name') or fm.get('id') or ''))} "
                                  f"{_esc(str(fm.get('method', '')))} "
                                  f"{_esc(str(fm.get('action', ''))[:80])}[/]")
                    show(fm.get("fields"), fm.get("submits"))
                if res.get("loose_fields") or res.get("loose_submits"):
                    console.print("\n[bold]outside any form[/]")
                    show(res.get("loose_fields"), res.get("loose_submits"))
                if res.get("captcha"):
                    console.print("[yellow]the page shows a CAPTCHA[/]")
                if res.get("tab"):
                    # The tab closes with this command: the id only matters in --json.
                    console.print("[dim]* required[/]")
            if not res.get("ok", True):
                raise typer.Exit(1)

    _run(go())


@form_app.command("fill")
def form_fill_cmd(
    url: str = typer.Argument(..., help="Page that holds the form."),
    sets: list[str] = typer.Option([], "--set", "-s", help='A field: "Email=a@b.co". Repeat.'),
    data: str = typer.Option("", "--data", help="JSON file with one field -> value object."),
    submit: bool = typer.Option(False, "--submit", help="Submit after filling."),
    mode: str = typer.Option("", "--mode", help="fast | human."),
    warm_session: bool = typer.Option(False, "--warm", help="Use a pre-warmed browser session."),
    form: str = typer.Option("", "--form", help="Which form, when the page has several."),
    expect_text: list[str] = typer.Option([], "--expect-text",
                                          help="QA: text the page must show after the submit."),
    expect_absent: list[str] = typer.Option([], "--expect-absent",
                                            help="QA: text the page must not show."),
    expect_url: str = typer.Option("", "--expect-url", help="QA: the new URL must contain this."),
    no_errors: bool = typer.Option(False, "--no-errors",
                                   help="QA: the page must show no validation error."),
    wait_ms: int = typer.Option(5000, "--wait-ms", min=0, max=60000),
    screenshot: str = typer.Option("", "--screenshot", help="Save a PNG of the result here."),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Fill one form in one step. Exit code 1 when a fill or a check fails."""
    s = _settings(None, False)
    fields = _field_pairs(sets, data)
    if not fields:
        err_console.print("[bold red]invalid:[/] give at least one --set or a --data file")
        raise typer.Exit(2)
    expect = _expect(expect_text, expect_absent, expect_url, no_errors)

    async def go():
        async with Engine(s) as eng:
            res = await eng.form_fill(
                fields, url=url, form=form.strip() or None, submit=submit,
                mode=mode.strip().lower(), warm=warm_session, wait_ms=wait_ms,
                expect=expect, screenshot=screenshot)
            if json_out:
                _emit_json(jsonlib.dumps(res, default=str))
            else:
                _print_fill(res)
            if _fill_failed(res):
                raise typer.Exit(1)

    _run(go())


@form_app.command("batch")
def form_batch_cmd(
    url: str = typer.Argument(..., help="Page that holds the form."),
    records: str = typer.Argument(..., help="Rows: a JSON array of objects, or a CSV with a header."),
    no_submit: bool = typer.Option(False, "--no-submit", help="Fill only: a dry run."),
    mode: str = typer.Option("", "--mode", help="fast | human."),
    warm_session: bool = typer.Option(False, "--warm", help="Use a pre-warmed browser session."),
    form: str = typer.Option("", "--form", help="Which form, when the page has several."),
    expect_text: list[str] = typer.Option([], "--expect-text"),
    expect_absent: list[str] = typer.Option([], "--expect-absent"),
    expect_url: str = typer.Option("", "--expect-url"),
    no_errors: bool = typer.Option(False, "--no-errors"),
    keep_going: bool = typer.Option(False, "--keep-going", help="Do not stop at a failed row."),
    limit: int = typer.Option(50, "--limit", min=1, max=1000),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Data entry: submit the form once per row of a JSON or CSV file."""
    s = _settings(None, False)
    rows = _records(records)
    expect = _expect(expect_text, expect_absent, expect_url, no_errors)

    async def go():
        async with Engine(s) as eng:
            res = await eng.form_fill_many(
                url, rows, form=form.strip() or None, submit=not no_submit,
                mode=mode.strip().lower(), warm=warm_session, expect=expect,
                stop_on_error=not keep_going, limit=limit)
            if json_out:
                _emit_json(jsonlib.dumps(res, default=str))
            else:
                for row in res.get("rows") or []:
                    mark = "[green]✓[/]" if row.get("ok") else "[red]✗[/]"
                    console.print(
                        f"  {mark} row {int(row.get('index', 0)) + 1}"
                        + (f" -> {_esc(str(row.get('url', ''))[:80])}" if row.get("submitted") else "")
                        + "".join(f"\n      [red]{_esc(str(e)[:160])}[/]"
                                  for e in row.get("errors") or []))
                console.print(
                    f"[bold]{res.get('submitted', 0)}[/] of {res.get('total', len(rows))} submitted, "
                    f"{res.get('failed', 0)} failed · {float(res.get('elapsed_s', 0) or 0):.1f}s")
                if res.get("note"):
                    console.print(f"[dim]{_esc(str(res['note'])[:400])}[/]")
                if res.get("error"):
                    err_console.print(f"[bold red]error:[/] {_esc(str(res['error'])[:300])}")
            if not res.get("ok", True):
                raise typer.Exit(1)

    _run(go())


# ── Site login: `searchio login add|list|remove|run|open|status|logout` ──────
from .login_cli import login_app  # noqa: E402

app.add_typer(login_app, name="login")

# ── Recorded flows: `searchio record`, `searchio flow list|show|run|delete|rename` ──
from .flows_cli import flow_app, record_cmd  # noqa: E402

app.add_typer(flow_app, name="flow")
app.command("record")(record_cmd)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8080, "--port"),
) -> None:
    """Run the HTTP API."""
    import uvicorn

    uvicorn.run("searchio.server:app", host=host, port=port, log_level="info")


@app.command()
def mcp(
    transport: str = typer.Option("stdio", "--transport",
                                  help="stdio | sse | streamable-http"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8080, "--port"),
    path: str = typer.Option("/mcp", "--path"),
) -> None:
    """Run the MCP server (Model Context Protocol) for search + research."""
    from .mcp import main as mcp_main

    mcp_main(["--transport", transport, "--host", host, "--port", port, "--path", path])


if __name__ == "__main__":
    app()
