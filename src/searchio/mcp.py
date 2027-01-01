"""MCP (Model Context Protocol) server for searchio.

Lets any MCP client -- Claude Desktop, an agent harness, or another server --
use searchio's search and research tools over the standard MCP wire instead of
the HTTP API in ``searchio.server``. The same ``Engine`` backs both: one engine
per process, because the learned domain tiers, circuit breakers, adaptive rate
limits and content cache all get better the longer they live.

Run (stdio, for a local client such as Claude Desktop)::

    python -m searchio.mcp

Run (streamable-http, for a hosted/server deployment)::

    python -m searchio.mcp --transport streamable-http --port 8080

Tools exposed:

    search         Fused, ranked web search across providers.
    search_items   Marketplace/product listings with prices.
    search_local   Facebook Marketplace classifieds near a city.
    read_url       Fetch one URL through the blocking-resistant ladder.
    deep_search    Page a listing search, verify its filters, check top rows.
    research       Run the multi-step research swarm (needs an LLM key).
    stats          Ladder + provider health.
    session_pool   Warm browser sessions: report, or warm more.
    site_login     Sign in to a site the user listed (site name only), or its state.

With ``SEARCHIO_FORMS_ENABLED=1`` (off by default; see :func:`_form_tools`)::

    form_inspect   List a page's forms and fields in one call.
    form_fill      Fill a form in one call; submit when asked.
    form_fill_many Data entry: the same form once per record.
    form_close     Close a form tab.

Payment gate (x402): when ``SEARCHIO_MCP_PAYMENT`` is set, every billable tool
checks a gate before it runs. A missing/insufficient payment yields an MCP
error whose data carries an HTTP 402 ``PaymentRequired`` body plus the
``X-Payment`` challenge header, so a hosted deployment can charge
search+research credits (x402) without changing the tool schema. The gate is a
pluggable async callable; the default honors a static bearer token or a header
presented by the client, and operators can swap in a real x402 verifier.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import os
from typing import Any

# FastMCP is optional: searchio runs fine with an empty environment, and the
# MCP surface is no different from the other optional backends. Importing this
# module without the SDK installed raises a clear error only when you actually
# try to serve.
try:
    from mcp.server.fastmcp import FastMCP
except ImportError:  # pragma: no cover - depends on the extra being installed
    FastMCP = None  # type: ignore[assignment]

from .config import get_settings
from .engine import Engine
from .errors import SearchioError

# One engine for the process lifetime, exactly as in server.py. Named with a
# trailing underscore-suffix style avoided on purpose: a module global and a
# same-named function collided here during the first smoke test, so the holder
# is a plainly distinct name.
_ENGINE: Engine | None = None


async def _engine() -> Engine:
    """Return the shared engine, creating it on first use.

    The MCP server has no lifespan hook as convenient as FastAPI's, so the
    engine is built lazily and closed via ``shutdown``.
    """
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine(get_settings())
    return _ENGINE


@contextlib.asynccontextmanager
async def _warm_lifespan(_server):
    """Warm the engine in the background while the client handshakes
    (``warmup_on_start``): the first tool call then skips the cold-start
    imports, robots round trips and TLS handshakes."""
    task = None
    s = get_settings()
    if s.warmup_on_start:
        task = asyncio.ensure_future((await _engine()).warmup())
    # The warm session pool's maintainer runs for the server's lifetime,
    # whether or not the ladder warm-up is on. Only when the pool is on:
    # building the engine here would undo its lazy start for everyone else.
    pool = None
    if s.warm_pool_size > 0:
        pool = asyncio.ensure_future((await _engine()).start_pool())
    try:
        yield {}
    finally:
        pending = [t for t in (task, pool) if t is not None and not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await shutdown()


async def shutdown() -> None:
    global _ENGINE
    if _ENGINE is not None:
        await _ENGINE.close()
        _ENGINE = None


def _to_jsonable(obj: Any) -> Any:
    """Pydantic model -> plain dict, recursively; plain primitives short-circuit."""
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, list):
        return [_to_jsonable(o) for o in obj]
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    return obj


# ── x402 payment gate ────────────────────────────────────────────────────────
# The gate is intentionally a thin, swappable seam. The default implementation
# is enough to develop against and to run a private server behind a shared
# token; a production x402 deployment replaces ``verify`` with one that checks
# an on-chain payment receipt or a credits ledger and returns the 402 body +
# X-Payment header when payment is missing or spent.

class PaymentRequired(Exception):
    """Raised by a gate when the caller must pay before a billable tool runs."""

    def __init__(self, body: dict, x_payment: str = "") -> None:
        super().__init__(body.get("error", "payment required"))
        self.body = body
        self.x_payment = x_payment


class PaymentGate:
    """Default x402-style gate.

    Modes (``SEARCHIO_MCP_PAYMENT``):
        "" (default)   gate open -- nothing is charged (local/dev use).
        "static:<tok>" require the MCP request to present bearer ``<tok>``;
                       without it, return a 402 + X-Payment challenge. This is
                       the shape a real verifier uses, minus the ledger.
    """

    def __init__(self, spec: str | None = None) -> None:
        self.spec = spec if spec is not None else os.environ.get("SEARCHIO_MCP_PAYMENT", "")
        self.enabled = bool(self.spec)
        self._static_bearer = (
            f"Bearer {self.spec.split(':', 1)[1]}"
            if (self.spec.startswith("static:") and self.spec.split(":", 1)[1])
            else ""
        )

    @property
    def scheme(self) -> str:
        """Public scheme label for health/diagnostics; never exposes secrets."""
        if not self.enabled:
            return "off"
        if ":" in self.spec:
            return self.spec.split(":", 1)[0] or "configured"
        return "configured"

    async def verify(self, tool: str, auth: str | None) -> None:
        if not self.enabled:
            return
        if self._static_bearer and isinstance(auth, str) and hmac.compare_digest(auth, self._static_bearer):
            return
        # 402 Payment Required. The X-Payment header is where a facilitator
        # advertises what to pay; a static deployment just names the tool.
        raise PaymentRequired(
            body={
                "error": "payment_required",
                "status": 402,
                "tool": tool,
                "detail": "search+research credits required (x402)",
            },
            x_payment=json.dumps({
                "scheme": "x402",
                "resource": f"mcp://searchio/{tool}",
                "accepts": ["credits"],
            }),
        )


_gate = PaymentGate()
_MCP_SERVER: Any = None


def _request_auth() -> str | None:
    """Read Authorization from the active HTTP MCP request when available,
    falling back to SEARCHIO_MCP_BEARER for stdio/local callers."""
    srv = _MCP_SERVER
    if srv is not None:
        try:
            ctx = srv.get_context()
            rc = getattr(ctx, "request_context", None)
            req = getattr(rc, "request", None)
            headers = getattr(req, "headers", None)
            if headers is not None:
                val = headers.get("authorization") or headers.get("Authorization")
                if val is not None:
                    return str(val)
                # An HTTP request arrived without an Authorization header: do
                # not silently fall back to a server-local env bearer.
                return None
        except Exception:  # noqa: BLE001 -- no active HTTP request (stdio or unit test)
            pass
    return os.environ.get("SEARCHIO_MCP_BEARER")


async def _check_gate(tool: str) -> None:
    await _gate.verify(tool, _request_auth())


async def _guarded(tool: str, coro):
    """Run a billable tool under the payment gate and map errors to MCP errors."""
    await _check_gate(tool)
    try:
        return await coro
    except PaymentRequired:
        raise
    except SearchioError as exc:
        raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc


# ── form tools ───────────────────────────────────────────────────────────────

def _form_tools(mcp: "FastMCP") -> None:
    """Register the form tools (``forms_enabled``).

    Two calls do a whole form: ``form_inspect`` lists the fields, ``form_fill``
    sets them all and (when asked) submits. A model never clicks through a
    page field by field, which is where browser automation spends its time
    and its tokens.
    """

    @mcp.tool()
    async def form_inspect(url: str = "", tab: str = "", warm: bool = False) -> dict:
        """List the forms on a page and every field in them, in one call.

        Opens the URL in a browser tab that stays open; the reply names it
        as ``tab``. Each field has a ``ref`` (like "f3"), a label, a type,
        its current value, its options (select/radio) and ``required``;
        each submit button has a ref too ("s1"). Password values are never
        returned. Call form_fill next, with the same ``tab``.

        Args:
            url: Page to open. Leave empty to re-read an open ``tab``.
            tab: A tab id an earlier form call returned.
            warm: Use a pre-warmed browser session (for sites that block
                automation). Needs the warm session pool.
        """
        eng = await _engine()
        return _to_jsonable(await _guarded(
            "form_inspect", eng.form_inspect(url.strip(), tab=tab.strip(), warm=warm)))

    @mcp.tool()
    async def form_fill(
        fields: dict,
        url: str = "",
        tab: str = "",
        submit: bool = False,
        expect: dict | None = None,
        mode: str = "",
        warm: bool = False,
        wait_ms: int = 5000,
        form: str = "",
    ) -> dict:
        """Fill a web form in one call, and optionally submit it.

        Name each field by its ``ref`` from form_inspect, or by its label,
        name, id or placeholder: {"Email": "a@b.co", "f4": "Texas",
        "Subscribe": true}. Checkboxes take true/false, selects take the
        option text or value, multi-selects take a list. Nothing is sent to
        the site unless ``submit`` is true.

        The reply lists what was filled, what was skipped and why, required
        fields still empty, and after a submit: the new URL, title, any
        validation errors the page shows, and a text excerpt.

        Args:
            fields: Field -> value.
            url: Page to open first. Leave empty to fill an open ``tab``.
            tab: A tab id from form_inspect (keeps the page state).
            submit: Submit the form after filling.
            expect: QA checks on the page after the submit, any of
                {"url_contains": "...", "text_contains": ["..."],
                "text_absent": ["..."], "no_errors": true}.
            mode: fast (default: one script sets every field) or human
                (real typing and mouse movement, for guarded sites).
            warm: Use a pre-warmed browser session.
            wait_ms: How long to wait for the page to settle after a submit.
            form: Which form, when the page has several: its index from
                form_inspect ("0", "1"), its id or its name. Default: the
                form the named fields are in.
        """
        eng = await _engine()
        return _to_jsonable(await _guarded("form_fill", eng.form_fill(
            fields, url=url.strip(), tab=tab.strip(), form=form.strip() or None,
            submit=submit, mode=mode.strip().lower(), warm=warm,
            wait_ms=wait_ms, expect=expect)))

    @mcp.tool()
    async def form_fill_many(
        url: str,
        records: list[dict],
        submit: bool = True,
        expect: dict | None = None,
        mode: str = "",
        warm: bool = False,
        stop_on_error: bool = True,
        form: str = "",
    ) -> dict:
        """Data entry: submit the same form once per record.

        Opens ``url`` fresh for each record, fills it, submits it, and
        reports each row's outcome. At most 50 records per call.

        Args:
            url: The page that holds the form.
            records: One field -> value mapping per submission.
            submit: Submit each record (default true). False fills only,
                as a dry run of the field matching.
            expect: The same QA checks as form_fill, applied to every row.
            mode: fast | human.
            warm: Use a pre-warmed browser session.
            stop_on_error: Stop at the first row that fails (default true).
            form: Which form, when the page has several.
        """
        eng = await _engine()
        return _to_jsonable(await _guarded("form_fill_many", eng.form_fill_many(
            url.strip(), records, form=form.strip() or None, submit=submit,
            mode=mode.strip().lower(), warm=warm, expect=expect,
            stop_on_error=stop_on_error)))

    @mcp.tool()
    async def form_close(tab: str) -> dict:
        """Close a form tab when the work on that page is done.

        Args:
            tab: The tab id form_inspect or form_fill returned.
        """
        eng = await _engine()
        return _to_jsonable(await _guarded("form_close", eng.form_close(tab.strip())))


# ── Recorded flows ───────────────────────────────────────────────────────────

def _flow_tools(mcp: "FastMCP") -> None:
    """Register the ``flow`` tool (``flows_enabled``). One tool, four actions:
    a person records a flow at the command line; a model lists, replays and
    repairs it here."""

    @mcp.tool()
    async def flow(action: str, name: str = "", values: dict[str, Any] | None = None,
                   step: int = 0, patch: dict[str, Any] | None = None, warm: bool = False,
                   keep_tab: bool = False) -> dict:
        """Replay a flow that a person recorded once in a browser (a site search,
        a multi-page form, a sign-in), with other values.

        Actions:
          list  - the recorded flows and their parameters.
          show  - one flow: parameters and numbered steps with their locators.
          run   - replay ``name`` with ``values``. Returns ``{ok, steps_run,
                  steps_total, url, title, text or rows, matched}``. A run that
                  stops has ``ok`` false, ``failed_step``, ``reason``,
                  ``expected`` and ``page`` (text, fields, buttons): use them
                  to repair the step with ``patch``, then run again.
          patch - repair step number ``step`` of ``name``.

        Do not put a password or a one-time code in ``values``: leave it out.
        The server reads a secret parameter from its own environment, and the
        result never holds it.

        Args:
            action: list | show | run | patch.
            name: The flow's name (show, run, patch).
            values: run: parameter name -> value, e.g. {"query": "steel bolt"}.
                A parameter with a default may be left out.
            step: patch: the step's number, as ``show`` gives it.
            patch: patch: any of {"locators": ["role=button[Search]", "name=q",
                "text=Next", "css=form button"], "value": "{{query}}",
                "expect": {"url": "https://site/results*"},
                "insert": {a whole step, placed before ``step``},
                "delete": true}.
            warm: run: use a pre-warmed browser session (for sites that block
                automation).
            keep_tab: run: leave the last page open as a form tab; the result
                names it as ``tab``.
        """
        eng = await _engine()
        act = action.strip().lower()
        if act == "list":
            await _check_gate("flow")
            return _to_jsonable(eng.flow_list())
        if act == "show":
            await _check_gate("flow")
            return _to_jsonable(eng.flow_show(name.strip()))
        if act == "run":
            return _to_jsonable(await _guarded("flow", eng.flow_run(
                name.strip(), values or {}, warm=warm, keep_tab=keep_tab)))
        if act == "patch":
            await _check_gate("flow")
            p = patch or {}
            return _to_jsonable(eng.flow_patch(
                name.strip(), int(step), locators=p.get("locators"), value=p.get("value"),
                expect=p.get("expect"), insert=p.get("insert"), delete=bool(p.get("delete"))))
        return {"ok": False, "error": f"unknown action {action!r}: use list, show, run or patch"}


# ── server construction ──────────────────────────────────────────────────────

def build_server() -> "FastMCP":
    if FastMCP is None:  # pragma: no cover
        raise RuntimeError(
            "The 'mcp' package is required for the MCP server. "
            "Install it with: pip install 'mcp>=1.8,<2'"
        )

    global _MCP_SERVER
    mcp = FastMCP("searchio", lifespan=_warm_lifespan)
    _MCP_SERVER = mcp

    @mcp.tool()
    async def search(
        query: str,
        intent: str = "web",
        k: int = 10,
        domains: str = "",
        freshness: str = "all",
        locale: str = "",
    ) -> dict:
        """Fused, ranked web search across keyless providers.

        Args:
            query: What to search for.
            intent: web | shopping | news | video ...
            k: Number of results (1-50).
            domains: Comma-separated allowlist, e.g. "example.com,other.org".
            freshness: all | day | week | month | year.
            locale: Language/market of the question, e.g. de-DE.
        """
        eng = await _engine()
        doms = [d.strip() for d in domains.split(",") if d.strip()]
        res = await _guarded("search", eng.search(
            query.strip(), intent=intent.strip().lower(), k=k, domains=doms,
            freshness=freshness.strip().lower(), locale=locale.strip(),
        ))
        return {
            "query": query,
            "intent": intent,
            "elapsed_ms": res.elapsed_ms,
            "providers_used": res.used,
            "providers_failed": res.failed,
            "results": [_to_jsonable(d) for d in res.docs],
        }

    @mcp.tool()
    async def search_and_read(
        query: str,
        intent: str = "auto",
        k: int = 8,
        read_top_k: int = 3,
        max_passage_chars: int = 1500,
        domains: str = "",
        freshness: str = "all",
        locale: str = "",
    ) -> dict:
        """One-shot search + parallel read + query-focused BM25 passage extraction.

        Faster and far more token-efficient than calling `search` followed by
        multiple `read_url` calls: returns ranked search results with compact
        relevant passages already extracted for the top ``read_top_k`` pages.

        Args:
            query: What to search for.
            intent: auto | web | code | academic | news | shopping | forum | video.
            k: Total search results to return (1-30).
            read_top_k: Top results to fetch and extract passages from (0-8).
            max_passage_chars: Maximum passage characters per read result.
            domains: Comma-separated allowlist, e.g. "docs.python.org".
            freshness: all | day | week | month | year.
            locale: BCP-47 market/language tag, e.g. "de-DE".
        """
        eng = await _engine()
        doms = [d.strip() for d in domains.split(",") if d.strip()]
        res = await _guarded("search", eng.search_and_read(
            query.strip(),
            intent=intent.strip().lower(),
            k=k,
            read_top_k=read_top_k,
            max_passage_chars=max_passage_chars,
            domains=doms,
            freshness=freshness.strip().lower(),
            locale=locale.strip(),
        ))
        return {
            "query": query,
            "intent": intent,
            "elapsed_ms": res.elapsed_ms,
            "providers_used": res.used,
            "providers_failed": res.failed,
            "results": [_to_jsonable(d) for d in res.docs],
        }

    @mcp.tool()
    async def search_many(
        queries: list[str],
        intent: str = "web",
        k: int = 10,
        freshness: str = "all",
        locale: str = "",
    ) -> dict:
        """Run several searches in one call, concurrently -- much faster than
        calling `search` once per query.

        Args:
            queries: The searches to run (at most 10).
            intent: web | news | academic | code ... (applies to all).
            k: Results per query (1-50).
            freshness: all | day | week | month | year.
            locale: Language/market of the questions, e.g. de-DE.
        """
        eng = await _engine()
        texts = [q.strip() for q in queries if q and q.strip()][:10]
        results = await _guarded("search", eng.search_many(
            texts, intent=intent.strip().lower(), k=k,
            freshness=freshness.strip().lower(), locale=locale.strip(),
        ))
        out = []
        for text, res in zip(texts, results):
            if isinstance(res, Exception):
                out.append({"query": text, "error": f"{type(res).__name__}: {res}"[:300]})
                continue
            out.append({
                "query": text,
                "elapsed_ms": res.elapsed_ms,
                "providers_used": res.used,
                "providers_failed": res.failed,
                "results": [_to_jsonable(d) for d in res.docs],
            })
        return {"intent": intent, "searches": out}

    @mcp.tool()
    async def read_many(urls: list[str]) -> dict:
        """Read several pages in one call, concurrently -- much faster than
        calling `read_url` once per page.

        Args:
            urls: The pages to read (at most 10).
        """
        eng = await _engine()
        targets = [u.strip() for u in urls if u and u.strip()][:10]
        docs = await _guarded("read_url", eng.read_many(targets))
        out = []
        for url, d in zip(targets, docs):
            if isinstance(d, Exception):
                out.append({"url": url, "error": f"{type(d).__name__}: {d}"[:300]})
            else:
                out.append(_to_jsonable(d))
        return {"pages": out}

    @mcp.tool()
    async def search_items(query: str, k: int = 10, domains: str = "") -> dict:
        """Marketplace/product listings with prices, merged across retailers.

        Args:
            query: Product to find, e.g. "sony wh-1000xm5".
            k: Maximum listings to return.
            domains: Comma-separated site scope, e.g. "bestbuy.com".
        """
        eng = await _engine()
        doms = [d.strip() for d in domains.split(",") if d.strip()] or None
        items = await _guarded("search_items", eng.find_items(query.strip(), k=k, domains=doms))
        return {"query": query, "count": len(items),
                "items": [_to_jsonable(i) for i in items]}

    @mcp.tool()
    async def search_people(
        company: str = "", name: str = "", location: str = "",
        limit: int = 10, locale: str = "",
    ) -> dict:
        """Find public LinkedIn profiles by company, name, and location.

        Search results are candidates only: returned rows are confirmed against
        each focal profile's own public identity and current-role fields. A
        company filter excludes profiles without explicit employer evidence.
        The bounded result is not company headcount or a private connection graph.

        Args:
            company: Current employer to verify, e.g. "DeepLearning.AI".
            name: Optional person's name, e.g. "Andrew Ng".
            location: Optional city/region/country stated by the public profile.
            limit: Maximum verified profiles to return (1-20).
            locale: Search language/market, e.g. en-US or de-DE.
        """
        eng = await _engine()
        found = await _guarded("search_people", eng.find_people(
            company=company.strip(), name=name.strip(), location=location.strip(),
            limit=limit, locale=locale.strip(),
        ))
        return _to_jsonable(found)

    @mcp.tool()
    async def search_local(query: str, city: str = "", k: int = 20) -> dict:
        """Facebook Marketplace classifieds near a city (browser-backed).

        Args:
            query: What to look for, e.g. "kayak".
            city: Marketplace city slug, e.g. "nyc". Empty follows the exit IP.
            k: Maximum listings.
        """
        eng = await _engine()
        items = await _guarded("search_local", eng.find_local_items(query.strip(), city=city, k=k))
        return {"query": query, "city": city or "(exit-ip)", "count": len(items),
                "items": [_to_jsonable(i) for i in items]}

    @mcp.tool()
    async def youtube_transcript(url: str, lang: str = "en") -> dict:
        """Pull the caption transcript of one YouTube video.

        Uses the caption track YouTube already publishes -- no audio
        download, no transcription -- so it is fast and the transcript of
        record when it exists. Returns timed segments plus the full plain
        text. A video without captions, or a string that is not a video, is
        an error naming which; it is never an empty success.

        Args:
            url: watch/youtu.be/shorts URL or bare 11-char video id.
            lang: Preferred caption language, e.g. "en", "de".
        """
        eng = await _engine()
        t = await _guarded(
            "youtube_transcript",
            eng.transcript(url.strip(), lang=lang.strip().lower() or "en"),
        )
        return _to_jsonable(t)

    @mcp.tool()
    async def deep_search(
        url: str = "",
        site: str = "",
        query: dict | None = None,
        max_pages: int = 3,
        max_rows: int = 60,
        detail: int = 3,
        sort: str = "price",
        full: bool = False,
    ) -> dict:
        """Read one listing search to the bottom: all pages, verified filters,
        and the top rows checked on their own pages.

        Use it for "find me a stay / home / item under X" on a listing site,
        instead of one read_url of the first page. It reads the result list
        page by page (rows de-duplicated), checks against the page's own
        state which filters the site really applied (a URL filter the site
        ignored is reported under ``filters.not_applied``), opens the top
        rows' own pages to confirm price, availability, capacity and rating,
        and returns the rows ranked, one line each: ``rank. title | price |
        rating | facts | url``. An opened row has a line saying what its
        page confirmed, what differed and what it did not show.

        Give ``url`` (a search URL you already have), or ``site`` + ``query``
        for a site with a query builder: airbnb (stays), zillow (homes for
        sale). For any other site without a URL the answer is
        ``error: no_builder`` with what to do next (the form tools); a URL
        is never guessed.

        Args:
            url: A listing search URL. Its query parameters are the filters
                that get verified.
            site: airbnb | zillow, with ``query``, in place of ``url``.
            query: {"place": "Chattanooga, TN", "checkin": "2026-12-12",
                "checkout": "2026-12-19", "guests": 4, "max_price": 2000,
                "min_price": 0, "bedrooms": 2, "beds": 2, "baths": 1}. Any
                subset. With dates, max_price is the stay's total. Other
                keys go to the site as raw filters and are verified too.
            max_pages: Result pages to read (1-20).
            max_rows: Stop after this many rows (1-500).
            detail: How many top rows have their own page opened (0-10).
            sort: price | rating | relevance (the site's order).
            full: Return every row as an object with all fields instead of
                one line per row.
        """
        from .deepsearch import compact

        eng = await _engine()
        res = await _guarded("deep_search", eng.deep_search(
            url.strip(), site=site.strip(), query=query or None,
            max_pages=max_pages, max_rows=max_rows, detail=detail,
            sort=sort.strip().lower() or "price"))
        return _to_jsonable(res if full else compact(res))

    @mcp.tool()
    async def read_url(url: str, offset: int = 0, max_chars: int = 0,
                       focus: str = "", profile_depth: str = "summary",
                       profile_pages: int | None = None,
                       profile_entries: int | None = None) -> dict:
        """Fetch one URL through the blocking-resistant acquisition ladder.

        Escalates plain HTTP -> TLS impersonation -> stealth browser as the
        target demands, and returns the page as extracted markdown.

        Args:
            url: Absolute URL to read.
            offset: Character offset to start the text at (continue a long
                page from the ``next_offset`` a previous call returned).
            max_chars: Return at most this many characters of text (0 = all).
            focus: Return only the paragraphs matching these words, each
                prefixed with its ``[@offset]`` in the full text.
            profile_depth: LinkedIn summary or public_full. public_full follows
                same-person public detail/activity links present in the response.
            profile_pages: public_full total page cap including base (1-20).
            profile_entries: public_full merged entries per section (1-200).
        """
        eng = await _engine()
        options = {}
        if profile_depth.strip().lower() != "summary":
            options = {"profile_depth": profile_depth, "max_pages": profile_pages,
                       "max_entries": profile_entries}
        doc = await _guarded("read_url", eng.read(url.strip(), **options))
        out = _to_jsonable(doc)
        if offset or max_chars or focus.strip():
            from .paging import focus_passages, window

            full = out.get("text") or ""
            out["total_chars"] = len(full)
            passages, matched = ("", 0)
            if focus.strip():
                passages, matched = focus_passages(full, focus, max_chars or 12_000)
            if matched:
                out["text"] = passages
                out["focus_matches"] = matched
            else:
                chunk, _total, nxt = window(full, offset, max_chars)
                out["text"] = chunk
                out["offset"] = max(0, min(int(offset or 0), len(full)))
                out["next_offset"] = nxt
                if focus.strip():
                    out["focus_matches"] = 0
        return out

    @mcp.tool()
    async def research(question: str) -> dict:
        """Run the multi-step research swarm on a question (needs an LLM key).

        Decomposes the question, runs parallel research workers over the live
        web, and returns a cited answer with findings, items and sources.

        Args:
            question: The research question, min 3 chars.
        """
        q = question.strip()
        if len(q) < 3:
            raise RuntimeError("question must be at least 3 characters")
        eng = await _engine()
        result = await _guarded("research", eng.research(q))
        return _to_jsonable(result)

    @mcp.tool()
    async def stats() -> dict:
        """Ladder and provider health (per-domain learned tiers, block rates)."""
        await _check_gate("stats")
        eng = await _engine()
        return _to_jsonable(eng.stats())

    @mcp.tool()
    async def session_pool(warm: int = 0, mode: str = "") -> dict:
        """The warm session pool: pre-warmed browser identities for walled sites.

        Each session is a separate browser profile that visited ordinary
        sites, so it has its own visitor ids and history. A read that a
        vendor refuses (DataDome, PerimeterX, Akamai, Cloudflare) is retried
        on one automatically; this tool only reports and tops up the pool.

        Args:
            warm: Create and warm this many new sessions now (0 = report only).
                A quick warm takes about a minute per session.
            mode: quick | full (default: the configured mode).
        """
        await _check_gate("session_pool")
        eng = await _engine()
        out: dict = {}
        if warm > 0:
            out["warmed"] = await _guarded(
                "session_pool", eng.pool_warm(min(int(warm), 8), mode=mode.strip().lower()))
        out.update(eng.pool_status())
        return _to_jsonable(out)

    if get_settings().forms_enabled:
        _form_tools(mcp)

    # ── Site login ───────────────────────────────────────────────────────────
    @mcp.tool()
    async def site_login(site: str, by_hand: bool = False, force: bool = False,
                         status_only: bool = False) -> dict:
        """Sign in to a site so later reads of it are logged in, or report the state.

        Use when a read of a site came back as its login page. The sign-in
        details are the user's and stay on the server: this tool takes a site
        name only, never a password or a code. A scripted sign-in works only
        for a site the user listed; for any other site the result says so and
        points at the window. Returns ``{ok, site, method, logged_in,
        session_saved, age, reason, next}``; ``next`` says what to do when
        ``ok`` is false (a CAPTCHA, a second factor and a "confirm it is you"
        page all need a person).

        Args:
            site: The site's host name, such as "example.com".
            by_hand: Open a visible browser window on the server's screen and
                wait for a person to sign in there. Works for any site.
            force: Sign in again even when a session is already saved.
            status_only: Sign in to nothing; return the saved-session state.
        """
        eng = await _engine()
        if status_only:
            await _check_gate("site_login")
            return _to_jsonable(eng.login_status(site.strip()))
        return _to_jsonable(await _guarded(
            "site_login", eng.login(site.strip(), by_hand=by_hand, force=force)))

    # ── Recorded flows ───────────────────────────────────────────────────────
    if getattr(get_settings(), "flows_enabled", False):
        _flow_tools(mcp)

    @mcp.resource("searchio://health")
    async def health() -> str:
        """Service health as a small JSON object."""
        await _engine()
        return json.dumps({"ok": True, "service": "searchio-mcp",
                           "payment": _gate.scheme})

    return mcp


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="searchio MCP server")
    parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http"],
                        default="stdio", help="MCP wire transport (default stdio).")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for http transports.")
    parser.add_argument("--port", type=int, default=8080, help="Bind port for http transports.")
    parser.add_argument("--path", default="/mcp", help="Mount path for http transports.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)

    mcp = build_server()
    try:
        if args.transport == "stdio":
            mcp.run("stdio")
        else:
            # FastMCP serves http transports from its own settings; host/port/path
            # are set via the constructor kwargs in v1. Rebuild with them.
            mcp.settings.host = args.host
            mcp.settings.port = args.port
            mcp.settings.mount_path = args.path
            mcp.run(args.transport)
    finally:
        if _ENGINE is not None:
            asyncio.run(shutdown())


if __name__ == "__main__":
    main()
