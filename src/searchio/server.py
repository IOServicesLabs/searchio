"""HTTP API.

One Engine for the process lifetime, not one per request. That is the whole
design note: the domain profiles, circuit breakers, adaptive rate limits and
content cache are all things that get *better* the longer they live, and a
per-request engine throws away every bit of learning between calls -- including
the knowledge that a domain needs tier 2, which is what stops the server
hammering a site it already knows will refuse it.

``/research`` streams Server-Sent Events because a swarm run legitimately takes
tens of seconds and a silent connection for that long is indistinguishable from
a hang.
"""

from __future__ import annotations

import asyncio
import contextvars
import hmac
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Request, FastAPI, HTTPException, Query as QueryParam
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from . import _fastjson as _fjson
from .config import get_settings
from .engine import Engine
from .errors import Blocked, ConfigError, NotFound, SearchioError, TargetRefused, TranscriptError

_engine: Engine | None = None
_http_log = logging.getLogger("searchio.http")
_REQ_ID: contextvars.ContextVar[str] = contextvars.ContextVar("searchio_request_id", default="")
_PUBLIC_HEALTH_PATHS = frozenset({"/healthz", "/readyz"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    _engine = Engine(get_settings())
    # Background, not awaited: the server is up at once and the first
    # request finds the ladder warm (or warming).
    warm = asyncio.ensure_future(_engine.warmup()) if _engine.s.warmup_on_start else None
    # The warm session pool keeps itself full in the background for as long
    # as the server lives, whether or not the ladder warm-up is on.
    pool = asyncio.ensure_future(_engine.start_pool())
    try:
        yield
    finally:
        for task in (warm, pool, *_pool_jobs):
            if task is not None and not task.done():
                task.cancel()
        await _engine.close()
        _engine = None


app = FastAPI(
    title="searchio",
    version="0.7.0",
    description="LLM-assisted search over a blocking-resistant acquisition ladder.",
    lifespan=lifespan,
)


def _active_settings():
    s = getattr(_engine, "s", None)
    return s if s is not None else get_settings()


class _EnterpriseASGIMiddleware:
    """Pure ASGI middleware (zero BaseHTTPMiddleware body/disconnect buffering):
    propagates X-Request-Id, enforces optional server_api_key auth on non-health
    routes, and emits optional structured JSON request/latency logs."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers") or ()
        hdrs: dict[bytes, str] = {}
        for k, v in raw_headers:
            kl = k.lower()
            if kl in (b"x-request-id", b"authorization", b"x-api-key"):
                hdrs[kl] = v.decode("latin-1", errors="ignore").strip()

        req_id = hdrs.get(b"x-request-id", "")[:64] or secrets.token_hex(8)
        tok = _REQ_ID.set(req_id)
        t0 = time.monotonic()
        s = _active_settings()
        path = scope.get("path", "")
        method = scope.get("method", "GET")
        status_code = 500

        try:
            api_key = str(getattr(s, "server_api_key", "") or "").strip()
            if api_key and path not in _PUBLIC_HEALTH_PATHS:
                auth = hdrs.get(b"authorization", "")
                presented = auth[7:].strip() if auth.lower().startswith("bearer ") else hdrs.get(b"x-api-key", "")
                if not presented or not hmac.compare_digest(presented, api_key):
                    resp = JSONResponse(
                        status_code=401,
                        content={"detail": "unauthorized", "request_id": req_id},
                        headers={"WWW-Authenticate": "Bearer", "X-Request-Id": req_id},
                    )
                    status_code = 401
                    await resp(scope, receive, send)
                    return

            async def send_with_req_id(message):
                nonlocal status_code
                if message.get("type") == "http.response.start":
                    status_code = int(message.get("status", 200))
                    headers = list(message.get("headers") or ())
                    headers.append((b"x-request-id", req_id.encode("latin-1")))
                    dur_ms = (time.monotonic() - t0) * 1000.0
                    headers.append((b"server-timing", f"total;dur={dur_ms:.1f}".encode("latin-1")))
                    message = {**message, "headers": headers}
                await send(message)

            await self.app(scope, receive, send_with_req_id)
        finally:
            if getattr(s, "server_json_logs", False):
                elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
                _http_log.info(
                    _fjson.dumps(
                        {
                            "event": "http_request",
                            "request_id": req_id,
                            "method": method,
                            "path": path,
                            "status": status_code,
                            "elapsed_ms": elapsed_ms,
                        }
                    )
                )
            _REQ_ID.reset(tok)


app.add_middleware(_EnterpriseASGIMiddleware)


def _http_error(exc: Exception) -> HTTPException:
    """One stable mapping for every route (bug 75): a refusal is the
    caller's problem (4xx), a block is 451, anything else upstream is 502.
    An agent programs against these codes; a bare 500 tells it nothing."""
    if isinstance(exc, Blocked):
        return HTTPException(451, f"blocked by {exc.vendor or 'unknown'}: {exc.reason}")
    if isinstance(exc, NotFound):
        return HTTPException(404, str(exc))
    if isinstance(exc, TargetRefused):
        return HTTPException(400, f"target_refused: {exc}")
    if isinstance(exc, ConfigError):
        return HTTPException(400, str(exc))
    if isinstance(exc, TranscriptError):
        # A transcript failure has no tier to escalate to, so the kind IS
        # the status: the caller's string was not a video (400), the video
        # or its captions do not exist (404), YouTube refused us (451).
        status = {"invalid_target": 400, "unavailable": 404, "blocked": 451}.get(exc.kind, 502)
        return HTTPException(status, f"{exc.kind}: {exc}")
    if isinstance(exc, SearchioError):
        return HTTPException(502, f"{type(exc).__name__}: {exc}")
    if isinstance(exc, ValidationError):
        return HTTPException(422, str(exc).splitlines()[0][:300])
    return HTTPException(500, f"{type(exc).__name__}: {exc}"[:300])


def engine() -> Engine:
    if _engine is None:  # pragma: no cover - only before startup
        raise HTTPException(503, "engine not ready")
    return _engine


class ResearchRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)


@app.get("/healthz")
async def healthz() -> dict:
    """Liveness probe: fast check that the process and event loop are alive."""
    return {"ok": True, "service": "searchio"}


@app.get("/readyz")
async def readyz() -> dict:
    """Readiness probe: 200 when the Engine and Ladder are initialized and open."""
    if _engine is None or getattr(getattr(_engine, "ladder", None), "_closed", True):
        raise HTTPException(503, {"ok": False, "ready": False, "detail": "engine not ready"})
    wp = getattr(_engine.ladder, "warmpool", None)
    return {
        "ok": True,
        "ready": True,
        "service": "searchio",
        "state_backend": str(getattr(_engine.s, "state_backend", "sqlite")),
        "warm_pool_enabled": bool(wp is not None and getattr(wp, "enabled", False)),
    }


@app.get("/search")
async def search(
    q: str = QueryParam(..., min_length=1, max_length=2000, description="Query text."),
    intent: str = QueryParam("web", max_length=32),
    k: int = QueryParam(10, ge=1, le=50),
    domains: str = QueryParam("", max_length=2000, description="Comma-separated allowlist."),
    freshness: str = QueryParam("all", max_length=8,
                                description="all | day | week | month | year: how recent the results must be."),
    locale: str = QueryParam("", max_length=35,
                             description="Language/market of the question, e.g. de-DE; providers search that web."),
    fresh: bool = QueryParam(False, description="Bypass the cache."),
) -> dict:
    # The knobs the engine and the agent tool already had, reachable over
    # HTTP too (bug 144); an unknown value is the caller's fault, not a
    # silent default. Blank text and capitalized intents are what agents
    # send: fold, then refuse only what is really empty.
    q = q.strip()
    if not q:
        raise HTTPException(422, "q is blank")
    intent = intent.strip().lower()
    freshness = freshness.strip().lower()
    if freshness not in ("all", "day", "week", "month", "year"):
        raise HTTPException(422, f"freshness must be all|day|week|month|year, got {freshness!r}")
    eng = engine()
    try:
        res = await eng.search(
            q, intent=intent, k=k,
            domains=[d.strip() for d in domains.split(",") if d.strip()],
            freshness=freshness, locale=locale, fresh=fresh,
        )
    except (SearchioError, ValidationError) as exc:
        raise _http_error(exc) from exc
    skipped = dict(getattr(res, "skipped", None) or {})
    if not res.docs and not res.used and (res.failed or skipped):
        # Nobody answered: not an honest empty (bug 75). 503 says "retry
        # later" and names what failed, which is what an agent needs. A
        # fan-out where everyone sat circuit-open is the same story (bug
        # 164): it used to be 200 + [] with failed={} -- an empty web.
        raise HTTPException(503, {"error": ("all providers failed" if res.failed
                                            else "all providers cooling down"),
                                  "providers_failed": dict(res.failed),
                                  "providers_skipped": skipped})
    return {
        "query": q,
        "intent": intent,
        "elapsed_ms": res.elapsed_ms,
        "providers_used": res.used,
        "providers_failed": res.failed,
        "providers_skipped": skipped,
        "results": [d.model_dump(exclude={"text"}) for d in res.docs],
    }


@app.get("/search_read")
async def search_read(
    q: str = QueryParam(..., min_length=1, max_length=2000, description="Query text."),
    intent: str = QueryParam("auto", max_length=32),
    k: int = QueryParam(8, ge=1, le=30),
    read_top_k: int = QueryParam(3, ge=0, le=8),
    max_passage_chars: int = QueryParam(1500, ge=200, le=12000),
    domains: str = QueryParam("", max_length=2000),
    freshness: str = QueryParam("all", max_length=8),
    locale: str = QueryParam("", max_length=35),
    fresh: bool = QueryParam(False),
) -> dict:
    """One-shot search + top-K parallel read + BM25 query-focused passage extraction."""
    q = q.strip()
    if not q:
        raise HTTPException(422, "q is blank")
    intent = intent.strip().lower()
    freshness = freshness.strip().lower()
    if freshness not in ("all", "day", "week", "month", "year"):
        raise HTTPException(422, f"freshness must be all|day|week|month|year, got {freshness!r}")
    eng = engine()
    try:
        res = await eng.search_and_read(
            q,
            intent=intent,
            k=k,
            read_top_k=read_top_k,
            max_passage_chars=max_passage_chars,
            domains=[d.strip() for d in domains.split(",") if d.strip()],
            freshness=freshness,
            locale=locale,
            fresh=fresh,
        )
    except (SearchioError, ValidationError) as exc:
        raise _http_error(exc) from exc
    skipped = dict(getattr(res, "skipped", None) or {})
    if not res.docs and not res.used and (res.failed or skipped):
        raise HTTPException(503, {"error": ("all providers failed" if res.failed
                                            else "all providers cooling down"),
                                  "providers_failed": dict(res.failed),
                                  "providers_skipped": skipped})
    return {
        "query": q,
        "intent": intent,
        "elapsed_ms": res.elapsed_ms,
        "providers_used": res.used,
        "providers_failed": res.failed,
        "providers_skipped": skipped,
        "results": [d.model_dump() for d in res.docs],
    }


class _BatchSearchRequest(BaseModel):
    queries: list[str] = Field(..., min_length=1, max_length=20)
    intent: str = Field("web", max_length=32)
    k: int = Field(10, ge=1, le=30)
    freshness: str = Field("all", max_length=8)
    locale: str = Field("", max_length=35)


class _BatchReadRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=20)


@app.post("/search_many")
async def search_many_route(req: _BatchSearchRequest) -> dict:
    """Run multiple web searches concurrently in a single HTTP round trip."""
    eng = engine()
    results = await eng.search_many(
        req.queries, intent=req.intent, k=req.k, freshness=req.freshness, locale=req.locale
    )
    out = []
    for q_text, r in zip(req.queries, results):
        if isinstance(r, BaseException):
            out.append({"query": q_text, "error": str(r)[:300], "results": []})
        else:
            out.append({
                "query": q_text,
                "elapsed_ms": r.elapsed_ms,
                "providers_used": r.used,
                "results": [d.model_dump(exclude={"text"}) for d in r.docs],
            })
    return {"count": len(out), "batches": out}


@app.post("/read_many")
async def read_many_route(req: _BatchReadRequest) -> dict:
    """Fetch and extract multiple URLs concurrently in a single HTTP round trip."""
    eng = engine()
    docs = await eng.read_many(req.urls)
    out = []
    for u, d in zip(req.urls, docs):
        if isinstance(d, BaseException):
            out.append({"url": u, "error": str(d)[:300]})
        else:
            out.append(d.model_dump())
    return {"count": len(out), "documents": out}


def _refuse_if_cooling(eng, intent: str) -> None:
    """503 when an empty item result is a provider cooldown, not an absence.

    find_items returns [] both for an honest empty and for every provider
    that serves the intent sitting circuit-open (find_items raises only on a
    total refusal, bug 130). /search already answers 503 + providers_skipped
    on a cooldown (bug 164); /items and /marketplace used to return 200 + []
    and hide it -- the HTTP twin of bug 182. A genuine empty (nobody cooling,
    or healthy shopping discovery engines still available) stays 200.
    """
    fn = getattr(eng.router, "_cooling", None)
    if fn is None:
        return
    cooling = fn(intent)
    if not cooling:
        return
    # On a real bound Router._cooling, one cooling generalist (e.g. duckduckgo)
    # should not 503 /items while sibling discovery engines (yahoo, bing) and
    # marketplace itself are healthy and answered.
    if hasattr(fn, "__self__") and intent == "shopping":
        reg = getattr(eng.router, "registry", None)
        s = getattr(eng, "s", None)
        if reg is not None and s is not None and "marketplace" not in cooling:
            discovery = [
                p for p in reg.all()
                if p.name != "marketplace" and p.configured(s) and p.supports("shopping")
            ]
            if any(p.name not in cooling for p in discovery):
                return
    raise HTTPException(503, {"error": "all providers cooling down",
                              "providers_cooling": cooling})


@app.get("/items")
async def items(
    q: str = QueryParam(..., min_length=1, max_length=2000),
    k: int = QueryParam(10, ge=1, le=50),
    domains: str = QueryParam("", max_length=2000),
    browser: bool = QueryParam(False, description="Allow the stealth browser tier."),
    locale: str = QueryParam("", max_length=35, description="Market locale, e.g. en-GB or de-DE."),
) -> dict:
    eng = engine()
    try:
        found = await eng.find_items(
            q, k=k, use_browser=browser, locale=locale,
            domains=[d.strip() for d in domains.split(",") if d.strip()] or None,
        )
    except (SearchioError, ValidationError) as exc:
        raise _http_error(exc) from exc
    if not found:
        _refuse_if_cooling(eng, "shopping")  # bug 183
    return {"query": q, "count": len(found), "items": [i.model_dump() for i in found]}


@app.get("/people")
async def people(
    company: str = QueryParam("", max_length=200, description="Current employer to verify."),
    name: str = QueryParam("", max_length=200, description="Optional person's full or partial name."),
    location: str = QueryParam("", max_length=200, description="Optional public-profile location filter."),
    limit: int = QueryParam(10, ge=1, le=20),
    locale: str = QueryParam("", max_length=35),
    fresh: bool = QueryParam(False, description="Bypass provider and page caches."),
    request: Request = None,
) -> dict:
    """Discover public profiles; employment comes from each profile, not its SERP snippet."""
    eng = engine()
    try:
        found = await _run_cancellable(request, eng.find_people(
            company=company.strip(), name=name.strip(), location=location.strip(),
            limit=limit, locale=locale.strip(), fresh=fresh,
        ))
    except (SearchioError, ValidationError) as exc:
        raise _http_error(exc) from exc
    if not found.people and not found.providers_used \
            and (found.providers_failed or found.providers_skipped):
        raise HTTPException(503, {
            "error": "all providers failed" if found.providers_failed else "all providers cooling down",
            "providers_failed": found.providers_failed,
            "providers_skipped": found.providers_skipped,
        })
    if not found.people and found.candidates_read \
            and len(found.failures) == found.candidates_read:
        raise HTTPException(502, {"error": "all candidate profile reads failed",
                                  "failures": found.failures})
    return found.model_dump()


@app.get("/marketplace")
async def marketplace(
    q: str = QueryParam(..., min_length=1, max_length=2000),
    k: int = QueryParam(20, ge=1, le=50),
    city: str = QueryParam("", max_length=100,
                           description="Marketplace city slug, e.g. nyc. "
                                       "Without one, results follow the exit IP."),
    request: Request = None,
) -> dict:
    """Facebook Marketplace classifieds. Browser-backed: expect ~15-30s."""
    eng = engine()
    try:
        found = await _run_cancellable(request, eng.find_local_items(q, city=city, k=k))
    except (SearchioError, ValidationError) as exc:
        raise _http_error(exc) from exc
    if not found:
        _refuse_if_cooling(eng, "local")  # bug 183
    return {
        "query": q,
        "city": city or "(exit-ip)",
        "count": len(found),
        "items": [i.model_dump() for i in found],
    }


async def _until_disconnect(request: Request, task: asyncio.Task) -> None:
    """Cancel ``task`` when the client hangs up (bug 142).

    Starlette does not cancel a handler on disconnect; the message sits on
    the receive channel until someone reads it. The streaming endpoint
    learned this through its generator teardown; the plain handler ran a
    swarm to completion for a caller that was long gone.
    """
    while not task.done():
        if await request.is_disconnected():
            task.cancel()
            return
        await asyncio.sleep(0.25)


async def _run_cancellable(request: Request | None, coro):
    """Run ``coro`` and cancel it promptly if the HTTP client disconnects."""
    task = asyncio.ensure_future(coro)
    watcher = asyncio.ensure_future(_until_disconnect(request, task)) if request is not None else None
    try:
        return await task
    except asyncio.CancelledError:
        raise HTTPException(status_code=499, detail="client disconnected") from None
    finally:
        if watcher is not None:
            watcher.cancel()


@app.get("/read")
async def read(url: str = QueryParam(..., max_length=4096,
                                     description="Absolute URL to fetch."),
               session: str = QueryParam("", max_length=64, pattern=r"^[A-Za-z0-9_.:@-]*$",
                                         description="Tenant/session id: cookies banked by "
                                                     "reads with this id never ride on another's."),
               profile_depth: str = QueryParam("summary", max_length=16,
                                               description="LinkedIn depth: summary | public_full."),
               profile_pages: int = QueryParam(None, ge=1, le=20,
                                               description="public_full total page cap, including base."),
               profile_entries: int = QueryParam(None, ge=1, le=200,
                                                 description="public_full merged entries per section."),
               request: Request = None) -> dict:
    eng = engine()
    depth = profile_depth.strip().lower()
    if depth != "summary":
        if session:
            raise HTTPException(400, "public_full is an anonymous public-page read; omit session")
        return await _read_doc(eng, url, request, profile_depth=depth,
                               max_pages=profile_pages, max_entries=profile_entries)
    if getattr(getattr(eng, "s", None), "read_via_engine", False) and not session:
        return await _read_doc(eng, url, request)
    task = asyncio.ensure_future(eng.ladder.fetch(url, session=session))
    watcher = asyncio.ensure_future(_until_disconnect(request, task)) if request is not None else None
    try:
        res = await task
    except asyncio.CancelledError:
        # A walled page can hold a browser rescue for a minute; nobody is
        # waiting for it any more (bug 142).
        raise HTTPException(status_code=499, detail="client disconnected") from None
    except SearchioError as exc:
        # 451 for a block (refused by an intermediary, not the origin's
        # logic), 400 for a target the policy refuses, 502 otherwise.
        raise _http_error(exc) from exc

    finally:
        if watcher is not None:
            watcher.cancel()

    from .extract import doc_from_fetch

    # Keep tenant-specific transport, but use the same structured readers as
    # Engine.read. A session must not turn X posts back into visible chrome.
    final = res.final_url or url
    cut = int(getattr(getattr(eng, "s", None), "read_offloop_bytes", 32768) or 0)
    if cut > 0 and len(res.body) >= cut:
        doc = await asyncio.to_thread(doc_from_fetch, final, res.body)
    else:
        doc = doc_from_fetch(final, res.body)
    title, text = doc.title, doc.text

    return {
        "url": res.final_url or url,
        "status": res.status,
        "tier": res.tier,
        "via": res.via,
        "elapsed_ms": res.elapsed_ms,
        "escalations": res.escalations,
        "title": title,
        "text": text,
    }


#: read_via_engine: the tier a Doc's ``fetched_via`` names (lean/markdown
#: variants keep their base tier: "http+md" is tier 0).
_VIA_TIER = {"http": 0, "impersonate": 1, "browser": 2}


async def _read_doc(
    eng, url: str, request: Request | None, *, profile_depth: str = "summary",
    max_pages: int | None = None, max_entries: int | None = None,
) -> dict:
    """/read through Engine.read (the MCP tool's path): lean reads,
    markdown negotiation, the redirect memo, the PDF budget. Same keys."""
    import time as _time

    t0 = _time.monotonic()
    options = {}
    if profile_depth != "summary":
        options = {"profile_depth": profile_depth, "max_pages": max_pages, "max_entries": max_entries}
    task = asyncio.ensure_future(eng.read(url, **options))
    watcher = asyncio.ensure_future(_until_disconnect(request, task)) if request is not None else None
    try:
        doc = await task
    except asyncio.CancelledError:
        raise HTTPException(status_code=499, detail="client disconnected") from None
    except SearchioError as exc:
        raise _http_error(exc) from exc
    finally:
        if watcher is not None:
            watcher.cancel()
    via = doc.fetched_via or ""
    out = {
        "url": doc.url or url,
        "status": 200,
        "tier": _VIA_TIER.get(via.split("+", 1)[0].split(":", 1)[0], 0),
        "via": via,
        "elapsed_ms": int((_time.monotonic() - t0) * 1000),
        "escalations": [],
        "title": doc.title,
        "text": doc.text,
    }
    if "profile_depth" in doc.meta:
        # Deep-read provenance is part of the answer: a partial detail crawl
        # must not look like a complete profile merely because the base worked.
        out["meta"] = doc.meta
    return out


@app.get("/transcript")
async def transcript(
    url: str = QueryParam(..., min_length=1, max_length=2000,
                          description="YouTube watch/youtu.be/shorts URL or bare video id."),
    lang: str = QueryParam("en", max_length=35, description="Preferred caption language, e.g. en, de."),
) -> dict:
    # Same contract as /search and /read: fold the blank, then let the
    # typed TranscriptError pick the status (400/404/451/502).
    target = url.strip()
    if not target:
        raise HTTPException(422, "url is blank")
    eng = engine()
    try:
        t = await eng.transcript(target, lang=lang.strip().lower() or "en")
    except (SearchioError, ValidationError) as exc:
        raise _http_error(exc) from exc
    return t.model_dump()


class DeepSearchRequest(BaseModel):
    #: A listing search URL, or ``site`` + ``query`` for a site with a builder.
    url: str = Field("", max_length=8192)
    site: str = Field("", max_length=200)
    query: dict[str, Any] | None = None
    max_pages: int = Field(3, ge=1, le=20)
    max_rows: int = Field(60, ge=1, le=500)
    detail: int = Field(3, ge=0, le=10)
    sort: str = Field("price", pattern=r"^(price|rating|relevance)$")
    render: bool | None = None
    #: Rows as one text line each (what a model reads) instead of objects.
    compact: bool = False


@app.post("/deep")
async def deep(req: DeepSearchRequest, request: Request = None) -> dict:
    """Deep search: page a listing search, verify its filters against the
    page's own state, open the top rows' pages, return the rows ranked.

    A site with no query builder (and no ``url``) answers 200 with
    ``ok: false, error: no_builder`` and what to do instead: that is an
    answer the caller acts on, not a failure of the request."""
    if not req.url.strip() and not req.site.strip():
        raise HTTPException(422, "give a url, or a site and a query")
    eng = engine()
    try:
        res = await _run_cancellable(
            request,
            eng.deep_search(
                req.url.strip(), site=req.site.strip(), query=req.query,
                max_pages=req.max_pages, max_rows=req.max_rows, detail=req.detail,
                sort=req.sort, render=req.render),
        )
    except (SearchioError, ValidationError) as exc:
        raise _http_error(exc) from exc
    if req.compact:
        from .deepsearch import compact

        return compact(res)
    return res


@app.get("/deep/url")
async def deep_url(request: Request, site: str = QueryParam(..., min_length=1, max_length=200)) -> dict:
    """The search URL a builder makes from the other query parameters
    (place, checkin, checkout, guests, max_price, ...); nothing is fetched."""
    query = {k: v for k, v in request.query_params.items() if k != "site"}
    try:
        return engine().search_url(site.strip(), query)
    except (SearchioError, ValidationError) as exc:
        raise _http_error(exc) from exc


@app.post("/research")
async def research(req: ResearchRequest, request: Request) -> dict:
    eng = engine()
    task = asyncio.ensure_future(eng.research(req.question))
    watcher = asyncio.ensure_future(_until_disconnect(request, task))
    try:
        result = await task
    except asyncio.CancelledError:
        # The caller left; there is nobody to answer. A 499-style close is
        # the honest outcome, and uvicorn discards the response anyway.
        raise HTTPException(status_code=499, detail="client disconnected") from None
    except SearchioError as exc:
        raise _http_error(exc) from exc
    finally:
        watcher.cancel()
    return result.model_dump()


#: Seconds of silence before the SSE stream writes a comment line (bug 145):
#: a planning or worker phase can be quiet for a minute or more, and an
#: idle-timeout proxy closes a stream with nothing on the wire.
SSE_KEEPALIVE_S = 15.0


#: Bound SSE progress queue so a stalled consumer cannot OOM the server.
SSE_QUEUE_MAX = 256


@app.post("/research/stream")
async def research_stream(req: ResearchRequest) -> StreamingResponse:
    """Run the swarm, streaming progress as Server-Sent Events."""
    eng = engine()
    queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue(maxsize=SSE_QUEUE_MAX)

    async def progress(event: str, data: dict) -> None:
        # Drop oldest non-terminal progress event if consumer falls behind
        # rather than growing memory unboundedly or blocking the swarm.
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait((event, data))
        except asyncio.QueueFull:
            pass

    async def _put_terminal(item: tuple[str, Any] | None) -> None:
        while queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        await queue.put(item)

    async def drive() -> None:
        try:
            result = await eng.research(req.question, progress=progress)
            await _put_terminal(("result", json.loads(result.model_dump_json())))
        except Exception as exc:
            await _put_terminal(("error", {"error": f"{type(exc).__name__}: {exc}"}))
        finally:
            await _put_terminal(None)

    async def stream():
        task = asyncio.create_task(drive())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), SSE_KEEPALIVE_S)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                event, data = item
                yield f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"
        finally:
            # A client that disconnects mid-run must not leave a swarm burning
            # tokens with nobody listening.
            if not task.done():
                task.cancel()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/providers")
async def providers() -> dict:
    return {"providers": engine().router.health_report()}


@app.get("/stats")
async def stats() -> dict:
    eng = engine()
    return {
        **eng.stats(),
        "domains": [
            {
                "domain": p.domain,
                "min_tier": p.min_tier,
                "successes": p.successes,
                "blocks": p.blocks,
                "vendor": p.last_block_vendor,
                "block_rate": round(p.block_rate, 3),
            }
            for p in eng.ladder.profiles.all()[:50]
        ],
    }


# ── warm session pool ────────────────────────────────────────────────────────

#: Warm runs started by POST /pool/warm, held so they are not collected.
_pool_jobs: set[asyncio.Task] = set()


@app.get("/pool")
async def pool() -> dict:
    """The warm session pool: counts and per-session age, use, reputation."""
    return engine().pool_status()


@app.post("/pool/warm")
async def pool_warm(
    count: int = QueryParam(1, ge=1, le=8, description="New sessions to create and warm."),
    mode: str = QueryParam("", max_length=8, pattern=r"^(quick|full)?$"),
    wait: bool = QueryParam(False, description="Hold the request until the warm ends."),
    request: Request = None,
) -> dict:
    """Create and warm sessions now. A warm is a minute or more of real
    browsing per session, so the default answers at once and warms in the
    background; ``GET /pool`` shows the sessions arrive."""
    eng = engine()
    if eng.ladder.warmpool is None:
        raise HTTPException(409, "the warm pool is off: set SEARCHIO_WARM_POOL_SIZE above 0")
    if wait:
        try:
            reports = await _run_cancellable(request, eng.pool_warm(count, mode=mode))
        except SearchioError as exc:
            raise _http_error(exc) from exc
        return {"warmed": reports, **eng.pool_status()}
    job = asyncio.ensure_future(eng.pool_warm(count, mode=mode))
    _pool_jobs.add(job)
    job.add_done_callback(_pool_job_done)
    return {"scheduled": count, **eng.pool_status()}


def _pool_job_done(job: asyncio.Task) -> None:
    _pool_jobs.discard(job)
    if not job.cancelled():
        job.exception()  # a failed warm is in the pool's last_error; never "unretrieved"


# ── forms ────────────────────────────────────────────────────────────────────

class FormInspectRequest(BaseModel):
    url: str = Field("", max_length=4096)
    tab: str = Field("", max_length=64)
    form: str = Field("", max_length=200)
    warm: bool = False


class FormFillRequest(BaseModel):
    #: field -> value, or a list of {"field": ..., "value": ...} pairs.
    fields: dict[str, Any] | list[dict[str, Any]]
    url: str = Field("", max_length=4096)
    tab: str = Field("", max_length=64)
    form: str = Field("", max_length=200)
    submit: bool = False
    submit_ref: str = Field("", max_length=64)
    mode: str = Field("", pattern=r"^(fast|human)?$")
    warm: bool = False
    wait_ms: int = Field(5000, ge=0, le=60_000)
    expect: dict[str, Any] | None = None


class FormBatchRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=4096)
    records: list[dict[str, Any] | list[dict[str, Any]]] = Field(..., min_length=1, max_length=50)
    form: str = Field("", max_length=200)
    submit: bool = True
    mode: str = Field("", pattern=r"^(fast|human)?$")
    warm: bool = False
    wait_ms: int = Field(5000, ge=0, le=60_000)
    expect: dict[str, Any] | None = None
    stop_on_error: bool = True


class FormCloseRequest(BaseModel):
    tab: str = Field(..., min_length=1, max_length=64)


def _forms_engine() -> Engine:
    """The engine, for a form route. Form routes exist only when the operator
    turned them on: a server that submits forms for any caller is an abuse
    path, so the default answers 403 and names the switch."""
    eng = engine()
    if not getattr(eng.s, "forms_enabled", False):
        raise HTTPException(403, "form routes are off: set SEARCHIO_FORMS_ENABLED=1")
    return eng


async def _form_call(coro) -> dict:
    try:
        return await coro
    except SearchioError as exc:
        raise _http_error(exc) from exc


@app.post("/form/inspect")
async def form_inspect(req: FormInspectRequest) -> dict:
    """List the forms on a page and every field in them."""
    eng = _forms_engine()
    return await _form_call(eng.form_inspect(
        req.url.strip(), tab=req.tab.strip(), warm=req.warm, form=req.form.strip() or None))


@app.post("/form/fill")
async def form_fill(req: FormFillRequest) -> dict:
    """Fill a form in one call; submit it when ``submit`` is true."""
    eng = _forms_engine()
    return await _form_call(eng.form_fill(
        req.fields, url=req.url.strip(), tab=req.tab.strip(), form=req.form.strip() or None,
        submit=req.submit, submit_ref=req.submit_ref.strip(), mode=req.mode, warm=req.warm,
        wait_ms=req.wait_ms, expect=req.expect))


@app.post("/form/batch")
async def form_batch(req: FormBatchRequest, request: Request = None) -> dict:
    """Data entry: the same form once per record."""
    eng = _forms_engine()
    return await _form_call(_run_cancellable(
        request,
        eng.form_fill_many(
            req.url.strip(), req.records, form=req.form.strip() or None, submit=req.submit,
            mode=req.mode, warm=req.warm, wait_ms=req.wait_ms, expect=req.expect,
            stop_on_error=req.stop_on_error),
    ))


@app.post("/form/close")
async def form_close(req: FormCloseRequest) -> dict:
    """Close a form tab."""
    eng = _forms_engine()
    return await _form_call(eng.form_close(req.tab.strip()))


# ── Site login ───────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    #: A site name only. No route takes or returns a password.
    site: str = Field(..., min_length=1, max_length=300)
    by_hand: bool = False
    force: bool = False


@app.post("/login")
async def login(req: LoginRequest) -> dict:
    """Sign in to a listed site (or open the by-hand window) and save the session."""
    try:
        return await engine().login(req.site.strip(), by_hand=req.by_hand, force=req.force)
    except SearchioError as exc:
        raise _http_error(exc) from exc


@app.get("/login/status")
async def login_status(site: str = QueryParam("", max_length=300)) -> dict:
    """The listed sites and the saved sessions: method, age, locked."""
    return engine().login_status(site.strip())


# ── Recorded flows ───────────────────────────────────────────────────────────

class FlowRunRequest(BaseModel):
    #: parameter -> value. A secret parameter that is left out is read from
    #: SEARCHIO_FLOW_SECRET_<NAME> on the server.
    values: dict[str, Any] = Field(default_factory=dict)
    warm: bool = False
    extract: bool = True
    keep_tab: bool = False


def _flows_engine() -> Engine:
    """The engine, for a flow route. A replay types into a site and submits
    its forms for the caller, so the routes are off until the operator turns
    them on, like the form routes."""
    eng = engine()
    if not getattr(eng.s, "flows_enabled", False):
        raise HTTPException(403, "flow routes are off: set SEARCHIO_FLOWS_ENABLED=1")
    return eng


@app.get("/flows")
async def flows_list() -> dict:
    """The recorded flows: name, start URL, step count, parameters."""
    return _flows_engine().flow_list()


@app.get("/flows/{name}")
async def flows_show(name: str) -> dict:
    """One flow: its parameters and its numbered steps."""
    res = _flows_engine().flow_show(name)
    if not res.get("ok"):
        raise HTTPException(404, str(res.get("error") or "no such flow"))
    return res


@app.post("/flows/{name}/run")
async def flows_run(name: str, req: FlowRunRequest | None = None, request: Request = None) -> dict:
    """Replay a flow with the given values. A run that stops is a 200 with
    ``ok: false``, the failing step and what the page showed."""
    eng = _flows_engine()
    req = req or FlowRunRequest()
    try:
        res = await _run_cancellable(
            request,
            eng.flow_run(name, req.values, warm=req.warm, extract=req.extract,
                         keep_tab=req.keep_tab),
        )
    except SearchioError as exc:
        raise _http_error(exc) from exc
    if res.get("reason") == "not_found":
        raise HTTPException(404, str(res.get("error") or "no such flow"))
    return res
