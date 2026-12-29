"""Providers backed by public JSON APIs.

These are the quiet workhorses. An official API is better than scraping on
every axis that matters here: it is faster, it returns structured fields
instead of guessed ones, it will not change shape next Tuesday because someone
shipped a redesign, and -- the point of this whole package -- it cannot be
blocked by an anti-bot system, because there is no bot detection in front of a
documented endpoint you are using as intended.

So the router prefers them wherever they can answer. The scraped engines in
:mod:`searchio.providers.engines` exist for the queries these cannot serve, not
the other way round.

Every adapter here is keyless. GitHub optionally takes a token, which only
raises its rate limit.
"""

from __future__ import annotations

import datetime as _dt
import html
import json
import re
import time
import urllib.parse
from typing import Any

from .. import _fastjson as _fjson
from ..errors import ProviderError, RateLimited
from ..models import Capability, Doc, Query
from .base import Provider, ProviderContext


async def _json(ctx: ProviderContext, url: str, *, max_tier: int = 1) -> Any:
    """Fetch and parse JSON through the ladder, so pacing and caching apply."""
    res = await ctx.ladder.fetch(url, max_tier=max_tier)
    try:
        return _fjson.loads(res.body)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ProviderError("json", f"{url}: {exc}") from exc


def _envelope_error(name: str, data: Any, results_key: str, *msg_keys: str) -> None:
    """Refuse an API's OWN error envelope instead of parsing it into [].

    ``_json`` only refuses a body that is not JSON. A 200 carrying valid error
    JSON (StackExchange's throttle_violation, an OpenAlex/Wikipedia error
    object, an Algolia message) used to flow into the parser and come out as
    "no results" -- so a throttled provider never reached the router as a
    failure: health recorded a success, the breaker never tripped, and the
    span suite's attrition bookkeeping read a refusal as "answered, 0 docs"
    (bug 53). A body WITH the results key is a real answer even when empty; a
    body WITHOUT it is a refusal, named by the API's own message when it has
    one. GitHub already did this; every provider now does.
    """
    if not isinstance(data, dict):
        raise ProviderError(name, f"unexpected payload: {type(data).__name__}")
    # A results key that is PRESENT is a real answer -- but only if its value
    # is not null (bug 174): {"items": null} passed the key check and then
    # GitHub's data["items"] did enumerate(None) -> TypeError. A null results
    # value is a refusal, named by the API's message when it has one.
    if results_key in data and data[results_key] is not None:
        return
    for k in msg_keys:
        v = data.get(k)
        if v:
            if isinstance(v, dict):  # Wikipedia: {"error": {"code", "info"}}
                v = v.get("info") or v.get("message") or v.get("code") or v
            raise ProviderError(name, str(v)[:150])
    raise ProviderError(name, f"no '{results_key}' in response")


def _epoch_to_iso(epoch) -> str | None:
    """A Unix epoch (seconds) as a strict ISO date, or None when it is not a
    usable number. ``published`` must be ISO-or-absent, never a raw epoch."""
    try:
        return _dt.datetime.fromtimestamp(
            float(epoch), tz=_dt.timezone.utc).date().isoformat()
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def _iso_from_parts(parts) -> str:
    """A strict ISO date from a partial ``[year, month?, day?]`` sequence.

    ``published`` is a machine field: the router's stale post-filter parses it
    with ``date.fromisoformat``, which on Python 3.10 is strict -- padded
    YYYY-MM-DD only. A bare year ("2021") or Crossref's unpadded join
    ("2026-9-5") fails the parse and escapes every freshness bound as
    "unprovable" -- the same hole as bug 19's relative YouTube text.

    Partial precision is completed with the LAST day consistent with it
    (year Y -> Y-12-31), which keeps the post-filter's provably-stale-only
    semantics: a doc is dropped only when even its most generous reading is
    too old.
    """
    if not parts:
        return ""
    try:
        y = int(parts[0])
        if len(parts) > 1 and parts[1] is not None:
            m = int(parts[1])
            if not 1 <= m <= 12:
                return ""
        else:
            m = 12
        if len(parts) > 2 and parts[2] is not None:
            d = int(parts[2])
        else:
            # Day 0 of the next month is the last day of this one.
            d = (_dt.date(y + (m == 12), m % 12 + 1, 1) - _dt.timedelta(days=1)).day
        return _dt.date(y, m, d).isoformat()
    except (TypeError, ValueError):
        return ""


def _q(text: str) -> str:
    return urllib.parse.quote_plus(text)


def _knob(ctx: ProviderContext, name: str) -> bool:
    """A batch-5 Settings flag; False for a test ctx without settings."""
    return bool(getattr(getattr(ctx, "settings", None), name, False))


#: lean_api_fields: exactly the fields each parser below reads, so the API
#: serializes and ships nothing else (an OpenAlex work carries ~14 KB of
#: authorships, concepts and referenced-works lists the parser never opens).
_OPENALEX_SELECT = ("id,doi,title,display_name,publication_date,publication_year,"
                    "primary_location,abstract_inverted_index,cited_by_count,open_access")
_CROSSREF_SELECT = "URL,title,abstract,issued,DOI,is-referenced-by-count,publisher"
_HN_FIELDS = ("&attributesToRetrieve=title,url,story_title,story_text,comment_text,"
              "created_at,points,num_comments&attributesToHighlight=&attributesToSnippet=")


_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _plain(text: str) -> str:
    """Tags out, entities decoded, whitespace folded."""
    if not text:
        return ""
    if "<" in text:
        text = _TAG_RE.sub(" ", text)
    if "&" in text:
        text = html.unescape(text)
    return _WS_RE.sub(" ", text).strip()


class Wikipedia(Provider):
    """Wikipedia full-text search (locale-aware, with en.wikipedia.org fallback).

    Cheap, instant, and unusually good at the thing search engines are worst
    at: giving a model a correct, neutral definition of an entity before it
    starts reasoning about it.
    """

    name = "wikipedia"
    caps = frozenset({Capability.REFERENCE, Capability.WEB})
    primary_domain = "en.wikipedia.org"
    fixed_domains = ("wikipedia.org",)

    @staticmethod
    def _lang(q: Query) -> str:
        raw = (getattr(q, "locale", "") or "en").split("-", 1)[0].strip().lower()
        return raw if (2 <= len(raw) <= 3 and raw.isalpha()) else "en"

    async def _query_lang(self, lang: str, q: Query, ctx: ProviderContext) -> list[Doc]:
        url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search&format=json"
            f"&srsearch={_q(q.text)}&srlimit={min(q.k, 20)}&srprop=snippet|timestamp"
        )
        data = await _json(ctx, url)
        _envelope_error(self.name, data, "query", "error")
        hits = (data.get("query") or {}).get("search") or []
        out = []
        for i, h in enumerate(hits):
            title = h.get("title", "")
            snippet = _plain(h.get("snippet", ""))
            out.append(
                Doc(
                    url=f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                    title=title,
                    snippet=snippet,
                    published=h.get("timestamp"),
                    source=self.name,
                    rank=i,
                )
            )
        return out

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        lang = self._lang(q)
        docs = await self._query_lang(lang, q, ctx)
        if not docs and lang != "en":
            docs = await self._query_lang("en", q, ctx)
        return docs


class HackerNews(Provider):
    """Hacker News via the Algolia index.

    Worth its slot for a reason that is easy to miss: HN comment threads are
    often the only place where a product or library's real failure modes are
    discussed candidly. Marketing pages and review sites systematically omit
    exactly what a research task most needs.
    """

    name = "hackernews"
    caps = frozenset({Capability.FORUM, Capability.CODE, Capability.NEWS})
    primary_domain = "hn.algolia.com"

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        tags = "story"
        endpoint = "search" if q.freshness == "all" else "search_by_date"
        url = (
            f"https://hn.algolia.com/api/v1/{endpoint}?query={_q(q.text)}"
            f"&tags={tags}&hitsPerPage={min(q.k, 30)}"
        )
        if _knob(ctx, "lean_api_fields"):
            # objectID always comes back; _highlightResult is the bulk.
            url += _HN_FIELDS
        data = await _json(ctx, url)
        _envelope_error(self.name, data, "hits", "message", "error")
        out = []
        for i, h in enumerate(data.get("hits") or []):
            hn_url = f"https://news.ycombinator.com/item?id={h.get('objectID')}"
            out.append(
                Doc(
                    url=h.get("url") or hn_url,
                    title=h.get("title") or h.get("story_title") or "",
                    # HN story_text/comment_text is HTML (bug 175): de-tag it
                    # like every other API snippet (bug 121's class).
                    snippet=_plain(h.get("story_text") or h.get("comment_text") or "")[:300],
                    published=h.get("created_at"),
                    source=self.name,
                    rank=i,
                    meta={
                        "points": h.get("points"),
                        "comments": h.get("num_comments"),
                        "discussion": hn_url,
                    },
                )
            )
        return out


class ArxivProvider(Provider):
    """arXiv preprints. Atom feed, so parsed as XML rather than JSON."""

    name = "arxiv"
    caps = frozenset({Capability.ACADEMIC})
    primary_domain = "export.arxiv.org"
    fixed_domains = ("arxiv.org",)

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        # arxiv_https: the http URL answers 301 -> https first, a full extra
        # round trip (and a second robots host) on every academic search.
        scheme = "https" if _knob(ctx, "arxiv_https") else "http"
        url = (
            f"{scheme}://export.arxiv.org/api/query?search_query=all:"
            f"{_q(q.text)}&start=0&max_results={min(q.k, 20)}"
            "&sortBy=relevance&sortOrder=descending"
        )
        res = await ctx.ladder.fetch(url, max_tier=1)
        # A body that is not an Atom feed at all -- a maintenance HTML page,
        # a proxy error served with 200 -- has no <entry> and used to ship as
        # an honest "no results" (bug 116). Zero results is a <feed> with
        # totalResults 0; anything without a <feed> root is a refusal.
        if "<feed" not in res.body[:4096]:
            raise ProviderError(self.name, "not an Atom feed: " + re.sub(r"\s+", " ", res.body[:120]))
        entries = re.findall(r"<entry>(.*?)</entry>", res.body, re.S)
        # arXiv reports an error as an Atom feed with a single entry whose id
        # is http://arxiv.org/api/errors#<reason> and title "Error". Parsed
        # naively that became a FAKE Doc -- a citable "paper" titled Error at
        # an api/errors URL (bug 54). It is a refusal carrying the summary.
        if len(entries) == 1 and "arxiv.org/api/errors" in entries[0]:
            m = re.search(r"<summary[^>]*>(.*?)</summary>", entries[0], re.S)
            raise ProviderError(self.name, (m.group(1).strip() if m else "api error")[:150])
        out = []
        for i, e in enumerate(entries):
            def pick(tag: str) -> str:
                m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", e, re.S)
                return _plain(m.group(1)) if m else ""

            link = re.search(r'<id>(.*?)</id>', e, re.S)
            out.append(
                Doc(
                    url=(link.group(1).strip() if link else ""),
                    title=pick("title"),
                    snippet=pick("summary")[:400],
                    published=pick("published"),
                    source=self.name,
                    rank=i,
                    meta={"authors": re.findall(r"<name>(.*?)</name>", e)},
                )
            )
        return [d for d in out if d.url]


class OpenAlex(Provider):
    """OpenAlex: open bibliographic metadata across all of scholarly publishing.

    Preferred over scraping Google Scholar, which is both hostile to automation
    and legally murkier. OpenAlex is explicitly built to be queried.
    """

    name = "openalex"
    caps = frozenset({Capability.ACADEMIC})
    primary_domain = "api.openalex.org"

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        url = (
            "https://api.openalex.org/works?search="
            f"{_q(q.text)}&per-page={min(q.k, 25)}&sort=relevance_score:desc"
        )
        if _knob(ctx, "lean_api_fields"):
            url += "&select=" + _OPENALEX_SELECT
        data = await _json(ctx, url)
        _envelope_error(self.name, data, "results", "error", "message")
        out = []
        for i, w in enumerate(data.get("results") or []):
            loc = (w.get("primary_location") or {}) or {}
            landing = loc.get("landing_page_url") or w.get("doi") or w.get("id") or ""
            # OpenAlex stores abstracts as an inverted index to dodge copyright
            # on the full text; rebuilding word order is the documented use.
            inv = w.get("abstract_inverted_index") or {}
            abstract = ""
            if inv:
                # Direct O(N) slot assignment for the first 80 word positions
                # (more than enough for the 400-char snippet), avoiding O(W log W) sort.
                slots: list[str] = [""] * 80
                hi = -1
                for word, idxs in inv.items():
                    for idx in idxs:
                        if 0 <= idx < 80:
                            slots[idx] = word
                            if idx > hi:
                                hi = idx
                if hi >= 0:
                    abstract = " ".join(s for s in slots[: hi + 1] if s)[:400]
            out.append(
                Doc(
                    url=landing,
                    title=w.get("title") or w.get("display_name") or "",
                    snippet=abstract,
                    # publication_date is full ISO; the bare year alone fails
                    # the router's strict parse, so complete it at the latest
                    # day it could mean.
                    published=w.get("publication_date")
                    or _iso_from_parts([w.get("publication_year")])
                    or None,
                    source=self.name,
                    rank=i,
                    meta={
                        "citations": w.get("cited_by_count"),
                        "doi": w.get("doi"),
                        "open_access": (w.get("open_access") or {}).get("is_oa"),
                    },
                )
            )
        return [d for d in out if d.url]


class Crossref(Provider):
    """Crossref DOI metadata. Authoritative for publication records."""

    name = "crossref"
    caps = frozenset({Capability.ACADEMIC})
    primary_domain = "api.crossref.org"

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        url = f"https://api.crossref.org/works?query={_q(q.text)}&rows={min(q.k, 20)}"
        if _knob(ctx, "lean_api_fields") and not _knob(ctx, "lean_skip_crossref"):
            # Crossref's select= trims the payload (54 -> 12 KB) but the
            # server answers it slower (probed 1.6-2.0 s vs 1.1-1.3 s).
            url += "&select=" + _CROSSREF_SELECT
        data = await _json(ctx, url)
        msg = data.get("message") if isinstance(data, dict) else None
        if not isinstance(data, dict) or data.get("status", "ok") != "ok" or not isinstance(msg, dict):
            # Refuse the FAILURE shape, not the absence of a success marker:
            # a validation failure ships status:"failed" with message as a
            # LIST of errors, and the old ``.get("items")`` on that list
            # crashed the fan-out with an AttributeError -- a parser crash
            # where an honest refusal was owed (bug 53). A dict message with
            # items is the answer, whether or not status accompanies it.
            if isinstance(msg, list) and msg:
                msg = (msg[0] or {}).get("message") or msg[0]
            status = data.get("status", "no status") if isinstance(data, dict) else "not an object"
            raise ProviderError(self.name, f"{status}: {str(msg)[:120]}")
        out = []
        for i, w in enumerate(((data.get("message") or {}).get("items")) or []):
            # The abstract went through _plain but the title did not (bug
            # 176): a JATS/MathML title ("<i>E. coli</i>") shipped raw tags.
            title = _plain(" ".join(w.get("title") or [])) or ""
            out.append(
                Doc(
                    url=w.get("URL") or "",
                    title=title,
                    snippet=_plain(w.get("abstract") or "")[:400],
                    published=_iso_from_parts(
                        ((w.get("issued") or {}).get("date-parts") or [[]])[0]
                    ) or None,
                    source=self.name,
                    rank=i,
                    meta={
                        "doi": w.get("DOI"),
                        "citations": w.get("is-referenced-by-count"),
                        "publisher": w.get("publisher"),
                    },
                )
            )
        return [d for d in out if d.url and d.title]


class GitHubRepos(Provider):
    """GitHub repository search.

    A token is optional and only buys rate limit: 60 requests/hour
    unauthenticated, 5000 with one.
    """

    name = "github"
    caps = frozenset({Capability.CODE})
    primary_domain = "api.github.com"
    fixed_domains = ("github.com",)

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        url = (
            "https://api.github.com/search/repositories?q="
            f"{_q(q.text)}&sort=stars&order=desc&per_page={min(q.k, 20)}"
        )
        data = await _json(ctx, url)
        _envelope_error(self.name, data, "items", "message")
        out = []
        for i, r in enumerate(data["items"]):
            out.append(
                Doc(
                    url=r.get("html_url") or "",
                    title=r.get("full_name") or "",
                    snippet=(r.get("description") or "")[:300],
                    published=r.get("pushed_at"),
                    source=self.name,
                    rank=i,
                    meta={
                        "stars": r.get("stargazers_count"),
                        "language": r.get("language"),
                        "forks": r.get("forks_count"),
                    },
                )
            )
        return [d for d in out if d.url]


class StackExchange(Provider):
    """Stack Overflow and friends. Excellent for concrete error messages."""

    name = "stackexchange"
    caps = frozenset({Capability.CODE, Capability.FORUM})
    primary_domain = "api.stackexchange.com"
    fixed_domains = (
        "stackoverflow.com",
        "stackexchange.com",
        "superuser.com",
        "serverfault.com",
        "askubuntu.com",
    )
    #: ratelimit_aware: the API's own "do not ask again before" (monotonic).
    _not_before: float = 0.0

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        aware = _knob(ctx, "ratelimit_aware")
        if aware:
            left = self._not_before - time.monotonic()
            if left > 0:
                # Nothing is sent: the API asked for this pause, and asking
                # anyway is what gets an IP's key-less quota revoked.
                raise RateLimited(f"stackexchange backoff, {left:.0f}s left", retry_after=left)
        url = (
            "https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance"
            f"&q={_q(q.text)}&site=stackoverflow&pagesize={min(q.k, 20)}&filter=default"
        )
        data = await _json(ctx, url)
        if aware and isinstance(data, dict):
            # The API's contract: a ``backoff`` field means no request to
            # this method for that many seconds; quota_remaining 0 means the
            # day's key-less quota is spent.
            pause = float(data.get("backoff") or 0)
            if data.get("quota_remaining") == 0:
                pause = max(pause, 3600.0)
            if pause:
                self._not_before = time.monotonic() + pause
        _envelope_error(self.name, data, "items", "error_message", "error_name")
        out = []
        for i, it in enumerate(data.get("items") or []):
            out.append(
                Doc(
                    url=it.get("link") or "",
                    title=it.get("title") or "",
                    snippet="",
                    # creation_date is a Unix epoch (bug 177): SE used to drop
                    # it, so every result was undated and escaped every
                    # freshness bound. Emit an ISO date -- a raw epoch int
                    # would be the date-honesty trap (unparseable -> undated).
                    published=_epoch_to_iso(it.get("creation_date")),
                    source=self.name,
                    rank=i,
                    meta={
                        "score": it.get("score"),
                        "answered": it.get("is_answered"),
                        "answers": it.get("answer_count"),
                        "tags": it.get("tags"),
                    },
                )
            )
        return [d for d in out if d.url]


class Marginalia(Provider):
    """Marginalia Search's public API: an independent, keyless web index.

    A third general web engine for when DuckDuckGo walls the egress and
    Bing answers degraded -- strongest on the text-heavy web (guides,
    blogs, docs), thin on shopping. Opt-in (``marginalia_enabled``): the
    shared ``public`` key is rate-limited, and the results are licensed
    CC-BY-NC-SA 4.0, which a commercial deployment must not take silently.
    """

    name = "marginalia"
    caps = frozenset({Capability.WEB})
    primary_domain = "api.marginalia.nu"

    def configured(self, settings) -> bool:
        return bool(getattr(settings, "marginalia_enabled", False))

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        url = (f"https://api.marginalia.nu/public/search/"
               f"{urllib.parse.quote(q.text, safe='')}?count={min(q.k, 20)}")
        data = await _json(ctx, url)
        _envelope_error(self.name, data, "results", "error", "message")
        out = []
        for i, r in enumerate(data.get("results") or []):
            out.append(
                Doc(
                    url=r.get("url") or "",
                    title=_plain(r.get("title") or ""),
                    snippet=_plain(r.get("description") or "")[:300],
                    source=self.name,
                    rank=i,
                )
            )
        return [d for d in out if d.url]


def _api_query(q: Query) -> str:
    """Apply site:/-site: operators for official SERP APIs."""
    text = q.text
    if q.domains:
        text += " (" + " OR ".join(f"site:{d}" for d in q.domains[:6]) + ")"
    for d in q.exclude_domains[:4]:
        text += f" -site:{d}"
    return text


_SHARED_API_CLIENT: Any = None
_SHARED_API_LOOP: Any = None


def _get_shared_api_client():
    """Reuse a persistent HTTP/2 AsyncClient across official SERP API calls so
    every search doesn't pay a fresh TCP+TLS handshake."""
    global _SHARED_API_CLIENT, _SHARED_API_LOOP
    import asyncio
    import httpx

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if _SHARED_API_CLIENT is None or _SHARED_API_CLIENT.is_closed or _SHARED_API_LOOP is not loop:
        _SHARED_API_CLIENT = httpx.AsyncClient(
            http2=True,
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=20, keepalive_expiry=30.0),
        )
        _SHARED_API_LOOP = loop
    return _SHARED_API_CLIENT


async def _http_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout_s: float = 12.0,
    provider_name: str = "api",
) -> Any:
    """Direct JSON call for key-authenticated official SERP APIs (connection-pooled)."""
    client = _get_shared_api_client()
    try:
        resp = await client.request(
            method, url, headers=headers, params=params, json=json_body, timeout=timeout_s
        )
    except Exception as exc:
        raise ProviderError(provider_name, f"{type(exc).__name__}: {str(exc)[:120]}") from exc
    if resp.status_code == 429:
        ra = float(resp.headers.get("retry-after", "60") or 60)
        raise RateLimited(f"{provider_name} rate limited (HTTP 429)", retry_after=ra)
    if resp.status_code >= 400:
        raise ProviderError(provider_name, f"HTTP {resp.status_code}: {resp.text[:150]}")
    try:
        return _fjson.loads(resp.content) if hasattr(resp, "content") and isinstance(resp.content, (bytes, bytearray)) else resp.json()
    except Exception as exc:
        raise ProviderError(provider_name, f"invalid JSON: {exc}") from exc


class PubMed(Provider):
    """PubMed biomedical literature via official keyless NCBI E-utilities JSON API."""

    name = "pubmed"
    caps = frozenset({Capability.ACADEMIC})
    primary_domain = "eutils.ncbi.nlm.nih.gov"
    fixed_domains = ("pubmed.ncbi.nlm.nih.gov",)

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        retmax = min(max(q.k, 1), 20)
        esearch = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            f"?db=pubmed&retmode=json&sort=relevance&retmax={retmax}&term={_q(q.text)}"
        )
        data = await _json(ctx, esearch)
        idlist = ((data.get("esearchresult") or {}).get("idlist") or []) if isinstance(data, dict) else []
        if not idlist:
            return []
        ids = ",".join(str(x) for x in idlist[:retmax] if str(x).isdigit())
        if not ids:
            return []
        esum = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db=pubmed&retmode=json&id={ids}"
        )
        sdata = await _json(ctx, esum)
        result = (sdata.get("result") or {}) if isinstance(sdata, dict) else {}
        out: list[Doc] = []
        for i, pmid in enumerate(idlist[:retmax]):
            rec = result.get(str(pmid))
            if not isinstance(rec, dict):
                continue
            title = _plain(str(rec.get("title") or "")).rstrip(".")
            if not title:
                continue
            journal = str(rec.get("fulljournalname") or rec.get("source") or "")
            pubdate = str(rec.get("pubdate") or "")
            authors = [str(a.get("name") or "") for a in (rec.get("authors") or [])[:4] if isinstance(a, dict)]
            snippet = " — ".join(p for p in (journal, ", ".join(a for a in authors if a), pubdate) if p)
            m_yr = re.search(r"\b(19|20)\d{2}\b", pubdate)
            pub_iso = f"{m_yr.group(0)}-12-31" if m_yr else None
            out.append(
                Doc(
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    title=title,
                    snippet=snippet[:300],
                    published=pub_iso,
                    source=self.name,
                    rank=i,
                    meta={"pmid": str(pmid), "journal": journal},
                )
            )
        return out


class GoogleNewsRSS(Provider):
    """Google News RSS search: free, keyless, Google-indexed news with real dates."""

    name = "google_news"
    caps = frozenset({Capability.NEWS})
    primary_domain = "news.google.com"

    _FRESH_WHEN = {"day": "1d", "week": "7d", "month": "30d", "year": "365d"}

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        from .engines import parse_bing_rss

        text = _api_query(q)
        when = self._FRESH_WHEN.get(q.freshness, "")
        if when:
            text = f"{text} when:{when}"
        lang = (q.locale or "en-US").split("-", 1)[0].lower() or "en"
        gl = (q.region or "us").upper()
        url = (
            f"https://news.google.com/rss/search?q={_q(text)}"
            f"&hl={lang}-{gl}&gl={gl}&ceid={gl}:{lang}"
        )
        res = await ctx.ladder.fetch(url, max_tier=1)
        rows = parse_bing_rss(res.body or "", q.k)
        return [
            Doc(url=u, title=t, snippet=s, source=self.name, rank=i, published=pub or None)
            for i, (u, t, s, pub) in enumerate(rows)
        ]


class SearXNG(Provider):
    """Self-hosted or federated SearXNG JSON metasearch (activated by ``SEARCHIO_SEARXNG_URLS``)."""

    name = "searxng"
    caps = frozenset({
        Capability.WEB, Capability.NEWS, Capability.SHOPPING,
        Capability.ACADEMIC, Capability.CODE, Capability.VIDEO, Capability.FORUM,
    })

    _CAT = {
        "web": "general", "news": "news", "shopping": "general",
        "academic": "science", "code": "it", "video": "videos", "forum": "social media",
    }
    _TIME = {"day": "day", "week": "week", "month": "month", "year": "year"}

    def configured(self, settings) -> bool:
        return bool(str(getattr(settings, "searxng_urls", "") or "").strip())

    def warm_origins(self, settings=None) -> list[str]:
        raw = str(getattr(settings, "searxng_urls", "") or "")
        return [u.strip().rstrip("/") for u in raw.split(",") if u.strip().startswith("http")][:3]

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        raw = str(getattr(getattr(ctx, "settings", None), "searxng_urls", "") or "")
        bases = [u.strip().rstrip("/") for u in raw.split(",") if u.strip().startswith("http")]
        if not bases:
            raise ProviderError(self.name, "searxng_urls not configured")
        params: dict[str, Any] = {
            "q": _api_query(q),
            "format": "json",
            "categories": self._CAT.get(q.intent, "general"),
        }
        if q.locale:
            params["language"] = q.locale
        if q.freshness in self._TIME:
            params["time_range"] = self._TIME[q.freshness]
        last_err = ""
        for base in bases:
            try:
                url = f"{base}/search?{urllib.parse.urlencode(params)}"
                data = await _json(ctx, url, max_tier=0)
                results = (data.get("results") or []) if isinstance(data, dict) else []
                out: list[Doc] = []
                for i, r in enumerate(results[: q.k]):
                    u = r.get("url") or ""
                    if not u.startswith("http"):
                        continue
                    pub = str(r.get("publishedDate") or "")[:10] or None
                    out.append(
                        Doc(
                            url=u,
                            title=_plain(r.get("title") or ""),
                            snippet=_plain(r.get("content") or "")[:300],
                            published=pub,
                            source=self.name,
                            rank=i,
                            meta={"engine": r.get("engine") or ""},
                        )
                    )
                if out:
                    return out
            except Exception as exc:  # noqa: BLE001
                last_err = f"{base}: {type(exc).__name__}: {str(exc)[:80]}"
                continue
        if last_err:
            raise ProviderError(self.name, last_err)
        return []


class BraveSearchAPI(Provider):
    """Brave Web Search REST API (optional, activated by ``SEARCHIO_BRAVE_KEY``)."""

    name = "brave"
    caps = frozenset({Capability.WEB, Capability.NEWS, Capability.SHOPPING})
    key_field = "brave_key"
    primary_domain = "api.search.brave.com"

    _FRESH = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        key = getattr(getattr(ctx, "settings", None), "brave_key", "") or ""
        if not key:
            raise ProviderError(self.name, "brave_key not configured")
        params: dict[str, Any] = {
            "q": _api_query(q),
            "count": min(q.k, 20),
        }
        if q.region:
            params["country"] = q.region.upper()
        if q.freshness in self._FRESH:
            params["freshness"] = self._FRESH[q.freshness]
        data = await _http_json(
            "GET",
            "https://api.search.brave.com/res/v1/web/search",
            headers={"Accept": "application/json", "X-Subscription-Token": key},
            params=params,
            provider_name=self.name,
        )
        web = (data.get("web") or {}) if isinstance(data, dict) else {}
        out: list[Doc] = []
        for i, r in enumerate(web.get("results") or []):
            url = r.get("url") or ""
            if not url.startswith("http"):
                continue
            out.append(
                Doc(
                    url=url,
                    title=_plain(r.get("title") or ""),
                    snippet=_plain(r.get("description") or "")[:300],
                    published=r.get("page_age") or None,
                    source=self.name,
                    rank=i,
                )
            )
        return out


class SerperAPI(Provider):
    """Serper.dev Google Search REST API (optional, ``SEARCHIO_SERPER_KEY``)."""

    name = "serper"
    caps = frozenset({Capability.WEB, Capability.NEWS, Capability.SHOPPING})
    key_field = "serper_key"
    primary_domain = "google.serper.dev"

    _TBS = {"day": "qdr:d", "week": "qdr:w", "month": "qdr:m", "year": "qdr:y"}

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        key = getattr(getattr(ctx, "settings", None), "serper_key", "") or ""
        if not key:
            raise ProviderError(self.name, "serper_key not configured")
        payload: dict[str, Any] = {"q": _api_query(q), "num": min(q.k, 20)}
        if q.region:
            payload["gl"] = q.region.lower()
        if q.locale:
            payload["hl"] = q.locale.split("-")[0].lower()
        if q.freshness in self._TBS:
            payload["tbs"] = self._TBS[q.freshness]
        data = await _http_json(
            "POST",
            "https://google.serper.dev/search",
            headers={"X-API-KEY": key, "Content-Type": "application/json"},
            json_body=payload,
            provider_name=self.name,
        )
        out: list[Doc] = []
        for i, r in enumerate((data.get("organic") or []) if isinstance(data, dict) else []):
            url = r.get("link") or ""
            if not url.startswith("http"):
                continue
            out.append(
                Doc(
                    url=url,
                    title=_plain(r.get("title") or ""),
                    snippet=_plain(r.get("snippet") or "")[:300],
                    source=self.name,
                    rank=i,
                )
            )
        return out


class TavilyAPI(Provider):
    """Tavily Search REST API (optional, ``SEARCHIO_TAVILY_KEY``)."""

    name = "tavily"
    caps = frozenset({Capability.WEB, Capability.NEWS})
    key_field = "tavily_key"
    primary_domain = "api.tavily.com"

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        key = getattr(getattr(ctx, "settings", None), "tavily_key", "") or ""
        if not key:
            raise ProviderError(self.name, "tavily_key not configured")
        payload: dict[str, Any] = {
            "api_key": key,
            "query": q.text,
            "max_results": min(q.k, 20),
        }
        if q.domains:
            payload["include_domains"] = list(q.domains)
        if q.exclude_domains:
            payload["exclude_domains"] = list(q.exclude_domains)
        if q.intent == "news":
            payload["topic"] = "news"
        data = await _http_json(
            "POST",
            "https://api.tavily.com/search",
            headers={"Content-Type": "application/json"},
            json_body=payload,
            provider_name=self.name,
        )
        out: list[Doc] = []
        for i, r in enumerate((data.get("results") or []) if isinstance(data, dict) else []):
            url = r.get("url") or ""
            if not url.startswith("http"):
                continue
            out.append(
                Doc(
                    url=url,
                    title=_plain(r.get("title") or ""),
                    snippet=_plain(r.get("content") or "")[:300],
                    published=r.get("published_date") or None,
                    source=self.name,
                    rank=i,
                )
            )
        return out


class SerpApiProvider(Provider):
    """SerpApi Google Search REST API (optional, ``SEARCHIO_SERPAPI_KEY``)."""

    name = "serpapi"
    caps = frozenset({Capability.WEB, Capability.NEWS, Capability.SHOPPING})
    key_field = "serpapi_key"
    primary_domain = "serpapi.com"

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        key = getattr(getattr(ctx, "settings", None), "serpapi_key", "") or ""
        if not key:
            raise ProviderError(self.name, "serpapi_key not configured")
        params: dict[str, Any] = {
            "engine": "google",
            "q": _api_query(q),
            "num": min(q.k, 20),
            "api_key": key,
        }
        if q.region:
            params["gl"] = q.region.lower()
        if q.locale:
            params["hl"] = q.locale.split("-")[0].lower()
        data = await _http_json(
            "GET",
            "https://serpapi.com/search.json",
            params=params,
            provider_name=self.name,
        )
        out: list[Doc] = []
        for i, r in enumerate((data.get("organic_results") or []) if isinstance(data, dict) else []):
            url = r.get("link") or ""
            if not url.startswith("http"):
                continue
            out.append(
                Doc(
                    url=url,
                    title=_plain(r.get("title") or ""),
                    snippet=_plain(r.get("snippet") or "")[:300],
                    source=self.name,
                    rank=i,
                )
            )
        return out
