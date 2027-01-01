"""The public face of searchio.

Three entry points at three very different price points, and choosing between
them is most of using this library well:

* :meth:`Engine.search` -- fan out to providers, fuse, return ranked documents.
  No model in the loop. Hundreds of milliseconds, free.
* :meth:`Engine.find_items` -- the same, plus fetching candidate product pages
  and normalising them into comparable listings. A few seconds, free.
* :meth:`Engine.research` -- the swarm. A lead agent plans, workers run in
  parallel, findings are synthesised with citations. Tens of seconds, and it
  costs real money.

The distinction matters because "look up an item quickly" and "research this
properly" are different questions wearing similar clothes, and answering the
first with the third is how a search tool becomes too slow and expensive to
use. The swarm earns its cost on open-ended questions; it is pure overhead on
"what does this cost".
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from .config import Settings, get_settings
from .errors import ConfigError, NotFound, ProviderError
from .models import Doc, Item, PeopleResult, Query, ResearchResult
from .net.ladder import Ladder
from .providers.base import ProviderContext
from .providers.facebook import FacebookMarketplace
from .providers.marketplace import MarketplaceItems, SidecarListings
from .providers.registry import Registry
from .router import RouteResult, Router

#: Inline ``site:`` / ``-site:`` operators, the way search engines speak them.
#: ``site:host`` and ``-site:host``, plus the colon-less ``site host`` (and
#: ``site: host``) a weaker model writes (iteration 56) -- only when the next
#: token is domain-shaped, so "building site safety" stays words.
_SITE_OP_RE = re.compile(
    r"(?<![^\s(\[\"'])(-?)site(?::\s*([^\s]+)|\s+((?=[A-Za-z0-9.-]*\.[A-Za-z]{2,})[^\s]+))",
    re.IGNORECASE)
#: Bare boolean glue left behind once the operators around it are pulled
#: ("site:a.gov OR site:b.int moon" -> "moon", not "OR moon").
_DANGLING_BOOL_RE = re.compile(r"(?<!\S)(?:OR|AND|\|)(?!\S)")
_LOCALE_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
#: lean_miss_memo: a lean fetch that ended on a 404/410 -- the lean form does
#: not exist for this URL (anything else may be transient).
_LEAN_GONE = re.compile(r"http_(?:404|410)'\]")


def _relevance_gate(q: Query, res: RouteResult, floor: float) -> RouteResult:
    """relevance_gate: drop docs whose title, snippet and url carry under
    ``floor`` of the query's distinctive terms. Uses diacritic folding and
    compact model-code matching so ``wh-1000xm5`` matches ``WH1000XM5`` and
    ``Müller`` matches ``Mueller``. Queries with fewer than 3 distinctive terms
    are left alone."""
    import dataclasses

    from .fuse import _fold_ascii
    from .providers.engines import _compact_code, query_terms

    terms = [_fold_ascii(t) for t in query_terms(q.text)]
    if len(terms) < 3:
        return res
    term_specs = [
        (
            t,
            _compact_code(t),
            re.compile(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])") if len(t) <= 3 else None,
        )
        for t in terms
    ]
    keep: list[Doc] = []
    dropped: dict[str, int] = {}
    for d in res.docs:
        hay = _fold_ascii(f"{d.title} {d.snippet} {d.url}")
        hay_compact = _compact_code(hay)
        matched = 0
        for t, tc, rx in term_specs:
            if rx is not None:
                if rx.search(hay):
                    matched += 1
            elif t in hay or (tc and tc in hay_compact):
                matched += 1
        if matched / len(terms) >= floor:
            keep.append(d)
        else:
            dropped[d.source] = dropped.get(d.source, 0) + 1
    if not dropped:
        return res
    return dataclasses.replace(res, docs=keep, off_topic=dropped)


_INTENT_CODE_RE = re.compile(
    r"(?i)\b(?:traceback|exception|error:|typeerror|valueerror|keyerror|segfault|"
    r"npm|pypi|pip install|cargo|docker|kubernetes|kubectl|sql|postgres|sqlite|"
    r"asyncio|python|rust|typescript|javascript|golang|react|nextjs|github|stackoverflow)\b"
)
_INTENT_ACADEMIC_RE = re.compile(
    r"(?i)\b(?:arxiv|doi:|10\.\d{4,9}/|meta-analysis|systematic review|preprint|"
    r"peer[- ]reviewed|paper on|research paper|citation|theorem|clinical trial)\b"
)
_INTENT_NEWS_RE = re.compile(
    r"(?i)\b(?:breaking news|latest news|announced today|this week|just released|"
    r"headlines|press release|earnings report)\b"
)
_INTENT_SHOP_RE = re.compile(
    r"(?i)\b(?:for sale|where to buy|buy online|best price|lowest price|cheapest|"
    r"in stock|price check|deals on)\b"
)
_INTENT_VIDEO_RE = re.compile(r"(?i)\b(?:youtube|watch video|video tutorial|livestream)\b")
_INTENT_FORUM_RE = re.compile(r"(?i)\b(?:reddit|hacker news|worth buying|opinions on|real world experience)\b")

_CONVO_FILLER = frozenset({
    "what", "is", "are", "was", "were", "the", "a", "an", "how", "do", "does",
    "did", "can", "could", "should", "would", "why", "when", "where", "who",
    "please", "tell", "me", "about", "explain", "find", "show", "give", "want",
    "need", "looking", "for", "that", "this", "these", "those", "with", "from",
    "into", "my", "your", "our", "their", "really", "actually", "basically",
    "currently", "right", "now", "best", "way", "to", "of", "in", "on", "at",
})


def classify_intent(text: str) -> str:
    """Zero-LLM intent classifier (~0.1 ms) for ``intent='auto'``."""
    t = (text or "").strip()
    if not t:
        return "web"
    if _INTENT_ACADEMIC_RE.search(t):
        return "academic"
    if _INTENT_VIDEO_RE.search(t):
        return "video"
    if _INTENT_SHOP_RE.search(t):
        return "shopping"
    if _INTENT_CODE_RE.search(t):
        return "code"
    if _INTENT_NEWS_RE.search(t):
        return "news"
    if _INTENT_FORUM_RE.search(t):
        return "forum"
    return "web"


def distill_keywords(text: str, max_words: int = 6) -> str:
    """Distill a long conversational prompt into concise search keywords."""
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9._\-/+]*", text or "")
    kept: list[str] = []
    seen: set[str] = set()
    for tok in toks:
        low = tok.lower().strip(".,;:!?")
        if not low or low in _CONVO_FILLER or low in seen:
            continue
        seen.add(low)
        kept.append(tok.strip(".,;:!?"))
        if len(kept) >= max_words:
            break
    return " ".join(kept)


_VS_RE = re.compile(
    r"^\s*(?P<a>[^?!.,;]{2,60}?)\s+(?:vs\.?|versus)\s+(?P<b>[^?!.,;]{2,80}?)\s*$",
    re.I,
)
_COMPARE_RE = re.compile(
    r"^\s*(?:compare|comparison\s+of|differences?\s+between)\s+"
    r"(?P<a>[^?!.,;]{2,50}?)\s+(?:and|vs\.?|versus)\s+(?P<b>[^?!.,;]{2,60}?)\s*$",
    re.I,
)
_ASPECT_WORDS = frozenset({
    "benchmark", "benchmarks", "latency", "performance", "review", "reviews",
    "comparison", "compare", "price", "pricing", "cost", "battery", "specs",
    "anc", "comfort", "camera", "speed", "throughput", "memory", "pros", "cons",
    "architecture", "security", "features", "guide", "2024", "2025", "2026", "2027",
})


def decompose_query(text: str) -> list[str]:
    """Decompose comparative queries (``X vs Y [aspect]``, ``compare X and Y``)
    into focused entity sub-queries so both sides get balanced retrieval."""
    raw = " ".join((text or "").strip().split())
    if not raw or len(raw) > 160 or '"' in raw:
        return []
    m = _COMPARE_RE.match(raw) or _VS_RE.match(raw)
    if not m:
        return []
    a = m.group("a").strip(" :-–—")
    b_raw = m.group("b").strip(" :-–—")
    if not a or not b_raw or a.lower() == b_raw.lower():
        return []
    # Split trailing shared aspect words from the right-hand entity (e.g.
    # "Redis vs Valkey latency benchmark 2026" -> b="Valkey", aspect="latency benchmark 2026").
    b_toks = b_raw.split()
    a_words = len(a.split())
    split_at = len(b_toks)
    for idx in range(max(1, min(a_words, len(b_toks))), len(b_toks)):
        if b_toks[idx].lower() in _ASPECT_WORDS:
            split_at = idx
            break
    b = " ".join(b_toks[:split_at]).strip()
    aspect = " ".join(b_toks[split_at:]).strip()
    if not b or a.lower() == b.lower():
        return []
    # Avoid decomposing trivial idioms like "buy vs build" where each side is 1 generic verb
    if len(a) < 3 or len(b) < 3:
        return []
    q1 = f"{a} {aspect}".strip() if aspect else a
    q2 = f"{b} {aspect}".strip() if aspect else b
    if q1.lower() == raw.lower() or q2.lower() == raw.lower():
        return []
    return [q1, q2]


def relax_query(text: str) -> str:
    """Relax an over-constrained query (strip exact quotes or drop filler words)."""
    raw = " ".join((text or "").strip().split())
    if not raw:
        return ""
    if '"' in raw:
        unquoted = " ".join(raw.replace('"', " ").split())
        if unquoted and unquoted.lower() != raw.lower():
            return unquoted
    if len(raw.split()) >= 5:
        distilled = distill_keywords(raw, max_words=5)
        if distilled and distilled.lower() != raw.lower():
            return distilled
    return ""


def _locale_fields(locale: str) -> dict:
    """Query locale/region from a BCP-47 tag; {} keeps the defaults.

    Subtags, not a split-on-first-dash (bug 131): "zh-Hant-TW" used to map
    to locale "zh-HANT-TW" with no region -- an invalid market tag Bing
    ignores (en-US results for a Traditional-Chinese question) and no gl=
    for YouTube. The region is the 2-letter (or 3-digit) subtag wherever it
    sits; a script subtag is title-cased; garbage is ignored.
    """
    loc = (locale or "").strip().replace("_", "-")
    if not loc or len(loc) > 35 or not _LOCALE_RE.match(loc):
        return {}
    parts = loc.split("-")
    canon = [parts[0].lower()]
    region = ""
    for p in parts[1:]:
        if len(p) == 4 and p.isalpha():
            canon.append(p.title())
        elif (len(p) == 2 and p.isalpha()) or (len(p) == 3 and p.isdigit()):
            canon.append(p.upper())
            if p.isalpha() and not region:
                region = p.lower()
        else:
            canon.append(p.lower())
    out = {"locale": "-".join(canon)}
    if region:
        out["region"] = region
    return out


_TLD_LOCALE: dict[str, str] = {
    "ch": "de-CH", "de": "de-DE", "at": "de-AT", "uk": "en-GB", "gb": "en-GB",
    "fr": "fr-FR", "it": "it-IT", "es": "es-ES", "nl": "nl-NL", "be": "nl-BE",
    "se": "sv-SE", "no": "nb-NO", "dk": "da-DK", "fi": "fi-FI", "pl": "pl-PL",
    "cz": "cs-CZ", "pt": "pt-PT", "ie": "en-IE", "ca": "en-CA", "au": "en-AU",
    "nz": "en-NZ", "jp": "ja-JP", "kr": "ko-KR", "in": "en-IN", "sg": "en-SG",
    "hk": "zh-HK", "tw": "zh-TW", "br": "pt-BR", "mx": "es-MX", "za": "en-ZA",
    "ae": "en-AE", "il": "he-IL",
}
_INLINE_CCTLD_RE = re.compile(
    r"\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+([a-z]{2})\b", re.I
)
_CURRENCY_LOCALE: dict[str, str] = {
    "CHF": "de-CH", "GBP": "en-GB", "CAD": "en-CA", "AUD": "en-AU",
    "NZD": "en-NZ", "JPY": "ja-JP", "KRW": "ko-KR", "INR": "en-IN",
    "BRL": "pt-BR", "MXN": "es-MX", "SEK": "sv-SE", "NOK": "nb-NO",
    "DKK": "da-DK", "PLN": "pl-PL", "CZK": "cs-CZ", "SGD": "en-SG",
    "HKD": "zh-HK", "ZAR": "en-ZA", "AED": "en-AE", "ILS": "he-IL",
}
_CURRENCY_RE = re.compile(
    r"\b(" + "|".join(_CURRENCY_LOCALE) + r")\b", re.I
)
_COUNTRY_LOCALE: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:switzerland|schweiz|suisse|svizzera)\b", re.I), "de-CH"),
    (re.compile(r"\b(?:germany|deutschland)\b", re.I), "de-DE"),
    (re.compile(r"\b(?:austria|österreich|oesterreich)\b", re.I), "de-AT"),
    (re.compile(r"\bfrance\b", re.I), "fr-FR"),
    (re.compile(r"\b(?:italy|italia)\b", re.I), "it-IT"),
    (re.compile(r"\b(?:spain|españa)\b", re.I), "es-ES"),
    (re.compile(r"\b(?:netherlands|nederland)\b", re.I), "nl-NL"),
    (re.compile(r"\b(?:belgium|belgië|belgique)\b", re.I), "nl-BE"),
    (re.compile(r"\b(?:sweden|sverige)\b", re.I), "sv-SE"),
    (re.compile(r"\b(?:norway|norge)\b", re.I), "nb-NO"),
    (re.compile(r"\b(?:denmark|danmark)\b", re.I), "da-DK"),
    (re.compile(r"\b(?:poland|polska)\b", re.I), "pl-PL"),
    (re.compile(r"\b(?:united kingdom|great britain|britain|uk)\b", re.I), "en-GB"),
    (re.compile(r"\bcanada\b", re.I), "en-CA"),
    (re.compile(r"\baustralia\b", re.I), "en-AU"),
    (re.compile(r"\bnew zealand\b", re.I), "en-NZ"),
    (re.compile(r"\bjapan\b", re.I), "ja-JP"),
    (re.compile(r"\bsouth korea\b", re.I), "ko-KR"),
    (re.compile(r"\bindia\b", re.I), "en-IN"),
    (re.compile(r"\b(?:brazil|brasil)\b", re.I), "pt-BR"),
    (re.compile(r"\b(?:mexico|méxico)\b", re.I), "es-MX"),
)


def _infer_locale(text: str, domains: list[str] | None = None) -> str:
    """Infer a BCP-47 locale when the caller left ``locale`` blank.

    Uses only country-agnostic signals: uniform ccTLDs in ``domains``, inline
    ccTLD domains in ``text``, unambiguous ISO-4217 currency codes, or explicit
    country names. Plain English queries without regional cues stay ``en-US``.
    """
    if domains:
        tlds: set[str] = set()
        for raw in domains:
            host = (raw or "").strip().lower().split(":", 1)[0].rstrip(".")
            if not host or "." not in host:
                tlds.clear()
                break
            tld = host.rsplit(".", 1)[-1]
            if tld in _TLD_LOCALE:
                tlds.add(tld)
            else:
                tlds.clear()
                break
        if len(tlds) == 1:
            return _TLD_LOCALE[next(iter(tlds))]
    if text:
        inline_tlds = {
            m.group(1).lower()
            for m in _INLINE_CCTLD_RE.finditer(text)
            if m.group(1).lower() in _TLD_LOCALE
        }
        if len(inline_tlds) == 1:
            return _TLD_LOCALE[next(iter(inline_tlds))]
        cm = _CURRENCY_RE.search(text)
        if cm:
            return _CURRENCY_LOCALE[cm.group(1).upper()]
        for pat, loc in _COUNTRY_LOCALE:
            if pat.search(text):
                return loc
    return ""


def _without_locale_cues(text: str, locale: str) -> str:
    """Remove only the country/currency cue already carried by ``locale``."""
    if not locale or not text:
        return text
    out = text
    for pattern, cue_locale in _COUNTRY_LOCALE:
        if cue_locale == locale:
            out = pattern.sub(" ", out)
    for match in list(_CURRENCY_RE.finditer(out)):
        if _CURRENCY_LOCALE.get(match.group(1).upper()) == locale:
            out = out.replace(match.group(0), " ")
    return " ".join(out.split())


def _operator_host(raw: str) -> str:
    """Reduce a ``site:`` operator value to a bare, lower-cased host.

    The router filters by HOST, so anything but a bare host silently dropped
    every doc (bug 50). An LLM writes ``site:example.com`` but also
    ``site:https://example.com/path``, ``site:example.com/r/x``,
    ``site:example.com:8443/deals``, or ``site:example.com,`` -- strip a
    scheme, keep the authority before the first ``/?#``, drop userinfo and a
    port, strip ``www.`` and surrounding punctuation. Returns ``""`` for a
    value that reduces to nothing (so no empty domain is injected).
    """
    raw = raw.strip().strip(".,;:!?()[]{}<>\"'")
    if "//" in raw:
        raw = raw.split("//", 1)[1]
    raw = raw.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    raw = raw.split("@")[-1].split(":", 1)[0]
    # site:*.gov means "any host under .gov" (bug 130): the literal "*.gov"
    # matched nothing in the router's dot-boundary filter. The bare suffix
    # is exactly that filter's semantics.
    return raw.strip().strip(".").lower().removeprefix("www.").removeprefix("*.").lstrip(".")


def _extract_operators(
    text: str,
    domains: list[str] | None,
    exclude_domains: list[str] | None,
) -> tuple[str, list[str], list[str]]:
    """Pull inline ``site:``/``-site:`` out of query text into the structured
    fields, returning ``(cleaned_text, domains, exclude_domains)``.

    Agents write operators inline because that is how search engines speak
    them; left as raw text, honoring them depends on each engine's own
    parser (Bing's RSS honors the site: OR-group only partially) and the
    router's post-filter never engages. Parsed here -- the one entry point
    every caller shares -- the guarantee holds no matter how the query was
    phrased, and the engines still receive the operators in canonical form
    via the structured fields. bench/span.py llm.price_check wrote
    ``site:bestbuy.com`` inline and got an honest-but-useless empty page.
    """
    # Caller-supplied scope is normalized the same way an inline operator is
    # (bug 134): an agent passes domains=["https://www.nasa.gov/"] and the
    # router's host filter matched it literally -- every doc dropped.
    dom: list[str] = []
    exc: list[str] = []
    for raw, target in ((domains or [], dom), (exclude_domains or [], exc)):
        for entry in raw:
            host = _operator_host(str(entry or ""))
            if host and host not in target:
                target.append(host)

    def _pull(m: re.Match) -> str:
        # "site:a.gov,b.int" is two hosts; a host already listed is not
        # listed twice (riders, iteration 60).
        for piece in (m.group(2) or m.group(3) or "").split(","):
            host = _operator_host(piece)
            target = exc if m.group(1) else dom
            if host and host not in target:
                target.append(host)
        return " "

    cleaned = _SITE_OP_RE.sub(_pull, text)
    cleaned = _DANGLING_BOOL_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, dom, exc


def _name_failure(exc: BaseException) -> bool:
    """A failed DNS lookup (any getaddrinfo error), not a refused dial."""
    import socket

    seen = 0
    while exc is not None and seen < 5:
        if isinstance(exc, socket.gaierror):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


def _markdown_reply(res, plain_ok: bool = False) -> bool:
    """accept_markdown: whether a reply is the markdown the read asked for --
    text/markdown, or (accept_markdown_plain) a text/plain body shaped like
    markdown (a heading or front matter first), as some docs hosts send."""
    ctype = (getattr(res, "content_type", "") or "").lower()
    if "markdown" in ctype:
        return True
    if not plain_ok or "text/plain" not in ctype:
        return False
    head = (getattr(res, "body", "") or "").lstrip()[:4]
    return head.startswith("# ") or head.startswith("---")


def _body_key(body: str) -> tuple:
    return (len(body), hash(body))


def _settle(t: "asyncio.Future") -> None:
    """Done-callback for a background prefetch: a failed speculative fetch
    is the read's problem when (if) it is asked for, never an unretrieved
    exception."""
    if not t.cancelled():
        t.exception()


def _report(obj: Any) -> dict:
    """A warm report as a plain dict, whatever shape the pool handed back.
    Hosts, counts and the session id: a report never holds a cookie value."""
    if isinstance(obj, dict):
        out = dict(obj)
    else:
        to_dict = getattr(obj, "to_dict", None)
        out = dict(to_dict()) if callable(to_dict) else {"ok": bool(getattr(obj, "ok", obj))}
    sid = getattr(obj, "session_id", "") if not isinstance(obj, dict) else ""
    if sid and not out.get("session_id"):
        out["session_id"] = str(sid)  # the pool stamps it on the warmer's report
    return out


class Engine:
    """Owns the ladder, the router, and the provider registry for a process.

    Long-lived by design. The domain profiles, circuit breakers, adaptive rate
    limits, and content cache all accumulate value over a session, and building
    a fresh Engine per request throws every bit of that away.
    """

    def __init__(self, settings: Settings | None = None, *, registry: Registry | None = None):
        self.s = settings or get_settings()
        self.ladder = Ladder(self.s)
        self.registry = registry or Registry()
        self.router = Router(self.ladder, settings=self.s, registry=self.registry)
        if self.s.prefetch_early and self.s.prefetch_top_k > 0:
            self.router.on_first_docs = self._early_prefetch
        # ── Site login: reads of a listed site sign in again when logged out ──
        from .login import install as _install_login

        self.logins = _install_login(self)
        #: Item-level TTL/SWR cache + singleflight for Engine.find_items().
        self._icache: OrderedDict[tuple, tuple[float, list[Item]]] = OrderedDict()
        self._iinflight: dict[tuple, asyncio.Future] = {}
        self._irefreshing: set[tuple] = set()

    # ── fast paths ───────────────────────────────────────────────────────────

    async def search(
        self,
        text: str,
        *,
        intent: str = "web",
        k: int = 10,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        freshness: str = "all",
        allow_expensive: bool = False,
        fresh: bool = False,
        locale: str = "",
    ) -> RouteResult:
        """Ranked documents from a fused multi-provider search.

        ``locale`` ("de-DE") is the language/market of the QUESTION: Bing
        honors it as mkt/setlang, so a German question is searched on the
        German web instead of en-US (iteration 56 -- the agent leg answered
        a German heat-pump question from en.wikipedia).

        ``fresh`` bypasses the ladder's cache for every provider fetch."""
        text, domains, exclude_domains = _extract_operators(
            text, domains, exclude_domains
        )
        s = getattr(self, "s", None)
        if intent == "auto" or (intent == "web" and getattr(s, "auto_intent", False)):
            intent = classify_intent(text)
        effective_locale = locale or _infer_locale(text, domains)
        q = Query(
            text=text,
            intent=intent,  # type: ignore[arg-type]
            k=k,
            domains=domains or [],
            exclude_domains=exclude_domains or [],
            freshness=freshness,  # type: ignore[arg-type]
            **_locale_fields(effective_locale),
        )
        if getattr(getattr(self, "s", None), "prefetch_yield", False):
            # The new search outranks the last one's speculative page
            # downloads: on a slow link they would share its bandwidth.
            for t in list(getattr(self, "_pf_tasks", ())):
                t.cancel()
        sub_qs = (
            decompose_query(text)
            if (s is not None and getattr(s, "query_decompose", True) and intent in ("web", "code", "academic", "forum", "news"))
            else []
        )
        if sub_qs:
            # Fan out original comparative query + focused entity sub-queries in
            # parallel so both sides of "X vs Y" get balanced coverage at the
            # same wall-clock latency, then fuse via RRF + BM25F.
            sub_k = max(4, min(k, 6))
            coros = [self.router.search(q, allow_expensive=allow_expensive, fresh=fresh)] + [
                self.router.search(
                    q.model_copy(update={"text": sq, "k": sub_k}),
                    allow_expensive=allow_expensive,
                    fresh=fresh,
                )
                for sq in sub_qs
            ]
            gathered = await asyncio.gather(*coros, return_exceptions=True)
            if isinstance(gathered[0], BaseException):
                raise gathered[0]
            res = gathered[0]
            extra_lists: dict[str, list[Doc]] = {"_primary": list(res.docs)}
            for idx_sq, sub_res in enumerate(gathered[1:], 1):
                if isinstance(sub_res, BaseException) or not getattr(sub_res, "docs", None):
                    continue
                extra_lists[f"_sub{idx_sq}"] = list(sub_res.docs)
                for u in sub_res.used:
                    if u not in res.used:
                        res.used.append(u)
            if len(extra_lists) > 1:
                from .fuse import fuse as _fuse

                max_dom = 0 if q.domains else int(getattr(s, "max_per_domain", 3) or 0)
                res.docs = _fuse(
                    extra_lists,
                    limit=k,
                    query=text if getattr(s, "hybrid_rerank", True) else "",
                    max_per_domain=max_dom,
                )
        else:
            res = await self.router.search(q, allow_expensive=allow_expensive, fresh=fresh)
        # Low-recall query relaxation: if a long natural-language query (>=10 words)
        # or an over-constrained quoted/5+-word query returned thin results (<3 docs),
        # run one distilled/unquoted fallback pass and merge unique docs.
        if (
            len(res.docs) < 3
            and getattr(s, "query_distill_fallback", True)
        ):
            relaxed = distill_keywords(text) if len(text.split()) >= 10 else relax_query(text)
            if relaxed and relaxed.lower() != text.lower():
                try:
                    q2 = q.model_copy(update={"text": relaxed})
                    res2 = await self.router.search(q2, allow_expensive=allow_expensive, fresh=fresh)
                    if res2.docs:
                        seen_u = {d.url for d in res.docs}
                        merged_docs = list(res.docs) + [d for d in res2.docs if d.url not in seen_u]
                        res.docs = merged_docs[:k]
                        for u in res2.used:
                            if u not in res.used:
                                res.used.append(u)
                except Exception:  # noqa: BLE001
                    pass
        gate = float(getattr(getattr(self, "s", None), "relevance_gate", 0) or 0)
        if gate > 0:
            res = _relevance_gate(q, res, gate)
        self._prefetch(res)
        self._preconnect(res)
        return res

    async def search_and_read(
        self,
        text: str,
        *,
        intent: str = "auto",
        k: int = 8,
        read_top_k: int = 3,
        max_passage_chars: int = 1500,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        freshness: str = "all",
        allow_expensive: bool = False,
        fresh: bool = False,
        locale: str = "",
    ) -> RouteResult:
        """One-shot search + parallel read + BM25 query-focused passage extraction.

        Returns a :class:`RouteResult` where the top ``read_top_k`` documents
        already carry compact, query-focused passages in ``doc.text``, saving
        multiple sequential LLM tool turns and 5-15x input tokens.
        """
        from .extract import extract_passages

        res = await self.search(
            text,
            intent=intent,
            k=k,
            domains=domains,
            exclude_domains=exclude_domains,
            freshness=freshness,
            allow_expensive=allow_expensive,
            fresh=fresh,
            locale=locale,
        )
        n_read = max(0, min(int(read_top_k), len(res.docs), 8))
        if n_read <= 0:
            return res
        targets = res.docs[:n_read]
        fetched = await self.read_many([d.url for d in targets])
        for doc, got in zip(targets, fetched):
            if isinstance(got, BaseException) or not getattr(got, "text", ""):
                continue
            doc.text = extract_passages(got.text, text, max_chars=max_passage_chars)
            doc.fetched_via = got.fetched_via
            doc.meta["passages"] = True
        return res

    def _preconnect(self, res: RouteResult) -> None:
        """preconnect_top_k: open a connection to the hosts of the top results
        the prefetch does not download, by GETting their robots.txt on the
        shared pool (~1 KB; loads the robots entry when it is missing). A read
        that follows skips the TCP+TLS setup -- most of a read's cost on a
        slow, high-latency link -- and this costs too few bytes to skip there."""
        n = int(getattr(getattr(self, "s", None), "preconnect_top_k", 0) or 0)
        if n <= 0:
            return
        from urllib.parse import urlsplit

        from .leanread import lean_target

        skip = int(getattr(self.s, "prefetch_top_k", 0) or 0)
        seen: set[str] = set()
        for i, doc in enumerate(res.docs[:n]):
            url = getattr(doc, "url", "")
            lean = lean_target(url, self.s) if url else None
            if lean is not None:
                url = lean[0][0] if isinstance(lean[0], tuple) else lean[0]
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.netloc:
                continue
            origin = f"{parts.scheme}://{parts.netloc}"
            if origin in seen:
                continue
            seen.add(origin)
            if i < skip:
                continue  # the prefetch already connects there
            t = asyncio.ensure_future(self._warm_origin(origin, url))
            self.router._background.add(t)
            t.add_done_callback(self.router._background.discard)
            t.add_done_callback(_settle)

    def _early_prefetch(self, provider, docs) -> None:
        """prefetch_early: the first provider to answer is usually the one
        whose top hit leads the fused ranking (the generalist); start that
        page now, while the fan-out waits out its deadline. Only a
        generalist's hit: a specialist's top result rarely leads."""
        if provider.name not in self.router.GENERALISTS or not docs:
            return
        from .router import RouteResult

        self._prefetch(RouteResult(docs=list(docs[:1])))

    def _prefetch(self, res: RouteResult) -> None:
        """prefetch_top_k: start fetching the top results' pages in the
        background, so the read an agent issues next for one of them joins
        that fetch (ladder singleflight) or hits the content cache instead
        of starting a cold climb after the search returns."""
        k = int(getattr(getattr(self, "s", None), "prefetch_top_k", 0) or 0)
        if k <= 0:
            return
        floor = float(getattr(self.s, "prefetch_min_kbps", 0) or 0)
        kbps = getattr(self.ladder, "link_kbps", None)
        if floor > 0 and kbps is not None and kbps < floor:
            # A slow link: a speculative page download (often 1 MB) would
            # hold the pipe the agent's next search needs.
            return
        for doc in res.docs[:k]:
            url = getattr(doc, "url", "")
            if not url:
                continue
            from .leanread import lean_target

            lean = lean_target(url, self.s)
            if lean is not None:
                # Warm what the read will actually fetch.
                urls = lean[0] if isinstance(lean[0], tuple) else (lean[0],)
                coro = asyncio.gather(*(self.ladder.fetch(u) for u in urls),
                                      return_exceptions=True)
            elif getattr(self.s, "prefetch_extract", False):
                coro = self._prefetch_doc(url)
            else:
                coro = self.ladder.fetch(url)
            t = asyncio.ensure_future(coro)
            pf = self.__dict__.setdefault("_pf_tasks", set())
            pf.add(t)
            t.add_done_callback(pf.discard)
            if getattr(self.s, "prefetch_extract", False):
                pending = self.__dict__.setdefault("_prefetching", {})
                pending[url] = t
                t.add_done_callback(lambda _t, u=url: pending.pop(u, None))
            self.router._background.add(t)
            t.add_done_callback(self.router._background.discard)
            t.add_done_callback(_settle)

    async def _warm_origin(self, origin: str, url: str) -> None:
        info = await self.ladder.robots.check(url)
        if info.reason != "robots_pending":
            # Rules already known (memory or the robots store): the load that
            # would have connected does not run, so connect with a tiny GET.
            await self.ladder._raw_get(origin + "/robots.txt")

    async def search_many(
        self, texts: list[str], *, intent: str = "web", k: int = 10, **kw: Any,
    ) -> list[RouteResult | Exception]:
        """Several searches at once: each its own fan-out, at most
        ``search_many_concurrency`` in flight (a whole wave at once draws a
        SERP wall). An agent that can only call one tool at a time otherwise
        pays N fan-outs back to back. Results keep the input order; a failed
        search is its exception, never the whole batch's."""
        gate = asyncio.Semaphore(max(1, int(getattr(self.s, "search_many_concurrency", 3) or 1)))

        async def one(text: str):
            async with gate:
                return await self.search(text, intent=intent, k=k, **kw)

        return list(await asyncio.gather(*(one(t) for t in texts), return_exceptions=True))

    async def search_stream(
        self,
        text: str,
        *,
        intent: str = "web",
        k: int = 10,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        freshness: str = "all",
        allow_expensive: bool = False,
        locale: str = "",
    ):
        """:meth:`search`, yielding a fused ranking as each provider lands."""
        text, domains, exclude_domains = _extract_operators(
            text, domains, exclude_domains
        )
        effective_locale = locale or _infer_locale(text, domains)
        q = Query(
            text=text,
            intent=intent,  # type: ignore[arg-type]
            k=k,
            domains=domains or [],
            exclude_domains=exclude_domains or [],
            freshness=freshness,  # type: ignore[arg-type]
            **_locale_fields(effective_locale),
        )
        async for res in self.router.search_stream(q, allow_expensive=allow_expensive):
            yield res

    async def find_people(
        self, *, company: str = "", name: str = "", location: str = "",
        limit: int = 10, locale: str = "", fresh: bool = False,
    ) -> PeopleResult:
        """Discover public profiles and verify identity/employment on each page."""
        from .people import find_people

        return await find_people(
            self, company=company, name=name, location=location,
            limit=limit, locale=locale, fresh=fresh,
        )

    async def find_items(
        self, text: str, *, domains: list[str] | None = None, k: int = 10,
        use_browser: bool = False, locale: str = "", fresh: bool = False,
    ) -> list[Item]:
        """Normalized, deduplicated marketplace listings for a product query.

        Uses item-level TTL/SWR caching and singleflight coalescing so
        concurrent or repeated lookups return in <1 ms instead of re-scraping.
        Falls back to the browser-backed extractor only when the cheap path
        finds nothing, so the common case never pays for Chromium.
        """
        from .net.ladder import _FETCH_SESSION

        s = getattr(self, "s", None)
        icache = self.__dict__.setdefault("_icache", OrderedDict())
        iinflight = self.__dict__.setdefault("_iinflight", {})
        irefreshing = self.__dict__.setdefault("_irefreshing", set())
        text, domains, _exc = _extract_operators(text, domains, None)
        effective_locale = locale or _infer_locale(text, domains)
        ttl = float(getattr(s, "items_cache_ttl_s", 300.0) or 0.0) if s is not None else 0.0
        swr = float(getattr(s, "items_cache_swr_s", 600.0) or 0.0) if s is not None else 0.0
        sf_on = bool(getattr(s, "singleflight", True)) if s is not None else False
        norm_text = " ".join(_without_locale_cues(text, effective_locale).lower().split())
        ikey = (
            norm_text,
            tuple(sorted(d.lower() for d in (domains or ()))),
            effective_locale.lower(),
            bool(use_browser),
            _FETCH_SESSION.get(),
        )
        if not fresh and ttl > 0:
            hit = icache.get(ikey)
            now = time.monotonic()
            if hit is not None:
                exp, cached_items = hit
                if exp > now:
                    icache.move_to_end(ikey)
                    return [it.model_copy(update={"price": it.price.model_copy(), "meta": dict(it.meta)}) for it in cached_items[:k]]
                if swr > 0 and exp + swr > now:
                    icache.move_to_end(ikey)
                    if ikey not in irefreshing:
                        irefreshing.add(ikey)

                        async def _bg_refresh() -> None:
                            try:
                                refreshed = await self._find_items_uncached(
                                    text, domains=domains, k=max(k, len(cached_items)),
                                    use_browser=use_browser, effective_locale=effective_locale,
                                )
                                if refreshed:
                                    self._icache_put(ikey, refreshed, ttl)
                            except Exception:  # noqa: BLE001
                                pass
                            finally:
                                irefreshing.discard(ikey)

                        t = asyncio.ensure_future(_bg_refresh())
                        self.router._background.add(t)
                        t.add_done_callback(self.router._background.discard)
                    return [it.model_copy(update={"price": it.price.model_copy(), "meta": dict(it.meta)}) for it in cached_items[:k]]

        if not fresh and sf_on:
            while (fut := iinflight.get(ikey)) is not None:
                await asyncio.wait({fut})
                if not fut.cancelled():
                    return [it.model_copy(update={"price": it.price.model_copy(), "meta": dict(it.meta)}) for it in fut.result()[:k]]
            fut = asyncio.get_running_loop().create_future()
            iinflight[ikey] = fut
        else:
            fut = None

        try:
            out = await self._find_items_uncached(
                text, domains=domains, k=k, use_browser=use_browser,
                effective_locale=effective_locale,
            )
        except asyncio.CancelledError:
            if fut is not None:
                fut.cancel()
            raise
        except BaseException as exc:
            if fut is not None and not fut.done():
                fut.set_exception(exc)
                fut.exception()
            raise
        finally:
            if fut is not None:
                iinflight.pop(ikey, None)

        if fut is not None and not fut.done():
            fut.set_result(out)
        if ttl > 0 and out:
            self._icache_put(ikey, out, ttl)
        return out

    def _icache_put(self, key: tuple, items: list[Item], ttl: float) -> None:
        icache = self.__dict__.setdefault("_icache", OrderedDict())
        icache[key] = (
            time.monotonic() + ttl,
            [it.model_copy(update={"price": it.price.model_copy(), "meta": dict(it.meta)}) for it in items],
        )
        icache.move_to_end(key)
        while len(icache) > 128:
            icache.popitem(last=False)

    async def _find_items_uncached(
        self, text: str, *, domains: list[str] | None, k: int,
        use_browser: bool, effective_locale: str,
    ) -> list[Item]:
        from .fuse import merge_items

        q = Query(
            text=_without_locale_cues(text, effective_locale),
            intent="shopping",
            k=k,
            domains=domains or [],
            **_locale_fields(effective_locale),
        )
        budget = float(getattr(self.s, "items_timeout_s", 30.0) or 30.0)
        deadline = time.monotonic() + budget
        ctx = ProviderContext(
            ladder=self.ladder, settings=self.s,
            session_id=self.ladder.session_id, router=self.router,
            extra={"items_deadline": deadline},
        )

        async def call_bounded(provider) -> list[Item]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProviderError("marketplace", f"find_items deadline exceeded ({budget:.0f}s)")
            task = asyncio.ensure_future(provider.find_items(q, ctx))
            try:
                done, _pending = await asyncio.wait({task}, timeout=remaining)
            except asyncio.CancelledError:
                task.cancel()
                task.add_done_callback(lambda t: t.cancelled() or t.exception())
                raise
            if task in done:
                return task.result()
            # Do not wait for a browser's cancellation to unwind: that cleanup
            # can take as long as the navigation timeout. The callback consumes
            # its eventual result/exception and the warm lease still releases.
            task.cancel()
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
            raise ProviderError("marketplace", f"find_items deadline exceeded ({budget:.0f}s)")

        items: list[Item] = []
        failures: list[str] = []
        answered = False
        provider = self.registry.get("marketplace") or MarketplaceItems()
        try:
            items = await call_bounded(provider)
            answered = True
        except NotFound:
            # A conclusively missing target needs no rendered retry of the same
            # stale discovery candidates. Preserve the terminal 404 for callers.
            raise
        except Exception as exc:  # noqa: BLE001 -- the refusal is kept, see below
            failures.append(f"{type(exc).__name__}: {str(exc)[:200]}")

        if not items and (use_browser or self.s.max_tier >= 2):
            fallback = self.registry.get("sidecar_listings") or SidecarListings()
            try:
                items = await call_bounded(fallback)
                answered = True
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{type(exc).__name__}: {str(exc)[:200]}")

        # A path that ANSWERED with nothing is an honest empty even when the
        # other path refused (bug 132, bug 120's second edge).
        if not items and failures and not answered:
            # Every path that ran refused and nothing answered: that is the
            # provider's refusal, not "no listings" (bug 120 -- bug 61's
            # "all product pages failed" was swallowed here into [] and the
            # tool, the API and the CLI all reported an honest empty).
            raise ProviderError("marketplace", "; ".join(failures)[:400])
        return merge_items([it for it in items if it.price.amount is not None])[:k]

    async def find_local_items(
        self, text: str, *, city: str = "", k: int = 20,
    ) -> list[Item]:
        """Classified listings from Facebook Marketplace.

        Kept separate from :meth:`find_items` rather than folded into it,
        because the two answer different questions. That one asks "what does
        this product cost", and merges offers for one SKU across retailers into
        a single row. This one asks "what is for sale near me", where every
        result is a distinct second-hand object that must never merge with
        another -- two "Kayak" listings in one city are two kayaks.

        Browser-only and geolocated, so ``city`` matters: without one Facebook
        answers against the exit IP, which for a hosted container is some
        datacentre's metro rather than the user's.
        """
        provider = self.registry.get("facebook_marketplace") or FacebookMarketplace()
        # Same instance, not a fresh one: the provider keeps per-process state
        # the next call benefits from -- the observed session gate, the
        # session-search-broken flag, and circuit-breaker health. A throwaway
        # here would re-prove the gate on every query. But ``city`` is NOT that
        # state -- it is this query's geo -- so set it UNCONDITIONALLY: the old
        # ``if city:`` guard let an empty-city call inherit the previous call's
        # city and silently search the wrong metro (bug 49). An empty city is
        # the honest "answer against the exit IP" request.
        ctx = ProviderContext(
            ladder=self.ladder, settings=self.s,
            session_id=self.ladder.session_id, router=self.router,
        )
        if isinstance(provider, FacebookMarketplace):
            # Pass city per-call instead of mutating provider.city on the
            # shared singleton (concurrent /marketplace calls raced on it).
            return await provider.find_items(
                Query(text=text, intent="shopping", k=k), ctx, city=city
            )
        provider.city = city
        return await provider.find_items(  # type: ignore[attr-defined]
            Query(text=text, intent="shopping", k=k), ctx
        )

    async def fetch(self, url: str, **kw: Any):
        """Retrieve one URL through the acquisition ladder."""
        return await self.ladder.fetch(url, **kw)

    async def read(
        self, url: str, *, profile_depth: str = "summary",
        max_pages: int | None = None, max_entries: int | None = None,
    ) -> Doc:
        """Fetch and extract a document; optionally deepen a public profile read."""
        depth = " ".join((profile_depth or "summary").strip().lower().split())
        if depth != "summary":
            from .profiles import read_public_profile

            return await read_public_profile(
                self, url, depth=depth, max_pages=max_pages, max_entries=max_entries,
            )
        thin = float(getattr(getattr(self, "s", None), "thin_read_memo_s", 0) or 0)
        if thin <= 0:
            return await self._read_walled(url)
        # thin_read_memo_s: a near-empty read (a JS shell no reachable tier
        # renders) is never page-cached, so each repeat fetched the same
        # shell again; within the TTL a repeat gets a copy of that Doc.
        memo = self.__dict__.setdefault("_thin", {})
        hit = memo.get(url)
        if hit is not None and hit[0] > time.monotonic():
            return hit[1].model_copy()
        doc = await self._read_walled(url)
        if len((doc.text or "").strip()) < 200:
            if len(memo) > 4096:
                memo.clear()
            memo[url] = (time.monotonic() + thin, doc.model_copy())
        return doc

    async def _read_walled(self, url: str) -> Doc:
        ttl = float(getattr(getattr(self, "s", None), "blocked_read_memo_s", 0) or 0)
        from .errors import Blocked

        memo = self.__dict__.setdefault("_walled", {}) if ttl > 0 else None
        if memo is not None:
            hit = memo.get(url)
            if hit is not None and hit[0] > time.monotonic():
                raise hit[1]
        try:
            return await self._read_swr(url)
        except Blocked as exc:
            if getattr(getattr(self, "s", None), "archive_fallback", False):
                archived = await self._archive_read(url)
                if archived is not None:
                    return archived
            if memo is not None:
                if len(memo) > 4096:
                    memo.clear()
                memo[url] = (time.monotonic() + ttl, exc)
            raise

    async def _archive_read(self, url: str) -> Doc | None:
        """Zero-block archival fallback (Wayback Machine Availability API):
        when a target origin walls our egress at every tier, serve its most
        recent public 200 snapshot instead of failing the read."""
        import urllib.parse

        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return None
        if parts.hostname in ("127.0.0.1", "localhost", "::1") or parts.hostname.endswith(".local"):
            return None
        api = f"https://archive.org/wayback/available?url={urllib.parse.quote(url, safe='')}"
        try:
            meta_res = await self.ladder.fetch(api, max_tier=0)
            data = json.loads(meta_res.body or "{}")
            snap = ((data.get("archived_snapshots") or {}).get("closest") or {})
            snap_url = snap.get("url") or ""
            if not snap.get("available") or not snap_url.startswith("http"):
                return None
            if snap_url.startswith("http://"):
                snap_url = "https://" + snap_url[7:]
            page_res = await self.ladder.fetch(snap_url, max_tier=1)
            if not (page_res.body or "").strip():
                return None
            doc = await self._extract(url, page_res.body)
            if len((doc.text or "").strip()) < 100:
                return None
            doc.fetched_via = "wayback"
            doc.meta["archive_url"] = snap_url
            doc.meta["archive_timestamp"] = str(snap.get("timestamp") or "")
            return doc
        except Exception:  # noqa: BLE001
            return None

    async def _read_swr(self, url: str) -> Doc:
        swr = float(getattr(getattr(self, "s", None), "page_swr_s", 0) or 0)
        if swr <= 0:
            return await self._read_or_doi(url)
        from .net.ladder import SERP_SWR

        # page_swr_s: an expired cached page answers now (via "cache-stale")
        # and is refetched in the background, as SERPs are under serp_swr_s.
        tok = SERP_SWR.set(swr)
        try:
            return await self._read_or_doi(url)
        finally:
            SERP_SWR.reset(tok)

    async def _read_or_doi(self, url: str) -> Doc:
        """doi_fallback: a read that fails (a publisher's 403 at every tier,
        a JS shell) or comes back near-empty, of a URL whose path names a
        DOI, answers with the paper's Crossref/OpenAlex record (metadata +
        abstract) instead. Pages that read fine never pay for it."""
        if not getattr(getattr(self, "s", None), "doi_fallback", False):
            return await self._read(url)
        from .leanread import doi_in_url

        doi = doi_in_url(url)
        if doi is None and getattr(self.s, "doi_ssrn", False):
            m = re.search(r"^https?://(?:papers|ssrn)\.ssrn\.com/.*[?&](?:abstract_?id)=([0-9]{4,9})", url, re.I)
            doi = f"10.2139/ssrn.{m.group(1)}" if m else None
        if doi is None:
            return await self._read(url)
        # doi_direct_memo: a URL whose page failed (or read near-empty) and
        # whose record answered goes straight to the record for cache_ttl_s
        # -- the wall is not climbed again on every repeat read.
        memo = self.__dict__.setdefault("_doi_direct", {}) if getattr(
            self.s, "doi_direct_memo", False) else None
        if memo is not None and memo.get(url, 0.0) > time.monotonic():
            rec = await self._doi_record(url, doi)
            if rec is not None:
                return rec
            memo.pop(url, None)

        def remember():
            if memo is not None:
                if len(memo) > 4096:
                    memo.clear()
                memo[url] = time.monotonic() + float(getattr(self.s, "cache_ttl_s", 3600) or 0)

        try:
            doc = await self._read(url)
        except Exception as exc:  # noqa: BLE001 -- re-raised when no record
            rec = await self._doi_record(url, doi)
            if rec is None:
                raise exc
            remember()
            return rec
        if len((doc.text or "").strip()) >= 200:
            return doc
        rec = await self._doi_record(url, doi)
        if rec is not None:
            remember()
        return rec if rec is not None else doc

    async def _doi_record(self, url: str, doi: str) -> Doc | None:
        from .leanread import doi_candidates

        for lean_url, build in doi_candidates(doi):
            urls = lean_url if isinstance(lean_url, tuple) else (lean_url,)
            try:
                parts = await asyncio.gather(*(self.ladder.fetch(u) for u in urls))
            except Exception:  # noqa: BLE001 -- the next candidate
                continue
            if any(getattr(r, "status", 200) != 200 for r in parts):
                continue
            built = build(*(r.body or "" for r in parts))
            if built is not None:
                return Doc(url=url, title=built[0], text=built[1], fetched_via=f"{parts[0].via}+doi")
        return None

    async def _read(self, url: str) -> Doc:
        lean = await self._lean_read(url)
        if lean is not None:
            return lean
        inflight = getattr(self, "_prefetching", {}).get(url)
        if inflight is not None:
            # Its extraction is already running: wait for it, not a second one.
            await asyncio.wait([inflight])
        md = bool(getattr(self.s, "accept_markdown", False))
        redir = bool(getattr(self.s, "redirect_memo", False))
        target = self._redirect_target(url) if redir else None
        if target is None and url.startswith("http://") and getattr(self.s, "https_upgrade", False):
            # https_upgrade: nearly every http:// origin answers with a
            # redirect to https -- ask https first; a miss reads as asked.
            target = "https://" + url[len("http://"):]
        res = None
        if target is not None:
            # redirect_memo: this origin moved the path before -- go straight
            # to where it went. Any miss reads the URL as asked, and forgets.
            try:
                res = await self._page_fetch(target, md)
                if getattr(res, "status", 200) != 200:
                    res = None
            except Exception as exc:  # noqa: BLE001 -- the original URL decides
                if (getattr(self.s, "upgrade_dns_final", False)
                        and _name_failure(exc)
                        and urlsplit(target).hostname == urlsplit(url).hostname):
                    # upgrade_dns_final: the name did not resolve -- the URL
                    # as asked has the same name, and its lookup can only
                    # fail the same way (a dead zone cost 2.8 s + 1.5 s).
                    raise
                res = None
            if res is None:
                self._redirect_forget(url)
                target = None
        fetched = target or url
        if res is None:
            res = await self._page_fetch(url, md)
        final = res.final_url or fetched
        if redir:
            self._redirect_learn(fetched, final)
        if md and _markdown_reply(res, getattr(self.s, "accept_markdown_plain", False)):
            from .leanread import markdown_build

            built = markdown_build(final)(res.body or "")
            if built is not None:
                return Doc(url=final, title=built[0], text=built[1],
                           fetched_via=f"{res.via}+md")
            # A stub ("Continue to <link>", a near-empty page): the HTML
            # read decides, never an extraction of the stub.
            res = await self._read_fetch(fetched)
            final = res.final_url or fetched
            if redir:
                self._redirect_learn(fetched, final)
        if getattr(self.s, "lean_md_alternate", False) or getattr(self.s, "lean_edit_link", False):
            self._learn_alternate(final, res.body, alias=url)
        from .net.ladder import _FETCH_SESSION

        memo = getattr(self, "_read_memo", None)
        if memo:
            memo_key = (_FETCH_SESSION.get() or "", final)
            hit = memo.get(memo_key)
            if hit is not None and hit[0] == _body_key(res.body):
                doc = hit[1].model_copy()
                doc.fetched_via = res.via
                return doc
        if getattr(self.s, "youtube_watch_details", False):
            from .leanread import youtube_watch_details

            yt = youtube_watch_details(final, res.body or "")
            if yt is not None:
                doc = Doc(url=final, title=yt[0], text=yt[1], fetched_via=res.via)
                if getattr(self.s, "read_memo", False):
                    self._memo_put(final, res.body, doc)
                return doc
        doc = await self._extract(final, res.body)
        if getattr(self.s, "read_links", False):
            # read_links: extraction drops every link; hand the reader the
            # page's own (citations, pagination, "next") so it can follow.
            from .paging import page_links

            links = page_links(res.body or "", final,
                               int(getattr(self.s, "read_links_max", 40) or 0))
            if links:
                doc.meta["links"] = links
        via = res.via
        if getattr(self.s, "thin_heavy_rescue", False):
            doc, via = await self._thin_heavy(fetched, final, res, doc)
        if getattr(self.s, "read_memo", False):
            self._memo_put(final, res.body, doc)
        doc.fetched_via = via
        return doc

    async def _thin_heavy(self, fetched: str, final: str, res, doc: Doc):
        """thin_heavy_rescue: a large 200 body that extracts to almost nothing.

        The classifier measures visible text, and a script-built page's footer
        clears its floor: a megabyte of application data reads as an "ok" page
        of 170 characters and nothing climbs. Extraction is the first place
        that knows the read came out empty, so the one browser pass is asked
        for here. The longer text wins; the outcome is stamped either way so a
        caller can tell an honest thin page from one nobody tried to render.
        """
        max_chars = int(getattr(self.s, "thin_heavy_max_chars", 300) or 0)
        min_bytes = int(getattr(self.s, "thin_heavy_min_bytes", 200_000) or 0)
        body = res.body or ""
        chars = len((doc.text or "").strip())
        if chars >= max_chars or len(body) < min_bytes or getattr(res, "rendered", False):
            return doc, res.via
        # Stamped whether or not a browser pass is allowed: "<chars>/<bytes>".
        stamp = f"{chars}/{len(body)}"
        doc.meta["thin_body"] = stamp
        if getattr(res, "tier", 0) >= 2 or int(getattr(self.s, "max_tier", 2)) < 2:
            return doc, res.via
        try:
            # force_tier: tier 0 called this page ok, so nothing would climb
            # on its own and `rendered` alone never reaches the browser.
            res2 = await self.ladder.fetch(fetched, rendered=True, use_cache=False, force_tier=2)
            doc2 = await self._extract(res2.final_url or final, res2.body)
        except Exception as exc:  # noqa: BLE001 -- the thin read stands
            doc.meta["thin_heavy"] = f"rescue_failed:{type(exc).__name__}"
            self.ladder._bump("thin_heavy_failed")
            return doc, res.via
        if len(doc2.text or "") > max(len(doc.text or ""), max_chars):
            doc2.meta["thin_heavy"] = "rescued"
            doc2.meta["thin_body"] = stamp
            self.ladder._bump("thin_heavy_rescued")
            return doc2, res2.via
        doc.meta["thin_heavy"] = "still_thin"
        self.ladder._bump("thin_heavy_still_thin")
        return doc, res.via

    async def _page_fetch(self, url: str, md: bool):
        budget = int(getattr(self.s, "pdf_read_budget", 0) or 0)
        if budget > 0:
            from .net.ladder import PDF_CHAR_BUDGET

            btok = PDF_CHAR_BUDGET.set(budget)
            try:
                return await self._page_fetch_md(url, md)
            finally:
                PDF_CHAR_BUDGET.reset(btok)
        return await self._page_fetch_md(url, md)

    async def _page_fetch_md(self, url: str, md: bool):
        if not md:
            return await self._read_fetch(url)
        from .net.ladder import ACCEPT_MD

        tok = ACCEPT_MD.set(True)
        try:
            return await self._read_fetch(url)
        finally:
            ACCEPT_MD.reset(tok)

    # ── redirect_memo ────────────────────────────────────────────────────────
    #: rules kept per origin (newest first)
    REDIRECT_RULES_MAX = 8

    def _redirects(self) -> dict:
        store = getattr(self, "_redir_map", None)
        if store is None:
            path = Path(self.s.state_dir) / "redirects.json"
            try:
                store = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(store, dict):
                    store = {}
            except (OSError, ValueError):
                store = {}
            self._redir_map = store
        return store

    def _redirects_save(self) -> None:
        path = Path(self.s.state_dir) / "redirects.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps(self._redirects()), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass

    def _redirect_target(self, url: str) -> str | None:
        """Where this URL went last time its origin redirected this path
        prefix (chains followed, at most three hops)."""
        store = self._redirects()
        if not store:
            return None
        once = bool(getattr(self.s, "redirect_host_once", False))
        cur = url
        for _ in range(3):
            p = urlsplit(cur)
            origin = f"{p.scheme}://{p.netloc}".lower()
            rules = store.get(origin) or []
            for old, new, seen in sorted(rules, key=lambda r: -len(r[0])):
                if not p.path.startswith(old):
                    continue
                if seen < 2 and not (once and old == "/" and urlsplit(new).path == "/"):
                    continue  # one read is an anecdote (a single page's rename);
                    # a whole-host move (apex -> www, golang.org -> go.dev) is not
                if new.lower().startswith(origin + "/") and p.path.startswith(new[len(origin):]):
                    continue  # an inserted prefix (/en-US/) the path already has
                cur = new + p.path[len(old):] + (f"?{p.query}" if p.query else "")
                break
            else:
                break
        return cur if cur != url else None

    def _redirect_learn(self, url: str, final: str) -> None:
        """A redirect that kept the path's tail (and the query) is a prefix
        move: /dev/peps/pep-8/ -> peps.python.org/pep-8/. Anything else (a
        login wall, a homepage bounce) teaches nothing."""
        if not final or final == url:
            return
        a, b = urlsplit(url), urlsplit(final)
        if a.query != b.query or b.scheme not in ("http", "https") or not b.netloc:
            return
        if a.path.endswith("/") != b.path.endswith("/"):
            return  # a slash normalisation, not a move
        sa, sb = a.path.rstrip("/").split("/"), b.path.rstrip("/").split("/")
        n = 0
        while n < min(len(sa), len(sb)) and sa[-1 - n] == sb[-1 - n] and sa[-1 - n]:
            n += 1
        if n == 0:
            return
        old = "/".join(sa[:-n]) + "/"
        new = f"{b.scheme}://{b.netloc}" + "/".join(sb[:-n]) + "/"
        key = f"{a.scheme}://{a.netloc}".lower()
        if f"{key}{old}" == new.lower():
            return
        store = self._redirects()
        rules = store.get(key, [])
        same = [r for r in rules if r[0] == old and r[1] == new]
        prev_seen = same[0][2] if same else 0
        if prev_seen >= 2:
            return  # rule is already active and persisted on disk
        seen = prev_seen + 1  # a different target restarts the count
        rules = [r for r in rules if r[0] != old]
        if len(store) >= 1024 and key not in store:
            store.pop(next(iter(store)))
        store[key] = ([[old, new, seen]] + rules)[:self.REDIRECT_RULES_MAX]
        self._redirects_save()

    def _redirect_forget(self, url: str) -> None:
        p = urlsplit(url)
        key = f"{p.scheme}://{p.netloc}".lower()
        rules = self._redirects().get(key) or []
        keep = [r for r in rules if not p.path.startswith(r[0])]
        if len(keep) != len(rules):
            self._redirects()[key] = keep
            self._redirects_save()

    def _memo_put(self, url: str, body: str, doc: Doc) -> None:
        from .net.ladder import _FETCH_SESSION

        memo = getattr(self, "_read_memo", None)
        if memo is None:
            memo = self._read_memo = OrderedDict()
        key = (_FETCH_SESSION.get() or "", url)
        memo[key] = (_body_key(body), doc.model_copy())
        memo.move_to_end(key)
        while len(memo) > self.READ_MEMO_MAX:
            memo.popitem(last=False)

    async def read_many(self, urls: list[str]) -> list[Doc | Exception]:
        """Several reads at once, at most ``read_many_concurrency`` in flight.
        An agent that can only call one tool at a time otherwise pays N page
        downloads back to back. Input order kept; a failed read is its
        exception, never the whole batch's."""
        gate = asyncio.Semaphore(max(1, int(getattr(self.s, "read_many_concurrency", 4) or 1)))

        async def one(url: str):
            async with gate:
                return await self.read(url)

        return list(await asyncio.gather(*(one(u) for u in urls), return_exceptions=True))

    async def _lean_read(self, url: str) -> Doc | None:
        """lean_read_*: read a page through its site's lean representation
        (searchio.leanread). Any miss -- no rewrite, a failed fetch, a body
        the rewrite does not recognise -- is None: the normal read runs."""
        from .leanread import lean_targets

        targets = lean_targets(url, getattr(self, "s", None))
        s = getattr(self, "s", None)
        if not targets and (getattr(s, "lean_md_alternate", False)
                            or getattr(s, "lean_edit_link", False)):
            targets = self._alt_targets(url)
        if not targets:
            return None
        # lean_miss_memo: a URL whose every candidate answered definitively
        # without a document (a 404 README.md, an arXiv paper with no HTML)
        # skips the lean attempt for cache_ttl_s -- otherwise each repeat
        # read pays that dead round trip before its cached page.
        memo = self.__dict__.setdefault("_lean_miss", {}) if getattr(
            s, "lean_miss_memo", False) else None
        if memo is not None and memo.get(url, 0.0) > time.monotonic():
            return None
        definitive = True
        for lean_url, build in targets:
            # A tuple is several parts of one document, fetched together.
            urls = lean_url if isinstance(lean_url, tuple) else (lean_url,)
            try:
                parts = await asyncio.gather(*(self.ladder.fetch(u) for u in urls))
            except Exception as exc:  # noqa: BLE001 -- the next candidate, then the page
                if not _LEAN_GONE.search(str(exc)):
                    definitive = False  # transient: try the lean form next time
                continue
            if any(getattr(r, "status", 200) != 200 for r in parts):
                continue
            res = parts[0]
            bodies = tuple(r.body or "" for r in parts)
            cut = int(getattr(s, "read_offloop_bytes", 32768) or 0)
            if cut > 0 and sum(len(b) for b in bodies) >= cut:
                built = await asyncio.to_thread(build, *bodies)
            else:
                built = build(*bodies)
            if built is None:
                continue
            title, text = built
            return Doc(url=url, title=title, text=text, fetched_via=f"{res.via}+lean")
        if memo is not None and definitive:
            if len(memo) > 4096:
                memo.clear()
            memo[url] = time.monotonic() + float(getattr(s, "cache_ttl_s", 3600) or 0)
        return None

    def _alt_store(self):
        store = self.__dict__.get("_alts")
        if store is None:
            from .leanread import AltStore

            store = self._alts = AltStore(self.s.state_dir / "md_alternates.json")
        return store

    def _alt_targets(self, url: str) -> list:
        from urllib.parse import urlsplit

        from .leanread import apply_edit_rule, apply_template, markdown_build, _source_build

        host = urlsplit(url).netloc.lower()
        rule = self._alt_store().get(host)
        name = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]
        if isinstance(rule, str) and getattr(self.s, "lean_md_alternate", False):
            lean = apply_template(rule, url)
            return [(lean, markdown_build(name))] if lean else []
        if isinstance(rule, dict) and getattr(self.s, "lean_edit_link", False):
            build = _source_build(name)
            return [(u, build) for u in apply_edit_rule(rule, url)]
        return []

    def _learn_alternate(self, url: str, body: str, alias: str = "") -> None:
        """lean_md_alternate / lean_edit_link: remember the host's lean rule
        -- under the requested host too when a redirect kept the path
        (vitejs.dev -> vite.dev), or later reads there would never use it."""
        from urllib.parse import urlsplit

        hosts = [urlsplit(url).netloc.lower()]
        a, f = urlsplit(alias or url), urlsplit(url)
        if a.netloc.lower() != hosts[0] and a.path.rstrip("/") == f.path.rstrip("/"):
            hosts.append(a.netloc.lower())
        for host in hosts:
            self._learn_for(host, url, body)

    def _learn_for(self, host: str, url: str, body: str) -> None:
        from .leanread import alternate_template, markdown_alternate

        if getattr(self.s, "lean_md_alternate", False):
            alt = markdown_alternate(url, body or "")
            template = alternate_template(url, alt) if alt else None
            if template:
                self._alt_store().put(host, template)
                return
        if getattr(self.s, "lean_edit_link", False) and not isinstance(
                self._alt_store().get(host), str):
            from .leanread import edit_rule

            rule = edit_rule(url, body or "")
            if rule:
                self._alt_store().put(host, rule)

    async def _read_fetch(self, url: str):
        """read_slow_kbps: on a measured-slow link, keep the first
        read_soft_cap_kb of the page (never cached) instead of all of it."""
        slow = float(getattr(self.s, "read_slow_kbps", 0) or 0)
        kbps = getattr(self.ladder, "link_kbps", None)
        if slow <= 0 or kbps is None or kbps >= slow:
            return await self.ladder.fetch(url)
        from .net.ladder import BODY_SOFT_CAP

        tok = BODY_SOFT_CAP.set((int(self.s.read_soft_cap_kb) * 1024, []))
        try:
            return await self.ladder.fetch(url)
        finally:
            BODY_SOFT_CAP.reset(tok)

    async def _extract(self, url: str, body: str) -> Doc:
        """doc_from_fetch, on a worker thread for a page of at least
        read_offloop_bytes: extraction is pure CPU (up to ~30 ms for a 1 MB
        page) and on the loop it stalls every concurrent fan-out."""
        from .extract import doc_from_fetch

        cut = int(getattr(self.s, "read_offloop_bytes", 0) or 0)
        if cut > 0 and len(body) >= cut:
            return await asyncio.get_running_loop().run_in_executor(
                None, doc_from_fetch, url, body)
        return doc_from_fetch(url, body)

    #: prefetch_extract: Docs kept (newest last).
    READ_MEMO_MAX = 64

    async def _prefetch_doc(self, url: str) -> None:
        """prefetch_extract: fetch, then extract off the loop and keep the
        Doc keyed by the body it came from, so :meth:`read` skips the work
        and a changed page (a cache refresh) is never answered stale."""
        from .extract import doc_from_fetch

        if getattr(self.s, "accept_markdown", False):
            # Warm the variant the read will ask for; a markdown reply needs
            # no extraction (the read builds it), so stop at the fetch.
            from .net.ladder import ACCEPT_MD

            tok = ACCEPT_MD.set(True)
            try:
                res = await self.ladder.fetch(url)
            finally:
                ACCEPT_MD.reset(tok)
            if _markdown_reply(res, getattr(self.s, "accept_markdown_plain", False)):
                return
        else:
            res = await self.ladder.fetch(url)
        final = res.final_url or url
        doc = await asyncio.get_running_loop().run_in_executor(
            None, doc_from_fetch, final, res.body)
        self._memo_put(final, res.body, doc)

    async def transcript(self, target: str, *, lang: str = "en") -> Transcript:
        """Caption transcript of one YouTube video.

        ``target`` is a watch / youtu.be / shorts / embed / live URL or a bare
        11-char video id; ``lang`` is the preferred caption language. This
        rides youtube-transcript-api, not the ladder: captions are a
        PO-token-gated handshake the library maintains (see
        :mod:`searchio.transcripts`), and no fetch tier can substitute for
        it. A missing track is a typed TranscriptError, never an honest
        empty.
        """
        from .transcripts import fetch_transcript

        wanted = lang.strip() or "en"
        return await fetch_transcript(target, languages=[wanted])

    # ── deep search ──────────────────────────────────────────────────────────

    async def deep_search(self, url: str = "", *, site: str = "", query: dict | None = None,
                          max_pages: int | None = None, max_rows: int | None = None,
                          detail: int | None = None, sort: str = "price",
                          render: bool | None = None) -> dict:
        """One listing search read to the bottom (see :mod:`searchio.deepsearch`).

        Give a search ``url``, or a ``site`` that has a query builder
        (``airbnb``, ``zillow``) with a structured ``query``: place, checkin,
        checkout, guests, min_price, max_price, bedrooms, beds, baths. The
        result list is read page by page up to ``max_pages`` / ``max_rows``
        (rows de-duplicated), the filters are checked against the page's own
        state, the top ``detail`` rows have their own page opened and
        compared, and the rows come back ranked (``sort``: price | rating |
        relevance), each with a confidence note. A site with no builder and
        no URL gets a ``no_builder`` answer that points at the form tools,
        never a guessed URL.
        """
        from .deepsearch import deep_search

        return await deep_search(self, url, site=site, query=query, max_pages=max_pages,
                                 max_rows=max_rows, detail=detail, sort=sort, render=render)

    def search_url(self, site: str, query: dict | None = None) -> dict:
        """The search URL a builder makes for ``site`` from ``query``, without
        fetching it; ``no_builder`` for a site that has none."""
        from .deepsearch import build_search_url

        return build_search_url(site, query)

    # ── the swarm ────────────────────────────────────────────────────────────

    def _llm(self):
        """Lazily create and reuse the LLM client so HTTP/2 + TLS connections
        stay warm across research() calls instead of re-handshaking every time."""
        from .swarm.llm import make_client

        key = (
            getattr(self.s, "llm_provider", ""),
            getattr(self.s, "model", ""),
            getattr(self.s, "deepseek_model", ""),
            getattr(self.s, "deepseek_base_url", ""),
        )
        cached = self.__dict__.get("_llm_cached")
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        client, model = make_client(self.s)
        self.__dict__["_llm_cached"] = (key, client, model)
        return client, model

    async def research(self, question: str, *, progress=None) -> ResearchResult:
        """Run the research swarm. Requires an Anthropic API key."""
        from .swarm.orchestrator import Orchestrator

        client, model = self._llm()
        return await Orchestrator(self, client, model=model, progress=progress).run(question)

    # ── lifecycle ────────────────────────────────────────────────────────────

    def warm_origins(self) -> list[str]:
        """Origin URLs derived dynamically from configured providers in Registry."""
        seen: set[str] = set()
        out: list[str] = []
        for p in self.registry.all():
            if not p.configured(self.s):
                continue
            for origin in p.warm_origins():
                if origin and origin not in seen:
                    seen.add(origin)
                    out.append(origin)
        return out

    async def warmup(self) -> None:
        """Warm the ladder for the providers' hosts (see Ladder.warm) and
        pre-import trafilatura off the event loop so the first read in a
        long-lived server does not pay the ~2 s cold import penalty."""
        from .extract import _trafilatura

        await asyncio.gather(
            self.ladder.warm(self.warm_origins()),
            asyncio.to_thread(_trafilatura),
            return_exceptions=True,
        )

    # ── warm session pool ────────────────────────────────────────────────────

    async def start_pool(self) -> None:
        """Start the warm pool's background maintainer (long-lived processes).

        It keeps the pool at its target size, warms idle sessions again and
        retires old ones. A one-shot CLI run never calls this: a warm takes
        minutes and would die with the process a second later. No-op when
        the pool is off.
        """
        pool = self.ladder.warmpool
        if pool is not None:
            try:
                await pool.start()
            except Exception:  # noqa: BLE001 -- the pool is an optimization
                pass

    def pool_status(self) -> dict:
        """The warm session pool: counts, and each session's age, use and
        reputation. Never a cookie value or a proxy address."""
        pool = self.ladder.warmpool
        if pool is None:
            return {"enabled": False, "available": False,
                    "reason": "off: set SEARCHIO_WARM_POOL_SIZE above 0",
                    "target": 0, "counts": {}, "sessions": []}
        return pool.status()

    async def pool_warm(self, count: int = 1, *, mode: str = "", session_id: str = "",
                        parallel: int = 0, grow: bool = False) -> list[dict]:
        """Warm sessions now instead of waiting for the maintainer.

        ``session_id`` warms that one session again. Otherwise ``count`` new
        sessions are made and warmed, at most ``parallel`` at a time (default
        ``warm_pool_parallel``): each is
        a real browser reading real sites, and a dozen cold profiles walking
        the same sites from one address in the same minute is its own tell.
        Returns one report per session (sites visited, walls, cookie counts).

        The pool's ceiling (``warm_pool_max``) bounds what a caller can add;
        a session past it comes back as a skipped report. ``grow`` lifts the
        ceiling to fit ``count`` -- for the operator's own command line, never
        for a network caller.
        """
        pool = self.ladder.warmpool
        if pool is None:
            raise ConfigError("the warm pool is off: set SEARCHIO_WARM_POOL_SIZE above 0")
        if session_id:
            return [_report(await pool.warm_session(session_id, mode=mode))]
        if grow:
            counts = pool.status().get("counts") or {}
            usable = sum(int(counts.get(k, 0) or 0) for k in ("new", "warming", "ready", "leased"))
            need = usable + max(1, int(count))
            if need > max(self.s.warm_pool_max, self.s.warm_pool_size):
                self.s.warm_pool_max = need
        gate = asyncio.Semaphore(max(1, int(parallel) or int(self.s.warm_pool_parallel)))

        async def one() -> dict:
            async with gate:
                return _report(await pool.warm_session(mode=mode))

        n = max(1, min(int(count), 32))
        return list(await asyncio.gather(*(one() for _ in range(n))))

    async def pool_retire(self, session_id: str) -> bool:
        """Retire one session: its browser stops and its profile is deleted."""
        pool = self.ladder.warmpool
        if pool is None:
            return False
        return bool(await pool.retire(session_id, reason="operator"))

    # ── forms ────────────────────────────────────────────────────────────────

    @property
    def forms(self):
        """The form manager (see :mod:`searchio.forms`), built on first use.

        Forms run on the real browser (the patchright sidecar): the Rust
        engine has no input path. With ``warm=True`` a call leases a warm
        pool session instead of the shared browser.
        """
        fm = self.__dict__.get("_forms")
        if fm is None:
            from .forms import FormManager

            fm = FormManager(
                client_for=self.ladder.fidelity_sidecar,
                pool=self.ladder.warmpool,
                mode=self.s.forms_mode,
                allow_domains=list(self.s.forms_allow_domains) or None,
                screenshot_dir=getattr(self.s, "forms_screenshot_dir", ""),
            )
            self.__dict__["_forms"] = fm
        return fm

    async def form_inspect(self, url: str = "", *, tab: str = "", warm: bool = False,
                           form: Any = None) -> dict:
        """List the fields of the forms on a page, in one call.

        Opens ``url`` in a tab that stays open (the reply names it as
        ``tab``), or re-reads an open ``tab``. Each field carries a ``ref``
        (``f3``), its label, type, current value, options and whether it is
        required: everything :meth:`form_fill` needs.
        """
        return await self.forms.inspect(url, tab=tab, warm=warm, form=form)

    async def form_fill(self, fields: Any, *, url: str = "", tab: str = "", form: Any = None,
                        submit: bool = False, submit_ref: str = "", mode: str = "",
                        warm: bool = False, wait_ms: int = 5000, expect: Any = None,
                        screenshot: str = "") -> dict:
        """Fill a form in one call, and optionally submit it.

        ``fields`` maps a field to its value; a field is named by ``ref``,
        label, name, id or placeholder. Nothing is submitted unless
        ``submit`` is true. With ``expect`` the page after the submit is
        checked (QA): the reply says which checks passed.
        """
        return await self.forms.fill(
            fields, url=url, tab=tab, form=form, submit=submit, submit_ref=submit_ref,
            mode=mode, warm=warm, wait_ms=wait_ms, expect=expect, screenshot=screenshot)

    async def form_fill_many(self, url: str, records: list, *, form: Any = None,
                             submit: bool = True, mode: str = "", warm: bool = False,
                             wait_ms: int = 5000, expect: Any = None,
                             stop_on_error: bool = True, limit: int = 50) -> dict:
        """Data entry: open ``url`` once per record, fill it, submit it."""
        return await self.forms.fill_many(
            url, records, form=form, submit=submit, mode=mode, warm=warm, wait_ms=wait_ms,
            expect=expect, stop_on_error=stop_on_error, limit=limit)

    async def form_close(self, tab: str) -> dict:
        """Close a form tab (and hand back its warm session, if it had one)."""
        return await self.forms.close_tab(tab)

    # ── Site login (searchio.login) ──────────────────────────────────────────

    async def login(self, site: str, *, force: bool = False, by_hand: bool = False,
                    timeout_s: float | None = None, cancel: Any = None, done: Any = None,
                    on_window: Any = None) -> dict:
        """Sign in to ``site`` and keep the session for later reads.

        The scripted sign-in works only for a site the user listed
        (``searchio login add``); any other site is refused with a pointer
        to the window. ``by_hand=True`` opens a visible browser window where
        a person signs in; it works for any site, and ``site`` may be a URL.
        ``force`` signs in even when a session is saved. Returns ``{ok, site,
        method, logged_in, session_saved, age, reason, next}``; no secret is
        ever in it.
        """
        return await self.logins.login(site, force=force, by_hand=by_hand, timeout_s=timeout_s,
                                       cancel=cancel, done=done, on_window=on_window)

    def login_status(self, site: str = "") -> dict:
        """The listed sites and the saved sessions: method, age, locked."""
        return self.logins.status(site)

    async def logout(self, site: str) -> dict:
        """Forget a site's saved session and its browser profile."""
        return await self.logins.logout(site)

    # ── Recorded flows (searchio.recorder, searchio.flows) ───────────────────

    @property
    def flows(self):
        """The flow manager (see :mod:`searchio.flows`), built on first use.

        A flow is a list of steps a person recorded once in a visible
        browser. It replays on the form tabs of the browser tier, so
        ``warm=True`` and the form tools work with it.
        """
        fl = self.__dict__.get("_flows")
        if fl is None:
            from .flows import FlowManager, FlowStore, headed_sidecar

            root = str(getattr(self.s, "flows_dir", "") or "") or (self.s.state_dir / "flows")
            fl = FlowManager(
                store=FlowStore(root),
                forms=lambda: self.forms,
                headed=lambda: headed_sidecar(self.s, self.s.state_dir / "flow-browser"),
                wait_ms=int(getattr(self.s, "flows_step_wait_ms", 8000)),
                pace=float(getattr(self.s, "flows_pace", 1.0)),
            )
            self.__dict__["_flows"] = fl
        return fl

    async def flow_record(self, name: str, url: str, *, keep_values: bool = False,
                          overwrite: bool = False, description: str = "", stop: Any = None,
                          actor: Any = None, timeout_s: float | None = None,
                          debug_port: int = 0) -> dict:
        """Open a visible browser at ``url`` and record what a person does.

        The recording ends when the person closes the window, when ``stop``
        (an ``asyncio.Event``) is set, or after ``timeout_s``. Passwords and
        one-time codes are saved as ``{{password}}`` / ``{{totp}}``, never
        as values. Returns ``{ok, name, path, steps, parameters, ended}``.
        """
        from .recorder import record

        return await record(
            self.flows.store, name, url, settings=self.s, keep_values=keep_values,
            overwrite=overwrite, description=description, stop=stop, actor=actor,
            timeout_s=float(timeout_s if timeout_s is not None
                            else getattr(self.s, "flows_record_timeout_s", 1800.0)),
            debug_port=debug_port)

    async def flow_run(self, name: str, values: dict[str, Any] | None = None, *,
                       warm: bool = False, visible: bool = False, extract: bool = True,
                       keep_tab: bool = False) -> dict:
        """Replay a recorded flow with ``values`` for its parameters.

        Returns ``{ok, name, steps_run, steps_total, url, title, text/rows,
        matched, tab?, elapsed_ms}``; a run that stops also names
        ``failed_step``, ``reason``, what was ``expected`` and what the
        ``page`` shows. A missing parameter is an error before the browser
        opens. Secret values go to the page and are not in the result.
        ``keep_tab`` leaves the page open as a form tab (``tab``).
        """
        return await self.flows.run(name, values, warm=warm, visible=visible, extract=extract,
                                    keep_tab=keep_tab)

    def flow_list(self) -> dict:
        """The recorded flows: name, start URL, step count, parameters."""
        return self.flows.list()

    def flow_show(self, name: str) -> dict:
        """One flow: its parameters and its steps, numbered from 1."""
        return self.flows.show(name)

    def flow_patch(self, name: str, step: int, *, locators: Any = None, value: Any = None,
                   expect: Any = None, insert: Any = None, delete: bool = False) -> dict:
        """Repair one step of a flow: new locators, value or expectation, or
        insert a step before it, or delete it."""
        return self.flows.patch(name, step, locators=locators, value=value, expect=expect,
                                insert=insert, delete=delete)

    def flow_delete(self, name: str) -> dict:
        """Delete a recorded flow."""
        return self.flows.delete(name)

    def flow_rename(self, name: str, new_name: str) -> dict:
        """Give a recorded flow another name."""
        return self.flows.rename(name, new_name)

    def stats(self) -> dict:
        from . import _fastjson
        from .providers.sitediscovery import _MANIFEST_CACHE

        lad_stats = self.ladder.stats()
        lad_stats["accelerators"] = {
            "orjson": _fastjson.HAS_ORJSON,
            "hot_cache_entries": len(getattr(self.ladder.cache, "_hot", ())),
            "item_cache_entries": len(getattr(self, "_icache", ())),
            "manifest_cache_entries": len(_MANIFEST_CACHE),
        }
        return {
            "ladder": lad_stats,
            "providers": self.router.health_report(),
        }

    async def close(self) -> None:
        # Detached stragglers (fanout_grace_ms) would otherwise run on into a
        # closed ladder and record a failure that is only shutdown.
        bg = list(self.router._background)
        for t in bg:
            t.cancel()
        if bg:
            await asyncio.gather(*bg, return_exceptions=True)
        llm_cached = self.__dict__.pop("_llm_cached", None)
        if llm_cached is not None:
            close_llm = getattr(llm_cached[1], "close", None)
            if close_llm:
                try:
                    await close_llm()
                except Exception:  # noqa: BLE001 -- shutdown is best effort
                    pass
        if self.router._health is not None:
            self.router._health.close()
        if getattr(self.router, "_holds", None) is not None:
            self.router._holds.close()
        if getattr(self.router, "_qstore", None) is not None:
            self.router._qstore.close()
        # Site login: a sign-in still running holds a browser of its own.
        try:
            await self.logins.close()
        except Exception:  # noqa: BLE001 -- shutdown is best effort
            pass
        fm = self.__dict__.pop("_forms", None)
        if fm is not None:
            # Before the ladder: open form tabs live in its browsers, and a
            # tab on a warm session holds a lease the pool wants back.
            try:
                await fm.close()
            except Exception:  # noqa: BLE001 -- shutdown is best effort
                pass
        # Recorded flows: a visible replay holds a browser of its own. After
        # the form tabs, which may be open in it.
        fl = self.__dict__.pop("_flows", None)
        if fl is not None:
            try:
                await fl.close()
            except Exception:  # noqa: BLE001 -- shutdown is best effort
                pass
        await self.ladder.close()

    async def __aenter__(self) -> "Engine":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()
