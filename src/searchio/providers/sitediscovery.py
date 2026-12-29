"""Direct site discovery via ``/llms.txt``, ``robots.txt`` sitemaps, and RSS/Atom feeds.

When a caller scopes a search to specific ``domains=[...]``, traditional search
engines can be blocked, rate-limited, or days behind on new pages. This provider
queries the site's own published discovery manifests (``/llms.txt``,
``Sitemap:`` entries in ``robots.txt`` / ``/sitemap.xml`` including recursive
``<sitemapindex>`` and ``.xml.gz`` child sitemaps, and RSS/Atom feeds) and ranks
matching entries locally with BM25 term matching. Parsed host manifests are
cached in memory so repeat searches on the same domain answer in <1 ms.
"""

from __future__ import annotations

import asyncio
import gzip
import math
import re
import time
from collections import OrderedDict
from html import unescape
from urllib.parse import urljoin, urlsplit

from ..fuse import _bm25_tokens, _fold_ascii
from ..models import Capability, Doc, Query
from .base import Provider, ProviderContext

_MD_LINK_RE = re.compile(r"\[([^\]]{2,200})\]\((https?://[^)\s]+|/[^)\s]+)\)(?:\s*[:\-–—]\s*([^\n]{0,240}))?")
_SITEMAP_DIRECTIVE_RE = re.compile(r"(?im)^sitemap:\s*(https?://\S+)")
_LOC_RE = re.compile(r"<loc>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</loc>", re.I | re.S)
_SITEMAP_BLOCK_RE = re.compile(r"<sitemap>(.*?)</sitemap>", re.I | re.S)
_URL_BLOCK_RE = re.compile(r"<url>(.*?)</url>", re.I | re.S)
_LASTMOD_RE = re.compile(r"<lastmod>\s*(.*?)\s*</lastmod>", re.I | re.S)
_RSS_ITEM_RE = re.compile(r"<(?:item|entry)\b[^>]*>(.*?)</(?:item|entry)>", re.I | re.S)
_RSS_TITLE_RE = re.compile(r"<title[^>]*>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</title>", re.I | re.S)
_RSS_LINK_RE = re.compile(
    r'<link[^>]+href=["\'](https?://[^"\']+)["\']|<link[^>]*>\s*(?:<!\[CDATA\[)?(https?://[^<\s]+)',
    re.I | re.S,
)
_RSS_DESC_RE = re.compile(
    r"<(?:description|summary)[^>]*>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</(?:description|summary)>",
    re.I | re.S,
)
_RSS_DATE_RE = re.compile(
    r"<(?:pubDate|updated|published)[^>]*>\s*(.*?)\s*</(?:pubDate|updated|published)>",
    re.I | re.S,
)
_TAG_RE = re.compile(r"<[^>]+>")

_INTENT_SITEMAP_HINTS: dict[str, tuple[str, ...]] = {
    "shopping": ("product", "products", "item", "shop", "store", "catalog", "sku"),
    "news": ("news", "post", "posts", "blog", "article", "articles", "press", "story"),
    "code": ("doc", "docs", "api", "reference", "guide", "sdk", "manual"),
    "reference": ("doc", "docs", "wiki", "guide", "help", "kb"),
}

#: Bounded per-domain manifest cache: ``(domain, bucket) -> (expires_mono, entries)``.
_MANIFEST_CACHE_MAX = 128
_MANIFEST_TTL_S = 600.0
_MANIFEST_CACHE: OrderedDict[tuple[str, str], tuple[float, list[tuple[str, str, str, str]]]] = OrderedDict()


def clear_manifest_cache() -> None:
    """Clear the in-memory host manifest cache (useful in tests)."""
    _MANIFEST_CACHE.clear()


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", unescape(_TAG_RE.sub(" ", s or ""))).strip()


def _maybe_decompress_xml(body: str | bytes, url: str = "") -> str:
    """Decompress ``.xml.gz`` payloads transparently when returned raw."""
    if not body:
        return ""
    if isinstance(body, (bytes, bytearray, memoryview)):
        raw = bytes(body)
        if raw.startswith(b"\x1f\x8b") or url.lower().endswith(".gz"):
            try:
                return gzip.decompress(raw).decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                return ""
        return raw.decode("utf-8", errors="replace")
    if body.startswith("\x1f\x8b"):
        try:
            return gzip.decompress(body.encode("latin-1", errors="ignore")).decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            return ""
    return body


def parse_llms_txt(text: str, base_url: str) -> list[tuple[str, str, str, str]]:
    """Extract ``(url, title, snippet, published)`` entries from an ``llms.txt`` file."""
    out: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    for m in _MD_LINK_RE.finditer(text or ""):
        title = _clean(m.group(1))
        url = urljoin(base_url, m.group(2).strip())
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        desc = _clean(m.group(3) or "")[:240]
        out.append((url, title, desc, ""))
        if len(out) >= 500:
            break
    return out


def parse_sitemap_index(
    xml: str,
    *,
    query_text: str = "",
    intent: str = "web",
    limit: int = 3,
) -> list[str]:
    """Extract and prioritize child sitemap URLs from a ``<sitemapindex>`` XML."""
    head = (xml or "")[:2048].lower()
    if "<sitemapindex" not in head:
        return []
    raw_urls: list[tuple[str, str]] = []
    seen: set[str] = set()
    blocks = _SITEMAP_BLOCK_RE.findall(xml or "")
    if blocks:
        for blk in blocks:
            lm = _LOC_RE.search(blk)
            if not lm:
                continue
            u = unescape(lm.group(1).strip())
            if not u.startswith(("http://", "https://")) or u in seen:
                continue
            seen.add(u)
            dm = _LASTMOD_RE.search(blk)
            raw_urls.append((u, dm.group(1).strip()[:10] if dm else ""))
    else:
        for raw in _LOC_RE.findall(xml or ""):
            u = unescape(raw.strip())
            if not u.startswith(("http://", "https://")) or u in seen:
                continue
            seen.add(u)
            raw_urls.append((u, ""))
    if not raw_urls:
        return []

    q_terms = set(_bm25_tokens(query_text))
    hints = _INTENT_SITEMAP_HINTS.get(intent, ())

    def _score(item: tuple[str, str]) -> tuple[int, int, str]:
        u, lastmod = item
        low = u.lower()
        toks = set(_bm25_tokens(urlsplit(low).path.replace("/", " ").replace("-", " ").replace("_", " ")))
        q_hit = len(q_terms & toks)
        hint_hit = sum(1 for h in hints if h in low)
        # Prefer non-media sitemaps (skip image/video-only sitemaps when text/product wanted)
        media_pen = -2 if any(m in low for m in ("image", "video", "photo", "tag", "author")) else 0
        return (q_hit * 3 + hint_hit * 2 + media_pen, 1 if lastmod else 0, lastmod)

    ranked = sorted(raw_urls, key=_score, reverse=True)
    return [u for u, _ in ranked[: max(1, limit)]]


def parse_sitemap_xml(xml: str, limit: int = 800) -> list[tuple[str, str, str, str]]:
    """Extract URL entries from a standard XML sitemap (not a sitemap index)."""
    if "<sitemapindex" in (xml or "")[:2048].lower():
        return []
    out: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    blocks = _URL_BLOCK_RE.findall(xml or "")
    if blocks:
        for blk in blocks:
            lm = _LOC_RE.search(blk)
            if not lm:
                continue
            url = unescape(lm.group(1).strip())
            if not url.startswith(("http://", "https://")) or url in seen:
                continue
            seen.add(url)
            dm = _LASTMOD_RE.search(blk)
            pub = dm.group(1).strip()[:10] if dm and len(dm.group(1).strip()) >= 10 else ""
            slug = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1].replace("-", " ").replace("_", " ")
            out.append((url, slug.title() if slug else url, "", pub))
            if len(out) >= limit:
                break
        return out
    for raw in _LOC_RE.findall(xml or ""):
        url = unescape(raw.strip())
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        slug = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1].replace("-", " ").replace("_", " ")
        out.append((url, slug.title() if slug else url, "", ""))
        if len(out) >= limit:
            break
    return out


def parse_mkdocs_index(text: str, base_url: str, limit: int = 800) -> list[tuple[str, str, str, str]]:
    """Extract ``(url, title, snippet, published)`` entries from a standard
    MkDocs ``/search/search_index.json`` full-text index."""
    from .. import _fastjson as _fjson

    try:
        data = _fjson.loads(text or "")
    except ValueError:
        return []
    docs = data.get("docs") if isinstance(data, dict) else None
    if not isinstance(docs, list):
        return []
    out: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    base = base_url.rstrip("/") + "/"
    for row in docs:
        if not isinstance(row, dict):
            continue
        loc = str(row.get("location") or "").strip()
        title = _clean(str(row.get("title") or ""))[:200]
        body = _clean(str(row.get("text") or ""))[:260]
        # Skip fragment-only anchors when the page itself is indexed, unless titled
        if "#" in loc and not body:
            continue
        url = urljoin(base, loc)
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        out.append((url, title or url, body, ""))
        if len(out) >= limit:
            break
    return out


def parse_feed_xml(xml: str, limit: int = 100) -> list[tuple[str, str, str, str]]:
    """Extract entries from an RSS or Atom feed."""
    out: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()
    for blk in _RSS_ITEM_RE.findall(xml or ""):
        lm = _RSS_LINK_RE.search(blk)
        url = unescape((lm.group(1) or lm.group(2) or "").strip()) if lm else ""
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        tm = _RSS_TITLE_RE.search(blk)
        dm = _RSS_DESC_RE.search(blk)
        dt = _RSS_DATE_RE.search(blk)
        pub = _clean(dt.group(1))[:16] if dt else ""
        out.append((
            url,
            _clean(tm.group(1)) if tm else "",
            _clean(dm.group(1))[:260] if dm else "",
            pub,
        ))
        if len(out) >= limit:
            break
    return out


def _rank_entries(
    query_text: str, entries: list[tuple[str, str, str, str]], limit: int
) -> list[tuple[str, str, str, str]]:
    q_terms = list(dict.fromkeys(_bm25_tokens(query_text)))
    if not q_terms or not entries:
        return entries[:limit]
    q_fold = " ".join(_fold_ascii(query_text).split())
    n = len(entries)
    df: dict[str, int] = {}
    tok_rows: list[tuple[list[str], str]] = []
    for url, title, snip, _pub in entries:
        path_words = urlsplit(url).path.replace("/", " ").replace("-", " ").replace("_", " ")
        hay = _fold_ascii(f"{title} {path_words} {snip}")
        toks = _bm25_tokens(hay)
        tok_rows.append((toks, hay))
        for t in set(toks):
            if t in q_terms:
                df[t] = df.get(t, 0) + 1
    avg_len = max(sum(len(r[0]) for r in tok_rows) / n, 1.0)
    scored: list[tuple[float, int, tuple[str, str, str, str]]] = []
    for idx, (entry, (toks, hay)) in enumerate(zip(entries, tok_rows)):
        tf_map: dict[str, int] = {}
        for w in toks:
            tf_map[w] = tf_map.get(w, 0) + 1
        sc = 0.0
        for term in q_terms:
            tf = tf_map.get(term, 0)
            if tf <= 0:
                continue
            idf = math.log(1.0 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
            sc += idf * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * len(toks) / avg_len))
        if sc <= 0:
            continue
        if len(q_terms) >= 2 and q_fold in hay:
            sc *= 1.3
        scored.append((sc, idx, entry))
    scored.sort(key=lambda r: (-r[0], r[1]))
    return [row for _, _, row in scored[:limit]]


class DirectSiteDiscovery(Provider):
    """Discover pages directly from a scoped domain's ``/llms.txt``, sitemaps & feeds.

    Runs only when ``q.domains`` is explicitly specified so unscoped searches
    incur zero overhead. Follows ``<sitemapindex>`` one level deep (prioritizing
    relevant child sitemaps), handles ``.xml.gz`` sitemaps, reads RSS/Atom feeds
    for news/fresh queries, and caches parsed host manifests in memory so repeat
    searches on the same domain run in <1 ms.
    """

    name = "site_discovery"
    caps = frozenset({Capability.WEB, Capability.CODE, Capability.REFERENCE, Capability.NEWS})

    def configured(self, settings) -> bool:
        return bool(getattr(settings, "direct_site_discovery", True))

    async def _discover_domain(
        self, domain: str, q: Query, ctx: ProviderContext
    ) -> list[tuple[str, str, str, str]]:
        dom = domain.strip().lower().removeprefix("www.")
        if not dom or "." not in dom:
            return []
        want_feed = q.intent == "news" or q.freshness != "all"
        cache_key = (dom, f"{q.intent}:{'feed' if want_feed else 'std'}")
        now = time.monotonic()
        cached = _MANIFEST_CACHE.get(cache_key)
        if cached is not None and cached[0] > now:
            _MANIFEST_CACHE.move_to_end(cache_key)
            return cached[1]

        base = f"https://{dom}"
        entries: list[tuple[str, str, str, str]] = []

        async def _try_get(url: str) -> str:
            try:
                res = await ctx.ladder.fetch(url, max_tier=1)
                if int(getattr(res, "status", 0) or 0) == 200:
                    return _maybe_decompress_xml(res.body or "", url)
            except Exception:  # noqa: BLE001
                pass
            return ""

        async def _probe_base(origin: str) -> list[tuple[str, str, str, str]]:
            found: list[tuple[str, str, str, str]] = []
            probes = [
                _try_get(f"{origin}/llms.txt"),
                _try_get(f"{origin}/robots.txt"),
            ]
            want_docs_idx = q.intent in ("code", "reference")
            if want_docs_idx:
                probes.append(_try_get(f"{origin}/search/search_index.json"))
            if want_feed:
                probes.append(_try_get(f"{origin}/feed.xml"))
                probes.append(_try_get(f"{origin}/rss.xml"))
            results = await asyncio.gather(*probes)
            llms_body, robots_body = results[0], results[1]
            idx_pos = 2
            if want_docs_idx:
                mk_body = results[idx_pos]
                idx_pos += 1
                if mk_body:
                    found.extend(parse_mkdocs_index(mk_body, origin))
            if llms_body:
                found.extend(parse_llms_txt(llms_body, origin))
            if want_feed:
                for feed_body in results[idx_pos:]:
                    if feed_body:
                        found.extend(parse_feed_xml(feed_body))

            sitemaps = _SITEMAP_DIRECTIVE_RE.findall(robots_body)[:2] if robots_body else []
            if not sitemaps and not found:
                sitemaps = [f"{origin}/sitemap.xml"]
            if sitemaps:
                sm_bodies = await asyncio.gather(*(_try_get(u) for u in sitemaps))
                child_sitemaps: list[str] = []
                for sm in sm_bodies:
                    if not sm:
                        continue
                    if "<sitemapindex" in sm[:2048].lower():
                        child_sitemaps.extend(
                            parse_sitemap_index(sm, query_text=q.text, intent=q.intent, limit=3)
                        )
                    else:
                        found.extend(parse_sitemap_xml(sm))
                if child_sitemaps:
                    dedup_children = list(dict.fromkeys(child_sitemaps))[:3]
                    child_bodies = await asyncio.gather(*(_try_get(u) for u in dedup_children))
                    for csm in child_bodies:
                        if csm:
                            found.extend(parse_sitemap_xml(csm))
            return found

        # For bare apex domains (e.g. python-httpx.org where only www. resolves),
        # probe apex and www. concurrently so a dead apex DNS lookup never burns
        # 2-3 s past fanout_deadline_max_ms before trying www.
        if not domain.strip().lower().startswith("www.") and dom.count(".") == 1:
            apex_res, www_res = await asyncio.gather(
                _probe_base(base),
                _probe_base(f"https://www.{dom}"),
            )
            seen_u: set[str] = set()
            for row in (*apex_res, *www_res):
                if row[0] not in seen_u:
                    seen_u.add(row[0])
                    entries.append(row)
        else:
            entries = await _probe_base(base)

        if entries:
            _MANIFEST_CACHE[cache_key] = (now + _MANIFEST_TTL_S, entries)
            _MANIFEST_CACHE.move_to_end(cache_key)
            while len(_MANIFEST_CACHE) > _MANIFEST_CACHE_MAX:
                _MANIFEST_CACHE.popitem(last=False)
        return entries

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        if not q.domains:
            return []
        targets = [d for d in q.domains[:3] if "." in d]
        if not targets:
            return []
        per_dom = await asyncio.gather(*(self._discover_domain(d, q, ctx) for d in targets))
        all_entries: list[tuple[str, str, str, str]] = []
        seen: set[str] = set()
        for rows in per_dom:
            for row in rows:
                if row[0] not in seen:
                    seen.add(row[0])
                    all_entries.append(row)
        ranked = _rank_entries(q.text, all_entries, q.k)
        return [
            Doc(url=u, title=t, snippet=s, published=pub or None, source=self.name, rank=i)
            for i, (u, t, s, pub) in enumerate(ranked)
        ]
