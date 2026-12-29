"""Merging results from providers that do not agree on anything.

Every provider returns a ranked list with its own scoring scheme, and those
scores are not comparable: DuckDuckGo relevance, an OpenAlex citation count,
and a GitHub star count live in different universes. Normalizing them against
each other requires calibration data nobody has.

Reciprocal Rank Fusion sidesteps that entirely by throwing the scores away and
keeping only the ranks::

    score(d) = sum over providers of  1 / (k + rank(d))

It is the standard answer for exactly this situation and it has two properties
worth the tradeoff. A document several providers rank highly beats one that a
single provider loves, which is the agreement signal we want. And ``k`` (60 by
convention) flattens the top of each list so the difference between rank 1 and
rank 2 does not dominate the difference between "found" and "not found".

Deduplication runs first, because fusing before deduping counts the same
document twice and lets a URL with three tracking-parameter variants outrank
everything.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import math
import re
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .models import Doc, Item

RRF_K = 60

# Parameters that never change what a page says.
_JUNK_PARAMS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "utm_id",
    "fbclid", "gclid", "gbraid", "wbraid", "msclkid", "mc_cid", "mc_eid",
    "ref", "ref_", "referrer", "source", "spm", "_ga", "igshid", "yclid",
    "ck_subscriber_id", "sc_channel", "sc_campaign", "trk", "trkCampaign",
    "msockid", "srsltid",
})

#: strip_result_trackers: the subset an engine or ad network stamps on a link
#: on the way out and the page never reads. Narrower than _JUNK_PARAMS on
#: purpose: ``ref``/``source`` select content on some sites, so a URL handed
#: back to read keeps them.
_CLICK_PARAMS = frozenset({
    "fbclid", "gclid", "gbraid", "wbraid", "msclkid", "msockid", "mc_cid", "mc_eid",
    "igshid", "yclid", "_ga", "ck_subscriber_id", "srsltid",
})


@lru_cache(maxsize=4096)
def strip_trackers(url: str) -> str:
    """``url`` without its click-tracking parameters; everything else,
    spelling and order included, is left exactly as it was."""
    head, sep, query = url.partition("?")
    if not sep:
        return url
    query, hsep, frag = query.partition("#")
    parts = query.split("&")
    kept = [kv for kv in parts
            if not ((k := kv.split("=", 1)[0].lower()) in _CLICK_PARAMS or k.startswith("utm_"))]
    if len(kept) == len(parts):
        return url
    q = "&".join(kept)
    return head + (f"?{q}" if q else "") + (f"#{frag}" if hsep else "")

_AMAZON_DP = re.compile(r"^(?P<pre>/(?:[^/]+/)?)?(?:dp|gp/product)/(?P<asin>[A-Z0-9]{10})", re.I)


@lru_cache(maxsize=4096)
def canonical_url(url: str) -> str:
    """A stable key for "the same page".

    Conservative on purpose. Stripping a parameter that *does* select content
    (``?p=2``, ``?id=99``) silently merges two different pages into one, which
    is a worse failure than keeping a duplicate.
    """
    try:
        p = urlsplit(url.strip())
    except ValueError:
        return url
    scheme = "https" if p.scheme in ("http", "https", "") else p.scheme
    host = p.netloc.lower().split("@")[-1]
    host = host.removeprefix("www.").removesuffix(":443").removesuffix(":80")
    path = p.path or "/"

    # Amazon serves one product under many slug-decorated paths; the ASIN is
    # the only part that identifies it. Match every Amazon TLD (amazon.com,
    # amazon.co.uk, amazon.de, ...) and subdomains (smile.amazon.com) -- the
    # old ``endswith("amazon.com")`` both MISSED the international domains
    # (bug 46) and FALSE-MATCHED "notamazon.com" (which endswith amazon.com).
    # A leading-label or dot-delimited "amazon" is the registrable tell.
    if host.startswith("amazon.") or ".amazon." in host:
        m = _AMAZON_DP.search(path)
        if m:
            path = f"/dp/{m.group('asin').upper()}"
            return urlunsplit((scheme, host, path, "", ""))

    if len(path) > 1:
        path = path.rstrip("/")
    query = (
        urlencode(
            sorted((k, v) for k, v in parse_qsl(p.query, keep_blank_values=False)
                   if k.lower() not in _JUNK_PARAMS)
        )
        if p.query
        else ""
    )
    return urlunsplit((scheme, host, path, query, ""))


# ── near-duplicate detection ─────────────────────────────────────────────────

_TOKEN = re.compile(r"[a-z0-9]{3,}")


def _shingles(text: str, n: int = 3) -> frozenset[str]:
    words = _TOKEN.findall(text.lower())
    if len(words) < n:
        return frozenset(words)
    return frozenset(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))


def _jaccard_sets(sa: frozenset[str], sb: frozenset[str], *, min_threshold: float = 0.0) -> float:
    la, lb = len(sa), len(sb)
    if not la or not lb:
        return 0.0
    if min_threshold > 0.0:
        # Upper bound: |A∩B|/|A∪B| <= min(|A|,|B|)/max(|A|,|B|). Reject in O(1)
        # without hashing intersections when the length ratio cannot reach threshold.
        if (la if la < lb else lb) < min_threshold * (lb if la < lb else la):
            return 0.0
    inter = len(sa & sb)
    if not inter:
        return 0.0
    return inter / (la + lb - inter)


def jaccard(a: str, b: str) -> float:
    return _jaccard_sets(_shingles(a), _shingles(b))


def dedupe_docs(
    docs: list[Doc],
    *,
    near_threshold: float = 0.82,
    shingle_cache: dict[int, frozenset[str]] | None = None,
) -> list[Doc]:
    """Collapse duplicate documents, keeping the best-ranked copy.

    Exact canonical-URL match first (cheap, certain), then a shingle-overlap
    pass over titles+snippets to catch syndicated articles republished under
    different URLs -- the same wire story on four news sites.
    """
    by_url: dict[str, Doc] = {}
    for d in docs:
        # An empty URL is not a shared identity (bug 179): canonical_url("")
        # normalises to "https:///" (its path defaults to "/"), so every
        # urlless doc keyed to that one slot and distinct docs merged into a
        # franken-record. Give each its own key, as merge_items already does
        # for urlless rows.
        key = canonical_url(d.url) if d.url.strip() else f"_{id(d)}"
        prev = by_url.get(key)
        if prev is None:
            by_url[key] = d
            continue
        # Merge: keep the richer record, remember every provider that found it.
        keep, drop = (prev, d) if prev.rank <= d.rank else (d, prev)
        keep.text = keep.text or drop.text
        keep.snippet = keep.snippet or drop.snippet
        keep.title = keep.title or drop.title
        keep.published = keep.published or drop.published
        srcs = set(keep.meta.get("sources", [keep.source])) | {drop.source}
        keep.meta["sources"] = sorted(s for s in srcs if s)
        by_url[key] = keep

    unique = list(by_url.values())
    out: list[Doc] = []
    out_shingles: list[frozenset[str]] = []
    out_domains: list[str] = []
    for d in unique:
        s_d = _shingles(f"{d.title} {d.snippet}")
        if shingle_cache is not None:
            shingle_cache[id(d)] = s_d
        dom = d.domain
        dup_of = None
        for kept, s_k, k_dom in zip(out, out_shingles, out_domains):
            if k_dom == dom:
                continue  # same site, different page: not a syndication dupe
            if _jaccard_sets(s_d, s_k, min_threshold=near_threshold) >= near_threshold:
                dup_of = kept
                break
        if dup_of is None:
            out.append(d)
            out_shingles.append(s_d)
            out_domains.append(dom)
        else:
            dup_of.meta.setdefault("near_duplicates", []).append(d.url)
    return out


# ── fusion ───────────────────────────────────────────────────────────────────


def rrf(lists: dict[str, list[Doc]], *, k: int = RRF_K, weights: dict[str, float] | None = None) -> list[Doc]:
    """Fuse per-provider ranked lists into one ranking.

    ``weights`` lets the router express that a provider is more trustworthy for
    the current intent (OpenAlex for academic, say) without having to make its
    raw scores comparable to anyone else's.
    """
    weights = weights or {}
    scores: dict[str, float] = defaultdict(float)
    best: dict[str, Doc] = {}
    found_by: dict[str, set[str]] = defaultdict(set)
    #: A dated copy loses the per-key best-doc pick to any better-ranked
    #: undated copy; remember the date so the winner can inherit it.
    dated: dict[str, str] = {}

    for provider, docs in lists.items():
        w = weights.get(provider, 1.0)
        for rank, d in enumerate(docs):
            key = canonical_url(d.url)
            scores[key] += w / (k + rank + 1)
            found_by[key].add(provider)
            if d.published:
                dated.setdefault(key, d.published)
            if key not in best or d.rank < best[key].rank:
                best[key] = d

    out: list[Doc] = []
    for key, score in scores.items():
        d = best[key]
        d.published = d.published or dated.get(key)
        d.score = score
        d.meta["sources"] = sorted(found_by[key])
        d.meta["agreement"] = len(found_by[key])
        out.append(d)
    out.sort(key=lambda x: x.score, reverse=True)
    return out


def _collapse_syndication(
    docs: list[Doc], *, near_threshold: float = 0.82,
    shingle_cache: dict[int, frozenset[str]] | None = None,
) -> list[Doc]:
    """The near-duplicate (syndication) pass over an already-URL-unique list.

    dedupe_docs runs this per-provider, but fuse keys rrf by canonical_url --
    so the SAME wire story arriving from two providers under different URLs
    (nytimes via ddg, cnn via bing) never got compared and both survived into
    the final ranking (bug 45), the exact case the module docstring promises
    to handle. Run over the rrf-sorted list, the higher-scored copy wins and
    records the rest under meta['near_duplicates']; the same-domain guard
    keeps distinct pages of one site apart, as in dedupe_docs.
    """
    out: list[Doc] = []
    out_shingles: list[frozenset[str]] = []
    out_domains: list[str] = []
    for d in docs:
        did = id(d)
        s_d = shingle_cache.get(did) if shingle_cache is not None else None
        if s_d is None:
            s_d = _shingles(f"{d.title} {d.snippet}")
        dom = d.domain
        dup_of = None
        for kept, s_k, k_dom in zip(out, out_shingles, out_domains):
            if k_dom == dom:
                continue
            if _jaccard_sets(s_d, s_k, min_threshold=near_threshold) >= near_threshold:
                dup_of = kept
                break
        if dup_of is None:
            out.append(d)
            out_shingles.append(s_d)
            out_domains.append(dom)
        else:
            dup_of.meta.setdefault("near_duplicates", []).append(d.url)
    return out


_BM25_STOP = frozenset({
    "the", "and", "for", "with", "how", "what", "why", "who", "when", "where",
    "best", "top", "is", "are", "was", "were", "of", "to", "in", "on", "at",
    "a", "an", "by", "or", "as", "it", "be", "from", "that", "this", "does",
    "do", "can", "should", "about", "into", "your", "you",
})
_BM25_TOK = re.compile(r"[a-z0-9][a-z0-9\-]{1,}")
_CODE_COMPACT = re.compile(r"-|(?<=\d)\s+(?=[a-z])|(?<=[a-z])\s+(?=\d)")


def _fold_ascii(text: str) -> str:
    if not text:
        return ""
    if text.isascii():
        return text.lower()
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text.lower())
        if not unicodedata.combining(ch)
    )


def _bm25_tokens(text: str) -> list[str]:
    return [t for t in _BM25_TOK.findall(_fold_ascii(text)) if t not in _BM25_STOP]


def rerank_docs(
    query: str,
    docs: list[Doc],
    *,
    max_per_domain: int = 0,
    bm25_weight: float = 0.35,
) -> list[Doc]:
    """Hybrid BM25F + RRF reranking with exact-code/phrase boost and domain diversity.

    Preserves multi-provider RRF consensus as the primary signal while using
    weighted BM25F (title 3x, URL slug 2x, snippet 1x) + exact model-code/phrase
    bonuses to promote tightly relevant hits and demote rank-1 SEO filler.
    """
    if len(docs) <= 1 or not query.strip():
        return docs

    q_terms = list(dict.fromkeys(_bm25_tokens(query)))
    if not q_terms:
        return docs
    q_fold = " ".join(_fold_ascii(query).split())
    q_codes = [
        _CODE_COMPACT.sub("", t)
        for t in q_terms
        if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)
    ]

    n = len(docs)
    # Build per-field token counters once per doc
    doc_fields: list[tuple[dict[str, int], dict[str, int], dict[str, int], str, str, float]] = []
    df: dict[str, int] = defaultdict(int)
    avg_len = 0.0
    for d in docs:
        t_toks = _bm25_tokens(d.title)
        u_toks = _bm25_tokens(urlsplit(d.url).path.replace("/", " ").replace("_", " "))
        s_toks = _bm25_tokens(d.snippet)
        tf_t: dict[str, int] = defaultdict(int)
        tf_u: dict[str, int] = defaultdict(int)
        tf_s: dict[str, int] = defaultdict(int)
        for w in t_toks:
            tf_t[w] += 1
        for w in u_toks:
            tf_u[w] += 1
        for w in s_toks:
            tf_s[w] += 1
        present = set(tf_t) | set(tf_u) | set(tf_s)
        for term in q_terms:
            if term in present:
                df[term] += 1
        dlen = len(t_toks) * 3.0 + len(u_toks) * 2.0 + len(s_toks)
        avg_len += dlen
        hay_fold = _fold_ascii(f"{d.title} {d.snippet} {d.url}")
        doc_fields.append((tf_t, tf_u, tf_s, hay_fold, _CODE_COMPACT.sub("", hay_fold) if q_codes else "", dlen))
    avg_len = max(avg_len / n, 1.0)

    # Precompute IDF once per query term outside the document loop
    idfs = {term: math.log(1.0 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5)) for term in q_terms}
    k1, b = 1.5, 0.75
    raw_bm25: list[float] = []
    max_rrf = max((d.score for d in docs), default=1.0) or 1.0
    for tf_t, tf_u, tf_s, hay_fold, compact_hay, doc_len in doc_fields:
        score = 0.0
        denom_base = k1 * (1.0 - b + b * doc_len / avg_len)
        for term in q_terms:
            tf = tf_t.get(term, 0) * 3.0 + tf_u.get(term, 0) * 2.0 + tf_s.get(term, 0)
            if tf <= 0:
                continue
            score += idfs[term] * (tf * (k1 + 1.0)) / (tf + denom_base)
        # Exact phrase bonus for multi-word queries
        if len(q_terms) >= 2 and q_fold in hay_fold:
            score *= 1.25
        # Exact compact model-code match bonus (e.g. wh-1000xm5 == WH1000XM5)
        if q_codes and all(c in compact_hay for c in q_codes):
            score += 1.5
        raw_bm25.append(score)

    max_bm25 = max(raw_bm25, default=0.0)
    if max_bm25 > 0.0:
        w = max(0.0, min(0.8, bm25_weight))
        for d, bm in zip(docs, raw_bm25):
            rrf_norm = (d.score / max_rrf) if max_rrf > 0 else 0.0
            bm_norm = bm / max_bm25
            d.score = (1.0 - w) * rrf_norm + w * bm_norm
        docs.sort(key=lambda x: x.score, reverse=True)

    if max_per_domain > 0:
        kept: list[Doc] = []
        overflow: list[Doc] = []
        counts: dict[str, int] = defaultdict(int)
        for d in docs:
            dom = d.domain
            if not dom or counts[dom] < max_per_domain:
                counts[dom] += 1
                kept.append(d)
            else:
                overflow.append(d)
        docs = kept + overflow
    return docs


def fuse(lists: dict[str, list[Doc]], *, k: int = RRF_K,
         weights: dict[str, float] | None = None, limit: int = 20,
         query: str = "", max_per_domain: int = 0) -> list[Doc]:
    """Dedupe, then fuse, then collapse cross-provider syndication, optionally
    rerank with BM25F + domain diversity, then trim.

    The order matters (see the module docstring): exact/URL dedup runs
    per-provider BEFORE rrf so a tracking-param variant cannot outrank
    everything, and the cross-provider near-duplicate collapse runs AFTER rrf,
    on the fused ranking, where syndicated copies from different providers
    finally meet (bug 45).
    """
    scache: dict[int, frozenset[str]] = {}
    cleaned = {name: dedupe_docs(docs, shingle_cache=scache) for name, docs in lists.items() if docs}
    fused = rrf(cleaned, k=k, weights=weights)
    collapsed = _collapse_syndication(fused, shingle_cache=scache)
    if query:
        collapsed = rerank_docs(query, collapsed, max_per_domain=max_per_domain)
    elif max_per_domain > 0:
        kept: list[Doc] = []
        overflow: list[Doc] = []
        counts: dict[str, int] = defaultdict(int)
        for d in collapsed:
            dom = d.domain
            if not dom or counts[dom] < max_per_domain:
                counts[dom] += 1
                kept.append(d)
            else:
                overflow.append(d)
        collapsed = kept + overflow
    return collapsed[:limit]


# ── items ────────────────────────────────────────────────────────────────────

#: Availability suffixes (schema.org, lowercased) that mean a buyer cannot
#: take the offer now. An EMPTY availability is unknown, not stale: most
#: retailers emit none at all, and demoting unknowns would bury live listings
#: whose pages simply stay quiet about stock.
_STALE_AVAILABILITY = frozenset({"outofstock", "soldout", "discontinued"})


def _is_stale(availability: str) -> bool:
    return availability.strip().lower() in _STALE_AVAILABILITY


def merge_items(items: list[Item]) -> list[Item]:
    """Collapse listings of the same product into one row per identity.

    Offers for the same product from different sellers are kept on the winner
    under ``meta['offers']`` rather than thrown away, because "who else sells
    this and for how much" is usually the actual question. The representative
    row is the cheapest LIVE offer with a real price -- a sold cheapest offer
    used to headline the row ("$10,000, OutOfStock") and mask a live pricier
    one in ``meta['offers']``. When nothing is live the cheapest stale quote
    still represents the group, honestly marked.

    Item URLs are stripped of click trackers first, then deduped by canonical
    URL across ALL identities (and urlless rows never share a dedupe key). Otherwise one
    page with conflicting extracted identities/prices survives once per group
    and the row offers ITSELF as an alternative seller.
    """
    def _richness(g: Item) -> tuple:
        return (g.verified, g.price.amount is not None,
                not _is_stale(g.availability), g.rating is not None,
                g.reviews is not None, bool(g.brand), bool(g.image))

    by_url: dict[str, Item] = {}
    for it in items:
        it.url = strip_trackers(it.url)
        key = canonical_url(it.url) if it.url else f"_{id(it)}"
        if key not in by_url or _richness(it) > _richness(by_url[key]):
            by_url[key] = it

    groups: dict[str, list[Item]] = defaultdict(list)
    loners: list[Item] = []
    for it in by_url.values():
        if it.identity:
            groups[it.identity].append(it)
        else:
            loners.append(it)

    out: list[Item] = []
    for identity, group in groups.items():
        priced = [g for g in group if g.price.amount is not None]
        if priced:
            # "Cheapest" only means something within one currency (iteration
            # 53 rider): min over raw amounts let a 1 EUR offer beat 250 USD.
            # Compare inside the currency most offers share; ties keep the
            # first seen so the pick is stable.
            counts: dict[str, int] = defaultdict(int)
            for g in priced:
                counts[g.price.currency or ""] += 1
            majority = max(counts, key=lambda c: (counts[c], c == priced[0].price.currency))
            pool = [g for g in priced if (g.price.currency or "") == majority]
            # Live offers rank before stale ones, cheapest within each band;
            # only an all-stale group quotes a sold price (documented above).
            winner = min(pool, key=lambda g: (_is_stale(g.availability), g.price.amount))
        else:
            winner = group[0]
        others = [g for g in group if g is not winner]
        if others:
            winner.meta["offers"] = [
                {
                    "url": o.url,
                    "seller": o.seller or o.domain,
                    "price": o.price.amount,
                    "currency": o.price.currency,
                    "availability": o.availability,
                    "condition": o.condition,
                }
                for o in others
            ]
            winner.meta["offer_count"] = len(group)
        # Fill gaps from siblings: one site lists the brand, another the rating.
        for o in others:
            winner.brand = winner.brand or o.brand
            winner.image = winner.image or o.image
            winner.rating = winner.rating if winner.rating is not None else o.rating
            winner.reviews = winner.reviews if winner.reviews is not None else o.reviews
        out.append(winner)

    out.extend(loners)
    # Currency-aware final order (bug 178): the winner pick already refuses to
    # compare amounts across currencies ("cheapest only means something within
    # one currency"), but the final sort used raw amounts regardless -- a EUR 5
    # row would slot between a $3 and a $10 row by the number 5. Order by the
    # most-common currency first (what a single-region shopper is looking at),
    # cheapest within each currency; a currency name breaks ties so it stays
    # deterministic. Single-currency results (the common case) are unchanged:
    # every row shares one currency, so this collapses to (unpriced-last,
    # amount).
    cur_counts: dict[str, int] = defaultdict(int)
    for i in out:
        if i.price.amount is not None:
            cur_counts[i.price.currency or ""] += 1

    def _sort_key(i: Item) -> tuple:
        unpriced = i.price.amount is None
        cur = i.price.currency or ""
        # Higher count first (negated), then currency name, then amount.
        return (unpriced, -cur_counts.get(cur, 0), cur, i.price.amount or 0.0)

    out.sort(key=_sort_key)
    return out
