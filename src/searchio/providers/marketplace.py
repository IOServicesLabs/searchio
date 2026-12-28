"""Finding the same product across marketplaces.

The approach is deliberately indirect. Querying each marketplace's own search
UI is the obvious design and the wrong one: every one of them has a bespoke
result layout, a bespoke pagination scheme, and the most aggressive bot
protection on the site, and all three change without notice. Maintaining eight
such adapters is most of the work of a shopping engine and none of the value.

So instead: use a general web search to *find* candidate product pages, then
fetch each one and read its schema.org JSON-LD. Product detail pages carry that
markup because Google Shopping requires it, sites keep it accurate for the same
reason, and it is a stable published schema rather than a layout to reverse
engineer. One extraction path serves every marketplace.

Where that is not enough -- a page that renders its price only after
JavaScript, or a site that walls off plain HTTP -- the SwarmIO sidecar's
``extract_listings`` handles it, using generic DOM-repetition analysis with no
per-site selectors.
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any
from urllib.parse import urljoin, urlsplit

from ..errors import Blocked, NotFound, ProviderError
from ..extract import (
    _is_stale_availability,
    embedded_items_from_html,
    identity_for,
    items_from_html,
    parse_price,
    price_from_detail_html,
    price_from_meta,
    snippet_offer_price,
)
from ..models import Capability, Doc, Item, Query
from .base import Provider, ProviderContext

#: Marketplaces worth scoping a shopping query to. Ordered roughly by breadth
#: of catalogue, which is also the order in which they tend to have the item.
MARKETPLACES: tuple[str, ...] = (
    "amazon.com",
    "walmart.com",
    "bestbuy.com",
    "target.com",
    "ebay.com",
    "newegg.com",
    "homedepot.com",
    "lowes.com",
    "bhphotovideo.com",
    "costco.com",
    # Manufacturer direct-sales sites: often the authoritative price and
    # always a real offer, unlike an encyclopedia article about the brand.
    "logitech.com",
    "sony.com",
    "apple.com",
    "samsung.com",
    "dell.com",
)

#: Paths that are catalogue navigation rather than a specific product.
_NON_PRODUCT_HINTS = (
    "/s?", "/search", "/b/", "/c/", "/browse", "/deals", "/gp/bestsellers",
    "/category", "/categories", "/collections", "/shop/all", "/brands",
    # Editorial and account paths (bug 119): a 5-digit run in /blog/12345-...
    # or /news/2024/12345 made an article a "product page" to fetch.
    "/blog", "/news", "/help", "/support", "/article", "/wiki", "/forum",
    "/community", "/question", "/review", "/compare", "/guide", "/about",
    "/page/", "/test/", "/produktserie/",
    "/press", "/career", "/policy", "/terms", "/privacy", "/cart", "/account",
    "/login", "/checkout", "/wishlist", "/track",
    # Non-English search & category paths.
    "/produktsuche", "/suche", "/recherche", "/buscar", "/producttype/", "/f/",
    "/preisvergleich/", "/liste/", "/cat/", "/kategorie/", "/productcategory",
)

#: Markers that mean "one product" on their own.
_STRONG_MARKERS = (
    "/dp/", "/gp/product/",         # Amazon
    "/ip/",                            # Walmart
    "/itm/",                           # eBay
    "/-/a-",                           # Target
    "/product/", "/products/",         # generic / Shopify
    "/produkt/", "/produkte/", "/produit/", "/producto/", "/prodotto/",
    "/artikeldetails/", "/item/",
)

#: Reference / social hosts that are never retailers when doing unscoped
#: international product discovery.
_NON_RETAIL_HOSTS = frozenset((
    "wikipedia.org", "reddit.com", "youtube.com", "youtu.be", "facebook.com",
    "instagram.com", "tiktok.com", "x.com", "twitter.com", "linkedin.com",
    "pinterest.com", "quora.com", "github.com", "stackoverflow.com", "medium.com",
))

def _region_tld(region: str) -> str:
    """Country-code TLD suffix for a non-US ISO-3166 region code, or ''."""
    reg = (region or "").strip().lower()
    if not reg or reg == "us" or len(reg) != 2 or not reg.isalpha():
        return ""
    return "uk" if reg == "gb" else reg

_REGION_CURRENCY = {
    "ch": "CHF", "de": "EUR", "at": "EUR", "gb": "GBP", "fr": "EUR",
    "it": "EUR", "es": "EUR", "nl": "EUR", "be": "EUR", "ie": "EUR",
    "se": "SEK", "no": "NOK", "dk": "DKK", "fi": "EUR", "pl": "PLN",
    "cz": "CZK", "pt": "EUR", "ca": "CAD", "au": "AUD", "nz": "NZD",
    "jp": "JPY", "kr": "KRW", "in": "INR", "sg": "SGD", "hk": "HKD",
    "tw": "TWD", "br": "BRL", "mx": "MXN", "za": "ZAR", "ae": "AED",
    "il": "ILS", "us": "USD",
}


def _items_deadline(ctx: ProviderContext) -> float:
    """Shared engine deadline, or a fresh bounded budget for direct callers."""
    extra = getattr(ctx, "extra", {}) or {}
    try:
        value = float(extra.get("items_deadline", 0.0) or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    if value > 0:
        return value
    budget = float(getattr(getattr(ctx, "settings", None), "items_timeout_s", 30.0) or 30.0)
    return time.monotonic() + budget


def _discard_later(task: asyncio.Task) -> None:
    task.cancel()
    task.add_done_callback(lambda t: t.cancelled() or t.exception())


async def _within(awaitable, seconds: float, what: str):
    """Finish a coroutine within seconds without awaiting browser cleanup."""
    if seconds <= 0:
        close = getattr(awaitable, "close", None)
        if close:
            close()
        raise ProviderError("marketplace", f"{what} exceeded the find_items deadline")
    task = asyncio.ensure_future(awaitable)
    try:
        done, _pending = await asyncio.wait({task}, timeout=seconds)
    except asyncio.CancelledError:
        _discard_later(task)
        raise
    if task in done:
        return task.result()
    _discard_later(task)
    raise ProviderError("marketplace", f"{what} exceeded the find_items deadline")


#: Markers that a retailer uses for products *and* departments. Best Buy serves
#: both /site/sony-wh1000xm5/6505727.p and /site/logitech/computer-accessories,
#: so these only count alongside a product id.
_WEAK_MARKERS = ("/p/", "/site/", "/pd/", "/pdp/", "/buy/", "/shop/", "/artikel/", "/a/")

#: Product ids can be long numeric runs or mixed alphanumeric SKUs. Numeric
#: category ids alone are insufficient: a detail path marker is still required.
_PATH_ID = re.compile(r"\d{5,}")
_MIXED_PRODUCT_ID = re.compile(
    r"(?<![a-z0-9])(?=[a-z0-9-]{6,}(?:/|$))(?=[a-z0-9-]*[a-z])"
    r"(?=[a-z0-9-]*\d[a-z0-9-]*\d[a-z0-9-]*\d[a-z0-9-]*\d)[a-z0-9-]+(?=/|$)",
    re.I,
)
#: Comparison/offer aggregators also have one-product detail pages. The numeric
#: offer id distinguishes those from their list/category siblings.
_OFFER_DETAIL_PATH = re.compile(r"/(?:offersofproduct|compare)/\d+(?:[/_\-.]|$)", re.I)
_CATEGORY_ID = re.compile(r"(?:^|[/_-])(?:abcat|cat|c)\d{4,}(?:[/_\-.]|$)", re.I)


def _has_product_id(path: str) -> bool:
    return bool(_PATH_ID.search(path) or _MIXED_PRODUCT_ID.search(path))


def _domain_allowed(domain: str, allowed) -> bool:
    """Dot-boundary, case-folded host match -- the router's _host_allowed rule.

    The provider used to test ``a in d.domain`` (a SUBSTRING), so
    domains=["amazon.com"] admitted amazon.com.mx / .br / .au -- regional
    stores in other currencies -- and merge_items then picked the cheapest
    offer ACROSS currencies (bug 60). ``www.amazon.com`` is inside
    ``amazon.com``; ``amazon.com.au`` and ``notamazon.com`` are not.
    """
    host = (domain or "").lower().split(":", 1)[0]
    for a in allowed or ():
        a = (a or "").lower().strip().removeprefix("www.")
        if a and (host == a or host.endswith("." + a)):
            return True
    return False


_ACCESSORY_WORDS = frozenset({
    "accessory", "accessories", "adapter", "backpack", "bag", "cable", "carrying",
    "case", "charger", "cover", "hülle", "schutzhülle", "skin", "sleeve", "sticker",
})


def _candidate_relevant(q: Query, doc: Doc, *, require_specs: bool = True) -> bool:
    """Keep the requested model/spec, not an accessory or a neighboring SKU."""
    from .engines import _compact_code, query_terms, specific_terms

    query = q.text.lower()
    hay = f"{doc.title} {doc.snippet} {doc.url}".lower()
    compact = _compact_code(hay)
    specific = specific_terms(query_terms(q.text))
    if require_specs and specific and not all(_compact_code(term) in compact for term in specific):
        return False
    words = set(re.findall(r"[a-zäöüß]+", hay))
    accessories = words & _ACCESSORY_WORDS
    if not accessories:
        return True
    query_words = set(re.findall(r"[a-zäöüß]+", query))
    return bool(accessories & query_words)


def is_product_url(url: str) -> bool:
    """Whether a URL has the path shape of one product's detail page.

    Only the path participates: a ``redirect=/search`` query does not turn a
    detail page into catalog navigation. Offer-comparison detail routes are
    accepted by shape, while numeric list/category identifiers stay rejected.
    """
    try:
        path = urlsplit(url).path.lower()
    except ValueError:
        return False
    if len(path) <= 8:
        return False
    if _OFFER_DETAIL_PATH.search(path):
        return True
    if _CATEGORY_ID.search(path):
        return False
    hints = tuple(
        h for h in _NON_PRODUCT_HINTS
        if h != "/c/" or "/product/" not in path
    )
    if any(h in path for h in hints):
        return False
    if any(m in path for m in _STRONG_MARKERS):
        return True
    if any(m in path for m in _WEAK_MARKERS):
        return _has_product_id(path)
    return False


def _product_links(html: str, page: str, limit: int = 24) -> list[Doc]:
    """Product anchors from a catalog page, with their card text as context."""
    if not html:
        return []
    from selectolax.parser import HTMLParser

    tree = HTMLParser(html)
    out: list[Doc] = []
    seen: set[str] = set()
    for anchor in tree.css("a[href]")[:2000]:
        raw = anchor.attributes.get("href") or ""
        url = urljoin(page, raw)
        if not url.startswith(("http://", "https://")) or url in seen or not is_product_url(url):
            continue
        title = " ".join((
            anchor.attributes.get("aria-label") or anchor.text()
        ).split()).strip()
        parent = anchor.parent
        card = " ".join(parent.text().split())[:500] if parent is not None else title
        if len(title) < 3 and len(card) < 3:
            continue
        seen.add(url)
        out.append(Doc(url=url, title=title or card[:200], snippet=card, source="catalog"))
        if len(out) >= limit:
            break
    return out


#: items_vehicle_listings: where vehicles are sold. A car is a classified
#: listing on a results page, not a product page with one SKU, and none of
#: MARKETPLACES carries one -- "2022 ford f-150 fx4" answered with two eBay
#: decals after 68 s.
VEHICLE_SITES: tuple[str, ...] = (
    "autotrader.com", "cars.com", "cargurus.com", "carmax.com", "carvana.com",
    "edmunds.com", "truecar.com", "kbb.com", "carfax.com",
)
_MAKES = frozenset((
    "acura", "alfa", "audi", "bmw", "buick", "cadillac", "chevrolet", "chevy", "chrysler", "dodge",
    "fiat", "ford", "gmc", "honda", "hyundai", "infiniti", "jaguar", "jeep", "kia",
    "lexus", "lincoln", "maserati", "mazda", "mercedes", "mercedes-benz",
    "mitsubishi", "nissan", "porsche", "rivian", "subaru", "tesla", "toyota",
    "volkswagen", "vw", "volvo",
))
_VEHICLE_YEAR = re.compile(r"\b(?:19[89]\d|20[0-4]\d)\b")
#: A part or accessory for a vehicle is a retail product, not a vehicle.
_NOT_VEHICLE = re.compile(
    r"\b(?:decals?|stickers?|emblems?|badges?|parts?|accessor\w+|covers?|mats?|liners?|kits?|wheels?|rims?|"
    r"tires?|grilles?|bumpers?|lights?|lamps?|filters?|manuals?|keys?|fobs?|toys?|diecast|"
    r"die-cast|models? kit|lego|shirts?|hats?|posters?|brakes?|pads?|rotors?|battery|"
    r"batteries|wipers?|mirrors?|hitch|tonneau|exhaust|intake|shocks?|struts?)\b", re.I)
_FOR_SALE = re.compile(r"\b(?:for sale|used|pre-?owned|certified|dealer|near|miles?)\b", re.I)
_QUERY_STOP = frozenset(("for", "sale", "used", "new", "pre-owned", "preowned", "certified", "near", "me",
                         "the", "a", "an", "with", "and", "or", "in", "best", "deal", "deals", "price",
                         "cheap", "cheapest", "package", "pkg", "truck", "car", "suv", "within", "of"))


def is_vehicle_query(text: str) -> bool:
    """A query for a vehicle itself: a make, with a model year or for-sale
    wording, and no part / accessory word."""
    low = text.lower()
    words = set(re.findall(r"[a-z][a-z-]+", low))
    if not words & _MAKES or _NOT_VEHICLE.search(low):
        return False
    return bool(_VEHICLE_YEAR.search(low) or _FOR_SALE.search(low))


def vehicle_urls(text: str) -> list[str]:
    """Results pages for a vehicle query on sites whose URL shape is its
    make / model / year (each shape seen answering live, 2026-11-25). Used
    when web search finds no vehicle page: discovery was the single point
    of failure of the shopping path whenever the search engines refused."""
    low = text.lower()
    words = re.findall(r"[a-z0-9][a-z0-9.-]*", low)
    make = next((w for w in words if w in _MAKES), "")
    if not make:
        return []
    make = {"chevy": "chevrolet", "vw": "volkswagen", "mercedes": "mercedes-benz"}.get(make, make)
    rest = [w for w in words[words.index(next(w for w in words if w in _MAKES)) + 1:]
            if w not in _QUERY_STOP and not _VEHICLE_YEAR.fullmatch(w)]
    if not rest:
        return []
    model, extra = rest[0].strip(".-"), " ".join(rest[1:])
    flat = re.sub(r"[^a-z0-9]", "", model)
    ym = _VEHICLE_YEAR.search(low)
    year = ym.group(0) if ym else ""
    kw = ("?keywordPhrases=" + extra.replace(" ", "+")) if extra else ""
    if year:
        return [
            f"https://www.autotrader.com/cars-for-sale/{year}/{make}/{flat}{kw}",
            f"https://www.kbb.com/cars-for-sale/used/{year}/{make}/{flat}{kw}",
            f"https://www.carmax.com/cars/{make}/{model}?year={year}-{year}",
            f"https://www.carvana.com/cars/{make}-{flat}",
        ]
    return [
        f"https://www.autotrader.com/cars-for-sale/{make}/{flat}{kw}",
        f"https://www.carmax.com/cars/{make}/{model}",
        f"https://www.carvana.com/cars/{make}-{flat}",
    ]


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def vehicle_items(html: str, page: str, query: str = "") -> list[Item]:
    """Vehicle listings on a results page as Items, from the same rows a
    read prints (extract.with_listings). With ``query``, only cars whose row
    states every query term other than the year and filler words (a package
    like "fx4" included) are kept; cars of the asked model year win, and
    only when the page has none are other years returned (marked in meta)."""
    from ..extract import with_listings

    text = with_listings("", html, page, packages=True)
    at = text.find("## Listings")
    if at < 0:
        return []
    low = query.lower()
    years = set(_VEHICLE_YEAR.findall(low))
    terms = [_squash(w) for w in re.findall(r"[a-z0-9][a-z0-9.-]*", low)
             if w not in _QUERY_STOP and not _VEHICLE_YEAR.fullmatch(w)]
    terms = [t for t in terms if len(t) >= 2]
    domain = urlsplit(page).netloc.lower().removeprefix("www.")
    out: list[Item] = []
    other_year: list[Item] = []
    for line in text[at:].splitlines():
        if not line.startswith("- "):
            continue
        parts = line[2:].split(" | ")
        name = parts[0]
        attrs: dict[str, str] = {}
        price, seller, link = "", "", ""
        for p in parts[1:]:
            if p.startswith("$") and not price:
                price = p
            elif p.endswith(" mi") and p[:1].isdigit():
                attrs["mileage"] = p
            elif p.startswith("VIN "):
                attrs["vin"] = p[4:]
            elif p.startswith("distance "):
                attrs["distance_mi"] = p[9:]
            elif p.startswith("pkgs: "):
                attrs["packages"] = p[6:]
            elif p.startswith("history: "):
                attrs["history"] = p[9:]
            elif p.startswith("http"):
                link = p
            elif "(" in p and p.endswith(")"):
                seller, _, where = p[:-1].partition("(")
                seller = seller.strip()
                attrs["location"] = where.strip()
            else:
                attrs.setdefault("details", "")
                attrs["details"] = (attrs["details"] + "; " + p).strip("; ")
        if not attrs.get("vin") or not price:
            # No VIN: not one car. No price: nothing to compare.
            continue
        flat = _squash(line)
        if any(t not in flat for t in terms):
            continue
        year_ok = not years or any(y in name for y in years)
        (out if year_ok else other_year).append(Item(
            title=name, url=link or f"{page}#{attrs['vin']}", price=parse_price(price),
            seller=seller or domain, condition="used" if name.lower().startswith("used") else "",
            identity=f"vin:{attrs['vin']}", attributes=attrs, source=domain,
            meta={"extraction": "listing_row", "page": page, **({} if year_ok else {"year_match": False})},
        ))
    # The asked model year first; a page with none of that year still answers
    # with the cars that match everything else (each row states its year).
    return out or other_year


class MarketplaceItems(Provider):
    """Shopping results assembled from web search plus JSON-LD extraction."""

    name = "marketplace"
    caps = frozenset({Capability.SHOPPING})

    def __init__(
        self, domains: tuple[str, ...] = MARKETPLACES, *, max_pages: int = 8,
        detail_tier: int = 1,
    ) -> None:
        super().__init__()
        self.domains = tuple(domains)
        self.max_pages = max_pages
        self.detail_tier = max(0, min(2, detail_tier))

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        """Provider interface: return the candidate product pages as documents.

        :meth:`find_items` is the interesting entry point; this exists so the
        router can treat shopping like any other intent.
        """
        items = await self.find_items(q, ctx)
        return [
            Doc(
                url=it.url,
                title=it.title,
                snippet=f"{it.price} · {it.seller or it.domain}",
                source=self.name,
                rank=i,
                meta={"item": it.model_dump()},
            )
            for i, it in enumerate(items)
        ]

    async def find_items(self, q: Query, ctx: ProviderContext) -> list[Item]:
        """Search, fetch candidate product pages in parallel, extract items."""
        if (getattr(ctx.settings, "items_vehicle_listings", False) and not q.domains
                and self.domains == MARKETPLACES and is_vehicle_query(q.text)):
            # A miss (no page, no matching car, every page refused) falls
            # through to the retail path: the query may not be a vehicle.
            try:
                found = await self._vehicles(q, ctx)
            except Exception:  # noqa: BLE001
                found = []
            if found:
                return found
        deadline = _items_deadline(ctx)
        unscoped_intl = (
            not q.domains
            and self.domains == MARKETPLACES
            and (q.region or "us").lower() != "us"
        )
        tld = _region_tld(q.region) if unscoped_intl else ""
        allowed = () if unscoped_intl else tuple(q.domains or self.domains)

        def select(documents: list[Doc]) -> list[Doc]:
            relevant = [
                d for d in documents
                if not _domain_allowed(d.domain, q.exclude_domains)
                and _candidate_relevant(q, d, require_specs=False)
            ]
            if unscoped_intl:
                raw = [
                    d for d in relevant
                    if is_product_url(d.url)
                    and not _domain_allowed(d.domain, _NON_RETAIL_HOSTS)
                ]
                if tld:
                    local = [d for d in raw if _domain_allowed(d.domain, (tld,))]
                    # Local offers outrank an unrelated US storefront. Other
                    # hosts remain a fallback only when no local detail exists.
                    raw = local or raw
                return raw[: self.max_pages]
            return [
                d for d in relevant
                if is_product_url(d.url) and _domain_allowed(d.domain, allowed)
            ][: self.max_pages]

        remaining = deadline - time.monotonic()
        try:
            docs = await _within(self._discover(q, ctx), remaining, "product discovery")
        except Exception as exc:
            extra = getattr(ctx, "extra", None)
            if isinstance(extra, dict):
                extra["product_discovery_error"] = exc
            raise
        extra = getattr(ctx, "extra", None)
        if isinstance(extra, dict):
            # Browser fallback changes the DETAIL tier, not the query. Reusing
            # discovery prevents one lookup from opening every provider breaker.
            extra["product_discovery_docs"] = docs
        candidates = select(docs)
        if not candidates and docs and deadline - time.monotonic() > 0.05:
            # Generic spec searches often return catalog hubs. Read a bounded
            # number for product links instead of returning the hubs as items.
            expanded = await self._expand_catalogs(q, docs, ctx, deadline, allowed, tld)
            candidates = select(expanded)
        if not candidates:
            return []

        # Browser detail reads are expensive and a sidecar serializes one host
        # anyway. Queue same-host candidates here rather than opening every tab
        # and RPC at once (which starved the active challenge clear until the
        # shared deadline). Two different hosts may still make progress.
        domain_locks: dict[str, asyncio.Lock] = {}
        browser_slots = asyncio.Semaphore(min(2, len(candidates)))

        async def read_candidate(doc: Doc) -> list[Item]:
            kw = {
                "allowed": allowed,
                "query": q.text,
                "default_currency": _REGION_CURRENCY.get((q.region or "us").lower(), "USD"),
            }
            if self.detail_tier < 2:
                return await self._one(doc, ctx, **kw)
            dom = (doc.domain or urlsplit(doc.url).netloc).lower().removeprefix("www.")
            lock = domain_locks.setdefault(dom, asyncio.Lock())
            async with lock, browser_slots:
                return await self._one(doc, ctx, **kw)

        tasks = [asyncio.ensure_future(read_candidate(d)) for d in candidates]
        remaining = max(0.0, deadline - time.monotonic())
        done, pending = await asyncio.wait(tasks, timeout=remaining)
        for task in pending:
            _discard_later(task)
        results = []
        for task in tasks:
            if task in done and not task.cancelled():
                results.append(task.exception() or task.result())
            else:
                results.append(asyncio.TimeoutError("find_items detail deadline"))

        # A discovery page can outlive the product it references. When every
        # candidate is conclusively gone, preserve that answer instead of
        # reporting a provider outage or repeating the same reads in a browser.
        missing = [r for r in results if isinstance(r, NotFound)]
        if results and len(missing) == len(results):
            raise missing[0]

        items: list[Item] = []
        failures: list[str] = []
        completed = 0
        for d, result in zip(candidates, results):
            if isinstance(result, NotFound):
                completed += 1
            elif isinstance(result, BaseException):
                failures.append(f"{d.domain}: {type(result).__name__}: {str(result)[:80]}")
            else:
                completed += 1
                items.extend(result)
        if failures and not items:
            detail = (
                f"all {len(candidates)} product pages failed"
                if not completed else
                f"no priced offers; {len(failures)} of {len(candidates)} product pages failed"
            )
            raise ProviderError(self.name, detail + ": " + "; ".join(failures)[:400])
        if pending and not items:
            raise ProviderError(
                self.name,
                f"product detail deadline left {len(pending)} of {len(candidates)} pages incomplete: "
                + "; ".join(failures)[:400],
            )
        expected_currency = _REGION_CURRENCY.get((q.region or "us").lower()) if unscoped_intl else None
        if expected_currency:
            items = [it for it in items if it.price.currency == expected_currency]
        return items

    #: items_vehicle_listings: results pages read per query, and how long one
    #: may take (a page behind a browser-only wall must not hold the answer).
    VEHICLE_PAGES = 5
    VEHICLE_BUDGET_S = 30.0

    async def _vehicles(self, q: Query, ctx: ProviderContext) -> list[Item]:
        """A vehicle query: results pages on the vehicle marketplaces, one
        Item per car (VIN-keyed, so two trucks never merge), cheapest first."""
        text = q.text if _FOR_SALE.search(q.text) else f"{q.text} for sale"
        docs: list[Doc] = []
        router = getattr(ctx, "router", None)
        if router is not None:
            # Unscoped first: eight ``site:`` terms make a 29-word query that
            # one engine rejected as prose and another blocked (live), while
            # the plain query's first page is vehicle marketplaces anyway.
            try:
                res = await router.search(Query(text=text, intent="web", k=max(q.k * 2, 12)),
                                          allow_expensive=False)
                docs = [d for d in res.docs if _domain_allowed(d.domain, VEHICLE_SITES)]
            except Exception:  # noqa: BLE001 -- the scoped search decides
                docs = []
        if not docs:
            try:
                docs = await self._discover(
                    Query(text=text, intent="shopping", k=q.k, domains=list(VEHICLE_SITES)), ctx)
            except Exception:  # noqa: BLE001 -- the direct pages below still answer
                docs = []
        if not any(_domain_allowed(d.domain, VEHICLE_SITES) for d in docs):
            # No engine found a vehicle page (or every engine refused): ask
            # the marketplaces directly.
            docs = [Doc(url=u, title=q.text, source=self.name) for u in vehicle_urls(q.text)]
        seen: set[str] = set()
        pages: list[Doc] = []
        for d in docs:
            # One page per site first: each site's results repeat across its URLs.
            if _domain_allowed(d.domain, VEHICLE_SITES) and d.domain not in seen:
                seen.add(d.domain)
                pages.append(d)
        pages = pages[: self.VEHICLE_PAGES]
        if not pages:
            return []

        async def one(d: Doc) -> list[Item]:
            res = await ctx.ladder.fetch(d.url)
            page = res.final_url or d.url
            loop = asyncio.get_running_loop()
            items = await loop.run_in_executor(None, vehicle_items, res.body or "", page, q.text)
            for it in items:
                it.meta["tier"] = res.tier
            return items

        # One deadline for all pages, and no waiting on a cancelled fetch to
        # unwind (wait_for does; a browser pass took 90 s to let go live): the
        # pages that answered in time are the answer.
        tasks = [asyncio.ensure_future(one(d)) for d in pages]
        done, pending = await asyncio.wait(tasks, timeout=self.VEHICLE_BUDGET_S)
        for t in pending:
            t.add_done_callback(lambda f: f.cancelled() or f.exception())
            t.cancel()
        results = [t.exception() or t.result() if t in done and not t.cancelled()
                   else asyncio.TimeoutError(f"over {self.VEHICLE_BUDGET_S:.0f} s") for t in tasks]
        items: list[Item] = []
        failures: list[str] = []
        for d, r in zip(pages, results):
            if isinstance(r, BaseException):
                failures.append(f"{d.domain}: {type(r).__name__}: {str(r)[:80]}")
            else:
                items.extend(r)
        if failures and len(failures) == len(pages):
            raise ProviderError(
                self.name, f"all {len(pages)} vehicle pages failed: " + "; ".join(failures)[:400])
        items.sort(key=lambda it: it.price.amount if it.price.amount is not None else float("inf"))
        return items

    async def _expand_catalogs(
        self,
        q: Query,
        docs: list[Doc],
        ctx: ProviderContext,
        deadline: float,
        allowed: tuple[str, ...],
        tld: str,
    ) -> list[Doc]:
        """Read up to three in-scope catalog pages for detail-page links."""
        seeds: list[Doc] = []
        seen: set[str] = set()
        for doc in docs:
            host = doc.domain
            if not doc.url.startswith(("http://", "https://")) or doc.url in seen:
                continue
            if _domain_allowed(host, _NON_RETAIL_HOSTS):
                continue
            if allowed and not _domain_allowed(host, allowed):
                continue
            if tld and not _domain_allowed(host, (tld,)):
                continue
            seen.add(doc.url)
            seeds.append(doc)
            if len(seeds) >= 3:
                break
        if not seeds:
            return []

        async def links(doc: Doc) -> list[Doc]:
            res = await ctx.ladder.fetch(doc.url, max_tier=self.detail_tier)
            page = res.final_url or doc.url
            landed = urlsplit(page).netloc
            if allowed and landed and not _domain_allowed(landed, allowed):
                return []
            body = res.body or ""
            if len(body) >= 32768:
                return await asyncio.to_thread(_product_links, body, page)
            return _product_links(body, page)

        tasks = [asyncio.ensure_future(links(doc)) for doc in seeds]
        done, pending = await asyncio.wait(
            tasks, timeout=max(0.0, deadline - time.monotonic())
        )
        for task in pending:
            _discard_later(task)
        out: list[Doc] = []
        for task in done:
            if task.cancelled() or task.exception() is not None:
                continue
            out.extend(task.result())
        return out

    async def _discover(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        """Find candidate product pages, with failover.

        Discovery goes through the router when there is one. Calling a single
        engine directly makes that engine a single point of failure for the
        whole shopping path -- when DuckDuckGo started refusing this client
        mid-development, item lookup returned nothing even though Bing and the
        browser tier were both available and willing.

        Intent is ``web``, not ``shopping``: routing a shopping intent here
        would select this very provider and recurse.
        """
        extra = getattr(ctx, "extra", {}) or {}
        if isinstance(extra, dict):
            if "product_discovery_docs" in extra:
                return list(extra["product_discovery_docs"])
            if extra.get("product_discovery_error") is not None:
                raise ProviderError(
                    self.name,
                    f"discovery already failed for this lookup: {extra['product_discovery_error']}",
                )
        reg = (q.region or "us").lower()
        unscoped_intl = (
            not q.domains
            and self.domains == MARKETPLACES
            and reg != "us"
        )
        scoped = Query(
            text=q.text,
            intent="web",
            k=max(q.k * 2, 16 if unscoped_intl else 12),
            domains=[] if unscoped_intl else list(q.domains or self.domains),
            # Non-retail/reference hosts are filtered after fusion below. Adding
            # that whole set as -site: operators makes the SERP look like prose
            # and triggers provider walls; only caller-supplied exclusions go out.
            exclude_domains=list(q.exclude_domains),
            locale=q.locale,
            region=q.region,
        )
        router = getattr(ctx, "router", None)
        if router is not None:
            # One fan-out only. Router.search_wall_rescue already owns its one
            # browser-backed SERP rescue; repeating the whole fan-out here and
            # again in SidecarListings amplified one failure into four health
            # strikes and poisoned later queries on the shared engine.
            res = await router.search(scoped, allow_expensive=False)
            if res.docs:
                return res.docs
            if not getattr(res, "used", ()) and (res.failed or getattr(res, "skipped", {})):
                raise ProviderError(
                    self.name,
                    f"discovery failed: failed={res.failed}, skipped={getattr(res, 'skipped', {})}",
                )
            # At least one provider answered and none had a candidate: an
            # honest empty. A fully skipped/failed fan-out is never this case.
            return []

        from .engines import DuckDuckGo

        try:
            return await DuckDuckGo().search(scoped, ctx)
        except ProviderError as exc:
            raise ProviderError(self.name, f"discovery failed: {exc}") from exc

    async def _one(
        self,
        doc: Doc,
        ctx: ProviderContext,
        *,
        allowed=(),
        query: str = "",
        default_currency: str = "USD",
    ) -> list[Item]:
        """Read one landed detail page and verify only its own priced offer."""
        fetch_kw: dict[str, Any] = {"max_tier": self.detail_tier}
        extra = getattr(ctx, "extra", {}) or {}
        if self.detail_tier == 2 and isinstance(extra, dict) and "product_discovery_docs" in extra:
            # The cheap provider already proved tiers 0/1 were walled. Starting
            # another full climb for every browser candidate repeats those same
            # failures inside the shared deadline; continue at the render tier.
            fetch_kw["force_tier"] = 2
        res = await ctx.ladder.fetch(doc.url, **fetch_kw)
        page = res.final_url or doc.url
        landed = urlsplit(page).netloc.lower().removeprefix("www.")
        if allowed and landed and not _domain_allowed(landed, allowed):
            raise ProviderError(self.name, f"{doc.domain}: redirected off-scope to {landed}")
        if not is_product_url(page):
            return []

        body = res.body or ""
        from ..net.blocks import classify, is_captcha_url

        verdict = classify(
            int(getattr(res, "status", 200) or 200),
            {"content-type": getattr(res, "content_type", "") or ""},
            body,
            content_type=getattr(res, "content_type", "") or "",
        )
        if verdict.blocked or (not verdict.ok and is_captcha_url(page)):
            raise Blocked(
                verdict.reason if verdict.blocked else "url:captcha",
                verdict.vendor,
                int(getattr(res, "status", 200) or 200),
            )
        if verdict.reason in ("http_404", "http_410"):
            # A confirmed missing item has no offer to extract. Unrelated
            # recommendation cards on that page must never become the requested
            # product's price. Thin-but-valid product markup still gets the
            # normal extraction path below.
            raise NotFound(page, status=410 if verdict.reason == "http_410" else 404)

        def page_items(items: list[Item], extraction: str) -> list[Item]:
            from ..fuse import canonical_url

            priced = [
                it for it in items
                if it.price.amount is not None and not _is_stale_availability(it.availability)
            ]
            if query:
                priced = [
                    it for it in priced
                    if _candidate_relevant(
                        Query(text=query),
                        Doc(url=it.url, title=it.title, snippet=doc.snippet),
                    )
                ]
            if not priced:
                return []
            own = [it for it in priced if canonical_url(it.url) == canonical_url(page)]
            # Multiple unrelated nodes are a carousel/list, not offers for the
            # requested detail page. A single node with a canonical/offer alias
            # remains valid on a recognized detail route.
            selected = own or (priced if len(priced) == 1 else [])
            for item in selected:
                item.verified = True
                item.meta["tier"] = res.tier
                item.meta["extraction"] = extraction
            return selected

        def unavailable_only(items: list[Item]) -> bool:
            from ..fuse import canonical_url

            priced = [it for it in items if it.price.amount is not None]
            own = [it for it in priced if canonical_url(it.url) == canonical_url(page)]
            selected = own or (priced if len(priced) == 1 else [])
            return bool(selected) and all(_is_stale_availability(it.availability) for it in selected)

        currency_kw = (
            {"default_currency": default_currency}
            if default_currency and default_currency != "USD" else {}
        )
        if len(body) >= 32768:
            items = await asyncio.to_thread(items_from_html, body, page, landed, **currency_kw)
        else:
            items = items_from_html(body, page, source=landed, **currency_kw)
        selected = page_items(items, "jsonld")
        if selected:
            return selected
        if unavailable_only(items):
            return []

        # State-backed storefronts publish the same offer outside JSON-LD.
        # Generic embedded/DOM extraction requires title and detail-page context
        # so related-card prices cannot become the main product's price.
        embedded = await asyncio.to_thread(
            embedded_items_from_html,
            body,
            page,
            title=doc.title,
            default_currency=default_currency,
            source=landed,
        )
        selected = page_items(embedded, "embedded")
        if selected:
            return selected
        if unavailable_only(embedded):
            return []

        price = price_from_meta(body, default_currency=default_currency)
        extraction = "meta"
        if price.amount is None:
            price = await asyncio.to_thread(
                price_from_detail_html,
                body,
                page,
                title=doc.title,
                default_currency=default_currency,
            )
            extraction = "detail_page"
        # price_from_meta/price_from_detail_html already apply the regional
        # default only when the page declares no currency. Never rewrite an
        # explicit USD value into the market's currency.
        page_verified = price.amount is not None
        if price.amount is None:
            escalations = getattr(res, "escalations", ()) or ()
            if any(str(e).startswith("accepted_thin:") for e in escalations):
                raise ProviderError(
                    self.name,
                    f"{doc.domain}: unusable thin page ({escalations[-1]})",
                )
            price = snippet_offer_price(doc.snippet)
            page_verified = False
        if not doc.title or price.amount is None:
            return []
        verified = page_verified
        if not verified and query and not _candidate_relevant(Query(text=query), doc):
            return []
        return [
            Item(
                title=doc.title,
                url=page,
                price=price,
                seller=landed,
                source=landed,
                verified=verified,
                identity=identity_for(title=doc.title, url=page),
                meta={"tier": res.tier, "extraction": extraction if verified else "snippet_fallback"},
            )
        ]


class SidecarListings(Provider):
    """Listing extraction through SwarmIO's browser.

    For pages whose prices only exist after JavaScript runs, or whose HTML is
    behind a challenge. Expensive, so the router reaches for it last.
    """

    name = "sidecar_listings"
    caps = frozenset({Capability.SHOPPING, Capability.LOCAL})
    cost_per_1k = 5.0

    def __init__(self, *, max_pages: int = 8) -> None:
        super().__init__()
        self.max_pages = max_pages

    async def search(self, q: Query, ctx: ProviderContext) -> list[Doc]:
        items = await self.find_items(q, ctx)
        return [
            Doc(url=i.url, title=i.title, snippet=str(i.price), source=self.name, rank=n,
                meta={"item": i.model_dump()})
            for n, i in enumerate(items)
        ]

    async def find_items(self, q: Query, ctx: ProviderContext) -> list[Item]:
        sc = getattr(ctx.ladder, "sidecar", None)
        if sc is None or not sc.available:
            raise ProviderError(self.name, "sidecar unavailable")

        international = not q.domains and (q.region or "us").lower() != "us"
        extra = getattr(ctx, "extra", {}) or {}
        prior_discovery = isinstance(extra, dict) and (
            "product_discovery_docs" in extra or "product_discovery_error" in extra
        )
        if international or prior_discovery or await sc.backend_kind() == "engine":
            # The Rust engine speaks the protocol verbs but not the sidecar
            # script's composed research_listings pipeline — SERP scraping has
            # no engine equivalent by design (the engine owns verbs, not web
            # search). The same shopping intent is served with the engine's
            # own primitives instead: router discovery, the ladder's browser
            # tier for JS-rendered prices, JSON-LD/meta extraction. One
            # backend, one adapter less, and the router's fallback provider
            # answers instead of erroring on an unknown verb.
            #
            # The same path is mandatory after the cheap marketplace provider
            # already discovered candidates, on EVERY backend and for scoped
            # queries too. Otherwise Patchright research_listings repeats the
            # SERP and starts a second full crawl inside the original lookup's
            # deadline instead of reading the candidates already in hand.
            return await self._engine_items(q, ctx)

        res = await sc.research_listings(
            q.text,
            sources=list(q.domains or self.default_sources()),
            extract_fields=["price", "brand", "condition", "availability"],
        )
        if not res.get("ok"):
            raise ProviderError(self.name, str(res.get("error"))[:200])

        # The sidecar was ASKED for these sources; rows from anywhere else are
        # not the answer to the question (bug 60: an ad or comparison-site hop
        # in its SERP scrape went out as a listing). Same predicate as the
        # cheap path. The cap is a cost bound -- engine.find_items trims the
        # merged result to k, so unbounded rows only buy merge work.
        allowed = tuple(q.domains or self.default_sources())
        cap = max(q.k * 4, 40)
        out: list[Item] = []
        for raw in res.get("listings") or res.get("items") or []:
            url = raw.get("url") or ""
            if not url.startswith("http"):
                continue
            if allowed and not _domain_allowed(urlsplit(url).netloc, allowed):
                continue
            title = str(raw.get("title") or "")
            if not is_product_url(url) or not _candidate_relevant(
                q, Doc(url=url, title=title, snippet=str(raw.get("snippet") or ""))
            ):
                continue
            price = parse_price(str(raw.get("price") or ""))
            if price.amount is None:
                continue
            if len(out) >= cap:
                break
            attrs = raw.get("attributes") or {}
            out.append(
                Item(
                    title=title,
                    url=url,
                    price=price,
                    seller=str(raw.get("seller") or urlsplit(url).netloc),
                    brand=str(attrs.get("brand") or ""),
                    condition=str(attrs.get("condition") or ""),
                    availability=str(attrs.get("availability") or ""),
                    attributes={k: str(v) for k, v in attrs.items()},
                    source=self.name,
                    verified=bool(raw.get("verified")),
                    identity=identity_for(brand=str(attrs.get("brand") or ""), title=title, url=url),
                )
            )
        return out

    async def _engine_items(self, q: Query, ctx: ProviderContext) -> list[Item]:
        """Engine-backend realization of this provider's intent.

        Delegates to the marketplace flow scoped to this provider's sources:
        same discovery discipline (router first, one engine directly as the
        failover), same rendered-page extraction. Items are tagged so an
        agent can see which backend served them.
        """
        if not q.domains:
            prov = MarketplaceItems(max_pages=self.max_pages, detail_tier=2)
        else:
            prov = MarketplaceItems(
                domains=tuple(q.domains),
                max_pages=self.max_pages,
                detail_tier=2,
            )
        from ..net.ladder import ESCALATION_NO_WAIT

        extra = getattr(ctx, "extra", {}) or {}
        resume = isinstance(extra, dict) and (
            "product_discovery_docs" in extra or "product_discovery_error" in extra
        )
        # Every candidate task inherits this context. Its first rendered attempt
        # is the continuation of the cheap attempt that just drew the wall, not a
        # new request that should sleep behind that wall's domain backoff.
        token = ESCALATION_NO_WAIT.set(resume)
        try:
            items = await prov.find_items(q, ctx)
        finally:
            ESCALATION_NO_WAIT.reset(token)
        for it in items:
            it.meta["backend"] = "engine"
        return items

    @staticmethod
    def default_sources() -> list[str]:
        return list(MARKETPLACES[:6])
