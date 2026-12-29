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
from functools import lru_cache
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
from ..models import Capability, Doc, Item, Price, Query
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
    "/page/", "/test/", "/produktserie/", "/picks/", "/r/", "/comments/", "/status/",
    "/press", "/career", "/policy", "/terms", "/privacy", "/cart", "/account",
    "/login", "/checkout", "/wishlist", "/track",
    # Non-English search & category paths.
    "/produktsuche", "/suche", "/recherche", "/buscar", "/producttype/", "/f/",
    "/preisvergleich/", "/liste/", "/cat/", "/kategorie/", "/productcategory",
)

#: Exact or prefix paths that identify social/editorial/reference pages rather
#: than retail catalog hubs or vehicle listing pages (works across any domain).
_NON_CATALOG_PATHS = (
    "/wiki", "/r/", "/comments/", "/status/", "/picks/", "/blog", "/news",
    "/help", "/support", "/article", "/forum", "/community", "/question",
    "/review", "/guide", "/about", "/press", "/career", "/policy", "/terms",
    "/privacy",
)


def _is_editorial_or_social(url: str) -> bool:
    """True when a URL path is structurally editorial, reference, or social."""
    try:
        path = urlsplit(url).path.lower()
    except ValueError:
        return True
    if path in ("/watch", "/shorts") or path.startswith(("/watch/", "/shorts/")):
        return True
    return any(h in path for h in _NON_CATALOG_PATHS)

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

#: Backwards-compatible alias kept empty; structural path checks in
#: :func:`_is_editorial_or_social` filter non-retail pages across all domains.
_NON_RETAIL_HOSTS: frozenset[str] = frozenset()

_LANG_CODES = frozenset((
    "en", "de", "fr", "it", "es", "pt", "nl", "sv", "nb", "no", "da", "fi",
    "pl", "cs", "ja", "ko", "zh", "he", "ar", "tr", "ru", "hi", "rm",
))
_PATH_LOCALE_PAIR = re.compile(r"^/([a-z]{2})[-_]([a-z]{2})(?:/|$)", re.I)
_PATH_LOCALE_ONE = re.compile(r"^/([a-z]{2})(?:/|$)", re.I)


def _norm_cc(code: str) -> str:
    c = (code or "").strip().lower()
    return "gb" if c == "uk" else c


@lru_cache(maxsize=4096)
def _url_locale_region(url_or_domain: str) -> str:
    """Infer an ISO-3166 region code structurally from a URL's ccTLD or leading locale path.

    Zero hardcoded domains: works for any ccTLD (``shop.de``, ``argos.co.uk``,
    ``store.jp``) and any localized generic-TLD storefront path (``/en-gb/``,
    ``/de-ch/``, ``/ch-de/``, ``/en-ca/``, ``/uk/``). Returns ``""`` when no
    country is structurally declared.
    """
    raw = (url_or_domain or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw if "://" in raw else f"https://{raw}")
    host = (parsed.netloc or "").lower().split(":", 1)[0].removeprefix("www.")
    if "." in host:
        cc = _norm_cc(host.rsplit(".", 1)[-1])
        if cc in _REGION_CURRENCY:
            return cc
    path = (parsed.path or "").lower()
    m2 = _PATH_LOCALE_PAIR.match(path)
    if m2:
        a, b = m2.group(1).lower(), m2.group(2).lower()
        cc_a, cc_b = _norm_cc(a), _norm_cc(b)
        if a in _LANG_CODES and cc_b in _REGION_CURRENCY:
            return cc_b
        if cc_a in _REGION_CURRENCY:
            return cc_a
        if cc_b in _REGION_CURRENCY:
            return cc_b
    m1 = _PATH_LOCALE_ONE.match(path)
    if m1:
        cc = _norm_cc(m1.group(1))
        if cc in _REGION_CURRENCY:
            return cc
    return ""


def _host_default_currency(url_or_domain: str, fallback: str) -> str:
    """Derive implicit currency structurally from ccTLD or locale path without hardcoding stores."""
    url_cc = _url_locale_region(url_or_domain)
    if url_cc and url_cc in _REGION_CURRENCY:
        return _REGION_CURRENCY[url_cc]
    raw = (url_or_domain or "").strip()
    parsed = urlsplit(raw if "://" in raw else f"https://{raw}")
    host = (parsed.netloc or "").lower().split(":", 1)[0].removeprefix("www.")
    last = host.rsplit(".", 1)[-1] if "." in host else ""
    if last in ("com", "us"):
        return "USD"
    return fallback


def _domain_health_key(
    domain: str,
    ctx: ProviderContext,
    query_words: frozenset[str] = frozenset(),
) -> tuple[int, int, int, int]:
    """Rank domains by brand match + observed ProfileStore block health & item yield.

    Health buckets: 0 (open/healthy), 1 (mixed), 2 (consistently blocked).
    Yield buckets: 0 (proven price-yielding store), 1 (unseen / mixed),
    2 (200-OK host that repeatedly yielded 0 priced items, e.g. editorial/shell).
    """
    host = (domain or "").lower().split(":", 1)[0].removeprefix("www.")
    health_bucket = 0
    yield_bucket = 1
    penalty = 0
    profiles = getattr(getattr(ctx, "ladder", None), "profiles", None)
    if profiles is not None and hasattr(profiles, "get") and host:
        try:
            prof = profiles.get(host)
            blocks = int(getattr(prof, "blocks", 0) or 0)
            successes = int(getattr(prof, "successes", 0) or 0)
            if blocks > 0 and successes == 0:
                health_bucket = 2
                penalty = blocks
            elif blocks > 0 and successes <= blocks:
                health_bucket = 1
                penalty = blocks - successes
            i_fetches = int(getattr(prof, "item_fetches", 0) or 0)
            i_found = int(getattr(prof, "items_found", 0) or 0)
            if i_found > 0:
                yield_bucket = 0
            elif i_fetches >= 2 and i_found == 0:
                yield_bucket = 2
        except Exception:  # noqa: BLE001
            pass
    base = host.split(".", 1)[0] if host else ""
    brand_rank = 0 if (health_bucket < 2 and base and base in query_words) else 1
    return (brand_rank, health_bucket, yield_bucket, penalty)


def _rank_candidates(
    cands: list[Doc],
    ctx: ProviderContext,
    query_words: frozenset[str],
) -> list[Doc]:
    """Order candidate product pages: open, proven-yield, snippet-priced storefronts first, diversified per host."""
    seen_host: dict[str, int] = {}
    keyed: list[tuple[tuple[int, int, int, int, int, int], Doc]] = []
    for idx, d in enumerate(cands):
        host = (d.domain or urlsplit(d.url).netloc).lower().split(":", 1)[0].removeprefix("www.")
        occ = seen_host.get(host, 0)
        seen_host[host] = occ + 1
        brand_rank, health_bucket, yield_bucket, _pen = _domain_health_key(host, ctx, query_words)
        has_snip_price = 0 if (d.snippet and snippet_offer_price(d.snippet).amount is not None) else 1
        keyed.append(((health_bucket, yield_bucket, brand_rank, has_snip_price, occ, idx), d))
    keyed.sort(key=lambda pair: pair[0])
    return [d for _k, d in keyed]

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


_SLUG_PRODUCT_MARKERS = ("/p/", "/pd/", "/pdp/", "/buy/", "/artikel/")
_SHOP_BUY_RE = re.compile(r"/shop/buy-[a-z0-9-]+/[a-z0-9][a-z0-9-]{3,}", re.I)
_T_PRODUCT_RE = re.compile(r"/t/[a-z0-9-]{4,}/[a-z0-9-]{4,}", re.I)
_CLEAN_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+){1,}(?:\.html?)?$", re.I)


def _has_clean_product_slug(path: str, marker: str) -> bool:
    """True when the segment after ``marker`` is a specific product slug (e.g.
    ``/p/mx-master-3s`` or ``/buy/macbook-air-m3``) rather than a bare category."""
    idx = path.find(marker)
    if idx < 0:
        return False
    tail = path[idx + len(marker):].strip("/")
    if not tail:
        return False
    seg = tail.split("/", 1)[0]
    if len(seg) < 5 or seg in ("all", "new", "sale", "deals", "accessories"):
        return False
    return bool(_CLEAN_SLUG_RE.match(seg))


@lru_cache(maxsize=4096)
def is_product_url(url: str) -> bool:
    """Whether a URL has the path shape of one product's detail page.

    Only the path participates: a ``redirect=/search`` query does not turn a
    detail page into catalog navigation. Offer-comparison detail routes and
    clean-slug product paths under ``/p/``, ``/pd/``, ``/pdp/``, ``/buy/``,
    ``/artikel/``, ``/shop/buy-<cat>/<slug>``, and ``/t/<slug>/<sku>`` are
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
    if _SHOP_BUY_RE.search(path) or _T_PRODUCT_RE.search(path):
        return True
    for m in _SLUG_PRODUCT_MARKERS:
        if m in path:
            if _has_product_id(path) or _has_clean_product_slug(path, m):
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
        self, domains: tuple[str, ...] = (), *, max_pages: int = 8,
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
        explicit_domains = tuple(q.domains or self.domains)
        if (getattr(ctx.settings, "items_vehicle_listings", False) and not explicit_domains
                and is_vehicle_query(q.text)):
            # A miss (no page, no matching car, every page refused) falls
            # through to the retail path: the query may not be a vehicle.
            try:
                found = await self._vehicles(q, ctx)
            except Exception:  # noqa: BLE001
                found = []
            if found:
                return found
        deadline = _items_deadline(ctx)
        reg = (q.region or "us").lower()
        unscoped_intl = not explicit_domains and reg != "us"
        tld = _region_tld(q.region) if unscoped_intl else ""
        allowed = explicit_domains
        q_words = frozenset(re.findall(r"[a-z0-9]{2,}", q.text.lower()))
        region_cur = _REGION_CURRENCY.get(reg, "USD")

        # Zero-HTML storefront JSON search fast-path: when scoped domains are
        # already known to run Shopify or WooCommerce, hit their public JSON
        # search API directly (~4 KB JSON, ~100 ms, 0 SERP calls, 0 HTML).
        direct_items: list[Item] = []
        if explicit_domains and self.detail_tier < 2:
            direct_items = await self._try_storefront_search_apis(
                explicit_domains, q, ctx, region_cur, known_only=True
            )
            if len(direct_items) >= q.k or (direct_items and len(explicit_domains) == 1):
                return direct_items[: q.k]

        def select(documents: list[Doc]) -> list[Doc]:
            relevant = [
                d for d in documents
                if not _domain_allowed(d.domain, q.exclude_domains)
                and _candidate_relevant(q, d, require_specs=False)
            ]
            if explicit_domains:
                in_scope = [
                    d for d in relevant
                    if is_product_url(d.url) and _domain_allowed(d.domain, allowed)
                ]
                return _rank_candidates(in_scope, ctx, q_words)[: self.max_pages]
            raw = [
                d for d in relevant
                if is_product_url(d.url) and not _is_editorial_or_social(d.url)
            ]
            if unscoped_intl and tld:
                # Accept ccTLD storefronts (*.de, *.co.uk, *.ch, ...) and
                # localized paths of global brands (brand.com/de-de/...,
                # brand.com/ch-de/...), without admitting unlocalized US .com pages.
                raw = [
                    d for d in raw
                    if _domain_allowed(d.domain, (tld,)) or _url_locale_region(d.url) == reg
                ]
            elif reg == "us":
                # Keep US unscoped lookups in USD markets rather than mixing in
                # foreign ccTLD storefronts (e.g. .co.uk / .de / .ch) unless requested.
                local_or_global = [
                    d for d in raw
                    if _url_locale_region(d.url) in ("", "us")
                ]
                raw = local_or_global or raw
            return _rank_candidates(raw, ctx, q_words)[: self.max_pages]

        async def fetch_batch(
            batch: list[Doc], *, batch_allowed: tuple[str, ...],
        ) -> tuple[list[Item], list[str], int, list[BaseException], int]:
            domain_locks: dict[str, asyncio.Lock] = {}
            browser_slots = asyncio.Semaphore(min(2, len(batch)))
            region_cur = _REGION_CURRENCY.get(reg, "USD")
            rem_start = max(0.0, deadline - time.monotonic())
            # Bound individual cheap-tier candidates so one hung host cannot
            # burn the full 30 s budget and starve the browser fallback tier.
            cand_cap = (
                min(8.0, max(2.5, rem_start * 0.55))
                if (len(batch) > 1 and self.detail_tier < 2)
                else rem_start
            )

            async def read_candidate(doc: Doc) -> list[Item]:
                kw = {
                    "allowed": batch_allowed,
                    "query": q.text,
                    "default_currency": _host_default_currency(doc.url or doc.domain, region_cur),
                }
                if self.detail_tier < 2:
                    if cand_cap > 0 and cand_cap < rem_start:
                        return await asyncio.wait_for(self._one(doc, ctx, **kw), timeout=cand_cap)
                    return await self._one(doc, ctx, **kw)
                dom = (doc.domain or urlsplit(doc.url).netloc).lower().removeprefix("www.")
                lock = domain_locks.setdefault(dom, asyncio.Lock())
                async with lock, browser_slots:
                    return await self._one(doc, ctx, **kw)

            tasks = [asyncio.ensure_future(read_candidate(d)) for d in batch]
            task_to_doc = {t: d for t, d in zip(tasks, batch)}
            pending_set = set(tasks)
            done_set: set[asyncio.Task] = set()
            # Adaptive quorum + grace early-exit: once enough verified offers
            # across >=2 distinct domains (or >= q.k verified offers) have landed,
            # give in-flight peers a brief grace window and return instead of
            # waiting 15-30 s for the slowest stalled host.
            quorum_n = (
                min(max(1, q.k), max(2, min(3, len(batch) - 1)))
                if len(batch) >= 3
                else len(batch)
            )
            grace_s = float(getattr(getattr(ctx, "settings", None), "items_quorum_grace_s", 0.7) or 0.7)
            verified_count = 0
            verified_domains: set[str] = set()
            grace_until: float | None = None

            while pending_set:
                now = time.monotonic()
                cap_at = min(deadline, grace_until) if grace_until is not None else deadline
                wait_for = cap_at - now
                if wait_for <= 0:
                    break
                just_done, pending_set = await asyncio.wait(
                    pending_set, timeout=wait_for, return_when=asyncio.FIRST_COMPLETED
                )
                if not just_done:
                    break
                done_set.update(just_done)
                for t in just_done:
                    if t.cancelled() or t.exception() is not None:
                        continue
                    got = t.result() or []
                    for it in got:
                        if it.verified and it.price.amount is not None:
                            verified_count += 1
                            verified_domains.add(it.domain or task_to_doc[t].domain)
                if (
                    grace_until is None
                    and grace_s > 0
                    and verified_count >= quorum_n
                    and (len(verified_domains) >= 2 or verified_count >= q.k)
                ):
                    grace_until = min(deadline, time.monotonic() + grace_s)

            for task in pending_set:
                _discard_later(task)
            results: list[Any] = []
            for task in tasks:
                if task in done_set and not task.cancelled():
                    results.append(task.exception() or task.result())
                else:
                    results.append(asyncio.TimeoutError("find_items detail deadline"))
            missing = [r for r in results if isinstance(r, NotFound)]
            items_out: list[Item] = []
            fails_out: list[str] = []
            completed_out = 0
            for d, result in zip(batch, results):
                if isinstance(result, NotFound):
                    completed_out += 1
                elif isinstance(result, BaseException):
                    fails_out.append(f"{d.domain}: {type(result).__name__}: {str(result)[:80]}")
                else:
                    completed_out += 1
                    items_out.extend(result)
            return items_out, fails_out, completed_out, missing, len(pending_set)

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

        items: list[Item] = []
        failures: list[str] = []
        completed = 0
        missing: list[BaseException] = []
        pending_count = 0
        if candidates:
            items, failures, completed, missing, pending_count = await fetch_batch(
                candidates, batch_allowed=allowed,
            )
        if direct_items:
            seen_urls = {it.url for it in items}
            items.extend(it for it in direct_items if it.url not in seen_urls)

        # If scoped storefront discovery yielded no candidates at all, probe
        # standard public Shopify/WooCommerce JSON search APIs on <=2 domains.
        if (
            not items
            and not candidates
            and explicit_domains
            and len(explicit_domains) <= 2
            and self.detail_tier < 2
            and deadline - time.monotonic() > 1.0
        ):
            probed = await self._try_storefront_search_apis(
                explicit_domains, q, ctx, region_cur, known_only=False
            )
            if probed:
                items = probed

        # SERP-snippet zero-fetch fallback (opt-in via items_snippet_fallback):
        # when detail fetches blocked/timed out on candidates whose SERP snippet
        # already carries an explicit price matching the query, emit clearly
        # tagged unverified snippet offers instead of dropping the retailer.
        if (
            getattr(ctx.settings, "items_snippet_fallback", False)
            and candidates
            and len(items) < q.k
            and not (len(missing) == len(candidates))
        ):
            expected_cur = _REGION_CURRENCY.get(reg) if unscoped_intl else None
            seen_hosts = {(it.domain or "").lower() for it in items}
            for cand in candidates:
                if len(items) >= q.k:
                    break
                chost = (cand.domain or urlsplit(cand.url).netloc).lower().removeprefix("www.")
                if chost in seen_hosts or not cand.snippet or not cand.title:
                    continue
                sp = snippet_offer_price(cand.snippet)
                if sp.amount is None:
                    continue
                if expected_cur and sp.currency != expected_cur:
                    continue
                if not _candidate_relevant(q, cand):
                    continue
                seen_hosts.add(chost)
                items.append(
                    Item(
                        title=cand.title[:400],
                        url=cand.url,
                        price=sp,
                        seller=chost,
                        source=chost,
                        verified=False,
                        identity=identity_for(title=cand.title, url=cand.url),
                        meta={"tier": 0, "extraction": "serp_snippet", "unverified_snippet": True},
                    )
                )

        # Shopping-intent query refinement (zero hardcoded domains): when an
        # unscoped lookup returned review articles or gated pages with 0 priced
        # offers, try one unscoped "buy" query to surface direct storefronts.
        router = getattr(ctx, "router", None)
        if (
            not items
            and not explicit_domains
            and router is not None
            and not (candidates and len(missing) == len(candidates))
            and not re.search(r"\b(?:buy|price|shop|store|kaufen|acheter|preis)\b", q.text, re.I)
            and deadline - time.monotonic() > 2.0
        ):
            try:
                buy_domains = [tld] if (unscoped_intl and tld) else []
                open_res = await _within(
                    router.search(
                        Query(
                            text=f"{q.text} buy",
                            intent="web",
                            k=max(q.k * 2, 12),
                            domains=buy_domains,
                            exclude_domains=list(q.exclude_domains),
                            locale=q.locale,
                            region=q.region,
                        ),
                        allow_expensive=False,
                    ),
                    max(0.0, deadline - time.monotonic()),
                    "open-web product discovery",
                )
                tried_urls = {d.url for d in candidates}
                open_cands = [
                    d for d in select(list(open_res.docs))
                    if d.url not in tried_urls
                ]
                if open_cands and deadline - time.monotonic() > 0.5:
                    open_items, _of, _oc, _om, _op = await fetch_batch(
                        open_cands, batch_allowed=(),
                    )
                    if open_items:
                        items = open_items
            except Exception:  # noqa: BLE001 -- preserve primary pass outcome
                pass

        if not candidates and not items:
            return []
        # A discovery page can outlive the product it references. When every
        # candidate is conclusively gone, preserve that answer instead of
        # reporting a provider outage or repeating the same reads in a browser.
        if candidates and len(missing) == len(candidates) and not items:
            raise missing[0]
        if failures and not items:
            detail = (
                f"all {len(candidates)} product pages failed"
                if not completed else
                f"no priced offers; {len(failures)} of {len(candidates)} product pages failed"
            )
            raise ProviderError(self.name, detail + ": " + "; ".join(failures)[:400])
        if pending_count and not items:
            raise ProviderError(
                self.name,
                f"product detail deadline left {pending_count} of {len(candidates)} pages incomplete: "
                + "; ".join(failures)[:400],
            )
        expected_currency = _REGION_CURRENCY.get(reg) if unscoped_intl else None
        if expected_currency:
            items = [it for it in items if it.price.currency == expected_currency]
        return items

    #: items_vehicle_listings: results pages read per query, and how long one
    #: may take (a page behind a browser-only wall must not hold the answer).
    VEHICLE_PAGES = 5
    VEHICLE_BUDGET_S = 30.0

    async def _vehicles(self, q: Query, ctx: ProviderContext) -> list[Item]:
        """A vehicle query: results pages on vehicle listing sites, one Item per
        car (VIN-keyed, so two vehicles never merge), cheapest first.

        Accepts any non-editorial listing page returned by unscoped web search
        (so international & local dealer sites work without hardcoding); falls
        back to ``VEHICLE_SITES`` / ``vehicle_urls`` only for US queries when
        unscoped discovery found no listing page.
        """
        text = q.text if _FOR_SALE.search(q.text) else f"{q.text} for sale"
        reg = (q.region or "us").lower()
        docs: list[Doc] = []
        router = getattr(ctx, "router", None)

        def _is_vehicle_listing_doc(d: Doc) -> bool:
            if not d.url.startswith(("http://", "https://")):
                return False
            if _is_editorial_or_social(d.url) or is_product_url(d.url):
                return False
            return True

        _veh_path_re = re.compile(
            r"/(?:cars|vehicles|auto|autos|inventory|used|gebrauchtwagen|occasion|voitures)",
            re.I,
        )

        if router is not None:
            try:
                res = await router.search(
                    Query(text=text, intent="web", k=max(q.k * 2, 12), locale=q.locale, region=q.region),
                    allow_expensive=False,
                )
                docs = [d for d in res.docs if _is_vehicle_listing_doc(d)]
                # Prioritize URLs whose path looks like a vehicle inventory/SRP.
                docs.sort(
                    key=lambda d: (
                        0 if _veh_path_re.search(urlsplit(d.url).path) else 1,
                        _domain_health_key(d.domain, ctx)[1],
                    )
                )
            except Exception:  # noqa: BLE001 -- the fallback decides
                docs = []
        if not docs and reg == "us":
            try:
                docs = await self._discover(
                    Query(text=text, intent="shopping", k=q.k, domains=list(VEHICLE_SITES)), ctx)
            except Exception:  # noqa: BLE001 -- the direct pages below still answer
                docs = []
        if not docs and reg == "us":
            # No engine found a vehicle page (or every engine refused): ask
            # the US fallback marketplaces directly.
            docs = [Doc(url=u, title=q.text, source=self.name) for u in vehicle_urls(q.text)]
        seen: set[str] = set()
        pages: list[Doc] = []
        for d in docs:
            # One page per site first: each site's results repeat across its URLs.
            if d.domain and d.domain not in seen:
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

        # Quorum + grace early-exit for vehicle results pages: once enough cars
        # across >=2 sites arrive, wait at most 1.0 s for peers instead of
        # burning the full 30 s budget on one stalled browser-gated dealer site.
        tasks = [asyncio.ensure_future(one(d)) for d in pages]
        pending_set = set(tasks)
        done_set: set[asyncio.Task] = set()
        end_at = time.monotonic() + self.VEHICLE_BUDGET_S
        grace_until: float | None = None
        cars_in = 0
        sites_in = 0
        quorum_cars = max(5, q.k)
        while pending_set:
            now = time.monotonic()
            cap_at = min(end_at, grace_until) if grace_until is not None else end_at
            wait_for = cap_at - now
            if wait_for <= 0:
                break
            just_done, pending_set = await asyncio.wait(
                pending_set, timeout=wait_for, return_when=asyncio.FIRST_COMPLETED
            )
            if not just_done:
                break
            done_set.update(just_done)
            for t in just_done:
                if not t.cancelled() and t.exception() is None:
                    got = t.result() or []
                    if got:
                        cars_in += len(got)
                        sites_in += 1
            if grace_until is None and cars_in >= quorum_cars and sites_in >= 2:
                grace_until = min(end_at, time.monotonic() + 1.0)
        for t in pending_set:
            t.add_done_callback(lambda f: f.cancelled() or f.exception())
            t.cancel()
        results = [t.exception() or t.result() if t in done_set and not t.cancelled()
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
            if _is_editorial_or_social(doc.url):
                continue
            if allowed and not _domain_allowed(host, allowed):
                continue
            if tld and not (_domain_allowed(host, (tld,)) or _url_locale_region(doc.url) == (q.region or "").lower()):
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
        explicit_domains = tuple(q.domains or self.domains)
        unscoped_intl = not explicit_domains and reg != "us"
        tld = _region_tld(reg) if unscoped_intl else ""
        if explicit_domains:
            q_words = frozenset(re.findall(r"[a-z0-9]{2,}", q.text.lower()))
            disc_domains = sorted(explicit_domains, key=lambda d: _domain_health_key(d, ctx, q_words))
        else:
            disc_domains = []
        scoped = Query(
            text=q.text,
            intent="web",
            k=max(q.k * 2, 16),
            domains=disc_domains,
            # Non-retail/reference paths are filtered after fusion below.
            exclude_domains=list(q.exclude_domains),
            locale=q.locale,
            region=q.region,
        )
        router = getattr(ctx, "router", None)
        if router is not None:
            # One fan-out first. Router.search_wall_rescue already owns its one
            # browser-backed SERP rescue; repeating the whole fan-out here and
            # again in SidecarListings amplified one failure into four health
            # strikes and poisoned later queries on the shared engine.
            res = await router.search(scoped, allow_expensive=False)
            docs = list(res.docs)
            # Only supplement with ccTLD-scoped discovery when the unscoped
            # query didn't already surface a local product page (saves a full
            # SERP round-trip on the common case).
            if unscoped_intl and tld and not any(
                is_product_url(d.url) and (urlsplit(d.url).hostname or "").lower().endswith(f".{tld}")
                for d in docs
            ):
                try:
                    tld_res = await router.search(
                        Query(
                            text=q.text,
                            intent="web",
                            k=max(q.k * 2, 16),
                            domains=[tld],
                            exclude_domains=list(q.exclude_domains),
                            locale=q.locale,
                            region=q.region,
                        ),
                        allow_expensive=False,
                    )
                    if tld_res.docs:
                        seen_urls = {d.url for d in tld_res.docs}
                        docs = list(tld_res.docs) + [d for d in docs if d.url not in seen_urls]
                except Exception:  # noqa: BLE001 -- keep unscoped docs if ccTLD pass fails
                    pass
            if docs:
                return docs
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

    async def _try_shopify_suggest(
        self,
        domain: str,
        q: Query,
        ctx: ProviderContext,
        default_currency: str,
    ) -> list[Item]:
        """Query a Shopify storefront's public ``/search/suggest.json`` endpoint."""
        from urllib.parse import quote_plus
        from .. import _fastjson as _fjson

        host = domain.strip().lower().removeprefix("www.")
        if not host or "." not in host:
            return []
        url = (
            f"https://{host}/search/suggest.json?q={quote_plus(q.text)}"
            f"&resources[type]=product&resources[limit]={min(max(q.k, 4), 10)}"
        )
        try:
            res = await ctx.ladder.fetch(url, max_tier=1)
        except Exception:  # noqa: BLE001
            return []
        if int(getattr(res, "status", 0) or 0) != 200:
            return []
        try:
            data = _fjson.loads(res.body or "")
        except ValueError:
            return []
        products = (
            ((data.get("resources") or {}).get("results") or {}).get("products")
            if isinstance(data, dict)
            else None
        )
        if not isinstance(products, list) or not products:
            return []
        profiles = getattr(getattr(ctx, "ladder", None), "profiles", None)
        out: list[Item] = []
        cur = _host_default_currency(host, default_currency)
        for p in products:
            if not isinstance(p, dict):
                continue
            title = str(p.get("title") or "").strip()[:400]
            raw_url = str(p.get("url") or "").strip()
            if not title or not raw_url:
                continue
            full_url = urljoin(f"https://{host}/", raw_url)
            raw_p = p.get("price") or p.get("price_min")
            try:
                amt = float(str(raw_p).replace(",", "").strip())
            except (TypeError, ValueError):
                continue
            if not (0 < amt < 10_000_000):
                continue
            if p.get("available") is False:
                continue
            if not _candidate_relevant(q, Doc(url=full_url, title=title, snippet=str(p.get("body") or ""))):
                continue
            brand = str(p.get("vendor") or "")[:120]
            img = str(p.get("image") or "")[:500]
            out.append(
                Item(
                    title=title,
                    url=full_url,
                    price=Price(amount=amt, currency=cur, raw=str(raw_p)),
                    brand=brand,
                    seller=host,
                    availability="InStock",
                    image=img,
                    source=host,
                    verified=True,
                    identity=identity_for(brand=brand, title=title, url=full_url),
                    meta={"tier": res.tier, "extraction": "shopify_suggest"},
                )
            )
        if out and profiles is not None and hasattr(profiles, "record_item_yield"):
            try:
                profiles.record_item_yield(host, len(out), platform="shopify")
            except Exception:  # noqa: BLE001
                pass
        return out

    async def _try_woocommerce_store_api(
        self,
        domain: str,
        q: Query,
        ctx: ProviderContext,
        default_currency: str,
        *,
        slug: str = "",
    ) -> list[Item]:
        """Query a WooCommerce store's public ``/wp-json/wc/store/v1/products`` API."""
        from urllib.parse import quote_plus
        from .. import _fastjson as _fjson

        host = domain.strip().lower().removeprefix("www.")
        if not host or "." not in host:
            return []
        if slug:
            url = f"https://{host}/wp-json/wc/store/v1/products?slug={quote_plus(slug)}"
        else:
            url = (
                f"https://{host}/wp-json/wc/store/v1/products?search={quote_plus(q.text)}"
                f"&per_page={min(max(q.k, 4), 10)}"
            )
        try:
            res = await ctx.ladder.fetch(url, max_tier=1)
        except Exception:  # noqa: BLE001
            return []
        if int(getattr(res, "status", 0) or 0) != 200:
            return []
        try:
            rows = _fjson.loads(res.body or "")
        except ValueError:
            return []
        if not isinstance(rows, list) or not rows:
            return []
        profiles = getattr(getattr(ctx, "ladder", None), "profiles", None)
        out: list[Item] = []
        fallback_cur = _host_default_currency(host, default_currency)
        for p in rows:
            if not isinstance(p, dict):
                continue
            title = str(p.get("name") or "").strip()[:400]
            full_url = str(p.get("permalink") or "").strip()
            if not title or not full_url:
                continue
            if p.get("is_in_stock") is False:
                continue
            prices = p.get("prices") if isinstance(p.get("prices"), dict) else {}
            raw_minor = prices.get("price") or prices.get("sale_price") or prices.get("regular_price")
            try:
                minor_unit = int(prices.get("currency_minor_unit", 2))
                amt = float(str(raw_minor).strip()) / (10 ** max(0, minor_unit))
            except (TypeError, ValueError):
                continue
            if not (0 < amt < 10_000_000):
                continue
            cur = str(prices.get("currency_code") or fallback_cur).upper()[:3] or fallback_cur
            if q.text and not _candidate_relevant(q, Doc(url=full_url, title=title, snippet="")):
                continue
            sku = str(p.get("sku") or "")
            img = ""
            imgs = p.get("images") or []
            if isinstance(imgs, list) and imgs and isinstance(imgs[0], dict):
                img = str(imgs[0].get("src") or "")[:500]
            out.append(
                Item(
                    title=title,
                    url=full_url,
                    price=Price(amount=round(amt, 2), currency=cur, raw=str(amt)),
                    seller=host,
                    availability="InStock",
                    image=img,
                    source=host,
                    verified=True,
                    identity=identity_for(mpn=sku, title=title, url=full_url),
                    meta={"tier": res.tier, "extraction": "woocommerce_api"},
                )
            )
        if out and profiles is not None and hasattr(profiles, "record_item_yield"):
            try:
                profiles.record_item_yield(host, len(out), platform="woocommerce")
            except Exception:  # noqa: BLE001
                pass
        return out

    async def _try_storefront_search_apis(
        self,
        domains: tuple[str, ...],
        q: Query,
        ctx: ProviderContext,
        default_currency: str,
        *,
        known_only: bool = True,
    ) -> list[Item]:
        """Fan out direct JSON search calls for Shopify / WooCommerce domains."""
        profiles = getattr(getattr(ctx, "ladder", None), "profiles", None)
        coros = []
        for raw in domains[:4]:
            host = raw.strip().lower().removeprefix("www.")
            if not host or "." not in host:
                continue
            platform = ""
            if profiles is not None and hasattr(profiles, "get"):
                try:
                    platform = str(getattr(profiles.get(host), "store_platform", "") or "")
                except Exception:  # noqa: BLE001
                    platform = ""
            if platform == "shopify":
                coros.append(self._try_shopify_suggest(host, q, ctx, default_currency))
            elif platform == "woocommerce":
                coros.append(self._try_woocommerce_store_api(host, q, ctx, default_currency))
            elif not known_only:
                coros.append(self._try_shopify_suggest(host, q, ctx, default_currency))
                coros.append(self._try_woocommerce_store_api(host, q, ctx, default_currency))
        if not coros:
            return []
        batches = await asyncio.gather(*coros, return_exceptions=True)
        out: list[Item] = []
        seen: set[str] = set()
        for b in batches:
            if isinstance(b, list):
                for it in b:
                    if it.url not in seen:
                        seen.add(it.url)
                        out.append(it)
        return out

    async def _try_shopify_json(
        self,
        url: str,
        ctx: ProviderContext,
        *,
        landed: str,
        default_currency: str,
        query: str,
    ) -> list[Item] | None:
        """Generic Shopify JSON fast-path (<product_url>.json -> ~3 KB structured
        product with exact variant price, barcode/GTIN, vendor, availability).
        Activated automatically once DomainStore learns store_platform='shopify'."""
        parts = urlsplit(url)
        if "/products/" not in parts.path.lower() or parts.path.lower().endswith(".json"):
            return None
        json_url = f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}.json"
        try:
            res = await ctx.ladder.fetch(json_url, max_tier=1)
        except Exception:  # noqa: BLE001
            return None
        if int(getattr(res, "status", 0) or 0) != 200:
            return None
        try:
            import json as _json

            data = _json.loads(res.body or "")
        except Exception:  # noqa: BLE001
            return None
        prod = data.get("product") if isinstance(data, dict) else None
        if not isinstance(prod, dict) or not prod.get("title"):
            return None
        title = str(prod.get("title") or "")[:400]
        brand = str(prod.get("vendor") or "")[:120]
        variants = prod.get("variants") or []
        if not isinstance(variants, list) or not variants:
            return None
        out: list[Item] = []
        for v in variants[:6]:
            if not isinstance(v, dict):
                continue
            raw_p = v.get("price")
            try:
                amt = float(str(raw_p).replace(",", "").strip())
            except (TypeError, ValueError):
                continue
            if not (0 < amt < 10_000_000):
                continue
            avail = "InStock" if v.get("available", True) is not False else "OutOfStock"
            if _is_stale_availability(avail):
                continue
            vtitle = str(v.get("title") or "").strip()
            full_title = f"{title} - {vtitle}" if (vtitle and vtitle.lower() != "default title") else title
            if query and not _candidate_relevant(Query(text=query), Doc(url=url, title=full_title, snippet="")):
                continue
            barcode = str(v.get("barcode") or "")
            sku = str(v.get("sku") or "")
            img = ""
            imgs = prod.get("images") or []
            if isinstance(imgs, list) and imgs and isinstance(imgs[0], dict):
                img = str(imgs[0].get("src") or "")[:500]
            out.append(
                Item(
                    title=full_title[:400],
                    url=url,
                    price=Price(amount=amt, currency=default_currency, raw=str(raw_p)),
                    brand=brand,
                    seller=landed,
                    availability=avail,
                    image=img,
                    source=landed,
                    verified=True,
                    identity=identity_for(gtin=barcode, mpn=sku, brand=brand, title=full_title, url=url),
                    meta={"tier": res.tier, "extraction": "shopify_json"},
                )
            )
            break  # primary in-stock variant
        return out or None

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
        profiles = getattr(getattr(ctx, "ladder", None), "profiles", None)
        doc_host = (doc.domain or urlsplit(doc.url).netloc).lower().split(":", 1)[0].removeprefix("www.")
        # Generic Shopify / WooCommerce JSON fast-paths when this host's
        # storefront platform was previously learned in DomainStore.
        known_platform = ""
        if self.detail_tier < 2 and profiles is not None and hasattr(profiles, "get") and doc_host:
            try:
                known_platform = str(getattr(profiles.get(doc_host), "store_platform", "") or "")
            except Exception:  # noqa: BLE001
                known_platform = ""
        if known_platform == "shopify":
            sh_cur = _host_default_currency(doc.url or doc_host, default_currency)
            sh_items = await self._try_shopify_json(
                doc.url, ctx, landed=doc_host, default_currency=sh_cur, query=query
            )
            if sh_items:
                if hasattr(profiles, "record_item_yield"):
                    profiles.record_item_yield(doc_host, len(sh_items), platform="shopify")
                return sh_items
        elif known_platform == "woocommerce":
            parts_u = urlsplit(doc.url)
            slug = parts_u.path.rstrip("/").rsplit("/", 1)[-1]
            if slug and len(slug) >= 2:
                wc_cur = _host_default_currency(doc.url or doc_host, default_currency)
                wc_items = await self._try_woocommerce_store_api(
                    doc_host, Query(text=query), ctx, wc_cur, slug=slug
                )
                if wc_items:
                    return wc_items

        fetch_kw: dict[str, Any] = {"max_tier": self.detail_tier}
        extra = getattr(ctx, "extra", {}) or {}
        if self.detail_tier == 2 and isinstance(extra, dict) and "product_discovery_docs" in extra:
            # The cheap provider already proved tiers 0/1 were walled. Starting
            # another full climb for every browser candidate repeats those same
            # failures inside the shared deadline; continue at the render tier.
            fetch_kw["force_tier"] = 2
        from ..net.ladder import BODY_SOFT_CAP

        cap_kb = int(getattr(ctx.settings, "items_detail_soft_cap_kb", 1024) or 0)
        soft_tok = (
            BODY_SOFT_CAP.set((cap_kb * 1024, []))
            if (self.detail_tier < 2 and cap_kb > 0 and BODY_SOFT_CAP.get() is None)
            else None
        )
        try:
            res = await ctx.ladder.fetch(doc.url, **fetch_kw)
        finally:
            if soft_tok is not None:
                BODY_SOFT_CAP.reset(soft_tok)
        page = res.final_url or doc.url
        landed = urlsplit(page).netloc.lower().removeprefix("www.")
        if allowed and landed and not _domain_allowed(landed, allowed):
            raise ProviderError(self.name, f"{doc.domain}: redirected off-scope to {landed}")
        if not is_product_url(page):
            return []
        default_currency = _host_default_currency(page, default_currency)

        body = res.body or ""
        from ..net.blocks import classify, is_captcha_url

        if getattr(res, "_classified_ok", False) and int(getattr(res, "status", 200) or 200) == 200:
            if is_captcha_url(page):
                raise Blocked("url:captcha", None, 200)
        else:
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

        detected_platform = ""
        if "cdn.shopify.com" in body or "Shopify.theme" in body:
            detected_platform = "shopify"
        elif "woocommerce" in body[:200_000].lower():
            detected_platform = "woocommerce"

        def _record_yield(items_found: list[Item]) -> list[Item]:
            if profiles is not None and hasattr(profiles, "record_item_yield") and landed:
                try:
                    profiles.record_item_yield(landed, len(items_found), platform=detected_platform)
                except Exception:  # noqa: BLE001
                    pass
            return items_found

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
            if own:
                selected = own
            elif len(priced) == 1:
                selected = priced
            elif query and (_OFFER_DETAIL_PATH.search(urlsplit(page).path.lower()) or len({it.seller for it in priced if it.seller}) >= 2):
                # Multi-offer comparison/aggregator page: every remaining item
                # passed strict _candidate_relevant filtering for this query.
                selected = priced[:8]
            else:
                selected = []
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
            return _record_yield(selected)
        if unavailable_only(items):
            return _record_yield([])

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
            return _record_yield(selected)
        if unavailable_only(embedded):
            return _record_yield([])

        price = price_from_meta(body, default_currency=default_currency)
        extraction = "meta"
        if price.amount is None:
            # skip_embedded=True avoids re-scanning multi-MB HTML + JSON islands
            # a second time right after embedded_items_from_html() above.
            price = await asyncio.to_thread(
                price_from_detail_html,
                body,
                page,
                title=doc.title,
                default_currency=default_currency,
                skip_embedded=True,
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
            return _record_yield([])
        verified = page_verified
        if not verified and query and not _candidate_relevant(Query(text=query), doc):
            return _record_yield([])
        return _record_yield([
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
        ])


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
