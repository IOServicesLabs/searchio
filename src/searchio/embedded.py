"""Listing rows from the data a page embeds.

A search page built by a script framework prints its results from a JSON
state it ships in the HTML: ``__NEXT_DATA__``, a ``data-deferred-state``
script, an ``application/json`` island, a ``window.__INITIAL_STATE__ = {...}``
assignment, a JSON-LD ``ItemList``. The prose extractor sees none of it, and
the price-anchored reader in :mod:`searchio.extract` needs a numeric
``price`` key, which a record whose price is a display object does not have.

This module reads that state with no site's schema in hand:

``blobs``          every JSON root the page embeds, labelled by where it sat
``listing_rows``   the page's repeated records as listing rows (dicts)
``page_state``     the filters the page's own state says it applied
``selected_chips`` filter chips the state marks as selected
``reported_total`` the search's total, from the page's own data
``listings_text``  the rows as compact text lines (for a read)

A record array is recognised by shape: several objects in a list that each
map to a row with a title, a price or a rating, and a link or an id. Fields
are found by key names and value shapes (a money string, a "4.91 (517)"
rating, a ``*Url`` key), wherever in the record they sit.
"""

from __future__ import annotations

import base64
import binascii
import html as html_mod
import json
import re
from typing import Any, Iterator
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit

from functools import lru_cache
from . import _fastjson as _fjson
from .extract import parse_price

_SCRIPT_OPEN = re.compile(r"<script\b", re.I)
_SCRIPT = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.S | re.I)
_ATTR = re.compile(r"""([\w:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
#: ``window.__STATE__ = `` / ``self.__next_f = `` / ``window["x"] = ``.
_ASSIGN = re.compile(
    r"""(?:window|self|globalThis)(?:\.([A-Za-z_$][\w$]*)|\[\s*["']([^"']+)["']\s*\])\s*=\s*"""
    r"""(JSON\.parse\(\s*)?(?=[{\["'])""")
_DECODER = json.JSONDecoder()
#: A page is never scanned past this many JSON roots or script bytes.
_MAX_BLOBS = 40
_MAX_SCRIPT = 8_000_000


@lru_cache(maxsize=4096)
def _norm(k: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(k).lower())


def blobs(html: str) -> list[tuple[str, Any]]:
    """``(label, root)`` for every JSON document embedded in ``html``.

    The label says where it came from (``__NEXT_DATA__``, ``ld+json``,
    ``data-deferred-state-0``, ``window.__INITIAL_STATE__``): a caller can
    name its evidence. A script that does not parse is skipped.
    """
    out: list[tuple[str, Any]] = []
    if not html or not _SCRIPT_OPEN.search(html):
        return out
    for m in _SCRIPT.finditer(html):
        if len(out) >= _MAX_BLOBS:
            break
        body = m.group(2)
        if len(body) < 2 or len(body) > _MAX_SCRIPT:
            continue
        attrs = {a.lower(): (b or c) for a, b, c in _ATTR.findall(m.group(1))}
        typ = attrs.get("type", "").lower()
        if attrs.get("src"):
            continue
        head = body.lstrip()[:1]
        if "json" in typ or head in "{[" and head:
            label = "ld+json" if "ld+json" in typ else (
                attrs.get("id") or next((k for k in attrs if k.startswith("data-")), "") or typ or "script")
            raw = body.strip()
            if raw.startswith("<!--"):
                raw = raw[4:].rsplit("-->", 1)[0]
            try:
                out.append((label, _fjson.loads(raw)))
            except ValueError:
                try:
                    out.append((label, _fjson.loads(html_mod.unescape(raw))))
                except ValueError:
                    pass
            continue
        if typ and "javascript" not in typ and typ != "module":
            continue
        if "=" not in body or ("window" not in body and "self" not in body and "globalThis" not in body):
            continue
        for a in _ASSIGN.finditer(body):
            if len(out) >= _MAX_BLOBS:
                break
            label = "window." + (a.group(1) or a.group(2))
            try:
                root, _end = _DECODER.raw_decode(body, a.end())
            except ValueError:
                continue
            if isinstance(root, str):
                # ``= JSON.parse("{\"a\":1}")`` or a state shipped as a string.
                try:
                    root = _fjson.loads(root)
                except ValueError:
                    continue
            if isinstance(root, (dict, list)) and root:
                out.append((label, root))
    return out


# ── a record's leaves ───────────────────────────────────────────────────────

_MAX_LEAVES = 700
_MAX_DEPTH = 7


def _leaves(rec: dict) -> list[tuple[tuple[str, ...], Any]]:
    """``(path, value)`` for the scalars of ``rec``: path is the normalised
    keys from the record down (list positions leave no mark), shallow first."""
    out: list[tuple[tuple[str, ...], Any]] = []
    queue: list[tuple[tuple[str, ...], Any]] = [((), rec)]
    while queue and len(out) < _MAX_LEAVES:
        nxt: list[tuple[tuple[str, ...], Any]] = []
        for path, node in queue:
            if isinstance(node, dict):
                for k, v in node.items():
                    if v is None or v == "":
                        continue
                    ks = k if isinstance(k, str) else str(k)
                    if ks.startswith("__"):
                        continue
                    p = path + (_norm(ks),)
                    if isinstance(v, (dict, list)):
                        if len(p) < _MAX_DEPTH:
                            nxt.append((p, v))
                    elif not (isinstance(v, str) and len(v) > 2048):
                        out.append((p, v))
            elif isinstance(node, list):
                for v in node[:8]:
                    if isinstance(v, (dict, list)):
                        nxt.append((path, v))
                    elif v not in (None, "") and not (isinstance(v, str) and len(v) > 2048):
                        out.append((path, v))
        queue = nxt
    return out


_B64 = re.compile(r"[A-Za-z0-9+/]{12,}={0,2}")
_GLOBAL_ID_RE = re.compile(r"[A-Za-z_]\w*:([\w-]{1,64})")
_NUM_STR_RE = re.compile(r"\s*\d[\d,]*(?:\.\d+)?\s*")
_ISO3_RE = re.compile(r"[A-Za-z]{3}")
_ID_KEYS = frozenset(("listingid", "zpid", "propertyid", "productid", "itemid", "sku", "asin", "offerid",
                      "roomid", "hotelid", "adid", "stockid", "mlsid", "vin", "listingkey", "id"))
_ID_PARENT = re.compile(r"listing|item|product|property|result|stay|home|room|node|offer|hotel|vehicle|ad$")
_NAME_KEYS = frozenset(("name", "title", "headline", "displayname", "listingtitle", "productname",
                        "producttitle", "itemname", "itemtitle", "listingname", "heading"))
#: A name under one of these is someone or something else's, not the item's.
_NOT_ITEM = re.compile(
    r"badge|host|seller|agent|broker|author|reviewer|user|owner|profile|avatar|category|typename"
    r"|photo|picture|image|price|explanation|button|action|logging|seo|filter|amenit|review|message"
    r"|breadcrumb|brand|vendor|dealer|store|merchant|payment|disclaimer|tooltip|legal|wishlist")
_ADDRESS_KEYS = frozenset(("address", "streetaddress", "addressstreet", "fulladdress",
                           "formattedaddress", "addressline1", "displayaddress"))
_PRICE_PART = re.compile(r"price|rent$|^rent|cost|amount|fare|rate$|^rate|^total")
#: Price-like keys that are not the asking price.
_PRICE_NOT = re.compile(
    r"imv|expected|estimat|zestimate|market|average|avg|typical|fair|original|previous|monthly|payment"
    r"|downpay|saving|discount(?!ed)|differ|lowest|highest|minimum|maximum|^min|^max|min$|max$|explanation"
    r"|detail|breakdown|strikethrough|crossed|was$|persq|sqft|tax|fee|deposit|range|filter|histor|change"
    r"|reduction|cut|secondary|style|typename|currency|unit|qualifier|logging|comparable|badge"
    r"|rating|review|accessibilitylabelprefix")
_MONEY = re.compile(r"^\s*(?:from\s+)?(?:[$€£¥₹]|[A-Z]{2,3}\$?\s?)\s?\d[\d,.]*", re.I)
_SHORT_MONEY = re.compile(r"\d\s?([KkMm])\b")
_RATING_PART = re.compile(r"rating|stars|reviewscore|starrating")
_RATING_NOT = re.compile(r"filter|min|max|count|histogram|distribution|host|seller|label$|scale|best|worst|typename")
_RATING_STR = re.compile(r"^\s*(\d(?:[.,]\d{1,2})?)\s*(?:\(\s*([\d,.]+[kK]?)\s*\)|out of|/\s*5|$)")
_REVIEWS_KEYS = re.compile(r"reviews?count|numreviews|numberofreviews|ratingcount|totalreviews|reviewstotal"
                           r"|reviewscount|visiblereviewcount|ratingscount")
_REVIEWS_STR = re.compile(r"([\d,]+)\s+(?:reviews?|ratings?)\b", re.I)
_URL_KEY = re.compile(r"(?:url|href|link|permalink|uri|path)$")
_ASSET = re.compile(r"image|img|photo|picture|thumb|logo|icon|video|avatar|media|map"
                    r"|\.(?:jpe?g|png|webp|gif|svg|avif|mp4)(?:$|\?)", re.I)
_TRACK = re.compile(r"track|beacon|click|impression|pixel|analytics|share|deeplink|api", re.I)
_DETAIL_HINT = re.compile(r"detail|listing|product|canonical|pdp|hdp|item|permalink")
#: Counted facts: key -> the word a row prints after the number.
_COUNT_FACTS = {
    "bedrooms": "bedrooms", "beds": "beds", "bathrooms": "baths", "baths": "baths", "guests": "guests",
    "personcapacity": "guests", "maxguests": "guests", "sleeps": "guests", "livingarea": "sqft",
    "area": "sqft", "sqft": "sqft", "squarefeet": "sqft", "mileage": "mi", "odometer": "mi",
    "lotsize": "lot sqft", "yearbuilt": "built", "daysonzillow": "days listed", "daysonmarket": "days listed",
}
_TEXT_FACTS = frozenset((
    "subtitle", "body", "text", "statustext", "status", "homestatus", "propertytype", "hometype",
    "roomtype", "condition", "eyebrowlocation", "neighborhood", "city", "location", "availability",
    "brokername", "tagline", "shortdescription", "flextext"))
_ENUM = re.compile(r"[A-Z0-9]+(?:_[A-Z0-9]+)+")


def _plain_id(v: Any) -> str:
    """An id as text. A global id (base64 of ``Type:123``) reads as ``123``."""
    s = str(v).strip()
    if isinstance(v, str) and _B64.fullmatch(s) and len(s) % 4 == 0:
        try:
            dec = base64.b64decode(s, validate=True).decode("ascii")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            return s
        m = _GLOBAL_ID_RE.fullmatch(dec)
        if m:
            return m.group(1)
    return s


def _number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and _NUM_STR_RE.fullmatch(v):
        try:
            return float(v.replace(",", ""))
        except ValueError:
            return None
    return None


@lru_cache(maxsize=4096)
def _kflags(k: str) -> int:
    """Bitmask of regex classifications for a normalized JSON key name (cached
    once per unique key instead of running 10 regexes per leaf x 50k leaves)."""
    f = 0
    if _NOT_ITEM.search(k):
        f |= 1
    if _PRICE_PART.search(k):
        f |= 2
    if _PRICE_NOT.search(k):
        f |= 4
    if _RATING_NOT.search(k):
        f |= 8
    if _REVIEWS_KEYS.search(k):
        f |= 16
    if _URL_KEY.search(k):
        f |= 32
    if _FACT_PATH_BAD.search(k):
        f |= 64
    return f


def _count(s: str) -> int | None:
    s = s.strip().lower().replace(",", "")
    try:
        if s.endswith("k"):
            return int(float(s[:-1]) * 1000)
        return int(float(s))
    except ValueError:
        return None


def row_from_record(rec: dict, page: str = "", *, loose: bool = False) -> dict | None:
    """One listing row from one record, or None when it is not a listing.

    A row has a ``title`` and a price or a rating, and a ``url`` or an
    ``id`` (``loose``, for JSON-LD list items: a title and a link is
    enough). Keys: title, price, currency, price_text, rating, reviews, url,
    id, image, facts.
    """
    leaves = _leaves(rec)
    if not leaves:
        return None
    row: dict[str, Any] = {}

    # id: a specific key anywhere shallow, else a bare ``id`` on the record
    # or on a child that names the item.
    best = None
    for path, v in leaves:
        if isinstance(v, bool) or isinstance(v, float) or len(path) > 3:
            continue
        k = path[-1]
        if k not in _ID_KEYS:
            continue
        if k == "id" and len(path) > 1 and not _ID_PARENT.search(path[-2]):
            continue
        rank = (0 if k != "id" else 1, len(path))
        if best is None or rank < best[0]:
            best = (rank, v)
    if best is not None:
        row["id"] = _plain_id(best[1])

    # title
    shallow: list[tuple[int, str]] = []
    deep: list[tuple[int, str]] = []
    for path, v in leaves:
        if not isinstance(v, str) or not 3 <= len(v.strip()) <= 200 or v.startswith(("http", "/")):
            continue
        named = path[-1] in _NAME_KEYS or (len(path) > 1 and any(
            p in _NAME_KEYS or p.startswith(("name", "title")) for p in path[:-1])
            and path[-1] not in ("locale", "language", "lang"))
        if not named or any(_kflags(p) & 1 for p in path) or _ENUM.fullmatch(v.strip()):
            continue
        # A ``name`` is the item's own; a ``title`` beside it is often its
        # kind ("Bungalow in Chattanooga"), so a name outweighs a little length.
        bonus = 15 if any("name" in p for p in path) else 0
        (shallow if len(path) <= 2 else deep).append((len(v) + bonus, " ".join(v.split())))
    names = shallow or deep
    also: list[str] = []
    if names:
        row["title"] = max(names, key=lambda n: n[0])[1]
        also = [n for n in dict.fromkeys(t for _w, t in names) if n != row["title"]][:2]
    address = next((" ".join(v.split()) for path, v in leaves if path[-1] in _ADDRESS_KEYS
                    and isinstance(v, str) and 5 <= len(v) <= 200 and len(path) <= 3), "")
    if not row.get("title") and address:
        row["title"], address = address, ""
    if not row.get("title"):
        return None

    # price: the shallowest price-like leaf that is the asking price.
    cands = []
    for path, v in leaves:
        if not any(_kflags(p) & 2 for p in path) or any(_kflags(p) & 4 for p in path):
            continue
        if isinstance(v, str):
            if not _MONEY.match(v) or len(v) > 80:
                continue
            p = parse_price(v)
            if not p.amount:
                continue
            short = _SHORT_MONEY.search(v)
            if short:
                # "$280K" is 280,000, said short: the exact figure usually
                # sits beside it, and its text is not kept.
                scale = 1_000_000 if short.group(1).lower() == "m" else 1_000
                cands.append((len(path), 2, p.amount * scale, p.currency, ""))
                continue
            cands.append((len(path), 0 if "price" in path[-1] else 1, p.amount, p.currency, v.strip()))
        else:
            n = _number(v)
            if n and n > 0 and "price" in "".join(path) or (n and path[-1] in ("amount", "rent", "cost", "rate")):
                cands.append((len(path), 0 if "price" in path[-1] else 1, n, "", ""))
    if cands:
        cands.sort(key=lambda c: (c[0], c[1]))
        _d, kind, amount, cur, text = cands[0]
        if kind == 2:
            exact = next((c for c in cands if c[1] != 2 and abs(c[2] - amount) <= 0.01 * amount), None)
            if exact:
                amount, cur = exact[2], cur or exact[3]
        # The same amount said in full ("$1,072 for 7 nights") is the row's
        # price text; a currency beside a bare number names its unit.
        texts = [c[4] for c in cands if c[4] and abs(c[2] - amount) < 0.005]
        cur = cur or next((c[3] for c in cands if c[3] and abs(c[2] - amount) < 0.005), "")
        if not cur:
            cur = next((str(v).upper() for path, v in leaves if "currency" in path[-1]
                        and isinstance(v, str) and _ISO3_RE.fullmatch(v)), "")
        row["price"] = amount
        if cur:
            row["currency"] = cur
        if texts:
            row["price_text"] = max(texts, key=len)

    # rating and review count
    for path, v in leaves:
        if "rating" in row and "reviews" in row:
            break
        joined = "".join(path)
        if (_kflags(path[-1]) & 16) and "reviews" not in row:
            n = _number(v)
            if n is not None and n >= 0:
                row["reviews"] = int(n)
            continue
        if not _RATING_PART.search(joined) or any(_kflags(p) & 8 for p in path):
            continue
        if isinstance(v, str):
            m = _RATING_STR.match(v)
            if not m:
                continue
            r = float(m.group(1).replace(",", "."))
            if 0 < r <= 5 and "rating" not in row:
                row["rating"] = r
                if m.group(2) and "reviews" not in row and (c := _count(m.group(2))) is not None:
                    row["reviews"] = c
                elif "reviews" not in row and (m2 := _REVIEWS_STR.search(v)):
                    row["reviews"] = int(m2.group(1).replace(",", ""))
        else:
            n = _number(v)
            if n is not None and 0 < n <= 5 and "rating" not in row:
                row["rating"] = round(n, 2)

    # link and picture
    links = []
    for path, v in leaves:
        if not isinstance(v, str) or not v.startswith(("http://", "https://", "/")) or v.startswith("//"):
            continue
        joined = "".join(path)
        if _ASSET.search(joined) or _ASSET.search(v):
            if "image" not in row and v.startswith("http") and not _TRACK.search(joined):
                row["image"] = v
            continue
        if not (_kflags(path[-1]) & 32) or _TRACK.search(joined) or len(v) > 600:
            continue
        links.append((0 if _DETAIL_HINT.search(joined) else 1, len(path), v))
    if links:
        links.sort()
        row["url"] = urljoin(page, links[0][2]) if page else links[0][2]

    if not row.get("title"):
        return None
    if loose:
        if not (row.get("url") or "price" in row):
            return None
    elif not ("price" in row or "rating" in row) or not (row.get("url") or row.get("id")):
        return None

    # facts: what else a comparison wants, in a few short strings.
    facts: list[str] = list(also)
    if address:
        facts.append(address)
    seen_counts: dict[str, float] = {}
    for path, v in leaves:
        if len(facts) >= 10:
            break
        k = path[-1]
        if k in _COUNT_FACTS and len(path) <= 4 and _COUNT_FACTS[k] not in seen_counts:
            n = _number(v)
            twin = {"beds": "bedrooms", "bedrooms": "beds"}.get(_COUNT_FACTS[k])
            if n is not None and n > 0 and seen_counts.get(twin) == n:
                # One count under both field names ("beds": 4, "bedrooms": 4).
                seen_counts[_COUNT_FACTS[k]] = n
            elif n is not None and n > 0:
                seen_counts[_COUNT_FACTS[k]] = n
                facts.append(f"{n:,.0f} {_COUNT_FACTS[k]}" if n == int(n) else f"{n:g} {_COUNT_FACTS[k]}")
            continue
        if k in _TEXT_FACTS and isinstance(v, str) and 2 <= len(v.strip()) <= 90 \
                and not v.startswith(("http", "/", "#")) and not _ENUM.fullmatch(v.strip()) \
                and not any(_kflags(p) & 64 for p in path):
            facts.append(" ".join(v.split()))
    title_l = row["title"].lower()
    facts = [f for f in dict.fromkeys(facts) if f.lower() not in title_l and f != row.get("price_text")]
    # A fact another fact (or the title) already contains says nothing new.
    row["facts"] = [f for i, f in enumerate(facts)
                    if not any(i != j and f.lower() in g.lower() and (len(g) > len(f) or j < i)
                               for j, g in enumerate(facts))][:8]
    return row


_FACT_PATH_BAD = re.compile(
    r"logging|price|explanation|button|action|disclaimer|payment|a11y"
    r"|accessib|color|style|seo|wishlist|tooltip|legal"
)

# ── record arrays ───────────────────────────────────────────────────────────

_MAX_NODES = 250_000
_CHILD_ARRAY_SKIP = frozenset((
    "photos", "images", "pictures", "media", "amenities", "reviews", "badges",
    "tags", "highlights", "breadcrumbs", "facets", "filters", "links",
))


def _arrays(root: Any) -> Iterator[list]:
    """Every list of objects under ``root`` (at least two of them)."""
    stack = [root]
    seen = 0
    while stack and seen < _MAX_NODES:
        node = stack.pop()
        seen += 1
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, list) and _norm(str(k)) in _CHILD_ARRAY_SKIP:
                    continue
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(node, list):
            dicts = [v for v in node if isinstance(v, dict)]
            if len(dicts) >= 2 and len(dicts) * 5 >= len(node) * 4 \
                    and sum(len(d) for d in dicts[:5]) >= 3 * min(len(dicts), 5):
                yield dicts
            stack.extend(v for v in node if isinstance(v, (dict, list)))


def _row_key(row: dict) -> str:
    return str(row.get("id") or row.get("url") or row.get("title") or "")


def _quality(row: dict) -> int:
    return sum(1 for k in ("price", "rating", "url", "id", "image") if row.get(k) not in (None, "")) \
        + (1 if row.get("facts") else 0)


#: Item pages by id, for sites whose search data carries no link: host
#: suffix -> (path template, search param -> detail param carried over).
DETAIL_URLS: dict[str, tuple[str, dict[str, str]]] = {
    "airbnb.": ("/rooms/{id}", {"checkin": "check_in", "checkout": "check_out", "adults": "adults",
                                "children": "children", "infants": "infants", "pets": "pets"}),
    "zillow.com": ("/homedetails/{id}_zpid/", {}),
}


def _detail_url(row_id: str, page: str) -> str:
    u = urlsplit(page)
    host = (u.hostname or "").lower()
    for key, (tmpl, carry) in DETAIL_URLS.items():
        if key in host and re.fullmatch(r"[\w-]+", row_id):
            q = dict(parse_qsl(u.query))
            keep = {new: q[old] for old, new in carry.items() if q.get(old)}
            return f"{u.scheme}://{u.netloc}{tmpl.format(id=row_id)}" + (f"?{urlencode(keep)}" if keep else "")
    return ""


def listing_rows(html: str, page: str = "", *, limit: int = 200,
                 data: list[tuple[str, Any]] | None = None) -> list[dict]:
    """The page's listings, from its embedded data.

    The array whose records map to the most (and fullest) rows is the
    result list; an array that repeats at least half of it (a map copy of
    the same search) adds the rows it has that the list lacks. A row with
    no link takes one from the page's markup when exactly one link names
    its id, else from :data:`DETAIL_URLS`. Each row says where it was read
    (``source``).
    """
    data = blobs(html) if data is None else data
    found: list[tuple[float, int, str, list[dict]]] = []
    order = 0
    ld_nodes: list[dict] = []
    for label, root in data:
        loose = label == "ld+json"
        if loose:
            for node in (root if isinstance(root, list) else [root]):
                if isinstance(node, dict):
                    ld_nodes.extend(n for n in (node.get("@graph") or [node]) if isinstance(n, dict))
        for arr in _arrays(root):
            cap = min(len(arr), max(limit * 2, 100))
            needed = max(2, (cap + 1) // 2)
            max_misses = cap - needed
            rows, keys, misses = [], set(), 0
            for rec in arr[:cap]:
                row = row_from_record(rec, page, loose=loose)
                if row is None:
                    misses += 1
                    if misses > max_misses:
                        break
                    continue
                key = _row_key(row)
                if key in keys:
                    misses += 1
                    if misses > max_misses:
                        break
                    continue
                keys.add(key)
                rows.append(row)
            # One stray object that looks like a listing is not a result list.
            if len(rows) >= needed:
                order += 1
                found.append((sum(_quality(r) for r in rows), -order, label, rows))
    if len(ld_nodes) >= 2:
        # Separate JSON-LD blocks, one product each, are one list.
        rows = [r for n in ld_nodes if (r := row_from_record(n, page, loose=True)) and "price" in r]
        if len(rows) >= 2:
            found.append((sum(_quality(r) for r in rows), -order - 1, "ld+json", rows))
    if not found:
        return []
    found.sort(key=lambda f: (f[0], f[1]), reverse=True)
    _score, _o, label, rows = found[0]
    out = [dict(r, source=label) for r in rows]
    at = {_row_key(r): i for i, r in enumerate(out)}
    for _s, _o2, label2, rows2 in found[1:]:
        keys2 = [_row_key(r) for r in rows2]
        shared = sum(1 for k in keys2 if k in at)
        if shared * 2 < min(len(rows2), len(out)):
            continue
        for k, r in zip(keys2, rows2):
            if k in at:
                kept = out[at[k]]
                for f, v in r.items():
                    if kept.get(f) in (None, "", []):
                        kept[f] = v
            else:
                at[k] = len(out)
                out.append(dict(r, source=label2))
    out = out[:limit]
    bare = {r["id"]: (r["id"],) for r in out if not r.get("url") and r.get("id")}
    if bare and page:
        try:
            from .extract import _id_links

            links = _id_links(html, page, bare)
        except Exception:  # noqa: BLE001 -- a link is an extra
            links = {}
        for r in out:
            if not r.get("url") and r.get("id"):
                r["url"] = links.get(r["id"]) or _detail_url(r["id"], page)
                if not r["url"]:
                    del r["url"]
    return out


# ── the search's own state ──────────────────────────────────────────────────

#: Containers that are a filter state by name, and (only when a page has
#: none of those) containers that usually hold one.
_STATE_KEY = re.compile(r"filterstate|querystate|appliedfilter|selectedfilter|activefilter|currentfilter")
_STATE_KEY_WEAK = re.compile(r"searchparam|searchrequest|searchquery|searchcriteria|queryparam|searchfilter"
                             r"|refinement|^filters$|^criteria$")
_VALUE_KEYS = ("value", "values", "selected", "selectedvalue", "selectedvalues")


def _scalar(v: Any, depth: int = 0) -> Any:
    """The one value a filter entry holds: ``{"integerValue": 2000}`` is 2000,
    ``{"stringValues": ["/homes"]}`` is its list."""
    if isinstance(v, dict):
        vals = [x for k, x in v.items() if not str(k).startswith("__") and x not in (None, "", [], {})]
        if len(vals) == 1 and depth < 3:
            return _scalar(vals[0], depth + 1)
        return None
    if isinstance(v, list):
        flat = [x for x in v if isinstance(x, (str, int, float)) and not isinstance(x, bool)]
        return flat if flat and len(flat) == len(v) and len(flat) <= 20 else None
    return v


def _state_from(node: Any, out: dict[str, Any], prefix: str = "", depth: int = 0) -> None:
    if isinstance(node, list):
        for e in node[:300]:
            if not isinstance(e, dict):
                continue
            name = next((e[k] for k in ("key", "name", "id", "field", "param") if isinstance(e.get(k), str)), None)
            if name is None:
                continue
            raw = next((e[k] for k in e if _norm(k) in _VALUE_KEYS), None)
            val = _scalar(raw)
            if val not in (None, "", []) and len(str(name)) <= 60:
                out.setdefault(prefix + str(name), val)
    elif isinstance(node, dict) and depth < 4:
        for k, v in node.items():
            if str(k).startswith("__") or v in (None, "", [], {}):
                continue
            if isinstance(v, dict):
                one = _scalar(v)
                if one is not None and not isinstance(one, list) and len(v) == 1 and _norm(next(iter(v))) == "value":
                    out.setdefault(prefix + str(k), one)
                else:
                    _state_from(v, out, f"{prefix}{k}.", depth + 1)
            elif isinstance(v, list):
                flat = _scalar(v)
                if flat is not None:
                    out.setdefault(prefix + str(k), flat)
            elif len(str(v)) <= 200:
                out.setdefault(prefix + str(k), v)


def page_state(html: str = "", *, data: list[tuple[str, Any]] | None = None) -> dict[str, Any]:
    """The filters the page's own state reports, as ``key -> value``.

    Read from any embedded container named like a filter or query state
    (``filterState``, ``queryState``, ``searchParams``...): a list of
    ``{key, value}`` entries or a nested object (``{"price": {"max": 5}}``
    reads as ``price.max``). Empty and null entries are not filters. An
    empty result means the page shipped no such state, not that no filter
    was applied.
    """
    data = blobs(html) if data is None else data
    for pattern in (_STATE_KEY, _STATE_KEY_WEAK):
        out: dict[str, Any] = {}
        for _label, root in data:
            stack: list[tuple[Any, int]] = [(root, 0)]
            seen = 0
            while stack and seen < _MAX_NODES and len(out) < 400:
                node, depth = stack.pop()
                seen += 1
                if isinstance(node, dict):
                    for k, v in node.items():
                        if not isinstance(v, (dict, list)):
                            continue
                        if pattern.search(_norm(k)) and depth < 14:
                            _state_from(v, out)
                        stack.append((v, depth + 1))
                elif isinstance(node, list):
                    stack.extend((v, depth + 1) for v in node[:200] if isinstance(v, (dict, list)))
        if out:
            return out
    return {}


def selected_chips(html: str = "", *, data: list[tuple[str, Any]] | None = None, limit: int = 20) -> list[str]:
    """Labels of the filter chips the page marks as selected: any object in
    the embedded data with ``selected``/``isSelected``/``applied`` true and
    a title, plus pressed filter buttons in the markup."""
    data = blobs(html) if data is None else data
    out: dict[str, None] = {}
    for _label, root in data:
        stack = [root]
        seen = 0
        while stack and seen < _MAX_NODES and len(out) < limit:
            node = stack.pop()
            seen += 1
            if isinstance(node, dict):
                if any(node.get(k) is True for k in ("selected", "isSelected", "applied", "isApplied", "active")):
                    label = next((node[k] for k in ("title", "label", "text", "name", "displayName")
                                  if isinstance(node.get(k), str) and 1 < len(node[k]) <= 80), None)
                    if label:
                        out.setdefault(" ".join(label.replace("\u200e", "").split()), None)
                stack.extend(v for v in node.values() if isinstance(v, (dict, list)))
            elif isinstance(node, list):
                stack.extend(v for v in node if isinstance(v, (dict, list)))
    if html and len(out) < limit and ("aria-pressed" in html or "aria-checked" in html):
        for m in re.finditer(r'<(button|a|li|span|div)\b[^>]*aria-(?:pressed|checked|selected)="true"[^>]*>(.*?)</\1>',
                             html, re.S | re.I):
            if not re.search(r"filter|chip|pill|facet|refine", m.group(0)[:600], re.I):
                continue
            text = " ".join(html_mod.unescape(re.sub(r"<[^>]+>", " ", m.group(2))).split())
            if 1 < len(text) <= 80:
                out.setdefault(text, None)
            if len(out) >= limit:
                break
    return list(out)[:limit]


_TOTAL_STR = re.compile(r"^(?:over |about |show )?([\d,]{1,9})\+?\s+(?:homes?|results?|listings?|places?|stays?"
                        r"|properties|items?|rentals?|products?|hotels?|cars?|vehicles?|matches|jobs?|ads?)\b", re.I)
_TOTAL_KEYS = frozenset(("totalresultcount", "totalcount", "totalresults", "totallistings", "resultcount",
                         "resultscount", "numfound", "totalhits", "totalitems", "numberofresults", "total"))


def reported_total(html: str = "", *, data: list[tuple[str, Any]] | None = None) -> int | None:
    """The search's total from the page's own data: a count field
    (``totalResultCount``) or a title that states it ("533 homes in ...").
    The value most of them agree on; None when the page says nothing."""
    data = blobs(html) if data is None else data
    votes: dict[int, int] = {}
    for _label, root in data:
        stack = [root]
        seen = 0
        while stack and seen < _MAX_NODES:
            node = stack.pop()
            seen += 1
            if isinstance(node, dict):
                for k, v in node.items():
                    if isinstance(v, (dict, list)):
                        stack.append(v)
                    elif isinstance(v, bool):
                        continue
                    elif isinstance(v, int) and v >= 0 and _norm(k) in _TOTAL_KEYS:
                        votes[v] = votes.get(v, 0) + (2 if _norm(k) != "total" else 1)
                    elif isinstance(v, str) and len(v) <= 80 and (m := _TOTAL_STR.match(v.strip())):
                        n = int(m.group(1).replace(",", "") or 0)
                        votes[n] = votes.get(n, 0) + 1
            elif isinstance(node, list):
                stack.extend(v for v in node[:500] if isinstance(v, (dict, list)))
    if not votes:
        return None
    return max(votes.items(), key=lambda kv: (kv[1], kv[0]))[0]


# ── text for a read ─────────────────────────────────────────────────────────

def money(amount: float | None, currency: str = "") -> str:
    if amount is None:
        return ""
    amt = f"{amount:,.0f}" if amount == int(amount) else f"{amount:,.2f}"
    return f"${amt}" if currency in ("", "USD") else f"{amt} {currency}"


def row_text(row: dict) -> str:
    """One row as ``title | price | rating | facts | url``."""
    rating = ""
    if row.get("rating") is not None:
        rating = f"{row['rating']:g}/5" + (f" ({row['reviews']:,})" if row.get("reviews") is not None else "")
    parts = [row.get("title", ""), row.get("price_text") or money(row.get("price"), row.get("currency", "")),
             rating, *row.get("facts", [])[:6],
             f"id {row['id']}" if row.get("id") and str(row["id"]) not in str(row.get("url", "")) else "",
             row.get("url", "")]
    return " | ".join(str(p) for p in parts if p)


def listings_text(html: str, url: str = "", *, limit: int = 60) -> tuple[list[str], int | None]:
    """``(lines, total)``: the page's embedded listings as text rows and the
    total its data reports. Empty when the page embeds no result list."""
    data = blobs(html)
    if not data:
        return [], None
    rows = listing_rows(html, url, limit=limit, data=data)
    if not rows:
        return [], None
    return [row_text(r) for r in rows], reported_total(data=data)
