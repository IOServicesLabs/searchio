"""Deep search: one listing search, read the way a careful buyer reads it.

A single read of a listing search shows the first page and trusts the URL.
Four things go wrong: the rows are only in the page's embedded data, the
first page is 18 of 530, the site quietly dropped a filter the URL asked
for, and the price on the card is not the price on the item's own page.

:func:`deep_search` does the whole job in one call:

1. **Build** the search URL from structured input for a site that has a
   builder (:func:`build_search_url`), or take the URL as given.
2. **Page**: read the result list page by page (:func:`searchio.paging.next_pages`)
   up to a page or row limit, de-duplicating rows by id or link.
3. **Verify filters**: read back from the page's own state which filters
   the site applied (:func:`verify_filters`), and name each requested one
   that it did not.
4. **Detail check**: open the top rows' own pages, a few at a time, and
   compare what they say with the search row (:func:`detail_facts`).
5. **Rank** the rows and note, per row, how far it was confirmed.

Rows come from :mod:`searchio.embedded` (shape heuristics over the page's
embedded data), falling back to the listing reader in :mod:`searchio.extract`.
Everything fetched goes through the engine's ladder: its robots policy,
per-host pacing and block handling apply unchanged.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import re
import time
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

from . import embedded
from .errors import Blocked, ConfigError, SearchioError

#: Hard ceilings, whatever a caller asks for.
MAX_PAGES = 20
MAX_ROWS = 500
MAX_DETAIL = 10

#: Structured query fields every builder understands (or reports as unsupported).
QUERY_FIELDS = ("place", "checkin", "checkout", "guests", "children", "infants", "pets",
                "min_price", "max_price", "bedrooms", "beds", "baths")
_QUERY_ALIASES = {
    "location": "place", "where": "place", "city": "place", "q": "place", "query": "place",
    "check_in": "checkin", "check_out": "checkout", "from": "checkin", "to": "checkout",
    "adults": "guests", "price_max": "max_price", "price_min": "min_price", "max_total": "max_price",
    "max_total_price": "max_price", "min_bedrooms": "bedrooms", "min_beds": "beds",
    "min_baths": "baths", "bathrooms": "baths", "min_bathrooms": "baths",
}
#: Names a site's own state uses for each field, for a page read without a
#: builder (normalised: lower-case letters, digits and dots).
_STATE_ALIASES = {
    "place": ("query", "userssearchterm", "location", "searchterm", "destination", "where", "city", "q"),
    "checkin": ("checkin", "checkindate", "startdate", "arrival", "datefrom"),
    "checkout": ("checkout", "checkoutdate", "enddate", "departure", "dateto"),
    "guests": ("adults", "guests", "numadults", "groupadults", "numguests"),
    "children": ("children", "numchildren", "groupchildren"),
    "infants": ("infants",),
    "pets": ("pets",),
    "max_price": ("pricemax", "maxprice", "price.max", "priceto", "maxrent"),
    "min_price": ("pricemin", "minprice", "price.min", "pricefrom", "minrent"),
    "bedrooms": ("minbedrooms", "bedrooms", "beds.min", "bedsmin", "minbeds"),
    "beds": ("minbeds", "beds"),
    "baths": ("minbathrooms", "bathrooms", "baths.min", "bathsmin", "minbaths", "baths"),
}


# ── query builders ──────────────────────────────────────────────────────────

def _date(v: Any, name: str) -> str:
    s = str(v).strip()
    try:
        return _dt.date.fromisoformat(s).isoformat()
    except ValueError:
        raise ConfigError(f"{name} must be a date like 2026-12-12, got {s!r}") from None


def _num(v: Any, name: str) -> int:
    try:
        n = float(str(v).replace(",", "").replace("$", "").strip())
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {v!r}") from None
    if n < 0:
        raise ConfigError(f"{name} must not be negative, got {v!r}")
    return int(n) if n == int(n) else n  # type: ignore[return-value]


def normalize_query(query: dict | None) -> dict[str, Any]:
    """``query`` with known aliases folded (``adults`` -> ``guests``), dates
    and numbers checked, and empty fields dropped. A key no builder knows is
    kept as given: it is passed to the site as a raw parameter and verified
    like the rest."""
    out: dict[str, Any] = {}
    for k, v in (query or {}).items():
        if v in (None, "", [], {}):
            continue
        key = str(k).strip()
        key = _QUERY_ALIASES.get(key.lower(), key.lower() if key.lower() in QUERY_FIELDS else key)
        if key in ("checkin", "checkout"):
            v = _date(v, key)
        elif key in QUERY_FIELDS and key != "place":
            v = _num(v, key)
        elif key == "place":
            v = " ".join(str(v).split())
        out[key] = v
    if out.get("checkin") and out.get("checkout") and out["checkout"] <= out["checkin"]:
        raise ConfigError(f"checkout {out['checkout']} is not after checkin {out['checkin']}")
    return out


def _nights(q: dict) -> int:
    if q.get("checkin") and q.get("checkout"):
        return (_dt.date.fromisoformat(q["checkout"]) - _dt.date.fromisoformat(q["checkin"])).days
    return 0


def _build_airbnb(q: dict) -> dict:
    if not q.get("place"):
        raise ConfigError("airbnb needs a place, like 'Chattanooga, TN'")
    slug = re.sub(r"\s+", "-", re.sub(r"\s*,\s*", "--", q["place"]))
    params: list[tuple[str, Any]] = []
    expect: dict[str, tuple[str, Any]] = {"place": ("query", q["place"])}
    notes: list[str] = []
    for field, key in (("checkin", "checkin"), ("checkout", "checkout"), ("guests", "adults"),
                       ("children", "children"), ("infants", "infants"), ("pets", "pets"),
                       ("min_price", "price_min"), ("max_price", "price_max"),
                       ("bedrooms", "min_bedrooms"), ("beds", "min_beds"), ("baths", "min_bathrooms")):
        if field in q:
            params.append((key, q[field]))
            expect[field] = (key, q[field])
    nights = _nights(q)
    if ("max_price" in q or "min_price" in q):
        if nights:
            # The price bounds are for the whole stay, not per night.
            params += [("price_filter_input_type", 2), ("price_filter_num_nights", nights)]
            notes.append(f"price bounds are totals for the {nights}-night stay")
        else:
            notes.append("no dates given: airbnb reads the price bounds per night")
    for k, v in q.items():
        if k not in QUERY_FIELDS:
            params.append((k, v))
            expect[k] = (k, v)
    url = f"https://www.airbnb.com/s/{quote(slug, safe='-')}/homes" + (f"?{urlencode(params)}" if params else "")
    return {"url": url, "expect": expect, "notes": notes, "unsupported": []}


def _build_zillow(q: dict) -> dict:
    if not q.get("place"):
        raise ConfigError("zillow needs a place, like 'Austin, TX'")
    slug = re.sub(r"[^a-z0-9]+", "-", q["place"].lower()).strip("-")
    filters: dict[str, Any] = {}
    expect: dict[str, tuple[str, Any]] = {"place": ("usersSearchTerm", q["place"])}
    price = {k: q[f] for f, k in (("min_price", "min"), ("max_price", "max")) if f in q}
    if price:
        filters["price"] = price
        for f, k in (("min_price", "min"), ("max_price", "max")):
            if f in q:
                expect[f] = (f"price.{k}", q[f])
    if "bedrooms" in q or "beds" in q:
        n = q.get("bedrooms", q.get("beds"))
        filters["beds"] = {"min": n}
        expect["bedrooms" if "bedrooms" in q else "beds"] = ("beds.min", n)
    if "baths" in q:
        filters["baths"] = {"min": q["baths"]}
        expect["baths"] = ("baths.min", q["baths"])
    unsupported = [f for f in ("checkin", "checkout", "guests", "children", "infants", "pets") if f in q]
    for k, v in q.items():
        if k not in QUERY_FIELDS:
            filters[k] = v if isinstance(v, dict) else {"value": v}
            expect[k] = (k, v)
    url = f"https://www.zillow.com/{slug}/"
    if filters:
        state = {"pagination": {}, "isMapVisible": False, "usersSearchTerm": q["place"],
                 "filterState": filters, "isListVisible": True}
        url += "?searchQueryState=" + quote(json.dumps(state, separators=(",", ":")), safe="")
    return {"url": url, "expect": expect, "notes": [], "unsupported": unsupported}


#: site name -> (hosts, builder, what it searches).
BUILDERS: dict[str, tuple[tuple[str, ...], Any, str]] = {
    "airbnb": (("airbnb.com",), _build_airbnb, "stays"),
    "zillow": (("zillow.com",), _build_zillow, "homes for sale"),
}


def site_of(site: str = "", url: str = "") -> str:
    """The builder name for a site name, a host or a URL; "" when none."""
    s = (site or "").strip().lower()
    host = (urlsplit(url).hostname or "").lower() if url else ""
    if s and "/" in s:
        host, s = (urlsplit(s if "://" in s else f"https://{s}").hostname or "").lower(), ""
    for name, (hosts, _b, _what) in BUILDERS.items():
        if s == name or any(h == s or s.endswith("." + h) for h in hosts if s) \
                or any(host == h or host.endswith("." + h) for h in hosts if host):
            return name
    return ""


def no_builder(site: str) -> dict:
    """The answer for a site with no query builder: what to do instead."""
    return {
        "ok": False, "error": "no_builder", "site": site,
        "builders": {name: what for name, (_h, _b, what) in BUILDERS.items()},
        "hint": (f"No query builder for {site or 'this site'}: a search URL is not guessed. "
                 "Either pass the search URL itself (url=...): its filters are still verified against the "
                 "page. Or submit the site's own search form: form_inspect(url) lists the fields, "
                 "form_fill(fields, submit=True) submits them and returns the result URL; then pass that "
                 "URL to deep search."),
    }


def build_search_url(site: str, query: dict | None) -> dict:
    """The search URL for ``site`` from a structured ``query``.

    Returns ``{"ok": True, "site", "url", "query", "expect", "unsupported",
    "notes"}``: ``expect`` maps each requested field to the key and value
    the site's own state should show for it, ``unsupported`` names fields
    the site has no filter for. A site with no builder gets
    :func:`no_builder`'s answer, never a guessed URL.
    """
    name = site_of(site)
    if not name:
        return no_builder(site)
    q = normalize_query(query)
    built = BUILDERS[name][1](q)
    return {"ok": True, "site": name, "query": q, **built}


# ── filter verification ─────────────────────────────────────────────────────

def _nk(k: Any) -> str:
    return re.sub(r"[^a-z0-9.]", "", str(k).lower())


def _same(want: Any, got: Any) -> bool:
    if isinstance(got, list):
        return any(_same(want, g) for g in got)
    if isinstance(want, list):
        return all(_same(w, got) for w in want)
    if isinstance(want, bool) or isinstance(got, bool):
        return str(want).lower() == str(got).lower()
    try:
        return abs(float(str(want).replace(",", "")) - float(str(got).replace(",", ""))) < 1e-6
    except ValueError:
        pass
    a, b = (re.sub(r"[^a-z0-9]", "", str(x).lower()) for x in (want, got))
    return bool(a) and (a == b or (len(a) >= 3 and a in b) or (len(b) >= 3 and b in a))


def _lookup(state: dict[str, Any], keys: tuple[str, ...]) -> tuple[str, Any] | None:
    """The state entry for one of ``keys``: an exact name, else its last
    dotted segment(s)."""
    index = {_nk(k): k for k in state}
    for key in keys:
        n = _nk(key)
        if n in index:
            return index[n], state[index[n]]
    for key in keys:
        n = _nk(key)
        for sk, orig in index.items():
            if sk.endswith("." + n) or (n.replace(".", "") == sk.replace(".", "") and "." in n + sk):
                return orig, state[orig]
    return None


def _row_number(row: dict, word: str) -> float | None:
    for f in row.get("facts", []):
        m = re.fullmatch(rf"(\d[\d,]*(?:\.\d+)?)\s+{word}", f)
        if m:
            return float(m.group(1).replace(",", ""))
    return None


def _rows_check(field: str, want: Any, rows: list[dict]) -> str:
    """What the rows themselves say about one numeric filter."""
    try:
        w = float(want)
    except (TypeError, ValueError):
        return ""
    if field in ("max_price", "min_price"):
        priced = [r["price"] for r in rows if r.get("price") is not None]
        if not priced:
            return ""
        bad = sum(1 for p in priced if (p > w if field == "max_price" else p < w))
        return f"{len(priced) - bad} of {len(priced)} priced rows are within it"
    word = {"bedrooms": "bedrooms", "beds": "beds", "baths": "baths"}.get(field)
    if not word:
        return ""
    vals = [v for r in rows if (v := _row_number(r, word)) is not None]
    if not vals and word == "bedrooms":
        # A site that counts bedrooms as "beds" (a home for sale).
        word = "beds"
        vals = [v for r in rows if (v := _row_number(r, word)) is not None]
    if not vals:
        return ""
    return f"{sum(1 for v in vals if v >= w)} of {len(vals)} rows that state {word} meet it"


def requested_from_url(url: str) -> dict[str, tuple[str, Any]]:
    """The filters a search URL asks for, as ``name -> (state key, value)``:
    its query parameters, with a JSON-valued one (a query state) read as
    its filter entries. Paging and tracking parameters are not filters."""
    out: dict[str, tuple[str, Any]] = {}
    for k, v in parse_qsl(urlsplit(url).query):
        if not v or k.lower() in ("cursor", "page", "p", "offset", "start", "ref", "source") \
                or k.lower().startswith(("utm_", "fbclid", "gclid")):
            continue
        if v[:1] == "{":
            try:
                blob = json.loads(v)
            except ValueError:
                blob = None
            if isinstance(blob, dict):
                flat: dict[str, Any] = {}
                embedded._state_from(blob.get("filterState", blob), flat)
                for fk, fv in list(flat.items())[:20]:
                    if not isinstance(fv, bool) or fv:
                        out[fk] = (fk, fv)
                continue
        out[k[:-2] if k.endswith("[]") else k] = (k[:-2] if k.endswith("[]") else k, v)
        if len(out) >= 24:
            break
    return out


def verify_filters(expect: dict[str, tuple[str, Any]], *, state: dict[str, Any], chips: list[str] | None = None,
                   rows: list[dict] | None = None, asked_url: str = "", final_url: str = "",
                   unsupported: list[str] | None = None) -> dict:
    """Which requested filters the site applied, from the page itself.

    ``expect`` is ``name -> (state key, value)``. Each filter comes back
    with a status: ``applied`` (the page's state, or a selected chip,
    shows the value), ``differs`` (the state holds another value),
    ``not_applied`` (the page has a filter state and this filter is not in
    it, or the site has no such filter), ``unverified`` (the page shipped
    no state to check against). ``rows`` adds what the rows themselves say
    about a numeric bound. Nothing is assumed from the URL alone.
    """
    chips = chips or []
    rows = rows or []
    checks: list[dict] = []
    final_q = {k: v for k, v in parse_qsl(urlsplit(final_url).query)} if final_url else {}
    moved = bool(final_url and asked_url and urlsplit(final_url)._replace(fragment="").geturl()
                 != urlsplit(asked_url)._replace(fragment="").geturl())
    for name, (key, want) in expect.items():
        keys = (key,) + tuple(a for a in _STATE_ALIASES.get(name, ()) if _nk(a) != _nk(key))
        check: dict[str, Any] = {"filter": name, "want": want}
        hit = _lookup(state, keys)
        if hit is not None:
            check["got"] = hit[1]
            check["status"] = "applied" if _same(want, hit[1]) else "differs"
            check["evidence"] = f"page state {hit[0]}"
        else:
            shown = str(want)
            try:
                shown = f"{float(want):,.0f}" if float(want) == int(float(want)) else shown
            except (TypeError, ValueError):
                pass
            chip = next((c for c in chips if shown and (shown in c or str(want) in c)
                         and len(str(want)) >= 2), None)
            if chip and name != "place":
                check.update(status="applied", evidence=f"selected chip {chip!r}")
            elif state:
                check.update(status="not_applied", evidence="the page's filter state has no such entry")
            else:
                check.update(status="unverified", evidence="the page shipped no filter state")
            if moved and key in dict(parse_qsl(urlsplit(asked_url).query)) and key not in final_q:
                check["evidence"] += "; the site redirected to a URL without it"
        said = _rows_check(name, want, rows)
        if said:
            check["rows"] = said
            if check["status"] == "unverified" and re.match(r"(\d+) of \1 ", said):
                check["evidence"] += "; every row is consistent with it"
        checks.append(check)
    for name in unsupported or []:
        checks.append({"filter": name, "status": "not_applied",
                       "evidence": "this site's search has no such filter"})
    return {
        "state_found": bool(state),
        "checks": checks,
        "applied": [c["filter"] for c in checks if c["status"] == "applied"],
        "not_applied": [c["filter"] for c in checks if c["status"] in ("not_applied", "differs")],
        "unverified": [c["filter"] for c in checks if c["status"] == "unverified"],
        "chips": chips[:10],
    }


# ── a detail page's facts ───────────────────────────────────────────────────

_META = re.compile(r"""<meta\b[^>]*(?:property|name)=["'](og:title|og:description|description|twitter:title"""
                   r"""|twitter:description)["'][^>]*>""", re.I)
_CONTENT = re.compile(r"""\bcontent=(?:"([^"]*)"|'([^']*)')""", re.I)
_CAPACITY = re.compile(
    r"(?<![\w.$,])(\d{1,2}(?:\.\d)?|\d{1,3}(?:,\d{3})+|\d{3,6})\+?\s*"
    r"(guests?|bedrooms?|beds?|bds?|(?:private |shared |full |half )?bath(?:room)?s?|ba|sq\.?\s?ft\.?|sqft)\b", re.I)
_RATING_TEXT = re.compile(r"(?:★|⭐|rated\s|rating:?\s)\s?(\d(?:\.\d{1,2})?)(?!\d)"
                          r"|(?<![\d.])(\d\.\d{1,2})\s*(?:out of 5|/\s?5\b|stars?\b)", re.I)
_REVIEWS_TEXT = re.compile(r"(?<![\d.])(\d[\d,]*)\s+reviews?\b", re.I)
_MONEY_ANY = re.compile(r"(?<![\w.])-?[$€£]\s?\d[\d,]*(?:\.\d{1,2})?")
_LINE_LABEL = re.compile(r"total|tax|fee|clean|service|night|discount|subtotal|due|deposit", re.I)
_TOTAL_LABEL = re.compile(r"^\s*(?:grand |estimated |order )?total\b|price after|amount due|total (?:price|cost)", re.I)
_TEXT_LINE = re.compile(
    r"((?:grand |estimated )?total[^\n$€£]{0,40}|tax(?:es)?[^\n$€£]{0,24}"
    r"|[A-Za-z][A-Za-z ]{0,24}\bfees?)\s*[:|]?\s*(-?[$€£]\s?\d[\d,]*(?:\.\d{1,2})?)", re.I)
_UNAVAILABLE = re.compile(
    r"(?:those|these|selected|your) dates (?:are|is) (?:not available|unavailable)|dates? (?:not available|unavailable)"
    r"|sold out|no longer available|off market|fully booked|out of stock|not available for (?:these|your) dates"
    r"|this listing is no longer|recently sold|currently unavailable", re.I)
#: Status fields in a page's data, and what their values mean.
_STATUS_KEYS = frozenset(("homestatus", "listingstatus", "availability", "availabilitystatus", "stockstatus",
                          "propertystatus"))
_STATUS_OFF = re.compile(r"sold|pending|off_?\s?market|unavailable|out_?\s?of_?\s?stock|contingent|closed|inactive",
                         re.I)
_STATUS_ON = re.compile(r"for_?\s?sale|for_?\s?rent|active|in_?\s?stock|available|coming_?\s?soon", re.I)
_INVISIBLE_OPEN = re.compile(r"<(script|style|noscript|template|svg)\b[^>]*>", re.I)
_TAG = re.compile(r"<[^>]+>")


def _visible(html: str, cap: int = 400_000) -> str:
    """The text a browser would show, tags and scripts removed: a booking
    panel the prose extractor drops as chrome is still in it."""
    from .extract import _strip_block_tags

    i = html.lower().find("<body")
    body = _strip_block_tags(html[max(i, 0):], _INVISIBLE_OPEN, " ")
    text = embedded.html_mod.unescape(_TAG.sub("\n", body))
    return re.sub(r"\s*\n\s*", "\n", text)[:cap]
_CAP_WORD = (("guest", "guests"), ("bedroom", "bedrooms"), ("bd", "bedrooms"), ("bed", "beds"),
             ("bath", "baths"), ("ba", "baths"), ("sq", "sqft"))
_RATING_KEYS = frozenset(("ratingvalue", "overallrating", "averagerating", "avgrating", "starrating",
                          "guestsatisfactionoverall", "reviewscore", "rating", "stars"))
_REVIEW_KEYS = frozenset(("reviewcount", "reviewscount", "numberofreviews", "numreviews", "ratingcount",
                          "totalreviews", "visiblereviewcount", "overallcount"))
_LABEL_KEYS = ("description", "title", "label", "name", "localizedTitle", "text")


def _strings(data: list, cap: int = 6000) -> tuple[list[str], list[tuple[str, str]], dict[str, Any]]:
    """From a page's embedded data: its short strings, its labelled money
    lines (``("Cleaning fee", "$85")``) and the first rating / review count."""
    strings: list[str] = []
    lines: list[tuple[str, str]] = []
    found: dict[str, Any] = {}
    stack = [root for _label, root in data]
    seen = 0
    while stack and seen < 250_000:
        node = stack.pop()
        seen += 1
        if isinstance(node, dict):
            label = next((node[k] for k in _LABEL_KEYS if isinstance(node.get(k), str)
                          and 2 < len(node[k]) <= 80), None)
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    stack.append(v)
                    continue
                nk = embedded._norm(k)
                if isinstance(v, str):
                    if 2 < len(v) <= 200 and len(strings) < cap:
                        strings.append(v)
                    if label and v is not label and _MONEY_ANY.fullmatch(v.strip()) and _LINE_LABEL.search(label) \
                            and re.search(r"price|amount|total|value|cost", nk) and len(lines) < 24:
                        lines.append((" ".join(label.split()), v.strip()))
                if nk in _STATUS_KEYS and "status" not in found and isinstance(v, str) and len(v) <= 40:
                    found["status"] = v
                if nk in _RATING_KEYS and "rating" not in found:
                    n = embedded._number(v)
                    if n is not None and 0 < n <= 5:
                        found["rating"] = round(n, 2)
                elif nk in _REVIEW_KEYS and "reviews" not in found:
                    n = embedded._number(v)
                    if n is not None and n >= 0:
                        found["reviews"] = int(n)
        elif isinstance(node, list):
            for v in node[:400]:
                if isinstance(v, (dict, list)):
                    stack.append(v)
                elif isinstance(v, str) and 2 < len(v) <= 200 and len(strings) < cap:
                    strings.append(v)
    return strings, list(dict.fromkeys(lines)), found


def _amount(s: str) -> float | None:
    from .extract import parse_price

    p = parse_price(s)
    return -p.amount if p.amount is not None and s.strip().startswith("-") else p.amount


def detail_facts(html: str, url: str = "") -> dict[str, Any]:
    """What an item's own page says, for a comparison with its search row.

    Keys, each present only when the page shows it: ``title``, ``price``
    (the item's stated price), ``total`` (a stated total, with
    ``total_label``), ``price_lines`` (labelled amounts: nights, fees,
    taxes, discounts), ``amounts`` (every money amount the page states),
    ``rating``, ``reviews``, ``guests``, ``bedrooms``, ``beds``, ``baths``,
    ``sqft``, ``availability`` (``available`` / ``unavailable``). Read from
    the page's metadata, JSON-LD, embedded data and visible text, in that
    order of trust; a fact no source states is simply absent.
    """
    from .extract import items_from_html, title_of, to_markdown

    facts: dict[str, Any] = {}
    if not html:
        return facts
    metas = []
    for m in _META.finditer(html[:400_000]):
        c = _CONTENT.search(m.group(0))
        if c:
            metas.append(embedded.html_mod.unescape(c.group(1) or c.group(2) or ""))
    title = title_of(html)
    if title:
        facts["title"] = title[:160]
    meta_text = "\n".join([title, *metas])
    visible = _visible(html)
    data = embedded.blobs(html)
    strings, lines, found = _strings(data)
    data_text = "\n".join(strings)

    try:
        items = items_from_html(html, url)
    except Exception:  # noqa: BLE001
        items = []
    if items:
        it = items[0]
        if it.title:
            facts["title"] = it.title[:160]
        if it.price.amount:
            facts["price"], facts["currency"] = it.price.amount, it.price.currency
        if it.rating:
            facts["rating"] = it.rating
        if it.reviews is not None:
            facts["reviews"] = it.reviews
        if it.availability:
            facts["availability"] = ("available" if re.search(r"instock|in stock|available|presale|preorder",
                                                              it.availability, re.I)
                                     and not re.search(r"out|un", it.availability, re.I) else "unavailable")

    all_cap_keys = {"guests", "bedrooms", "beds", "baths", "sqft"}
    for source in (meta_text, data_text, visible):
        if all_cap_keys.issubset(facts):
            break
        for m in _CAPACITY.finditer(source):
            unit = m.group(2).lower().split()[-1]
            key = next((name for stem, name in _CAP_WORD if unit.startswith(stem)), "")
            if key and key not in facts:
                n = float(m.group(1).replace(",", ""))
                if key == "sqft" and n < 80:
                    continue
                facts[key] = int(n) if n == int(n) else n
                if all_cap_keys.issubset(facts):
                    break
    for source in (meta_text, visible):
        if "rating" not in facts and (m := _RATING_TEXT.search(source)):
            r = float(m.group(1) or m.group(2))
            if 0 < r <= 5:
                facts["rating"] = r
        if "reviews" not in facts and (m := _REVIEWS_TEXT.search(source)):
            facts["reviews"] = int(m.group(1).replace(",", ""))
        if "rating" in facts and "reviews" in facts:
            break
    for k in ("rating", "reviews"):
        if k not in facts and k in found:
            facts[k] = found[k]

    for m in _TEXT_LINE.finditer(visible):
        lines.append((" ".join(m.group(1).split()).strip(" :|"), m.group(2)))
        if len(lines) >= 48:
            break
    lines = list(dict.fromkeys(lines))[:12]
    if lines:
        facts["price_lines"] = [f"{label}: {amount}" for label, amount in lines]
        totals = [(label, amount) for label, amount in lines if _TOTAL_LABEL.search(label)]
        if totals:
            # A total that names taxes or fees is the one a buyer pays.
            label, amount = next(((l, a) for l, a in totals if re.search(r"tax|fee|incl", l, re.I)
                                  and not re.search(r"before|excl", l, re.I)), totals[-1])
            value = _amount(amount)
            if value:
                facts["total"], facts["total_label"] = value, label
    amounts: dict[float, None] = {}
    for source in (meta_text, visible, data_text):
        for m in _MONEY_ANY.finditer(source):
            v = _amount(m.group(0))
            if v and v > 0:
                amounts.setdefault(v, None)
            if len(amounts) >= 400:
                break
    if amounts:
        facts["amounts"] = list(amounts)
    if "availability" not in facts:
        # A notice the page prints outranks a status field in its data.
        m = _UNAVAILABLE.search(f"{meta_text}\n{visible}")
        status = found.get("status", "")
        if m:
            facts["availability"], facts["availability_note"] = "unavailable", " ".join(m.group(0).split())
        elif status and _STATUS_OFF.search(status):
            facts["availability"], facts["availability_note"] = "unavailable", status
        elif status and _STATUS_ON.search(status):
            facts["availability"], facts["availability_note"] = "available", status
    return facts


def compare_detail(row: dict, facts: dict[str, Any], *, dated: bool = False, guests: int = 0) -> dict:
    """``{"confirmed", "differs", "unread", "facts"}`` for one row against
    its own page: what the page confirms, what it states differently, and
    what it did not show. ``dated`` marks a search for given dates (a
    priced page then counts as available for them); ``guests`` is the party
    size the page's capacity is checked against."""
    confirmed: dict[str, Any] = {}
    differs: dict[str, Any] = {}
    unread: list[str] = []
    price = row.get("price")
    stated = facts.get("total", facts.get("price"))
    amounts = facts.get("amounts") or []
    if price is not None:
        if stated is not None and abs(stated - price) <= max(1.0, 0.005 * price):
            confirmed["price"] = stated
        elif any(abs(a - price) <= max(1.0, 0.005 * price) for a in amounts):
            confirmed["price"] = price
            if stated is not None:
                confirmed["total"] = f"{embedded.money(stated)} ({facts.get('total_label') or 'stated price'})"
        elif stated is not None:
            differs["price"] = {"search": price, "detail": stated,
                                "detail_label": facts.get("total_label") or "stated price"}
        else:
            unread.append("price")
    elif stated is not None:
        confirmed["price"] = stated
    if facts.get("price_lines"):
        fees = [l for l in facts["price_lines"] if re.search(r"tax|fee", l, re.I)
                and not re.search(r"assessed|history|before tax", l, re.I)]
        if fees:
            confirmed["taxes_fees"] = fees[:4]
    if not any(re.search(r"tax|fee", l, re.I) for l in facts.get("price_lines", [])):
        unread.append("taxes_fees")
    if facts.get("rating") is not None:
        if row.get("rating") is None or abs(facts["rating"] - row["rating"]) <= 0.051:
            confirmed["rating"] = facts["rating"]
        else:
            differs["rating"] = {"search": row["rating"], "detail": facts["rating"]}
    else:
        unread.append("rating")
    capacity = {k: facts[k] for k in ("guests", "bedrooms", "beds", "baths", "sqft") if k in facts}
    if capacity:
        confirmed["capacity"] = ", ".join(f"{v:g} {k}" for k, v in capacity.items())
        for k in ("bedrooms", "beds", "baths"):
            said = _row_number(row, k)
            if said is not None and k in capacity and abs(said - capacity[k]) > 0.01:
                differs[k] = {"search": said, "detail": capacity[k]}
        if guests and "guests" in capacity:
            if capacity["guests"] < guests:
                differs["guests"] = {"wanted": guests, "detail": capacity["guests"]}
    else:
        unread.append("capacity")
    avail = facts.get("availability")
    note = facts.get("availability_note", "")
    if avail == "unavailable":
        differs["availability"] = f"its page says: {note}" if note else "its page says it is not available"
    elif dated and (facts.get("total") is not None or (price is not None and "price" in confirmed)):
        # A page that prices the stay for the dates is offering them.
        confirmed["availability"] = "priced for the dates"
    elif avail == "available" and not dated:
        confirmed["availability"] = f"available ({note})" if note else "available"
    else:
        unread.append("availability")
    return {"confirmed": confirmed, "differs": differs, "unread": unread}


# ── rows from the older listing reader ──────────────────────────────────────

def rows_from_lines(text: str) -> list[dict]:
    """Rows from a read's ``## Listings`` section (``- name | $price | ... |
    url``): the listing reader in :mod:`searchio.extract` finds records this
    module's shape rules do not (a vehicle keyed by its VIN)."""
    from .extract import parse_price

    _head, sep, body = text.partition("## Listings")
    out: list[dict] = []
    if not sep:
        return out
    for line in body.splitlines():
        if not line.startswith("- "):
            continue
        parts = [p.strip() for p in line[2:].split(" | ") if p.strip()]
        if not parts:
            continue
        row: dict[str, Any] = {"title": parts[0], "facts": [], "source": "listing reader"}
        for p in parts[1:]:
            if p.startswith(("http://", "https://")):
                row["url"] = p
            elif "price" not in row and re.fullmatch(r"[$€£]?\s?\d[\d,.]*(?:\s[A-Z]{3})?", p) \
                    and (pr := parse_price(p if re.match(r"[$€£]", p) or " " in p else f"${p}")).amount:
                row["price"], row["currency"] = pr.amount, pr.currency
            elif p.startswith("VIN "):
                row["id"] = p[4:]
                row["facts"].append(p)
            else:
                row["facts"].append(p)
        row["facts"] = row["facts"][:8]
        if row.get("url") or row.get("id"):
            out.append(row)
    return out


def page_rows(html: str, url: str, *, data: list | None = None, limit: int = 200) -> list[dict]:
    """A result page's rows: the embedded-data reader, else the listing reader."""
    rows = embedded.listing_rows(html, url, limit=limit, data=data)
    if rows:
        return rows
    from .extract import with_listings

    try:
        return rows_from_lines(with_listings("", html, url))[:limit]
    except Exception:  # noqa: BLE001 -- no rows is an answer
        return []


# ── the operation ───────────────────────────────────────────────────────────

def _key(row: dict) -> str:
    if row.get("id"):
        return f"id:{row['id']}"
    u = urlsplit(row.get("url", ""))
    return f"url:{u.netloc.lower()}{u.path.rstrip('/')}" if u.netloc else f"t:{row.get('title', '')}"


def _fail(exc: Exception) -> str:
    if isinstance(exc, Blocked):
        return f"blocked ({exc.vendor or 'unknown'}: {exc.reason})"[:160]
    return f"{type(exc).__name__}: {exc}"[:160]


def rank_rows(rows: list[dict], sort: str = "price", *, max_price: float | None = None,
              min_price: float | None = None) -> list[dict]:
    """Rows in comparison order. ``price``: cheapest first; ``rating``: best
    rated first (more reviews break a tie); ``relevance``: the site's own
    order. A row past a requested price bound is flagged and goes last; a
    row with no price (or rating) goes after those that have one."""
    for i, r in enumerate(rows):
        r.setdefault("_site_order", i)
        flags = []
        if max_price is not None and r.get("price") is not None and r["price"] > max_price:
            flags.append(f"over max_price {max_price:g}")
        if min_price is not None and r.get("price") is not None and r["price"] < min_price:
            flags.append(f"under min_price {min_price:g}")
        if flags:
            r["flags"] = flags
    if sort == "rating":
        def key(r):
            return (bool(r.get("flags")), r.get("rating") is None, -(r.get("rating") or 0),
                    -(r.get("reviews") or 0), r["_site_order"])
    elif sort == "relevance":
        def key(r):
            return (bool(r.get("flags")), r["_site_order"])
    else:
        def key(r):
            return (bool(r.get("flags")), r.get("price") is None, r.get("price") or 0,
                    -(r.get("rating") or 0), r["_site_order"])
    out = sorted(rows, key=key)
    for n, r in enumerate(out, 1):
        r["rank"] = n
        r.pop("_site_order", None)
    return out


def _confidence(row: dict) -> str:
    d = row.get("detail")
    if d is None:
        return "search row only (detail page not opened)"
    if d.get("status") != "ok":
        return f"search row only: detail page {d.get('status')}" + (f" - {d['error']}" if d.get("error") else "")
    ok, bad = d.get("confirmed", {}), d.get("differs", {})
    if bad:
        what = "; ".join(
            f"{k} {v['search']:g} in search, {v['detail']:g} on its page" if isinstance(v, dict)
            and isinstance(v.get("search"), (int, float)) and isinstance(v.get("detail"), (int, float))
            else f"{k}: {v if isinstance(v, str) else json.dumps(v)}" for k, v in bad.items())
        return f"check before relying on it: {what}"
    if "price" in ok and len(ok) >= 3:
        return "high: its page confirms " + ", ".join(ok)
    if ok:
        return "medium: its page confirms " + ", ".join(ok) + (
            f"; not shown there: {', '.join(d['unread'])}" if d.get("unread") else "")
    return "low: its page opened but showed none of the facts"


async def deep_search(engine: Any, url: str = "", *, site: str = "", query: dict | None = None,
                      max_pages: int | None = None, max_rows: int | None = None, detail: int | None = None,
                      sort: str = "price", render: bool | None = None) -> dict:
    """Run one listing search to the bottom; see the module docstring.

    Give a search ``url``, or a ``site`` with a structured ``query`` (place,
    checkin, checkout, guests, min_price, max_price, bedrooms, beds, baths)
    for a site that has a builder. ``query`` beside a ``url`` names the
    filters to verify on that page. ``max_pages`` / ``max_rows`` bound the
    paging, ``detail`` is how many top rows have their own page opened (0:
    none), ``sort`` is ``price`` | ``rating`` | ``relevance``. ``render``
    is the detail pages' browser use: None follows ``deep_search_render``
    (``auto``: a page that shows no price or availability to a plain read
    is read once more in the browser), True always, False never.

    Returns a dict: ``ok``, ``site``, ``url``, ``total_reported``, ``pages``
    (one entry per page read), ``rows`` (ranked; each with ``confidence``,
    and ``detail`` when opened), ``filters`` (see :func:`verify_filters`),
    ``detail`` (counts), ``stopped`` (why paging ended) and ``notes``. A
    site with no builder and no URL gets :func:`no_builder`'s answer.
    """
    s = getattr(engine, "s", None)

    def setting(name: str, default: Any) -> Any:
        v = getattr(s, name, None)
        return default if v is None else v

    sort = (sort or "price").strip().lower()
    if sort not in ("price", "rating", "relevance"):
        raise ConfigError(f"sort must be price|rating|relevance, got {sort!r}")
    max_pages = max(1, min(int(setting("deep_search_max_pages", 3) if max_pages is None else max_pages), MAX_PAGES))
    max_rows = max(1, min(int(setting("deep_search_max_rows", 60) if max_rows is None else max_rows), MAX_ROWS))
    detail = max(0, min(int(setting("deep_search_detail", 3) if detail is None else detail), MAX_DETAIL))
    page_delay = float(setting("deep_search_page_delay_s", 2.0))
    detail_delay = float(setting("deep_search_detail_delay_s", 1.5))
    detail_conc = max(1, int(setting("deep_search_detail_concurrency", 2)))
    mode = {True: "always", False: "never"}.get(render, str(setting("deep_search_render", "auto")).strip().lower())
    if int(setting("max_tier", 2)) < 2:
        mode = "never"

    url = (url or "").strip()
    notes: list[str] = []
    unsupported: list[str] = []
    q = normalize_query(query)
    name = site_of(site, url)
    if url:
        if not url.startswith(("http://", "https://")):
            raise ConfigError(f"url must start with http:// or https://, got {url[:80]!r}")
        expect = requested_from_url(url)
        for field, value in q.items():
            expect.setdefault(field, (field, value))
    else:
        if not (site or "").strip():
            raise ConfigError("deep search needs a url, or a site and a query")
        built = build_search_url(site, q)
        if not built.get("ok"):
            return built
        url, expect, unsupported = built["url"], dict(built["expect"]), built["unsupported"]
        notes += built["notes"]
    t0 = time.monotonic()

    pages: list[dict] = []
    rows: list[dict] = []
    seen: set[str] = set()
    total: int | None = None
    filters: dict = {}
    stopped = ""
    cur, how = url, "start"
    tried: set[str] = set()
    backlog: list[dict] = []
    while True:
        n = len(pages) + 1
        tried.add(cur)
        try:
            res = await engine.fetch(cur)
        except SearchioError as exc:
            if not pages:
                raise
            pages.append({"page": n, "url": cur, "rows": 0, "new": 0, "error": _fail(exc)})
            stopped = f"page {n} failed"
            break
        html = res.body or ""
        final = res.final_url or cur
        if len(html) >= 32768:
            data, got = await asyncio.to_thread(
                lambda: ((d := embedded.blobs(html)), page_rows(html, final, data=d))
            )
        else:
            data = embedded.blobs(html)
            got = page_rows(html, final, data=data)
        new = []
        for r in got:
            k = _key(r)
            if k not in seen:
                seen.add(k)
                r["page"] = n
                new.append(r)
        entry = {"page": n, "url": cur, "rows": len(got), "new": len(new), "via": res.via, "found_by": how}
        if n == 1:
            if len(html) >= 65536:
                def _p1_meta():
                    tot = embedded.reported_total(data=data)
                    if tot is None:
                        from .extract import _result_count
                        tot = _result_count(html)
                    flt = verify_filters(
                        expect, state=embedded.page_state(data=data),
                        chips=embedded.selected_chips(html, data=data), rows=got,
                        asked_url=url, final_url=final, unsupported=unsupported)
                    return tot, flt
                total, filters = await asyncio.to_thread(_p1_meta)
            else:
                total = embedded.reported_total(data=data)
                if total is None:
                    from .extract import _result_count

                    total = _result_count(html)
                filters = verify_filters(
                    expect, state=embedded.page_state(data=data),
                    chips=embedded.selected_chips(html, data=data), rows=got,
                    asked_url=url, final_url=final, unsupported=unsupported)
            if final != cur:
                entry["final_url"] = final
        if n > 1 and filters.get("applied"):
            # A next link may drop the search's filters: a page whose own
            # state no longer shows one is not a page of this search.
            state = embedded.page_state(data=data)
            again = verify_filters({k: v for k, v in expect.items() if k in filters["applied"]},
                                   state=state, chips=embedded.selected_chips(html, data=data))
            lost = again["not_applied"] if state else []
            if lost:
                entry.update(new=0, filters_lost=lost)
                pages.append(entry)
                stopped = f"page {n} no longer applied: {', '.join(lost)} (its rows were dropped)"
                for r in new:
                    seen.discard(_key(r))
                break
        if n > 1 and not new:
            # A candidate that repeats what is already in hand is not a next
            # page; another candidate may be.
            if backlog:
                nxt = backlog.pop(0)
                cur, how = nxt["url"], nxt["how"]
                await asyncio.sleep(page_delay)
                continue
            pages.append(entry)
            stopped = "the next page added no new rows"
            break
        pages.append(entry)
        rows += new
        if not got:
            stopped = "no listing rows on the page" if n == 1 else "the next page had no rows"
            break
        if len(rows) >= max_rows:
            stopped = f"row limit ({max_rows})"
            break
        if len(pages) >= max_pages:
            stopped = f"page limit ({max_pages})"
            break
        if total is not None and len(rows) >= total:
            stopped = "every reported result is in hand"
            break
        from .net.ladder import domain_of as _domain_of
        from .paging import next_pages

        cur_dom = _domain_of(final)
        backlog = [c for c in next_pages(html, final, data=data, rows_on_page=len(got),
                                         more_expected=bool(total and total > len(rows)))
                   if c["url"] not in tried
                   and urlsplit(c["url"]).scheme in ("http", "https")
                   and _domain_of(c["url"]) == cur_dom]
        if not backlog:
            stopped = "no next page found"
            break

        # Speculative parallel pagination: when the top next-page URL uses a
        # deterministic numeric page parameter/path (e.g. ?page=2 or /page/2)
        # and deep_search_parallel_pages is on, extrapolate pages N+1..N+3 and
        # fetch them concurrently (preserving strict page-order filter checks
        # and dedupe) instead of paying serial RTT + sleeps.
        def _extrapolate_numeric_pages(first_cand: dict, count: int) -> list[dict]:
            from .paging import _PAGE_PARAMS, _PAGE_PATH, _with_param

            u_str = first_cand["url"]
            how_str = first_cand["how"]
            parsed = urlsplit(u_str)
            qs = parse_qsl(parsed.query, keep_blank_values=True)
            for k_q, v_q in qs:
                if k_q.lower() in _PAGE_PARAMS and v_q.isdigit():
                    start_p = int(v_q)
                    if start_p >= 2:
                        return [
                            {"url": _with_param(u_str, k_q, str(start_p + i)), "how": how_str}
                            for i in range(count)
                        ]
            m_path = _PAGE_PATH.search(parsed.path)
            if m_path:
                num_str = m_path.group(2) or m_path.group(3)
                if num_str and num_str.isdigit() and int(num_str) >= 2:
                    start_p = int(num_str)
                    prefix = m_path.group(1) or ""
                    suffix = m_path.group(4) or ""
                    out_cands: list[dict] = []
                    for i in range(count):
                        repl = f"{prefix}{start_p + i}{suffix}"
                        new_path = parsed.path[: m_path.start()] + repl + parsed.path[m_path.end():]
                        out_cands.append({"url": parsed._replace(path=new_path).geturl(), "how": how_str})
                    return out_cands
            return []

        par_on = bool(setting("deep_search_parallel_pages", True))
        want_more = max_pages - len(pages)
        num_batch = (
            _extrapolate_numeric_pages(backlog[0], min(want_more, 3))
            if (par_on and want_more >= 2 and backlog)
            else []
        )
        num_batch = [bc for bc in num_batch if bc["url"] not in tried]
        if len(num_batch) >= 2:
            batch_cands = num_batch
            backlog.pop(0)
            for bc in batch_cands:
                tried.add(bc["url"])

            async def _fetch_one_page(idx_offset: int, cand: dict):
                if page_delay > 0 and idx_offset > 0:
                    await asyncio.sleep(min(page_delay, 0.35) * idx_offset)
                try:
                    r_p = await engine.fetch(cand["url"])
                except SearchioError as exc:
                    return cand, None, exc
                h_p = r_p.body or ""
                f_p = r_p.final_url or cand["url"]
                if len(h_p) >= 32768:
                    d_p, g_p = await asyncio.to_thread(
                        lambda: ((dd := embedded.blobs(h_p)), page_rows(h_p, f_p, data=dd))
                    )
                else:
                    d_p = embedded.blobs(h_p)
                    g_p = page_rows(h_p, f_p, data=d_p)
                return cand, (r_p, h_p, f_p, d_p, g_p), None

            fetched_batch = await asyncio.gather(
                *(_fetch_one_page(i, bc) for i, bc in enumerate(batch_cands))
            )
            stop_now = False
            last_html, last_final, last_data, last_got, last_res = html, final, data, got, res
            for cand, payload, exc in fetched_batch:
                n_b = len(pages) + 1
                if exc is not None or payload is None:
                    pages.append({"page": n_b, "url": cand["url"], "rows": 0, "new": 0,
                                  "error": _fail(exc) if exc else "fetch failed"})
                    stopped = f"page {n_b} failed"
                    stop_now = True
                    break
                r_p, h_p, f_p, d_p, g_p = payload
                new_b = []
                for rr in g_p:
                    kk = _key(rr)
                    if kk not in seen:
                        seen.add(kk)
                        rr["page"] = n_b
                        new_b.append(rr)
                entry_b = {"page": n_b, "url": cand["url"], "rows": len(g_p),
                           "new": len(new_b), "via": r_p.via, "found_by": cand["how"]}
                if filters.get("applied"):
                    st_b = embedded.page_state(data=d_p)
                    ag_b = verify_filters(
                        {k: v for k, v in expect.items() if k in filters["applied"]},
                        state=st_b, chips=embedded.selected_chips(h_p, data=d_p),
                    )
                    lost_b = ag_b["not_applied"] if st_b else []
                    if lost_b:
                        entry_b.update(new=0, filters_lost=lost_b)
                        pages.append(entry_b)
                        stopped = f"page {n_b} no longer applied: {', '.join(lost_b)} (its rows were dropped)"
                        for rr in new_b:
                            seen.discard(_key(rr))
                        stop_now = True
                        break
                if not new_b:
                    pages.append(entry_b)
                    stopped = "the next page added no new rows"
                    stop_now = True
                    break
                pages.append(entry_b)
                rows += new_b
                last_html, last_final, last_data, last_got, last_res = h_p, f_p, d_p, g_p, r_p
                if len(rows) >= max_rows:
                    stopped = f"row limit ({max_rows})"
                    stop_now = True
                    break
                if len(pages) >= max_pages:
                    stopped = f"page limit ({max_pages})"
                    stop_now = True
                    break
                if total is not None and len(rows) >= total:
                    stopped = "every reported result is in hand"
                    stop_now = True
                    break
            if stop_now:
                break
            backlog = [c for c in next_pages(last_html, last_final, data=last_data, rows_on_page=len(last_got),
                                             more_expected=bool(total and total > len(rows)))
                       if c["url"] not in tried
                       and urlsplit(c["url"]).scheme in ("http", "https")
                       and _domain_of(c["url"]) == _domain_of(last_final)]
            if not backlog:
                stopped = "no next page found"
                break
            nxt = backlog.pop(0)
            cur, how = nxt["url"], nxt["how"]
            if page_delay > 0 and not getattr(last_res, "from_cache", False):
                await asyncio.sleep(page_delay)
            continue

        nxt = backlog.pop(0)
        cur, how = nxt["url"], nxt["how"]
        if page_delay > 0 and not getattr(res, "from_cache", False):
            await asyncio.sleep(page_delay)
    rows = rows[:max_rows]

    if filters and len(pages) > 1:
        # The bounds held on page one; say what every row in hand says.
        for c in filters["checks"]:
            said = _rows_check(c["filter"], c.get("want"), rows)
            if said:
                c["rows"] = said

    def bound(field: str) -> float | None:
        v = next((c.get("want") for c in filters.get("checks", []) if c["filter"] == field), q.get(field))
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    rows = rank_rows(rows, sort, max_price=bound("max_price"), min_price=bound("min_price"))

    # ── detail check: the top rows' own pages, a few at a time ──────────────
    counts = {"checked": 0, "ok": 0, "failed": 0, "confirmed_price": 0, "differs": 0}
    targets = [r for r in rows if r.get("url") and not r.get("flags")][:detail]
    if targets:
        gate = asyncio.Semaphore(detail_conc)
        pace = asyncio.Lock()
        last = [0.0]
        dated = bool(q.get("checkin") or re.search(r"check_?in=\d{4}", url))
        guests = int(q.get("guests") or 0)

        async def one(row: dict) -> None:
            # Pace OUTSIDE the concurrency gate so sleeping workers don't occupy
            # active fetch slots.
            async with pace:
                wait = last[0] + detail_delay - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                last[0] = time.monotonic()
            async with gate:
                d: dict[str, Any] = {"status": "ok"}
                loop = asyncio.get_running_loop()
                browser = {"rendered": True, "force_tier": 2}
                try:
                    res = await engine.fetch(row["url"], **(browser if mode == "always" else {}))
                except Exception as exc:  # noqa: BLE001 -- one page failing is that row's answer
                    d["status"] = "blocked" if isinstance(exc, Blocked) else "failed"
                    d["error"] = _fail(exc)
                    row["detail"] = d
                    return
                d["via"] = res.via
                body = res.body or ""
                facts = await loop.run_in_executor(None, detail_facts, body, res.final_url or row["url"])
                got = compare_detail(row, facts, dated=dated, guests=guests)
                if mode == "auto" and getattr(res, "tier", 0) < 2 and not getattr(res, "rendered", False) \
                        and ("price" in got["unread"] or "availability" in got["unread"]):
                    # The page builds its price panel in the browser: one
                    # browser read, and what it adds is kept.
                    try:
                        res2 = await engine.fetch(row["url"], **browser)
                    except Exception as exc:  # noqa: BLE001 -- the plain read stands
                        d["render"] = f"failed: {_fail(exc)}"
                    else:
                        body = res2.body or body
                        facts2 = await loop.run_in_executor(None, detail_facts, body, res2.final_url or row["url"])
                        facts = {**facts, **facts2}
                        got = compare_detail(row, facts, dated=dated, guests=guests)
                        d["via"], d["render"] = res2.via, "browser"
                        if "price" in got["unread"] and "availability" in got["unread"]:
                            # Read before its price panel loaded: the second
                            # look finds the page's parts already in the
                            # browser's cache and lands after it.
                            try:
                                res3 = await engine.fetch(row["url"], use_cache=False, **browser)
                            except Exception:  # noqa: BLE001 -- the first browser read stands
                                pass
                            else:
                                body = res3.body or body
                                facts3 = await loop.run_in_executor(
                                    None, detail_facts, body, res3.final_url or row["url"])
                                facts = {**facts, **facts3}
                                got = compare_detail(row, facts, dated=dated, guests=guests)
                                d["render"] = "browser, read twice"
                d.update(got)
                if not d["confirmed"] and not d["differs"]:
                    d["status"] = "unreadable"
                    d["error"] = f"{len(body):,} bytes, none of the facts in them"
                row["detail"] = d

        await asyncio.gather(*(one(r) for r in targets))
        for r in targets:
            d = r["detail"]
            counts["checked"] += 1
            counts["ok" if d["status"] == "ok" else "failed"] += 1
            counts["confirmed_price"] += 1 if "price" in d.get("confirmed", {}) else 0
            counts["differs"] += 1 if d.get("differs") else 0
    for r in rows:
        r["confidence"] = _confidence(r)

    if total and total > len(rows):
        notes.append(f"{len(rows)} of {total:,} reported results read; raise max_pages / max_rows for more")
    if filters.get("not_applied"):
        notes.append("filters the site did not apply: " + ", ".join(filters["not_applied"]))
    if not rows:
        notes.append("no listing rows were found in the page; a site that renders its results in the "
                     "browser needs the browser tier (read the URL with rendering), or the form tools")
    return {
        "ok": bool(rows), "site": name or (urlsplit(url).hostname or ""), "url": url,
        "total_reported": total, "pages": pages, "rows": rows, "filters": filters,
        "detail": counts, "sort": sort, "stopped": stopped, "notes": notes,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
    }


# ── compact output ──────────────────────────────────────────────────────────

def _detail_line(d: dict) -> str:
    if d.get("status") != "ok":
        return f"detail {d.get('status')}: {d.get('error', '')}".rstrip(": ")
    parts = []
    for k, v in d.get("confirmed", {}).items():
        parts.append(f"{k} {embedded.money(v) if k == 'price' else ('; '.join(v) if isinstance(v, list) else v)}")
    out = "confirmed: " + (", ".join(parts) or "nothing")
    if d.get("differs"):
        out += " | differs: " + json.dumps(d["differs"], default=str)
    if d.get("unread"):
        out += " | not shown: " + ", ".join(d["unread"])
    return out


def compact(result: dict) -> dict:
    """The result for a model to read: rows as one line each (``rank. title
    | price | rating | facts | url``), a detail line under each opened row,
    and only the filter checks that matter."""
    if not result.get("rows") and "pages" not in result:
        return result
    lines = []
    for r in result["rows"]:
        line = f"{r['rank']}. {embedded.row_text(r)}"
        if r.get("flags"):
            line += f" [{'; '.join(r['flags'])}]"
        lines.append(line)
        if r.get("detail"):
            lines.append(f"   {_detail_line(r['detail'])}")
            lines.append(f"   confidence: {r['confidence']}")
    f = result.get("filters") or {}
    checks = []
    for c in f.get("checks", []):
        text = f"{c['filter']}={c.get('want')}: {c['status']}" if "want" in c else f"{c['filter']}: {c['status']}"
        if c["status"] == "differs":
            text += f" (page has {c.get('got')})"
        text += f" [{c.get('evidence', '')}]"
        if c.get("rows"):
            text += f" rows: {c['rows']}"
        checks.append(text)
    return {
        "ok": result["ok"], "site": result["site"], "url": result["url"],
        "total_reported": result["total_reported"], "rows_read": len(result["rows"]),
        "pages": [f"page {p['page']}: {p['new']} new of {p['rows']} rows"
                  + (f", {p['error']}" if p.get("error") else f" (via {p.get('via', '')}; {p.get('found_by', '')})")
                  + (f" filters lost: {', '.join(p['filters_lost'])}" if p.get("filters_lost") else "")
                  for p in result["pages"]],
        "stopped": result["stopped"],
        "filters": {"state_found": f.get("state_found", False), "checks": checks,
                    "not_applied": f.get("not_applied", []), "unverified": f.get("unverified", [])},
        "detail": result["detail"], "sort": result["sort"], "rows": lines, "notes": result["notes"],
    }


def render_text(result: dict) -> str:
    """The result as plain text, for a terminal or a prompt."""
    if result.get("error") == "no_builder":
        return (f"no builder for {result.get('site') or 'this site'}\n{result['hint']}\n"
                "builders: " + ", ".join(f"{k} ({v})" for k, v in result["builders"].items()))
    c = compact(result)
    out = [f"{c['site']}: {c['rows_read']} rows"
           + (f" of {c['total_reported']:,} reported" if c["total_reported"] else "")
           + f", sorted by {c['sort']}", c["url"], ""]
    out += ["Pages:"] + [f"  {p}" for p in c["pages"]] + [f"  stopped: {c['stopped']}", ""]
    if c["filters"]["checks"]:
        out += ["Filters:"] + [f"  {x}" for x in c["filters"]["checks"]] + [""]
    elif not c["filters"]["state_found"]:
        out += ["Filters: none requested", ""]
    d = c["detail"]
    if d["checked"]:
        out += [f"Detail check: {d['checked']} opened, {d['ok']} read, {d['confirmed_price']} price confirmed, "
                f"{d['differs']} differ, {d['failed']} failed", ""]
    out += ["Rows:"] + c["rows"]
    if c["notes"]:
        out += ["", "Notes:"] + [f"  {n}" for n in c["notes"]]
    return "\n".join(out)
