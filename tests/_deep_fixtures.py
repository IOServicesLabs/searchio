"""Small synthetic pages for the deep-search tests.

Shaped like what real listing sites embed (a stays search whose price is a
display object and whose id is a global id; a homes search with a query
state; a detail page), a few hundred bytes each.
"""

from __future__ import annotations

import base64
import json


def gid(n: int | str) -> str:
    return base64.b64encode(f"DemandStayListing:{n}".encode()).decode()


def stay(n: int, name: str, price: int, rating: str = "4.91 (517)", *, original: int | None = None,
         beds: str = "2 bedrooms") -> dict:
    line = {"accessibilityLabel": f"${price:,} for 7 nights", "price": f"${price:,}", "qualifier": "for 7 nights"}
    if original:
        line = {"accessibilityLabel": f"${price:,} for 7 nights, originally ${original:,}",
                "discountedPrice": f"${price:,}", "originalPrice": f"${original:,}", "qualifier": "for 7 nights"}
    return {
        "__typename": "StaySearchResult",
        "avgRatingLocalized": rating,
        "structuredDisplayPrice": {
            "primaryLine": line,
            "explanationData": {"priceDetails": [{"items": [
                {"description": "7 nights x $199.00", "priceString": f"${price + 300:,}.00"}]}]},
        },
        "badges": [{"text": "Guest favorite", "textColor": "#000000", "style": "LOUD_ROUNDED_PILL"}],
        "contextualPictures": [{"id": "999", "picture": f"https://img.example/p/{n}.jpeg"}],
        "title": "Townhouse in Chattanooga",
        "subtitle": "Private balcony and garage",
        "nameLocalized": {"localizedStringWithTranslationPreference": name},
        "structuredContent": {"primaryLine": [{"body": beds, "type": "BEDINFO"},
                                              {"body": "2 beds", "type": "BEDINFO"}]},
        "demandStayListing": {"id": gid(n), "location": {"coordinate": {"latitude": 35.0, "longitude": -85.3}}},
    }


def stays_page(stays: list[dict], *, cursors: list[str] | None = None, state: dict | None = None,
               total: int = 533, chips: list[str] | None = None) -> str:
    """A stays search page: results in a ``data-deferred-state-0`` script."""
    state = {"query": "Chattanooga, TN", "checkin": "2026-12-12", "checkout": "2026-12-19",
             "adults": 4, "price_max": 2000} if state is None else state
    kinds = {str: "stringValue", int: "integerValue", bool: "boolValue"}
    filter_state = [{"key": k, "value": {"__typename": "X", kinds[type(v)]: v}} for k, v in state.items()]
    filter_state.append({"key": "children", "value": None})
    results = {
        "searchResults": stays,
        "paginationInfo": {"pageCursors": cursors or []},
        "filters": {
            "filterState": filter_state,
            "filterBar": {"items": [{"selected": True, "title": c} for c in (chips or [])]
                          + [{"selected": False, "title": "Wifi"}]},
        },
        "sectionConfiguration": {"pageTitleSections": {"sections": [
            {"sectionData": {"structuredTitle": f"{total} homes in Chattanooga"}}]}},
    }
    blob = {"niobeClientData": [["StaysSearch:x", {"data": {"presentation": {"staysSearch": {"results": results}}}}]]}
    return ("<html><head><title>Stays</title></head><body><div>Skip to content</div>"
            '<script id="data-deferred-state-0" data-deferred-state-0="true" type="application/json">'
            + json.dumps(blob) + "</script></body></html>")


def home(zpid: int, address: str, price: int, beds: int = 3, baths: int = 2, area: int = 1500,
         *, short: bool = False) -> dict:
    return {
        "zpid": str(zpid), "id": str(zpid),
        "price": f"${price // 1000}K" if short else f"${price:,}", "unformattedPrice": price,
        "address": address, "addressCity": "Austin", "beds": beds, "baths": baths, "area": area,
        "detailUrl": f"https://homes.example/homedetails/{zpid}_zpid/",
        "imgSrc": f"https://photos.example/{zpid}.jpg", "statusText": "Active",
        "hdpData": {"homeInfo": {"zpid": zpid, "price": price, "bedrooms": beds, "zestimate": price + 9000}},
    }


def homes_page(homes: list[dict], *, filter_state: dict | None = None, total: int = 1665,
               next_link: str = "", term: str = "Austin, TX") -> str:
    """A homes search page: results and query state in ``__NEXT_DATA__``."""
    blob = {"props": {"pageProps": {"searchPageState": {
        "queryState": {"usersSearchTerm": term, "filterState": filter_state or {},
                       "pagination": {"currentPage": 1}},
        "cat1": {"searchResults": {"listResults": homes}, "searchList": {"totalResultCount": total}},
        "categoryTotals": {"cat1": {"totalResultCount": total}},
    }}}}
    link = f'<link rel="next" href="{next_link}">' if next_link else ""
    return (f"<html><head><title>Homes</title>{link}</head><body>"
            '<script id="__NEXT_DATA__" type="application/json">' + json.dumps(blob) + "</script></body></html>")


def detail_page(*, title: str = "Cozy Cottage", rating: float = 4.91, reviews: int = 517,
                panel: str = "", capacity: str = "4 guests · 2 bedrooms · 2 beds · 2.5 baths") -> str:
    """An item page: JSON-LD with the rating, the capacity in its data, and
    ``panel`` as the visible booking panel (empty: not rendered yet)."""
    ld = {"@context": "https://schema.org", "@type": "Product", "name": title,
          "aggregateRating": {"@type": "AggregateRating", "ratingValue": rating, "reviewCount": reviews}}
    data = {"sections": [{"overview": {"title": capacity}}]}
    return (f"<html><head><title>{title} - Rentals</title>"
            f'<script type="application/ld+json">{json.dumps(ld)}</script></head><body>'
            f"<h1>{title}</h1><div class='book'>{panel}</div>"
            f'<script id="data-deferred-state-0" type="application/json">{json.dumps(data)}</script>'
            "</body></html>")
