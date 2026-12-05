"""Listing rows, filter state and totals from a page's embedded data."""

from __future__ import annotations

import json

import pytest

from searchio import embedded
from searchio.config import Settings, get_settings, set_settings
from searchio.extract import doc_from_fetch, with_listings

from ._deep_fixtures import gid, home, homes_page, stay, stays_page

STAYS_URL = "https://www.airbnb.com/s/Chattanooga--TN/homes?checkin=2026-12-12&checkout=2026-12-19&adults=4"


def three_stays() -> list[dict]:
    return [stay(27760172, "*2 Master Suites* - Downtown Southside", 1072),
            stay(600847232716216833, "The Terrace 117 Highland Park Retreat", 1139, "4.98 (250)", original=1381),
            stay(17092803, "St Elmo Charming Cottage", 700, "4.81 (350)")]


class TestBlobs:
    def test_every_embedding_style_is_read(self):
        html = (
            '<script id="__NEXT_DATA__" type="application/json">{"a": 1}</script>'
            '<script data-deferred-state-0="true" type="application/json">{"b": 2}</script>'
            '<script type="application/ld+json">{"@type": "ItemList"}</script>'
            '<script>window.__INITIAL_STATE__ = {"c": 3}; window.other = 5;</script>'
            '<script>window["__APOLLO_STATE__"] = JSON.parse("{\\"d\\": 4}");</script>'
            '<script src="/app.js"></script><script>var x = function () { return 1 }</script>'
        )
        got = dict(embedded.blobs(html))
        assert got == {"__NEXT_DATA__": {"a": 1}, "data-deferred-state-0": {"b": 2},
                       "ld+json": {"@type": "ItemList"}, "window.__INITIAL_STATE__": {"c": 3},
                       "window.__APOLLO_STATE__": {"d": 4}}

    def test_broken_json_is_skipped_not_raised(self):
        html = '<script type="application/json">{"a": </script><script type="application/json">{"ok": 1}</script>'
        assert [root for _l, root in embedded.blobs(html)] == [{"ok": 1}]

    def test_no_script_no_work(self):
        assert embedded.blobs("<html><p>hi</p></html>") == []
        assert embedded.blobs("") == []


class TestRowFromRecord:
    def test_stay_record_with_display_price_and_global_id(self):
        row = embedded.row_from_record(stay(27760172, "*2 Master Suites* - Downtown Southside", 1072), STAYS_URL)
        assert row["id"] == "27760172"  # base64 of "DemandStayListing:27760172"
        assert row["title"] == "*2 Master Suites* - Downtown Southside"
        assert row["price"] == 1072.0 and row["currency"] == "USD"
        assert row["price_text"] == "$1,072 for 7 nights"
        assert row["rating"] == 4.91 and row["reviews"] == 517
        assert row["image"] == "https://img.example/p/27760172.jpeg"
        assert "Townhouse in Chattanooga" in row["facts"] and "2 bedrooms" in row["facts"]
        assert "Guest favorite" in row["facts"]
        assert "2 beds" in row["facts"]  # a bed count is not the bedroom count
        # Styling values and the explanation's pre-discount line are not facts or prices.
        assert not any("#000000" in f or "LOUD" in f for f in row["facts"])

    def test_discounted_price_is_the_price_not_the_original(self):
        row = embedded.row_from_record(stay(1, "Somewhere Nice Place", 1139, original=1381))
        assert row["price"] == 1139.0
        assert row["price_text"] == "$1,139 for 7 nights, originally $1,381"

    def test_home_record_titled_by_address(self):
        row = embedded.row_from_record(home(29461521, "1900 Woodland Ave, Austin, TX 78741", 750000, 4, 3, 2073))
        assert row["title"] == "1900 Woodland Ave, Austin, TX 78741"
        assert row["price"] == 750000.0 and row["id"] == "29461521"
        assert row["url"] == "https://homes.example/homedetails/29461521_zpid/"
        assert {"Active", "4 beds", "3 baths", "2,073 sqft"} <= set(row["facts"])
        assert "4 bedrooms" not in row["facts"]  # the same number as "4 beds"
        assert "rating" not in row

    def test_short_money_reads_as_the_exact_figure_beside_it(self):
        row = embedded.row_from_record(home(1, "10005 Mount Rainier Dr, Austin, TX", 279900, short=True))
        assert row["price"] == 279900.0
        alone = embedded.row_from_record({"id": "9", "name": "Lake house", "price": "$1.2M", "url": "/h/9"})
        assert alone["price"] == 1_200_000.0

    def test_plain_product_record(self):
        row = embedded.row_from_record(
            {"sku": "A1", "name": "Trail Shoe", "salePrice": 89.5, "currency": "EUR", "listPrice": 120,
             "rating": 4.4, "reviewCount": 31, "productUrl": "/p/a1", "thumbnailUrl": "https://c.example/a1.png",
             "trackingUrl": "https://t.example/click"}, "https://shop.example/c/shoes")
        assert row["title"] == "Trail Shoe" and row["price"] == 89.5 and row["currency"] == "EUR"
        assert row["rating"] == 4.4 and row["reviews"] == 31
        assert row["url"] == "https://shop.example/p/a1"
        assert row["image"] == "https://c.example/a1.png"

    @pytest.mark.parametrize("rec", [
        {"title": "Price", "selected": True},  # a filter chip
        {"id": "5", "picture": "https://img.example/5.jpg"},  # a photo
        {"name": "Free shipping", "price": 0},  # no id, no link
        {"key": "price_max", "value": {"integerValue": 2000}},  # a filter entry
        {"id": "7", "rating": 5, "reviewer": {"name": "Ann"}, "comments": "Great"},  # a review
        {},
    ])
    def test_things_that_are_not_listings(self, rec):
        assert embedded.row_from_record(rec) is None

    def test_estimates_and_monthly_payments_are_not_the_price(self):
        row = embedded.row_from_record({"id": "3", "name": "Bungalow on Elm", "zestimate": 410000,
                                        "monthlyPayment": 2300, "url": "/b/3", "rating": 4.0})
        assert "price" not in row


class TestListingRows:
    def test_rows_from_a_stays_page_with_links_built_from_ids(self):
        rows = embedded.listing_rows(stays_page(three_stays()), STAYS_URL)
        assert [r["id"] for r in rows] == ["27760172", "600847232716216833", "17092803"]
        # No link in the data or the markup: the id template carries the dates over.
        assert rows[0]["url"] == ("https://www.airbnb.com/rooms/27760172"
                                  "?check_in=2026-12-12&check_out=2026-12-19&adults=4")
        assert all(r["source"] == "data-deferred-state-0" for r in rows)

    def test_unknown_host_without_links_keeps_the_id_only(self):
        rows = embedded.listing_rows(stays_page(three_stays()), "https://stays.example/s/x")
        assert rows and all("url" not in r and r["id"] for r in rows)

    def test_link_taken_from_markup_when_one_anchor_names_the_id(self):
        html = stays_page(three_stays()).replace(
            "<div>Skip to content</div>", '<a href="/listing/17092803/view">cottage</a>')
        rows = embedded.listing_rows(html, "https://stays.example/s/x")
        assert {r["id"]: r.get("url") for r in rows}["17092803"] == "https://stays.example/listing/17092803/view"

    def test_map_copy_of_the_same_search_adds_its_extra_rows(self):
        stays = three_stays()
        extra = stay(555, "Only On The Map House", 900, "4.5 (10)")
        blob = {"results": {"searchResults": stays}, "mapResults": {"mapSearchResults": stays + [extra]}}
        html = '<script type="application/json">' + json.dumps(blob) + "</script>"
        rows = embedded.listing_rows(html, STAYS_URL)
        assert len(rows) == 4 and rows[-1]["id"] == "555"

    def test_unrelated_second_list_is_not_mixed_in(self):
        blob = {"results": three_stays(),
                "sponsored": [stay(900 + i, f"Sponsored Place Number {i}", 300 + i) for i in range(2)]}
        rows = embedded.listing_rows('<script type="application/json">' + json.dumps(blob) + "</script>", STAYS_URL)
        assert len(rows) == 3 and not any("Sponsored" in r["title"] for r in rows)

    def test_json_ld_item_list(self):
        ld = {"@type": "ItemList", "itemListElement": [
            {"@type": "ListItem", "position": i, "item": {
                "@type": "Product", "name": f"Kayak model {i}", "url": f"https://shop.example/k/{i}",
                "offers": {"@type": "Offer", "price": 400 + i, "priceCurrency": "USD"},
                "aggregateRating": {"ratingValue": 4.5, "reviewCount": 12}}} for i in (1, 2, 3)]}
        rows = embedded.listing_rows('<script type="application/ld+json">' + json.dumps(ld) + "</script>",
                                     "https://shop.example/kayaks")
        assert [r["price"] for r in rows] == [401.0, 402.0, 403.0]
        assert rows[0]["url"] == "https://shop.example/k/1" and rows[0]["rating"] == 4.5

    def test_page_without_a_result_list(self):
        html = '<script type="application/json">{"user": {"name": "x"}, "flags": [{"a": 1}, {"a": 2}]}</script>'
        assert embedded.listing_rows(html, "https://x.example/") == []

    def test_limit(self):
        stays = [stay(i, f"Stay number {i} by the river", 500 + i) for i in range(1, 31)]
        assert len(embedded.listing_rows(stays_page(stays), STAYS_URL, limit=10)) == 10


class TestPageState:
    def test_key_value_entries(self):
        st = embedded.page_state(stays_page(three_stays()))
        assert st == {"query": "Chattanooga, TN", "checkin": "2026-12-12", "checkout": "2026-12-19",
                      "adults": 4, "price_max": 2000}

    def test_nested_object_state(self):
        st = embedded.page_state(homes_page([home(1, "1 A St, Austin, TX", 300000)],
                                            filter_state={"price": {"max": 500000}, "beds": {"min": 3},
                                                          "sort": {"value": "globalrelevanceex"}}))
        assert st["price.max"] == 500000 and st["beds.min"] == 3
        assert st["usersSearchTerm"] == "Austin, TX" and st["sort"] == "globalrelevanceex"

    def test_page_with_no_state(self):
        assert embedded.page_state('<script type="application/json">{"items": [1, 2]}</script>') == {}

    def test_selected_chips_from_data_and_markup(self):
        html = stays_page(three_stays(), chips=["Up to \u200e$2,000"]) + (
            '<button class="filter-chip" aria-pressed="true"><span>Free cancellation</span></button>'
            '<button class="menu" aria-pressed="true">Open menu</button>')
        assert embedded.selected_chips(html) == ["Up to $2,000", "Free cancellation"]

    def test_reported_total(self):
        assert embedded.reported_total(stays_page(three_stays(), total=533)) == 533
        assert embedded.reported_total(homes_page([home(1, "1 A St", 1)], total=1665)) == 1665
        assert embedded.reported_total('<script type="application/json">{"a": 1}</script>') is None


class TestReadFallback:
    """``searchio read`` of a page whose rows the price-anchored reader
    misses still shows a Listings section, with links."""

    def test_listings_section_with_links_and_total(self):
        text = with_listings("Skip to content", stays_page(three_stays()), STAYS_URL)
        assert "## Listings" in text
        assert "The page's own data reports 533 results in all." in text
        assert ("- *2 Master Suites* - Downtown Southside | $1,072 for 7 nights | 4.91/5 (517)" in text)
        assert "https://www.airbnb.com/rooms/27760172?check_in=2026-12-12" in text
        assert text.count("\n- ") == 3

    def test_doc_from_fetch_carries_them(self):
        doc = doc_from_fetch(STAYS_URL, stays_page(three_stays()))
        assert "## Listings" in doc.text and "rooms/17092803" in doc.text

    def test_setting_turns_it_off(self):
        before = get_settings()
        try:
            set_settings(Settings(listing_embedded_rows=False))
            assert "## Listings" not in with_listings("x", stays_page(three_stays()), STAYS_URL)
        finally:
            set_settings(before)

    def test_page_the_older_reader_handles_is_left_to_it(self):
        html = homes_page([home(i, f"{i} Oak St, Austin, TX", 300000 + i) for i in (1, 2, 3)])
        text = with_listings("x", html, "https://homes.example/austin-tx/")
        assert text.count("\n- ") == 3 and "$300,001" in text

    def test_ordinary_page_is_untouched(self):
        html = ('<html><body><p>An article about prices and ratings.</p>'
                '<script type="application/json">{"theme": "dark", "nav": [{"t": "Home"}, {"t": "About"}]}</script>'
                "</body></html>")
        assert with_listings("An article.", html, "https://blog.example/a") == "An article."

    def test_row_text_names_an_id_that_has_no_link(self):
        assert embedded.row_text({"title": "T", "price": 5.0, "id": "77", "facts": []}) == "T | $5 | id 77"
        assert gid(5) != "5"
