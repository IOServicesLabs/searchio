"""Deep search: builders, filter verification, paging, detail check, ranking.

Offline: a fake engine serves small synthetic pages (tests/_deep_fixtures.py).
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from searchio import deepsearch as ds
from searchio import paging
from searchio.errors import Blocked, ConfigError, TransientError

from ._deep_fixtures import detail_page, home, homes_page, stay, stays_page

QUERY = {"place": "Chattanooga, TN", "checkin": "2026-12-12", "checkout": "2026-12-19",
         "guests": 4, "max_price": 2000}


class FakeEngine:
    """``fetch`` answers from ``pages``: url -> html, an exception, or a
    callable(url, kw). Records every call."""

    def __init__(self, pages: dict, **settings):
        self.pages = pages
        self.calls: list[tuple[str, dict]] = []
        self.s = SimpleNamespace(deep_search_page_delay_s=0, deep_search_detail_delay_s=0, max_tier=2,
                                 **settings)

    async def fetch(self, url, **kw):
        self.calls.append((url, kw))
        hit = self.pages.get(url)
        if hit is None:
            hit = next((v for k, v in self.pages.items() if k.endswith("*") and url.startswith(k[:-1])), None)
        if callable(hit):
            hit = hit(url, kw)
        if isinstance(hit, Exception):
            raise hit
        if hit is None:
            raise TransientError(f"no page for {url}")
        browser = kw.get("force_tier") == 2
        return SimpleNamespace(body=hit, final_url=url, via="browser" if browser else "http",
                               tier=2 if browser else 0, rendered=browser)


def stays(lo: int, hi: int, base: int = 600) -> list[dict]:
    return [stay(i, f"Stay number {i} near the river", base + 10 * i, f"4.{50 + i % 40} ({i * 3})")
            for i in range(lo, hi)]


# ── builders ────────────────────────────────────────────────────────────────

class TestBuilders:
    def test_airbnb_url_and_expectations(self):
        b = ds.build_search_url("airbnb", {**QUERY, "bedrooms": 2})
        assert b["ok"] and b["site"] == "airbnb"
        u = urlsplit(b["url"])
        assert u.netloc == "www.airbnb.com" and u.path == "/s/Chattanooga--TN/homes"
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        assert q == {"checkin": "2026-12-12", "checkout": "2026-12-19", "adults": "4", "price_max": "2000",
                     "min_bedrooms": "2", "price_filter_input_type": "2", "price_filter_num_nights": "7"}
        assert b["expect"]["max_price"] == ("price_max", 2000)
        assert b["expect"]["guests"] == ("adults", 4)
        assert b["expect"]["place"] == ("query", "Chattanooga, TN")
        assert any("7-night" in n for n in b["notes"])

    def test_airbnb_price_without_dates_is_per_night_and_says_so(self):
        b = ds.build_search_url("airbnb.com", {"place": "Lisbon", "max_price": 150})
        assert "price_filter_input_type" not in b["url"]
        assert any("per night" in n for n in b["notes"])

    def test_zillow_url_carries_a_query_state(self):
        b = ds.build_search_url("zillow", {"place": "Austin, TX", "max_price": 500000, "bedrooms": 3,
                                           "baths": 2, "guests": 2})
        u = urlsplit(b["url"])
        assert u.netloc == "www.zillow.com" and u.path == "/austin-tx/"
        state = json.loads(unquote(u.query.split("=", 1)[1]))
        assert state["usersSearchTerm"] == "Austin, TX"
        assert state["filterState"] == {"price": {"max": 500000}, "beds": {"min": 3}, "baths": {"min": 2}}
        assert b["expect"]["max_price"] == ("price.max", 500000)
        assert b["expect"]["bedrooms"] == ("beds.min", 3)
        assert b["unsupported"] == ["guests"]

    def test_zillow_without_filters_is_the_plain_place_page(self):
        assert ds.build_search_url("zillow", {"place": "Austin, TX"})["url"] == "https://www.zillow.com/austin-tx/"

    def test_aliases_fold_and_raw_params_pass_through(self):
        b = ds.build_search_url("airbnb", {"location": "Chattanooga, TN", "adults": "4", "price_max": "$2,000",
                                           "superhost": "true", "pets": None})
        assert b["query"] == {"place": "Chattanooga, TN", "guests": 4, "max_price": 2000, "superhost": "true"}
        assert "superhost=true" in b["url"] and b["expect"]["superhost"] == ("superhost", "true")

    def test_no_builder_names_the_form_tools_and_guesses_nothing(self):
        b = ds.build_search_url("vrbo", {"place": "Chattanooga, TN"})
        assert b["ok"] is False and b["error"] == "no_builder" and b["site"] == "vrbo"
        assert "url" not in b
        assert "form_inspect" in b["hint"] and "form_fill" in b["hint"]
        assert set(b["builders"]) == {"airbnb", "zillow"}

    @pytest.mark.parametrize("query, word", [
        ({"place": "X", "checkin": "12/12/2026"}, "checkin"),
        ({"place": "X", "checkin": "2026-12-19", "checkout": "2026-12-12"}, "not after"),
        ({"place": "X", "max_price": "cheap"}, "max_price"),
        ({"place": "X", "guests": -1}, "guests"),
        ({"max_price": 5}, "place"),
    ])
    def test_bad_input_is_a_config_error(self, query, word):
        with pytest.raises(ConfigError, match=word):
            ds.build_search_url("airbnb", query)

    def test_site_of(self):
        assert ds.site_of("Airbnb") == "airbnb"
        assert ds.site_of("www.zillow.com") == "zillow"
        assert ds.site_of("", "https://www.airbnb.com/s/x/homes") == "airbnb"
        assert ds.site_of("https://www.zillow.com/austin-tx/") == "zillow"
        assert ds.site_of("notairbnb.com") == "" and ds.site_of("vrbo") == ""


# ── filter verification ─────────────────────────────────────────────────────

class TestVerifyFilters:
    STATE = {"query": "Chattanooga, TN", "checkin": "2026-12-12", "adults": 4, "price_max": 2000}

    def check(self, expect, **kw):
        res = ds.verify_filters(expect, **kw)
        return res, {c["filter"]: c for c in res["checks"]}

    def test_applied_differs_and_missing(self):
        res, by = self.check(
            {"max_price": ("price_max", 2000), "guests": ("adults", 6), "bedrooms": ("min_bedrooms", 2),
             "place": ("query", "chattanooga tn")},
            state=self.STATE)
        assert by["max_price"]["status"] == "applied" and by["max_price"]["evidence"] == "page state price_max"
        assert by["guests"]["status"] == "differs" and by["guests"]["got"] == 4
        assert by["bedrooms"]["status"] == "not_applied"
        assert by["place"]["status"] == "applied"
        assert res["applied"] == ["max_price", "place"]
        assert res["not_applied"] == ["guests", "bedrooms"] and res["unverified"] == []

    def test_no_state_on_the_page_is_unverified_not_assumed(self):
        res, by = self.check({"max_price": ("price_max", 2000)}, state={})
        assert res["state_found"] is False
        assert by["max_price"]["status"] == "unverified" and res["unverified"] == ["max_price"]

    def test_rows_say_what_they_say(self):
        rows = [{"price": 900.0, "facts": ["2 bedrooms"]}, {"price": 2400.0, "facts": ["1 bedrooms"]},
                {"facts": []}]
        _res, by = self.check({"max_price": ("price_max", 2000), "bedrooms": ("min_bedrooms", 2)},
                              state={"price_max": 2000, "min_bedrooms": 2}, rows=rows)
        assert by["max_price"]["rows"] == "1 of 2 priced rows are within it"
        assert by["bedrooms"]["rows"] == "1 of 2 rows that state bedrooms meet it"

    def test_unverified_but_every_row_agrees(self):
        _res, by = self.check({"max_price": ("price_max", 2000)}, state={}, rows=[{"price": 5.0}, {"price": 7.0}])
        assert by["max_price"]["status"] == "unverified"
        assert "every row is consistent" in by["max_price"]["evidence"]

    def test_selected_chip_is_evidence_when_the_state_lacks_the_key(self):
        _res, by = self.check({"max_price": ("price_max", 2000)}, state={"query": "x"}, chips=["Up to $2,000"])
        assert by["max_price"]["status"] == "applied" and "chip" in by["max_price"]["evidence"]

    def test_dotted_state_keys_and_aliases(self):
        state = {"filterState.price.max": 500000, "beds.min": 3, "usersSearchTerm": "Austin, TX"}
        res, by = self.check({"max_price": ("price.max", 500000), "bedrooms": ("bedrooms", 3),
                              "place": ("place", "Austin, TX")}, state=state)
        assert res["applied"] == ["max_price", "bedrooms", "place"]
        assert by["bedrooms"]["evidence"] == "page state beds.min"

    def test_redirect_that_dropped_the_parameter_is_named(self):
        _res, by = self.check({"price_max": ("price_max", "2000")}, state={"query": "x"},
                              asked_url="https://s.example/s?price_max=2000", final_url="https://s.example/s")
        assert by["price_max"]["status"] == "not_applied"
        assert "redirected to a URL without it" in by["price_max"]["evidence"]

    def test_unsupported_fields_are_reported_as_not_applied(self):
        res, by = self.check({}, state={"a": 1}, unsupported=["guests"])
        assert res["not_applied"] == ["guests"] and "no such filter" in by["guests"]["evidence"]

    def test_requested_from_url(self):
        got = ds.requested_from_url(
            "https://s.example/s?checkin=2026-12-12&adults=4&cursor=abc&utm_source=x&room_types[]=Entire&empty=")
        assert got == {"checkin": ("checkin", "2026-12-12"), "adults": ("adults", "4"),
                       "room_types": ("room_types", "Entire")}

    def test_requested_from_a_json_query_state(self):
        url = ds.build_search_url("zillow", {"place": "Austin, TX", "max_price": 500000, "bedrooms": 3})["url"]
        assert ds.requested_from_url(url) == {"price.max": ("price.max", 500000), "beds.min": ("beds.min", 3)}


# ── next page ───────────────────────────────────────────────────────────────

class TestNextPages:
    def test_cursor_list_in_page_data(self):
        html = stays_page(stays(1, 4), cursors=["c0", "c1", "c2"])
        got = paging.next_pages(html, "https://s.example/s?adults=4")
        assert got[0] == {"url": "https://s.example/s?adults=4&cursor=c1", "how": "cursor 2 of 3 in page data"}
        again = paging.next_pages(html, "https://s.example/s?adults=4&cursor=c1")
        assert again[0]["url"].endswith("cursor=c2")
        assert paging.next_pages(html, "https://s.example/s?adults=4&cursor=c2") == []

    def test_single_next_cursor(self):
        html = '<script type="application/json">{"pageInfo": {"endCursor": "zz9", "hasNextPage": true}}</script>'
        assert paging.next_pages(html, "https://s.example/s?q=x")[0] == {
            "url": "https://s.example/s?q=x&cursor=zz9", "how": "next cursor in page data"}

    def test_rel_next_then_next_link_then_page_parameter(self):
        html = ('<link rel="next" href="/s?q=x&amp;page=3"><a class="pg" aria-label="Next page" href="/s?q=x&page=3">'
                '<svg></svg></a>')
        got = paging.next_pages(html, "https://s.example/s?q=x&page=2")
        assert got == [{"url": "https://s.example/s?q=x&page=3", "how": "rel=next"}]
        got = paging.next_pages('<a href="/s?q=x&p=3">Next</a>', "https://s.example/s?q=x&p=2")
        assert got == [{"url": "https://s.example/s?q=x&p=3", "how": "next link"}]
        got = paging.next_pages("", "https://s.example/s?q=x&page=2")
        assert got == [{"url": "https://s.example/s?q=x&page=3", "how": "page parameter"}]

    def test_offset_parameter_steps_by_the_rows_on_the_page(self):
        got = paging.next_pages("", "https://s.example/s?q=x&offset=40", rows_on_page=20)
        assert got == [{"url": "https://s.example/s?q=x&offset=60", "how": "offset parameter"}]

    def test_next_url_in_data_and_page_number_in_path(self):
        html = '<script type="application/json">{"pagination": {"nextUrl": "/austin-tx/2_p/"}}</script>'
        assert paging.next_pages(html, "https://h.example/austin-tx/")[0] == {
            "url": "https://h.example/austin-tx/2_p/", "how": "next URL in page data"}
        assert paging.next_pages("", "https://h.example/austin-tx/2_p/")[0]["url"] == "https://h.example/austin-tx/3_p/"
        assert paging.next_pages("", "https://b.example/blog/page/4")[0]["url"] == "https://b.example/blog/page/5"

    def test_a_path_only_next_link_keeps_the_search_query(self):
        url = ds.build_search_url("zillow", {"place": "Austin, TX", "max_price": 500000})["url"]
        got = paging.next_pages('<link rel="next" href="https://www.zillow.com/austin-tx/2_p/">', url)
        assert got[0]["how"] == "rel=next, query carried over"
        u = urlsplit(got[0]["url"])
        assert u.path == "/austin-tx/2_p/"
        state = json.loads(parse_qs(u.query)["searchQueryState"][0])
        assert state["filterState"] == {"price": {"max": 500000}} and state["pagination"] == {"currentPage": 2}

    def test_guess_only_when_more_is_expected(self):
        assert paging.next_pages("", "https://s.example/s?q=x") == []
        assert paging.next_pages("", "https://s.example/s?q=x", more_expected=True) == [
            {"url": "https://s.example/s?q=x&page=2", "how": "guessed page parameter"}]


# ── detail page ─────────────────────────────────────────────────────────────

class TestDetail:
    ROW = {"price": 1072.0, "rating": 4.91, "facts": ["2 bedrooms"], "url": "https://s.example/rooms/1"}

    def test_facts_from_json_ld_and_data(self):
        f = ds.detail_facts(detail_page(), "https://s.example/rooms/1")
        assert f["title"] == "Cozy Cottage" and f["rating"] == 4.91 and f["reviews"] == 517
        assert (f["guests"], f["bedrooms"], f["beds"], f["baths"]) == (4, 2, 2, 2.5)
        assert "total" not in f and "availability" not in f

    def test_plain_read_confirms_rating_and_capacity_only(self):
        got = ds.compare_detail(self.ROW, ds.detail_facts(detail_page()), dated=True, guests=4)
        assert got["confirmed"] == {"rating": 4.91, "capacity": "4 guests, 2 bedrooms, 2 beds, 2.5 baths"}
        assert got["differs"] == {} and got["unread"] == ["price", "taxes_fees", "availability"]

    def test_rendered_panel_confirms_price_and_availability(self):
        html = detail_page(panel="<span>$1,072</span><span>for 7 nights</span><button>Reserve</button>")
        got = ds.compare_detail(self.ROW, ds.detail_facts(html), dated=True, guests=4)
        assert got["confirmed"]["price"] == 1072.0
        assert got["confirmed"]["availability"] == "priced for the dates"
        assert got["unread"] == ["taxes_fees"]

    def test_total_with_fees_that_differs_from_the_search_row(self):
        panel = ("<div>7 nights x $153.14 $1,072.00</div><div>Cleaning fee $85.00</div>"
                 "<div>Taxes $140.33</div><div>Total incl. taxes $1,297.33</div>")
        f = ds.detail_facts(detail_page(panel=panel))
        assert f["total"] == 1297.33 and f["total_label"].lower().startswith("total")
        got = ds.compare_detail({**self.ROW, "price": 1100.0}, f, dated=True)
        assert got["differs"]["price"]["search"] == 1100.0 and got["differs"]["price"]["detail"] == 1297.33
        assert any("Cleaning fee" in line for line in got["confirmed"]["taxes_fees"])
        # The search price is on the page too: confirmed, and the fee-inclusive total is reported beside it.
        got = ds.compare_detail(self.ROW, f, dated=True)
        assert got["confirmed"]["price"] == 1072.0 and "$1,297.33" in got["confirmed"]["total"]

    def test_unavailable_notice_is_a_difference(self):
        got = ds.compare_detail(self.ROW, ds.detail_facts(detail_page(panel="Those dates are not available")),
                                dated=True)
        assert got["differs"]["availability"] == "its page says: Those dates are not available"

    def test_capacity_below_the_party_and_other_differences(self):
        f = ds.detail_facts(detail_page(rating=4.5, capacity="3 guests · 1 bedroom · 1 bed · 1 bath"))
        got = ds.compare_detail(self.ROW, f, guests=4)
        assert got["differs"]["rating"] == {"search": 4.91, "detail": 4.5}
        assert got["differs"]["bedrooms"] == {"search": 2.0, "detail": 1}
        assert got["differs"]["guests"] == {"wanted": 4, "detail": 3}

    def test_status_field_in_data(self):
        html = ('<html><title>1 A St</title><body><script type="application/json">'
                '{"property": {"homeStatus": "PENDING", "price": 300000}}</script></body></html>')
        f = ds.detail_facts(html)
        assert f["availability"] == "unavailable" and f["availability_note"] == "PENDING"
        sale = ds.detail_facts(html.replace("PENDING", "FOR_SALE"))
        assert ds.compare_detail({"facts": []}, sale)["confirmed"]["availability"] == "available (FOR_SALE)"

    def test_empty_page(self):
        assert ds.detail_facts("") == {}
        got = ds.compare_detail(self.ROW, {})
        assert got["confirmed"] == {} and "price" in got["unread"]


# ── ranking ─────────────────────────────────────────────────────────────────

class TestRank:
    ROWS = [{"title": "a", "price": 900.0, "rating": 4.2, "reviews": 10},
            {"title": "b", "price": 700.0, "rating": 4.9, "reviews": 5},
            {"title": "c", "rating": 4.9, "reviews": 50},
            {"title": "d", "price": 2500.0, "rating": 5.0, "reviews": 1}]

    def order(self, sort, **kw):
        return [r["title"] for r in ds.rank_rows([dict(r) for r in self.ROWS], sort, **kw)]

    def test_orders(self):
        assert self.order("price") == ["b", "a", "d", "c"]
        assert self.order("rating") == ["d", "c", "b", "a"]
        assert self.order("relevance") == ["a", "b", "c", "d"]

    def test_row_past_a_bound_is_flagged_and_last(self):
        rows = ds.rank_rows([dict(r) for r in self.ROWS], "rating", max_price=2000)
        assert [r["title"] for r in rows] == ["c", "b", "a", "d"]
        assert rows[-1]["flags"] == ["over max_price 2000"] and [r["rank"] for r in rows] == [1, 2, 3, 4]

    def test_rows_from_the_listing_reader_lines(self):
        text = ("intro\n\n## Listings\n\nThe page's own data reports 12 results in all.\n\n"
                "- 2023 Ford Mustang GT | $41,500 | 12,000 mi | VIN 1FA6P8CF5P5300001 | https://cars.example/v/1\n"
                "- Used Kayak | $300 | https://shop.example/k/2\n- no link here | $5\n")
        rows = ds.rows_from_lines(text)
        assert [(r["title"], r["price"], r["url"]) for r in rows] == [
            ("2023 Ford Mustang GT", 41500.0, "https://cars.example/v/1"),
            ("Used Kayak", 300.0, "https://shop.example/k/2")]
        assert rows[0]["id"] == "1FA6P8CF5P5300001" and "12,000 mi" in rows[0]["facts"]


# ── the operation ───────────────────────────────────────────────────────────

class TestDeepSearch:
    def urls(self):
        first = ds.build_search_url("airbnb", QUERY)["url"]
        return first, first + "&cursor=c1", first + "&cursor=c2"

    async def test_pages_dedupes_verifies_and_ranks(self):
        p1, p2, _p3 = self.urls()
        eng = FakeEngine({
            p1: stays_page(stays(1, 19), cursors=["c0", "c1", "c2"], chips=["Up to $2,000"]),
            p2: stays_page(stays(17, 35), cursors=["c0", "c1", "c2"]),
        })
        res = await ds.deep_search(eng, site="airbnb", query=QUERY, max_pages=2, detail=0)
        assert res["ok"] and res["site"] == "airbnb" and res["url"] == p1
        assert res["total_reported"] == 533
        assert [(p["page"], p["rows"], p["new"]) for p in res["pages"]] == [(1, 18, 18), (2, 18, 16)]
        assert res["pages"][1]["found_by"] == "cursor 2 of 3 in page data"
        assert res["stopped"] == "page limit (2)"
        assert len(res["rows"]) == 34 and len({r["id"] for r in res["rows"]}) == 34
        prices = [r["price"] for r in res["rows"]]
        assert prices == sorted(prices) and [r["rank"] for r in res["rows"]][:3] == [1, 2, 3]
        f = res["filters"]
        assert f["applied"] == ["place", "checkin", "checkout", "guests", "max_price"]
        assert f["not_applied"] == [] and f["chips"] == ["Up to $2,000"]
        assert {c["filter"]: c.get("rows") for c in f["checks"]}["max_price"] == "34 of 34 priced rows are within it"
        assert all(r["confidence"] == "search row only (detail page not opened)" for r in res["rows"])
        assert any("34 of 533 reported" in n for n in res["notes"])
        assert [u for u, _kw in eng.calls] == [p1, p2]

    async def test_a_filter_the_site_dropped_is_reported(self):
        p1 = ds.build_search_url("airbnb", {**QUERY, "bedrooms": 3})["url"]
        eng = FakeEngine({p1 + "*": stays_page(stays(1, 5))})  # the state has no min_bedrooms
        res = await ds.deep_search(eng, site="airbnb", query={**QUERY, "bedrooms": 3}, detail=0)
        assert res["filters"]["not_applied"] == ["bedrooms"]
        assert "filters the site did not apply: bedrooms" in res["notes"]
        # 533 results reported and no next link: one guessed page, which
        # repeats the first and ends the paging.
        assert res["pages"][1]["found_by"] == "guessed page parameter" and res["pages"][1]["new"] == 0
        assert res["stopped"] == "the next page added no new rows" and len(res["rows"]) == 4

    async def test_no_guess_when_every_reported_result_is_in_hand(self):
        url = "https://s.example/s?q=x"
        eng = FakeEngine({url: stays_page(stays(1, 5), total=4)})
        res = await ds.deep_search(eng, url, detail=0)
        assert res["stopped"] == "every reported result is in hand" and len(eng.calls) == 1

    async def test_row_limit_stops_the_paging(self):
        p1, p2, p3 = self.urls()
        eng = FakeEngine({p1: stays_page(stays(1, 19), cursors=["c0", "c1", "c2"]),
                          p2: stays_page(stays(19, 37), cursors=["c0", "c1", "c2"]),
                          p3: stays_page(stays(37, 55))})
        res = await ds.deep_search(eng, site="airbnb", query=QUERY, max_pages=5, max_rows=30, detail=0)
        assert len(res["rows"]) == 30 and res["stopped"] == "row limit (30)"
        assert len(eng.calls) == 2

    async def test_a_next_page_that_repeats_ends_the_paging(self):
        p1, p2, _ = self.urls()
        page = stays_page(stays(1, 6), cursors=["c0", "c1"])
        eng = FakeEngine({p1: page, p2: page})
        res = await ds.deep_search(eng, site="airbnb", query=QUERY, max_pages=4, detail=0)
        assert len(res["rows"]) == 5 and res["stopped"] == "the next page added no new rows"
        assert [(p["rows"], p["new"]) for p in res["pages"]] == [(5, 5), (5, 0)]

    async def test_a_later_page_that_fails_keeps_what_was_read(self):
        p1, p2, _ = self.urls()
        eng = FakeEngine({p1: stays_page(stays(1, 6), cursors=["c0", "c1"]),
                          p2: Blocked("http_403", vendor="datadome")})
        res = await ds.deep_search(eng, site="airbnb", query=QUERY, detail=0)
        assert res["ok"] and len(res["rows"]) == 5 and res["stopped"] == "page 2 failed"
        assert "datadome" in res["pages"][1]["error"]

    async def test_first_page_failure_raises(self):
        eng = FakeEngine({})
        with pytest.raises(TransientError):
            await ds.deep_search(eng, "https://s.example/s?q=x")

    async def test_next_page_that_lost_the_filters_is_dropped(self):
        url = ds.build_search_url("zillow", {"place": "Austin, TX", "max_price": 500000})["url"]
        fs = {"price": {"max": 500000}}
        first = homes_page([home(i, f"{i} Oak St, Austin, TX", 300000 + i) for i in range(1, 6)],
                           filter_state=fs, next_link="https://www.zillow.com/austin-tx/2_p/")
        unfiltered = homes_page([home(i, f"{i} Elm St, Austin, TX", 900000 + i) for i in range(10, 15)],
                                total=4924)
        eng = FakeEngine({url: first, "https://www.zillow.com/austin-tx/2_p/*": unfiltered})
        res = await ds.deep_search(eng, site="zillow", query={"place": "Austin, TX", "max_price": 500000},
                                   detail=0)
        assert res["filters"]["applied"] == ["place", "max_price"]
        assert len(res["rows"]) == 5 and all(r["price"] < 500000 for r in res["rows"])
        assert res["stopped"].startswith("page 2 no longer applied: max_price")
        assert res["pages"][1]["filters_lost"] == ["max_price"]
        # The path-only next link went out with the search's query on it.
        assert "searchQueryState" in eng.calls[1][0]

    async def test_url_mode_verifies_the_urls_own_parameters(self):
        url = "https://www.airbnb.com/s/Chattanooga--TN/homes?adults=4&price_max=1500&min_beds=3"
        eng = FakeEngine({url: stays_page(stays(1, 4))})
        res = await ds.deep_search(eng, url, detail=0)
        by = {c["filter"]: c["status"] for c in res["filters"]["checks"]}
        assert by == {"adults": "applied", "price_max": "differs", "min_beds": "not_applied"}
        assert res["site"] == "airbnb"

    async def test_no_rows_is_not_ok_and_says_what_to_try(self):
        eng = FakeEngine({"https://s.example/s?q=x": "<html><body><p>Loading...</p></body></html>"})
        res = await ds.deep_search(eng, "https://s.example/s?q=x")
        assert res["ok"] is False and res["rows"] == [] and res["stopped"] == "no listing rows on the page"
        assert any("browser tier" in n for n in res["notes"])

    async def test_no_builder_and_missing_input(self):
        eng = FakeEngine({})
        res = await ds.deep_search(eng, site="vrbo", query={"place": "X"})
        assert res["error"] == "no_builder" and eng.calls == []
        with pytest.raises(ConfigError, match="url, or a site"):
            await ds.deep_search(eng)
        with pytest.raises(ConfigError, match="sort"):
            await ds.deep_search(eng, "https://s.example/", sort="cheapest")
        with pytest.raises(ConfigError, match="http"):
            await ds.deep_search(eng, "ftp://s.example/")

    async def test_listing_reader_rows_are_the_fallback(self):
        html = ('<html><body><div data-vehicle=\'{"vin": "1FA6P8CF5P5300001", "year": 2023, "make": "Ford", '
                '"model": "Mustang", "price": 41500, "url": "/v/1"}\'></div>'
                '<div data-vehicle=\'{"vin": "1FA6P8CF5P5300002", "year": 2022, "make": "Ford", '
                '"model": "Bronco", "price": 38000, "url": "/v/2"}\'></div></body></html>')
        eng = FakeEngine({"https://cars.example/s": html})
        res = await ds.deep_search(eng, "https://cars.example/s", detail=0)
        assert [r["price"] for r in res["rows"]] == [38000.0, 41500.0]
        assert res["rows"][0]["source"] == "listing reader" and res["rows"][0]["url"] == "https://cars.example/v/2"


class TestDetailCheck:
    def setup_pages(self, room):
        first = ds.build_search_url("airbnb", QUERY)["url"]
        return first, {first: stays_page(stays(1, 6)), "https://www.airbnb.com/rooms/*": room}

    async def test_browser_read_when_the_plain_page_shows_no_price(self):
        def room(url, kw):
            n = int(urlsplit(url).path.rsplit("/", 1)[1])
            panel = f"<span>${600 + 10 * n:,} for 7 nights</span>" if kw.get("force_tier") == 2 else ""
            return detail_page(rating=float(f"4.{50 + n % 40}"), panel=panel)

        _first, pages = self.setup_pages(room)
        eng = FakeEngine(pages)
        res = await ds.deep_search(eng, site="airbnb", query=QUERY, detail=2)
        assert res["detail"] == {"checked": 2, "ok": 2, "failed": 0, "confirmed_price": 2, "differs": 0}
        top = res["rows"][0]
        assert top["detail"]["render"] == "browser" and top["detail"]["via"] == "browser"
        assert top["detail"]["confirmed"]["price"] == top["price"]
        assert top["detail"]["confirmed"]["availability"] == "priced for the dates"
        assert top["confidence"].startswith("high: its page confirms price")
        assert "detail" not in res["rows"][2]
        room_calls = [(u, kw) for u, kw in eng.calls if "/rooms/" in u]
        assert [kw for _u, kw in room_calls if kw] == [{"rendered": True, "force_tier": 2}] * 2
        assert all("check_in=2026-12-12" in u and "adults=4" in u for u, _kw in room_calls)

    async def test_render_never_keeps_to_the_plain_read(self):
        _first, pages = self.setup_pages(detail_page(rating=4.51))
        eng = FakeEngine(pages)
        res = await ds.deep_search(eng, site="airbnb", query=QUERY, detail=1, render=False)
        d = res["rows"][0]["detail"]
        assert d["status"] == "ok" and "render" not in d and "price" in d["unread"]
        assert res["rows"][0]["confidence"].startswith("medium: its page confirms rating, capacity")
        assert not any(kw for _u, kw in eng.calls)

    async def test_max_tier_below_two_never_asks_for_a_browser(self):
        _first, pages = self.setup_pages(detail_page())
        eng = FakeEngine(pages)
        eng.s.max_tier = 1
        await ds.deep_search(eng, site="airbnb", query=QUERY, detail=1)
        assert not any(kw for _u, kw in eng.calls)

    async def test_second_browser_read_when_the_first_landed_early(self):
        seen = {"n": 0}

        def room(url, kw):
            if kw.get("force_tier") != 2:
                return detail_page(rating=4.51)
            seen["n"] += 1
            return detail_page(rating=4.51,
                               panel="<span>$610 for 7 nights</span>" if kw.get("use_cache") is False else "")

        _first, pages = self.setup_pages(room)
        eng = FakeEngine(pages)
        res = await ds.deep_search(eng, site="airbnb", query=QUERY, detail=1)
        d = res["rows"][0]["detail"]
        assert seen["n"] == 2 and d["render"] == "browser, read twice" and d["confirmed"]["price"] == 610.0

    async def test_blocked_and_unreadable_detail_pages_are_named_per_row(self):
        def room(url, kw):
            return Blocked("http_403", vendor="perimeterx") if url.split("?")[0].endswith("/1") else "<html></html>"

        _first, pages = self.setup_pages(room)
        res = await ds.deep_search(FakeEngine(pages), site="airbnb", query=QUERY, detail=2, render=False)
        d1, d2 = res["rows"][0]["detail"], res["rows"][1]["detail"]
        assert d1["status"] == "blocked" and "perimeterx" in d1["error"]
        assert d2["status"] == "unreadable"
        assert res["detail"]["failed"] == 2 and res["detail"]["ok"] == 0
        assert "detail page blocked" in res["rows"][0]["confidence"]

    async def test_difference_lowers_the_confidence(self):
        _first, pages = self.setup_pages(detail_page(rating=4.51, panel="Those dates are not available"))
        res = await ds.deep_search(FakeEngine(pages), site="airbnb", query=QUERY, detail=1)
        row = res["rows"][0]
        assert row["confidence"].startswith("check before relying on it: availability")
        assert res["detail"]["differs"] == 1

    async def test_rows_past_the_price_bound_are_not_opened(self):
        first = ds.build_search_url("airbnb", {**QUERY, "max_price": 620})["url"]
        eng = FakeEngine({first: stays_page(stays(1, 6)), "https://www.airbnb.com/rooms/*": detail_page()})
        res = await ds.deep_search(eng, site="airbnb", query={**QUERY, "max_price": 620}, detail=5, render=False)
        assert sum(1 for u, _kw in eng.calls if "/rooms/" in u) == 2  # 610 and 620 only
        assert res["rows"][-1]["flags"] == ["over max_price 620"]

    async def test_detail_concurrency_is_bounded(self):
        import asyncio

        live = {"now": 0, "peak": 0}
        first, pages = self.setup_pages(detail_page())
        eng = FakeEngine(pages, deep_search_detail_concurrency=2)
        plain = eng.fetch

        async def slow(url, **kw):
            if "/rooms/" not in url:
                return await plain(url, **kw)
            live["now"] += 1
            live["peak"] = max(live["peak"], live["now"])
            await asyncio.sleep(0.01)
            live["now"] -= 1
            return await plain(url, **kw)

        eng.fetch = slow
        res = await ds.deep_search(eng, site="airbnb", query=QUERY, detail=5, render=False)
        assert res["detail"]["checked"] == 5 and live["peak"] == 2


# ── output ──────────────────────────────────────────────────────────────────

class TestOutput:
    async def result(self):
        first = ds.build_search_url("airbnb", {**QUERY, "bedrooms": 3})["url"]
        eng = FakeEngine({first: stays_page(stays(1, 6)),
                          "https://www.airbnb.com/rooms/*": detail_page(rating=4.51, panel="$610 for 7 nights")})
        return await ds.deep_search(eng, site="airbnb", query={**QUERY, "bedrooms": 3}, detail=1, render=False,
                                    max_pages=1)

    async def test_compact_is_lines_not_objects(self):
        c = ds.compact(await self.result())
        assert c["rows_read"] == 5 and c["total_reported"] == 533
        assert c["rows"][0].startswith("1. Stay number 1 near the river | $610 for 7 nights | 4.51/5 (3) | ")
        assert c["rows"][0].endswith("https://www.airbnb.com/rooms/1?check_in=2026-12-12&check_out=2026-12-19&adults=4")
        assert c["rows"][1].strip().startswith("confirmed: price $610")
        assert c["rows"][2].strip().startswith("confidence: high")
        assert c["pages"] == ["page 1: 5 new of 5 rows (via http; start)"]
        assert "bedrooms=3: not_applied [the page's filter state has no such entry]" in c["filters"]["checks"][-1]
        assert c["filters"]["not_applied"] == ["bedrooms"]
        assert len(json.dumps(c)) < len(json.dumps(await self.result(), default=str))

    async def test_render_text(self):
        text = ds.render_text(await self.result())
        assert text.splitlines()[0] == "airbnb: 5 rows of 533 reported, sorted by price"
        assert "Filters:" in text and "max_price=2000: applied [page state price_max]" in text
        assert "Detail check: 1 opened, 1 read, 1 price confirmed, 0 differ, 0 failed" in text
        assert "filters the site did not apply: bedrooms" in text

    def test_render_text_for_no_builder(self):
        text = ds.render_text(ds.no_builder("vrbo"))
        assert text.startswith("no builder for vrbo") and "form_inspect" in text
        assert ds.compact(ds.no_builder("vrbo"))["error"] == "no_builder"
