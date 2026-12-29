"""Tests for self-extending open-storefront failover, structural currency/region detection, and partial-cooldown /items handling."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from searchio.config import Settings
from searchio.engine import Engine
from searchio.errors import Blocked
from searchio.models import Doc, DomainProfile, Query
from searchio.net.profiles import DomainStore
from searchio.providers.base import ProviderContext
from searchio.providers.marketplace import (
    MarketplaceItems,
    _domain_health_key,
    _host_default_currency,
    _rank_candidates,
    _url_locale_region,
)
from searchio.router import RouteResult
from searchio.server import _refuse_if_cooling


def _ctx(profiles: DomainStore | None = None, router=None, ladder=None, extra=None) -> ProviderContext:
    lad = ladder or SimpleNamespace(profiles=profiles, session_id="test")
    return ProviderContext(
        ladder=lad,
        settings=Settings(warm_pool_size=0, robots_policy="off"),
        session_id="test",
        router=router,
        extra=extra if extra is not None else {"items_deadline": time.monotonic() + 5},
    )


def test_domain_health_key_deprioritizes_blocked_and_boosts_open_brand(tmp_path):
    store = DomainStore(tmp_path / "domains.sqlite3")
    store.save(DomainProfile(domain="newegg.com", min_tier=2, successes=0, blocks=12, last_block_vendor="cloudflare"))
    store.save(DomainProfile(domain="walmart.com", min_tier=1, successes=1, blocks=2, last_block_vendor="akamai"))
    store.save(DomainProfile(domain="logitech.com", min_tier=0, successes=5, blocks=0))
    ctx = _ctx(profiles=store)
    q_words = frozenset({"logitech", "mx", "master", "3s"})

    k_logi = _domain_health_key("logitech.com", ctx, q_words)
    k_costco = _domain_health_key("costco.com", ctx, q_words)
    k_walmart = _domain_health_key("walmart.com", ctx, q_words)
    k_newegg = _domain_health_key("newegg.com", ctx, q_words)

    assert k_logi < k_costco < k_walmart < k_newegg
    assert k_newegg[1] == 2  # consistently blocked bucket
    assert k_logi[0] == 0 and k_logi[1] == 0  # open brand match


def test_rank_candidates_diversifies_hosts_and_puts_open_storefronts_first(tmp_path):
    store = DomainStore(tmp_path / "domains.sqlite3")
    store.save(DomainProfile(domain="newegg.com", min_tier=2, successes=0, blocks=6, last_block_vendor="cloudflare"))
    store.save(DomainProfile(domain="costco.com", min_tier=0, successes=4, blocks=0))
    ctx = _ctx(profiles=store)
    cands = [
        Doc(url="https://www.newegg.com/p/111111", title="Item A"),
        Doc(url="https://www.newegg.com/p/222222", title="Item B"),
        Doc(url="https://www.costco.com/p/-/item-111111", title="Item C"),
        Doc(url="https://www.costco.com/p/-/item-222222", title="Item D"),
        Doc(url="https://www.sony.com/en/product/item-333333", title="Item E"),
    ]
    ranked = _rank_candidates(cands, ctx, frozenset({"sony"}))
    hosts = [d.domain for d in ranked]
    assert hosts[0] == "sony.com"
    assert hosts[1] == "costco.com"
    assert hosts[-2:] == ["newegg.com", "newegg.com"]


def test_structural_url_locale_and_default_currency_without_hardcoded_stores():
    # Generic .com without a locale path defaults to USD for ANY store (no hardcoded list).
    assert _url_locale_region("https://www.random-us-shop.com/products/widget-123") == ""
    assert _host_default_currency("https://www.random-us-shop.com/products/widget-123", "EUR") == "USD"
    assert _host_default_currency("https://www.walmart.com/ip/Laptop/123456", "CHF") == "USD"

    # Localized .com storefronts infer currency from path locale segments automatically.
    assert _url_locale_region("https://www.brand.com/de-de/product/laptop-123") == "de"
    assert _host_default_currency("https://www.brand.com/de-de/product/laptop-123", "USD") == "EUR"
    assert _url_locale_region("https://www.brand.com/ch-de/product/laptop-123") == "ch"
    assert _host_default_currency("https://www.brand.com/ch-de/product/laptop-123", "USD") == "CHF"
    assert _url_locale_region("https://www.brand.com/en-gb/product/laptop-123") == "gb"
    assert _host_default_currency("https://www.brand.com/en-gb/product/laptop-123", "USD") == "GBP"
    assert _url_locale_region("https://www.brand.com/en-ca/product/laptop-123") == "ca"
    assert _host_default_currency("https://www.brand.com/en-ca/product/laptop-123", "USD") == "CAD"

    # ccTLDs infer their market currency automatically.
    assert _host_default_currency("https://www.shop.de/produkt/123", "USD") == "EUR"
    assert _host_default_currency("https://www.shop.co.uk/product/123", "USD") == "GBP"
    assert _host_default_currency("https://www.shop.ch/product/123", "USD") == "CHF"
    assert _host_default_currency("https://www.store.jp/item/123", "USD") == "JPY"
    # Non-.com test/custom TLDs preserve caller fallback.
    assert _host_default_currency("https://shop.example/product/123456", "EUR") == "EUR"


@pytest.mark.asyncio
async def test_intl_lookup_excludes_unlocalized_com_and_runs_cctld_supplement():
    seen_queries: list[Query] = []

    class _Router:
        async def search(self, q: Query, *, allow_expensive: bool = False):
            seen_queries.append(q)
            if not q.domains:
                # Unlocalized generic .com from any unknown store must NOT leak into DE.
                return RouteResult(
                    docs=[Doc(url="https://www.any-us-store.com/products/laptop-i5-16gb-12345", title="Laptop i5 16GB")],
                    used=["bing"],
                )
            return RouteResult(
                docs=[Doc(url="https://www.shop.de/produkt/laptop-i5-16gb-123456", title="Laptop i5 16GB")],
                used=["yahoo"],
            )

    html = (
        '<html><head><title>Laptop i5 16GB</title>'
        '<script type="application/ld+json">'
        '{"@type":"Product","name":"Laptop i5 16GB",'
        '"offers":{"@type":"Offer","price":599,"priceCurrency":"EUR","availability":"InStock"}}'
        "</script></head></html>"
    )

    class _Ladder:
        profiles = None
        session_id = "test"

        async def fetch(self, url: str, **_kw):
            return SimpleNamespace(status=200, body=html, final_url=url, content_type="text/html", tier=1, escalations=())

    mp = MarketplaceItems(detail_tier=1)
    items = await mp.find_items(
        Query(text="laptop core i5 16gb ram", intent="shopping", locale="de-DE", region="de", k=5),
        _ctx(router=_Router(), ladder=_Ladder()),
    )
    assert len(seen_queries) == 2
    assert seen_queries[0].domains == []
    assert seen_queries[1].domains == ["de"]
    assert len(items) == 1
    assert items[0].source == "shop.de"
    assert items[0].price.amount == 599.0 and items[0].price.currency == "EUR"


@pytest.mark.asyncio
async def test_unscoped_first_us_discovery_reaches_arbitrary_storefronts_without_hardcoded_list():
    seen_queries: list[Query] = []

    class _Router:
        async def search(self, q: Query, *, allow_expensive: bool = False):
            seen_queries.append(q)
            if "buy" not in q.text.lower():
                # First unscoped search returns a blocked storefront + editorial review.
                return RouteResult(
                    docs=[
                        Doc(url="https://www.newegg.com/p/123456", title="Breville Barista Express"),
                        Doc(url="https://www.reviewsite.com/picks/best-espresso-machines", title="Best Espresso"),
                    ],
                    used=["yahoo"],
                )
            # Second unscoped "buy" refinement discovers an arbitrary specialty storefront.
            return RouteResult(
                docs=[
                    Doc(
                        url="https://www.specialty-espresso.com/products/breville-barista-express-bes870",
                        title="Breville Barista Express",
                    )
                ],
                used=["yahoo"],
            )

    open_html = (
        '<html><head><title>Breville Barista Express</title>'
        '<script type="application/ld+json">'
        '{"@type":"Product","name":"Breville Barista Express",'
        '"offers":{"@type":"Offer","price":699.95,"priceCurrency":"USD","availability":"InStock"}}'
        "</script></head></html>"
    )

    class _Ladder:
        profiles = None
        session_id = "test"

        async def fetch(self, url: str, **_kw):
            if "newegg.com" in url:
                raise Blocked("http_403", "cloudflare", 403)
            return SimpleNamespace(status=200, body=open_html, final_url=url, content_type="text/html", tier=1, escalations=())

    items = await MarketplaceItems(detail_tier=1).find_items(
        Query(text="breville barista express", intent="shopping", k=5),
        _ctx(router=_Router(), ladder=_Ladder()),
    )
    assert len(seen_queries) == 2
    assert seen_queries[0].domains == []  # unscoped first, no hardcoded MARKETPLACES
    assert seen_queries[1].domains == [] and "buy" in seen_queries[1].text
    assert len(items) == 1
    assert items[0].source == "specialty-espresso.com"
    assert items[0].price.amount == 699.95 and items[0].price.currency == "USD"


def test_universal_publisher_doi_works_for_any_academic_host():
    from searchio import leanread as lr

    # Publishers outside the old 8-host _DOI_HOSTS list now work automatically.
    for url, expected in [
        ("https://dl.acm.org/doi/10.1145/3686994", "10.1145/3686994"),
        ("https://journals.aps.org/prl/doi/10.1103/PhysRevLett.123.010101", "10.1103/PhysRevLett.123.010101"),
        ("https://www.emerald.com/insight/content/doi/10.1108/jeas-04/full/html", "10.1108/jeas-04"),
        ("https://www.tandfonline.com/doi/full/10.1080/1040.2017.139?scroll=top", "10.1080/1040.2017.139"),
    ]:
        cands = lr._publisher_doi(url)
        assert cands is not None, url
        assert cands[0][0][0] == f"https://api.crossref.org/works/{expected}"


def test_dynamic_engine_warm_origins_and_empty_default_rendered_first(tmp_path):
    s = Settings(state_dir=tmp_path, cache_enabled=False, warm_pool_size=0)
    assert s.rendered_first_domains == []
    eng = Engine(s)
    try:
        origins = eng.warm_origins()
        assert "https://html.duckduckgo.com" in origins
        assert "https://www.bing.com" in origins
        assert "https://ca.search.yahoo.com" in origins
        assert "https://en.wikipedia.org" in origins
        assert "https://api.crossref.org" in origins
        # Unconfigured paid API providers are not warmed.
        assert "https://api.search.brave.com" not in origins
    finally:
        asyncio.run(eng.close())


@pytest.mark.asyncio
async def test_generic_com_bare_price_never_forged_to_eur_in_one():
    url = "https://www.arbitrary-us-retailer.com/products/laptop-i5-16gb-12345"
    state = {"product": {"@type": "Product", "name": "Laptop i5 16GB", "price": 389.99}}
    html = (
        "<html><head><title>Laptop i5 16GB</title></head><body>"
        '<script id="__NEXT_DATA__">' + json.dumps(state) + "</script></body></html>"
    )

    class _Ladder:
        profiles = None
        session_id = "test"

        async def fetch(self, u: str, **_kw):
            return SimpleNamespace(status=200, body=html, final_url=u, content_type="text/html", tier=1, escalations=())

    items = await MarketplaceItems(detail_tier=1)._one(
        Doc(url=url, title="Laptop i5 16GB"),
        _ctx(ladder=_Ladder()),
        default_currency="EUR",
    )
    assert len(items) == 1
    assert items[0].price.currency == "USD"


def test_refuse_if_cooling_ignores_single_cooling_generalist_when_siblings_healthy(tmp_path):
    eng = Engine(Settings(state_dir=tmp_path, cache_enabled=False, warm_pool_size=0))
    try:
        ddg = eng.router.registry.get("duckduckgo")
        assert ddg is not None
        ddg.health.opened_at = time.monotonic()
        ddg.health.consecutive_failures = 3
        _refuse_if_cooling(eng, "shopping")

        for p in eng.router.registry.all():
            if p.configured(eng.s) and p.supports("shopping") and p.name != "marketplace":
                p.health.opened_at = time.monotonic()
                p.health.consecutive_failures = 3
        with pytest.raises(HTTPException) as exc:
            _refuse_if_cooling(eng, "shopping")
        assert exc.value.status_code == 503
    finally:
        asyncio.run(eng.close())
