"""Cross-site regression gates for generalized product retrieval behavior."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from searchio.config import Settings
from searchio.engine import Engine
from searchio.errors import NotFound
from searchio.extract import embedded_items_from_html, price_from_detail_html
from searchio.models import Doc, Query
from searchio.net.blocks import classify
from searchio.net.cache import Cache
from searchio.net.ladder import Ladder
from searchio.providers.base import ProviderContext
from searchio.providers.marketplace import MarketplaceItems
from searchio.server import _http_error


def _settings(tmp_path, **kw) -> Settings:
    return Settings(
        state_dir=tmp_path,
        warm_pool_size=0,
        robots_policy="off",
        sidecar_engine=False,
        sidecar_autostart=False,
        **kw,
    )


def _ctx(ladder, settings: Settings) -> ProviderContext:
    return ProviderContext(
        ladder=ladder,
        settings=settings,
        session_id=ladder.session_id,
        router=None,
        extra={"items_deadline": time.monotonic() + 5},
    )


def _missing_html() -> str:
    return (
        '<script>window.__errorInfo__={"type":"ERROR_CODE_NO_ITEM"}</script>'
        "<p>Sorry, the requested item could not be found.</p>"
        + "<p>store navigation recommendations " * 180
    )


class _MissingLadder(Ladder):
    async def _try_tier(self, tier, url, **_kw):
        return 200, {"content-type": "text/html"}, _missing_html(), "text/html", url


@pytest.mark.asyncio
async def test_real_ladder_soft_404_is_typed_not_found(tmp_path):
    ladder = _MissingLadder(_settings(tmp_path, max_tier=0))
    try:
        with pytest.raises(NotFound) as caught:
            await ladder.fetch("https://shop.example/product/123456", use_cache=False)
        assert caught.value.status == 404
        assert caught.value.reason == "http_404"
        assert _http_error(caught.value).status_code == 404
    finally:
        await ladder.close()


@pytest.mark.asyncio
async def test_all_missing_candidates_skip_engine_browser_fallback(tmp_path):
    settings = _settings(tmp_path, max_tier=2, items_timeout_s=2)
    ladder = _MissingLadder(settings)

    class MissingItems(MarketplaceItems):
        async def _discover(self, q, ctx):
            return [Doc(url="https://shop.example/product/123456", title="Missing Widget")]

    class Fallback:
        calls = 0

        async def find_items(self, q, ctx):
            self.calls += 1
            return []

    provider = MissingItems(domains=("shop.example",), detail_tier=0)
    fallback = Fallback()
    engine = Engine.__new__(Engine)
    engine.s = settings
    engine.ladder = ladder
    engine.router = None
    engine.registry = SimpleNamespace(
        get=lambda name: provider if name == "marketplace" else fallback
    )
    try:
        with pytest.raises(NotFound):
            await engine.find_items("missing widget")
        assert fallback.calls == 0
    finally:
        await ladder.close()


def test_error_code_translation_dictionary_does_not_poison_live_product(tmp_path):
    url = "https://shop.example/product/123456"
    body = (
        '<script type="application/ld+json">'
        '{"@type":"Product","name":"Live Widget",'
        '"offers":{"price":209,"priceCurrency":"USD","availability":"InStock"}}'
        "</script>"
        '<script>{"translations":{"ERROR_CODE_NO_ITEM":"not found",'
        '"ERROR_CODE_PRODUCT_NOT_FOUND":"missing"}}</script>'
        + "<p>Detailed healthy product description " * 80
    )
    verdict = classify(200, {"content-type": "text/html"}, body)
    assert verdict.ok

    cache = Cache(tmp_path / "cache.sqlite")
    value = {
        "url": url,
        "final_url": url,
        "status": 200,
        "body": body,
        "content_type": "text/html",
        "tier": 0,
        "via": "direct",
        "escalations": [],
        "rendered": False,
    }
    cache.put(url, value)
    assert cache.get(url) is not None
    cache.close()


class _StubLadder:
    def __init__(self, body: str, final_url: str):
        self.body = body
        self.final_url = final_url
        self.session_id = "test"
        self.urls: list[str] = []

    async def fetch(self, url: str, **_kw):
        self.urls.append(url)
        return SimpleNamespace(
            status=200,
            body=self.body,
            final_url=self.final_url,
            content_type="text/html",
            tier=0,
            escalations=(),
        )


@pytest.mark.asyncio
async def test_explicit_meta_currency_survives_regional_default(tmp_path):
    url = "https://shop.example/product/123456"
    body = (
        '<meta property="og:price:amount" content="209.00">'
        '<meta property="og:price:currency" content="USD">'
    )
    ladder = _StubLadder(body, url)
    items = await MarketplaceItems(detail_tier=0)._one(
        Doc(url=url, title="Explicit Currency Widget"),
        _ctx(ladder, _settings(tmp_path)),
        default_currency="EUR",
    )
    assert len(items) == 1
    assert items[0].verified
    assert (items[0].price.amount, items[0].price.currency) == (209.0, "USD")


def test_unnamed_offer_under_related_state_is_not_main_product_price():
    url = "https://shop.example/product/123456"
    state = {
        "product": {"title": "Requested Widget"},
        "recommendations": [
            {"@type": "Offer", "price": 41.0, "priceCurrency": "USD"},
        ],
    }
    html = (
        "<html><head><title>Requested Widget</title></head><body>"
        '<script id="__NEXT_DATA__">' + json.dumps(state) + "</script></body></html>"
    )
    assert embedded_items_from_html(html, url) == []
    assert price_from_detail_html(html, url).amount is None


@pytest.mark.asyncio
async def test_unavailable_embedded_price_never_becomes_verified_offer(tmp_path):
    url = "https://shop.example/product/123456"
    state = {
        "props": {
            "pageProps": {
                "product": {
                    "@type": "Product",
                    "name": "Unavailable Widget",
                    "canAddToCart": False,
                    "availability": "OutOfStock",
                    "price": {"amountInclusive": 199.0, "currency": "EUR"},
                }
            }
        }
    }
    html = (
        "<html><head><title>Unavailable Widget</title>"
        '<meta property="og:price:amount" content="999.00">'
        '<meta property="og:price:currency" content="EUR"></head><body>'
        '<script id="__NEXT_DATA__">' + json.dumps(state) + "</script></body></html>"
    )
    embedded = embedded_items_from_html(html, url, default_currency="EUR")
    assert embedded and embedded[0].availability == "OutOfStock"
    assert price_from_detail_html(html, url, default_currency="EUR").amount is None

    ladder = _StubLadder(html, url)
    items = await MarketplaceItems(detail_tier=0)._one(
        Doc(url=url, title="Unavailable Widget"),
        _ctx(ladder, _settings(tmp_path)),
        default_currency="EUR",
    )
    assert items == []


@pytest.mark.asyncio
async def test_unavailable_jsonld_price_never_falls_back_to_meta(tmp_path):
    url = "https://shop.example/product/123456"
    body = (
        '<meta property="og:price:amount" content="999.00">'
        '<meta property="og:price:currency" content="EUR">'
        '<script type="application/ld+json">'
        '{"@type":"Product","name":"Unavailable Widget",'
        '"offers":{"price":199,"priceCurrency":"EUR","availability":"OutOfStock"}}'
        "</script>"
    )
    ladder = _StubLadder(body, url)
    items = await MarketplaceItems(detail_tier=0)._one(
        Doc(url=url, title="Unavailable Widget"),
        _ctx(ladder, _settings(tmp_path)),
        default_currency="EUR",
    )
    assert items == []


@pytest.mark.asyncio
async def test_catalog_expansion_respects_explicit_domain_scope(tmp_path):
    url = "https://www.walmart.com/browse/electronics/laptops"
    ladder = _StubLadder("<html><body>No detail links</body></html>", url)
    provider = MarketplaceItems(domains=("walmart.com",), detail_tier=0)
    docs = [Doc(url=url, title="Laptops")]
    expanded = await provider._expand_catalogs(
        Query(text="laptop", domains=["walmart.com"]),
        docs,
        _ctx(ladder, _settings(tmp_path)),
        time.monotonic() + 2,
        ("walmart.com",),
        "",
    )
    assert expanded == []
    assert ladder.urls == [url]


class _ContentLadder(Ladder):
    def __init__(self, settings, final_url: str):
        super().__init__(settings)
        self._final_url = final_url

    async def _try_tier(self, tier, url, **_kw):
        body = (
            "<html><head><title>CAPTCHA integration guide</title></head><body><p>"
            + "ordinary technical documentation " * 100
            + "</p></body></html>"
        )
        return 200, {"content-type": "text/html"}, body, "text/html", self._final_url


@pytest.mark.asyncio
async def test_readable_captcha_documentation_is_not_a_wall(tmp_path):
    url = "https://docs.example/product/123456"
    final_url = "https://docs.example/captcha"
    ladder = _ContentLadder(_settings(tmp_path, max_tier=0), final_url)
    try:
        result = await ladder.fetch(url)
        assert result.status == 200
        assert "ordinary technical documentation" in result.body
        assert ladder.cache.get(url) is not None
    finally:
        await ladder.close()


@pytest.mark.asyncio
async def test_locale_root_redirect_is_not_a_homepage_wall(tmp_path):
    url = "https://shop.example/de"
    ladder = _ContentLadder(_settings(tmp_path, max_tier=0), "https://shop.example/")
    try:
        result = await ladder.fetch(url, use_cache=False)
        assert result.status == 200
        assert result.final_url == "https://shop.example/"
    finally:
        await ladder.close()


def _state_page(state: dict, title: str = "Live Widget") -> str:
    return (
        f"<html><head><title>{title}</title></head><body>"
        '<script id="__NEXT_DATA__">' + json.dumps(state) + "</script></body></html>"
    )


def test_explicit_live_offer_overrides_product_stock_flag():
    url = "https://shop.example/product/123456"
    html = _state_page({
        "product": {
            "@type": "Product",
            "name": "Live Widget",
            "canAddToCart": False,
            "offers": {"price": 100, "priceCurrency": "USD", "availability": "InStock"},
        }
    })
    items = embedded_items_from_html(html, url)
    assert len(items) == 1
    assert items[0].availability == "InStock"
    assert items[0].price.amount == 100


def test_unrelated_wrapper_stock_flag_does_not_override_live_product():
    url = "https://shop.example/product/123456"
    html = _state_page({
        "inStock": False,
        "product": {
            "@type": "Product",
            "name": "Live Widget",
            "offers": {"price": 100, "priceCurrency": "USD", "availability": "InStock"},
        },
    })
    items = embedded_items_from_html(html, url)
    assert len(items) == 1
    assert items[0].availability == "InStock"


@pytest.mark.parametrize("key", ["sponsoredProducts", "productRecommendations", "recommendationItems"])
def test_compound_recommendation_keys_cannot_donate_bare_offer_prices(key):
    url = "https://shop.example/product/123456"
    html = _state_page({
        "product": {"title": "Live Widget"},
        key: [{"@type": "Offer", "price": 41.0, "priceCurrency": "USD"}],
    })
    assert embedded_items_from_html(html, url) == []
    assert price_from_detail_html(html, url).amount is None


def test_backslash_escaped_structured_missing_state_is_detected():
    body = (
        r'<script>self.__next_f.push("{\"type\":\"ERROR_CODE_NO_ITEM\"}")</script>'
        "<p>store navigation recommendations " * 180
    )
    verdict = classify(200, {"content-type": "text/html"}, body)
    assert not verdict.ok and not verdict.blocked
    assert verdict.reason == "http_404"


@pytest.mark.asyncio
async def test_missing_and_empty_candidates_are_not_provider_failures(tmp_path):
    class Mixed(MarketplaceItems):
        async def _discover(self, q, ctx):
            return [
                Doc(url="https://shop.example/product/123456", title="Missing Widget"),
                Doc(url="https://shop.example/product/234567", title="Unpriced Widget"),
            ]

        async def _one(self, doc, ctx, **_kw):
            if "123456" in doc.url:
                raise NotFound(doc.url)
            return []

    settings = _settings(tmp_path)
    provider = Mixed(domains=("shop.example",), detail_tier=0)
    ctx = ProviderContext(
        ladder=SimpleNamespace(session_id="test"),
        settings=settings,
        session_id="test",
        router=None,
        extra={"items_deadline": time.monotonic() + 2},
    )
    assert await provider.find_items(Query(text="widget", domains=["shop.example"]), ctx) == []
