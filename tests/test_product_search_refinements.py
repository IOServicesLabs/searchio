"""Tests for product-search, SERP-resilience, and international extraction refinements."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import AsyncMock, patch

import pytest

from searchio.config import Settings
from searchio.engine import _infer_locale
from searchio.errors import Blocked, ProviderError
from searchio.extract import _page_currency, _rec_row, parse_price, snippet_offer_price, with_listings
from searchio.models import Query
from searchio.net import blocks, persona
from searchio.net.ladder import SERP_RATES, Ladder
from searchio.providers.apis import (
    BraveSearchAPI,
    SerpApiProvider,
    SerperAPI,
    TavilyAPI,
)
from searchio.providers.base import ProviderContext
from searchio.providers.engines import (
    Bing,
    DuckDuckGo,
    SidecarSearch,
    Yahoo,
    _apply_operators,
    _domain_chunks,
    _unwrap_yahoo,
    _yahoo_host,
    looks_degraded,
    parse_yahoo,
)
from searchio.providers.marketplace import MARKETPLACES, MarketplaceItems, is_product_url
from searchio.providers.registry import Registry
from searchio.router import Router


@dataclass
class _FakeRes:
    status: int = 200
    body: str = ""
    final_url: str = ""
    tier: int = 1
    content_type: str = "text/html"
    escalations: tuple[str, ...] = ()
    from_cache: bool = False


class _StubLadder:
    def __init__(self, handler):
        self._handler = handler
        self.urls: list[str] = []

    async def fetch(self, url: str, **kw):
        self.urls.append(url)
        return self._handler(url, kw)


def _ctx(ladder, settings: Settings | None = None, router=None) -> ProviderContext:
    return ProviderContext(
        ladder=ladder,
        settings=settings or Settings(max_tier=1),
        session_id="test",
        router=router,
    )


# ── 1. DuckDuckGo anomaly-modal classification & SERP pacing ─────────────────

def test_ddg_anomaly_modal_classified_as_duckduckgo():
    html = (
        '<html><body><div class="anomaly-modal">'
        "Unfortunately, bots use DuckDuckGo too.</div></body></html>"
    )
    verdict = blocks.classify(202, {}, html)
    assert verdict.blocked is True
    assert verdict.vendor == "duckduckgo"


def test_nextjs_200_captcha_empty_shell_classified_as_blocked():
    html = (
        '<!DOCTYPE html><html><body><div id="__next"></div>'
        '<script id="__NEXT_DATA__" type="application/json">'
        '{"props":{},"page":"/captcha","query":{}}</script></body></html>'
    )
    verdict = blocks.classify(200, {"content-type": "text/html"}, html)
    assert verdict.blocked is True
    assert verdict.ok is False


def test_nav_padded_captcha_and_robot_titles_classified_as_blocked():
    # Simulate a nav/select dropdown pushing visible text past 1500 chars on a small captcha page.
    options = "".join(f"<option>Department Category Name {i}</option>" for i in range(90))
    html = (
        f"<html><head><title>Storefront</title></head><body>"
        f"<select>{options}</select>"
        f'<form action="/errors_page/validateCaptcha"><button>Continue shopping</button></form>'
        f"</body></html>"
    )
    verdict = blocks.classify(200, {"content-type": "text/html"}, html)
    assert verdict.blocked is True
    assert verdict.vendor == "amazon"
    assert verdict.text_len >= 1500

    # Large (278 KB) storefront-wrapped checkpoint interstitial with no <title>.
    pad_script = "<script>" + ("/*x*/" * 52000) + "</script>"
    ckpt_html = (
        f"<html><body><select>{options}</select>{pad_script}"
        '<form method="POST" action="/checkpoint/validate" id="checkpointForm">'
        "<button>Continue shopping</button></form></body></html>"
    )
    assert len(ckpt_html) > 250000
    v_ckpt = blocks.classify(200, {"content-type": "text/html"}, ckpt_html)
    assert v_ckpt.blocked is True
    assert v_ckpt.vendor == "amazon"

    # Title-based detection catches robot/security walls even on larger bodies.
    for title in ("Robot Check", "Robot or human?", "Security Check", "Verify you are human"):
        v = blocks.classify(200, {"content-type": "text/html"}, f"<html><head><title>{title}</title></head><body>{'word ' * 500}</body></html>")
        assert v.blocked is True, f"expected {title!r} to be blocked"


def test_page_currency_reads_jsonld_when_meta_currency_absent():
    html_eur = (
        '<html><head><title>Item</title></head><body>'
        '<script type="application/ld+json">{"@type":"Offer","price":"499","priceCurrency":"EUR"}</script>'
        '</body></html>'
    )
    assert _page_currency(html_eur) == "EUR"
    html_chf = (
        '<html><head><title>Item</title></head><body>'
        '<script type="application/ld+json">{"@type":"Offer","price":"749","priceCurrency":"CHF"}</script>'
        '</body></html>'
    )
    assert _page_currency(html_chf) == "CHF"
    assert _page_currency("<html><body>No currency here</body></html>") == ""


@pytest.mark.asyncio
async def test_marketplace_rejects_accepted_thin_stub_without_price():
    from searchio.models import Doc

    @dataclass
    class _ThinRes:
        status: int = 200
        body: str = "<html><body>Just a tiny shell</body></html>"
        final_url: str = "https://www.amazon.com/dp/B000000001"
        tier: int = 1
        escalations: list[str] = None  # type: ignore[assignment]

        def __post_init__(self):
            if self.escalations is None:
                self.escalations = ["accepted_thin:too_thin:17"]

    lad = _StubLadder(lambda url, kw: _ThinRes())
    mp = MarketplaceItems(domains=("amazon.com",))
    doc = Doc(
        url="https://www.amazon.com/dp/B000000001",
        title="Some Product",
        snippet="$99.00",
        source="yahoo",
    )
    with pytest.raises(ProviderError, match="unusable thin page"):
        await mp._one(doc, _ctx(lad), allowed=("amazon.com",))


def test_ladder_seeds_ddg_serp_rates_for_normal_settings(tmp_path):
    s = Settings(state_dir=tmp_path, max_tier=1)
    lad = Ladder(s)
    for host, (rps, burst) in SERP_RATES.items():
        bucket = lad.limiter._buckets.get(host)
        assert bucket is not None
        assert bucket.rate == pytest.approx(rps)
        assert bucket.burst == burst


def test_ladder_skips_ddg_serp_rates_for_high_rate_test_settings(tmp_path):
    s = Settings(state_dir=tmp_path, max_tier=1, per_domain_rps=1000.0, per_domain_burst=1000)
    lad = Ladder(s)
    assert "html.duckduckgo.com" not in lad.limiter._buckets


# ── 2. Yahoo regional provider, URL unwrapping & forced Safari persona ───────

def test_yahoo_unwrap_and_host_selection():
    wrapped = (
        "https://r.search.yahoo.com/_ylt=Awr/RV=2/RE=1798/RO=10/"
        "RU=https%3a%2f%2fwww.galaxus.ch%2fde%2fs1%2fproduct%2fwingspan-12345/"
        "RK=2/RS=abc"
    )
    assert _unwrap_yahoo(wrapped) == "https://www.galaxus.ch/de/s1/product/wingspan-12345"
    assert _yahoo_host(Query(text="laptop", region="ch")) == "ch.search.yahoo.com"
    assert _yahoo_host(Query(text="laptop", region="us")) == "ca.search.yahoo.com"
    assert _yahoo_host(Query(text="laptop", region="gb")) == "uk.search.yahoo.com"
    assert _yahoo_host(Query(text="laptop", region="de")) == "de.search.yahoo.com"


def test_parse_yahoo_extracts_organic_results_and_strips_breadcrumbs():
    html = """
    <html><body>
      <div class="algo">
        <h3 class="title">
          <a href="https://r.search.yahoo.com/_ylt=1/RU=https%3a%2f%2fwww.galaxus.ch%2fde%2fs1%2fproduct%2fwingspan-12345/RK=2/RS=x">
            <span>www.galaxus.ch › de › s1</span>Wingspan Brettspiel - Galaxus
          </a>
        </h3>
        <div class="compText"><p>CHF 49.– auf Lager</p></div>
      </div>
      <div class="algo">
        <h3 class="title">
          <a href="https://r.search.yahoo.com/_ylt=1/RU=https%3a%2f%2fsearch.yahoo.com%2fsearch%3fp%3dx/RK=2/RS=y">
            Yahoo Self Redirect
          </a>
        </h3>
      </div>
      <div class="algo">
        <h3 class="title">
          <a href="https://r.search.yahoo.com/_ylt=1/RU=https%3a%2f%2fwww.bing.com%2faclick%3fld%3dabc/RK=2/RS=z">
            Bing Ad Redirect
          </a>
        </h3>
      </div>
    </body></html>
    """
    rows = parse_yahoo(html, limit=10)
    assert len(rows) == 1
    url, title, snippet, _pub = rows[0]
    assert url == "https://www.galaxus.ch/de/s1/product/wingspan-12345"
    assert title == "Wingspan Brettspiel - Galaxus"
    assert "CHF 49" in snippet


def test_parse_yahoo_strips_nested_middle_dot_breadcrumbs():
    html = """
    <html><body>
      <div class="algo">
        <h3 class="title">
          <a href="https://rd.search.yahoo.com/_ylt=1/RU=https%3a%2f%2fwww.bestbuy.ca%2fen-ca%2fproduct%2fsony-wh-1000xm5%2f16162187/RK=0/RS=x"
             aria-label="Sony WH-1000XM5 Over-Ear Noise Cancelling Bluetooth ...">
            <span class="d-ib">www.bestbuy.ca<span class="p-crumb"> · en-ca · product</span></span>Sony WH-1000XM5 Over-Ear Noise Cancelling Bluetooth ...
          </a>
        </h3>
      </div>
      <div class="algo">
        <h3 class="title">
          <a href="https://rd.search.yahoo.com/_ylt=2/RU=https%3a%2f%2fwww.target.com%2fp%2fsony-wh-1000xm5%2f-%2fA-86220149/RK=0/RS=y">
            <span class="d-ib">www.target.com<span class="p-crumb"> · p · sony-wh-1000xm5</span></span>Sony WH-1000XM5 Headphones
          </a>
        </h3>
      </div>
    </body></html>
    """
    rows = parse_yahoo(html, limit=10)
    assert len(rows) == 2
    assert rows[0][1] == "Sony WH-1000XM5 Over-Ear Noise Cancelling Bluetooth ..."
    assert rows[1][1] == "Sony WH-1000XM5 Headphones"
    assert "·" not in rows[0][1]
    assert "·" not in rows[1][1]


def test_snippet_offer_price_ignores_shipping_discount_and_installments():
    assert snippet_offer_price(
        "Shop Sony WH-1000XM5 at Target. Free standard shipping with $35 orders."
    ).amount is None
    p = snippet_offer_price("Now $348.00 or $29/mo. Save $52! Free shipping on orders over $35.")
    assert p.amount == 348.0 and p.currency == "USD"
    p_plain = snippet_offer_price("$10")
    assert p_plain.amount == 10.0 and p_plain.currency == "USD"
    assert not is_product_url(
        "https://www.idealo.de/preisvergleich/Liste/116988766/core-i5-16gb-ram-laptop.html"
    )


@pytest.mark.asyncio
async def test_yahoo_forces_safari_persona_during_fetch():
    seen_personas: list[str] = []

    def handler(url, kw):
        seen_personas.append(persona.for_domain("ch.search.yahoo.com").name)
        return _FakeRes(
            status=200,
            body=(
                '<div class="algo"><h3 class="title">'
                '<a href="https://www.brack.ch/produkt-123456">Brack Laptop</a>'
                "</h3><div class=\"compText\"><p>CHF 799.–</p></div></div>"
            ),
        )

    lad = _StubLadder(handler)
    docs = await Yahoo().search(Query(text="laptop i5", region="ch", k=5), _ctx(lad))
    assert len(docs) == 1
    assert seen_personas == ["safari-mac"]
    # ContextVar must be reset after search returns.
    assert persona._FORCED_PERSONA.get() == ""


# ── 3. Domain chunking & SidecarSearch cap/configured ────────────────────────

def test_domain_chunks_and_max_domains():
    doms = [f"shop{i}.ch" for i in range(9)]
    chunks = _domain_chunks(doms, 4)
    assert len(chunks) == 3
    assert [len(c) for c in chunks] == [4, 4, 1]
    q = Query(text="wingspan", domains=doms)
    capped = _apply_operators(q, max_domains=3)
    assert capped.count("site:") == 3


@pytest.mark.asyncio
async def test_ddg_chunks_many_domains_and_stops_on_block():
    calls = 0

    def handler(url, kw):
        nonlocal calls
        calls += 1
        raise Blocked(url, vendor="duckduckgo", status=202)

    lad = _StubLadder(handler)
    q = Query(text="wingspan", domains=[f"shop{i}.ch" for i in range(9)], k=5)
    with pytest.raises(ProviderError) as exc_info:
        await DuckDuckGo().search(q, _ctx(lad))
    assert exc_info.value.walled is True
    # Must stop on first wall rather than hammering all 3 chunks.
    assert calls == 1


@pytest.mark.asyncio
async def test_bing_chunks_many_domains():
    def handler(url, kw):
        return _FakeRes(
            status=200,
            body=(
                '<li class="b_algo"><h2><a href="https://shop0.ch/p/12345">'
                "Wingspan</a></h2><p>In stock</p></li>"
            ),
        )

    lad = _StubLadder(handler)
    q = Query(text="wingspan", domains=[f"shop{i}.ch" for i in range(9)], k=5)
    docs = await Bing().search(q, _ctx(lad))
    # 3 chunks (4, 4, 1 domains), each trying RSS then HTML in this stub.
    assert len(lad.urls) == 6
    assert all(u.count("site%3A") <= 4 for u in lad.urls)
    assert len(docs) == 1  # deduplicated by URL


def test_sidecar_search_configured_requires_tier2_and_script(tmp_path):
    prov = SidecarSearch()
    assert prov.configured(Settings(max_tier=1)) is False
    # With max_tier=2 but no sidecar URL and no script on disk:
    with patch("searchio.net.sidecar.default_script_path", return_value=None):
        assert prov.configured(Settings(max_tier=2, sidecar_url="", sidecar_script="")) is False


# ── 4. Router skips fixed-host specialists on non-overlapping q.domains ──────

def test_router_skips_fixed_domain_specialists_on_retail_domains(tmp_path):
    s = Settings(state_dir=tmp_path, max_tier=1)
    lad = Ladder(s)
    router = Router(lad, settings=s, registry=Registry())
    q = Query(text="wingspan", intent="web", domains=["galaxus.ch", "brack.ch"])
    ranked = [p.name for p in router._ranked(q, allow_expensive=False)]
    assert "wikipedia" not in ranked
    assert "arxiv" not in ranked
    assert "github" not in ranked
    assert "stackexchange" not in ranked
    assert "youtube" not in ranked
    assert "yahoo" in ranked


def test_router_keeps_wikipedia_when_domain_matches(tmp_path):
    s = Settings(state_dir=tmp_path, max_tier=1)
    lad = Ladder(s)
    router = Router(lad, settings=s, registry=Registry())
    q = Query(text="wingspan", intent="web", domains=["en.wikipedia.org"])
    ranked = [p.name for p in router._ranked(q, allow_expensive=False)]
    assert "wikipedia" in ranked


# ── 5. Locale inference ──────────────────────────────────────────────────────

def test_infer_locale_from_domains_and_text():
    # Uniform ccTLD domains
    assert _infer_locale("laptop", ["shop-a.de", "shop-b.de"]) == "de-DE"
    assert _infer_locale("laptop", ["shop-a.fr", "shop-b.fr"]) == "fr-FR"
    assert _infer_locale("laptop", ["shop-a.co.uk", "shop-b.co.uk"]) == "en-GB"
    assert _infer_locale("laptop", ["shop-a.ch", "shop-b.ch"]) == "de-CH"
    assert _infer_locale("laptop", ["shop-a.de", "amazon.com"]) == ""
    # Inline ccTLD domain in text
    assert _infer_locale("store.jp laptop 16GB", None) == "ja-JP"
    assert _infer_locale("shop.co.uk laptop 16GB", None) == "en-GB"
    # ISO-4217 currency codes
    assert _infer_locale("best laptop 16GB GBP", None) == "en-GB"
    assert _infer_locale("best laptop 16GB CAD", None) == "en-CA"
    assert _infer_locale("best laptop 16GB JPY", None) == "ja-JP"
    assert _infer_locale("best laptop 16GB CHF", None) == "de-CH"
    # Standard country names
    assert _infer_locale("best laptop in Germany 16GB", None) == "de-DE"
    assert _infer_locale("best laptop in France 16GB", None) == "fr-FR"
    assert _infer_locale("best laptop in Japan 16GB", None) == "ja-JP"
    assert _infer_locale("best laptop in Switzerland 16GB", None) == "de-CH"
    # Plain English without regional cues stays default
    assert _infer_locale("best laptop 16gb ram", None) == ""


# ── 6. Optional official SERP API providers ──────────────────────────────────

@pytest.mark.asyncio
async def test_optional_serp_api_providers_configured_and_parse():
    empty = Settings()
    assert not BraveSearchAPI().configured(empty)
    assert not SerperAPI().configured(empty)
    assert not TavilyAPI().configured(empty)
    assert not SerpApiProvider().configured(empty)

    brave_s = Settings(brave_key="k-brave")
    assert BraveSearchAPI().configured(brave_s)
    with patch(
        "searchio.providers.apis._http_json",
        new=AsyncMock(return_value={
            "web": {"results": [{"url": "https://www.galaxus.ch/p/1", "title": "Laptop", "description": "CHF 799"}]}
        }),
    ):
        docs = await BraveSearchAPI().search(Query(text="laptop", region="ch"), _ctx(None, brave_s))
        assert len(docs) == 1 and docs[0].source == "brave"

    serper_s = Settings(serper_key="k-serper")
    assert SerperAPI().configured(serper_s)
    with patch(
        "searchio.providers.apis._http_json",
        new=AsyncMock(return_value={
            "organic": [{"link": "https://www.brack.ch/p/2", "title": "Laptop 2", "snippet": "CHF 699"}]
        }),
    ):
        docs = await SerperAPI().search(Query(text="laptop", region="ch"), _ctx(None, serper_s))
        assert len(docs) == 1 and docs[0].source == "serper"

    tavily_s = Settings(tavily_key="k-tavily")
    assert TavilyAPI().configured(tavily_s)
    with patch(
        "searchio.providers.apis._http_json",
        new=AsyncMock(return_value={
            "results": [{"url": "https://www.digitec.ch/p/3", "title": "Laptop 3", "content": "CHF 849"}]
        }),
    ):
        docs = await TavilyAPI().search(Query(text="laptop", region="ch"), _ctx(None, tavily_s))
        assert len(docs) == 1 and docs[0].source == "tavily"

    serpapi_s = Settings(serpapi_key="k-serpapi")
    assert SerpApiProvider().configured(serpapi_s)
    with patch(
        "searchio.providers.apis._http_json",
        new=AsyncMock(return_value={
            "organic_results": [{"link": "https://www.toppreise.ch/p/4", "title": "Laptop 4", "snippet": "CHF 749"}]
        }),
    ):
        docs = await SerpApiProvider().search(Query(text="laptop", region="ch"), _ctx(None, serpapi_s))
        assert len(docs) == 1 and docs[0].source == "serpapi"


# ── 7. Swiss price parsing, currency honesty, and DACH product URLs ──────────

def test_parse_price_swiss_formats():
    p1 = parse_price("CHF 31.–")
    assert p1.amount == 31.0 and p1.currency == "CHF"
    p2 = parse_price("499.- CHF")
    assert p2.amount == 499.0 and p2.currency == "CHF"
    p3 = parse_price("SFr. 399.90")
    assert p3.amount == 399.90 and p3.currency == "CHF"
    p4 = parse_price("CHF 1'299.—")
    assert p4.amount == 1299.0 and p4.currency == "CHF"


def test_rec_row_preserves_non_usd_currency():
    rec = {
        "name": "Lenovo ThinkPad E14 i5 16GB",
        "price": "799",
        "priceCurrency": "CHF",
        "url": "https://www.digitec.ch/de/s1/product/thinkpad-e14-123456",
    }
    row, key, named, _ = _rec_row(rec, "https://www.digitec.ch/")
    assert "799 CHF" in row
    assert "$" not in row

    rec_fallback = {
        "name": "HP ProBook 450 i5 16GB",
        "price": "649.50",
        "url": "https://www.brack.ch/hp-probook-123456",
    }
    row2, *_ = _rec_row(rec_fallback, "https://www.brack.ch/", page_currency="EUR")
    assert "649.50 EUR" in row2
    assert "$" not in row2


def test_looks_degraded_accepts_spaced_unit_tokens():
    rows = [
        ("https://www.digitec.ch/de/s1/product/asus-vivobook-16-12345",
         "ASUS Vivobook 16 i5-13420H", "Mit 16 GB DDR4 RAM und 512 GB SSD"),
        ("https://www.interdiscount.ch/de/product/lenovo-ideapad-5-12345",
         "LENOVO IdeaPad 5 (Intel Core i5, 16 GB RAM)", "16 GB LPDDR5x RAM"),
        ("https://www.galaxus.ch/de/s1/product/lenovo-ideapad-slim-3-12345",
         '16", 256 GB, 16 GB, CH, Intel Core 5 320', "Lenovo IdeaPad Slim 3"),
    ]
    assert looks_degraded("laptop Core i5 16GB RAM", rows) is False


def test_multilingual_product_url_markers():
    assert is_product_url("https://www.example.de/produkt/thinkpad-e14")
    assert is_product_url("https://www.example.fr/produit/thinkpad-e14")
    assert is_product_url("https://www.example.es/producto/thinkpad-e14")
    assert is_product_url("https://www.example.it/prodotto/thinkpad-e14")
    assert is_product_url("https://www.example.ch/artikeldetails/laptop-i5-16gb")
    assert not is_product_url("https://www.example.de/produktsuche?q=laptop")
    assert not is_product_url("https://www.example.fr/recherche?q=laptop")
    assert not is_product_url("https://www.example.de/s1/producttype/notebook-6")
    assert not is_product_url("https://www.example.de/de/f/laptop-16-gb-ram-5057221.html")


@pytest.mark.asyncio
async def test_marketplace_unscoped_intl_discovery_does_not_force_us_sites():
    seen_queries: list[Query] = []

    class _FakeRouter:
        async def search(self, q: Query, *, allow_expensive: bool = False):
            seen_queries.append(q)
            from searchio.models import Doc
            from searchio.router import RouteResult

            return RouteResult(docs=[
                Doc(
                    url="https://www.shop.de/produkt/lenovo-thinkpad-123456",
                    title="Lenovo ThinkPad i5 16GB",
                    snippet="749.– EUR",
                    source="yahoo",
                ),
                Doc(
                    url="https://www.walmart.com/ip/16-Laptop-Core-i5-16GB/123456789",
                    title="US Walmart Laptop",
                    snippet="$499",
                    source="duckduckgo",
                ),
                Doc(
                    url="https://en.wikipedia.org/wiki/ThinkPad_123456",
                    title="ThinkPad - Wikipedia",
                    snippet="Info",
                    source="yahoo",
                ),
            ])

    def handler(url, kw):
        return _FakeRes(
            status=200,
            final_url=url,
            body=(
                '<html><head><script type="application/ld+json">'
                '{"@type":"Product","name":"Lenovo ThinkPad i5 16GB",'
                '"offers":{"@type":"Offer","price":"749","priceCurrency":"EUR"}}'
                "</script></head></html>"
            ),
        )

    mp = MarketplaceItems()
    items = await mp.find_items(
        Query(text="laptop i5 16GB Germany EUR", intent="shopping", locale="de-DE", region="de", k=5),
        _ctx(_StubLadder(handler), router=_FakeRouter()),
    )
    assert len(seen_queries) == 1
    # Unscoped international discovery: no hardcoded US or per-country retailer list.
    assert seen_queries[0].domains == []
    assert seen_queries[0].exclude_domains == []
    assert seen_queries[0].region == "de"
    # US-only chains (walmart.com) and non-retail hosts (wikipedia.org) are excluded.
    assert len(items) == 1
    assert items[0].price.amount == 749.0
    assert items[0].price.currency == "EUR"


# ── 8. Remaining live-result correctness, cache hygiene, and total deadline ──


def test_cache_rejects_new_and_legacy_blocked_pages(tmp_path):
    import json
    import time

    from searchio.net.cache import Cache, _key

    cache = Cache(tmp_path / "cache.sqlite3", ttl_s=3600)
    url = "https://www.digitec.ch/de/s1/product/notebook-702737"
    wall = {
        "url": url,
        "final_url": url,
        "status": 200,
        "body": '<div id="__next"></div><script id="__NEXT_DATA__">{"page":"/captcha"}</script>',
        "content_type": "text/html",
        "tier": 0,
    }
    cache.put(url, wall)
    assert cache.get(url) is None
    assert cache._db.execute("select count(*) from entries").fetchone()[0] == 0

    # Simulate a row written by the old release before the wall signature existed.
    cache._db.execute(
        "insert into entries(key,url,payload,tier,created,size_bytes) values(?,?,?,?,?,?)",
        (_key(url), url, json.dumps(wall), 0, time.time(), 100),
    )
    cache._db.commit()
    assert cache.get(url) is None
    assert cache.get(url, stale_for=86400) is None
    assert cache._db.execute("select count(*) from entries").fetchone()[0] == 0
    cache.close()


def test_cache_purges_legacy_item_not_found_shells(tmp_path):
    import json
    import time

    from searchio.net.cache import Cache, _key

    cache = Cache(tmp_path / "cache.sqlite3", ttl_s=3600)
    url = "https://www.newegg.com/p/0TH-000U-00DF2"
    row = {
        "url": url,
        "final_url": url,
        "status": 200,
        "body": (
            '<script>window.__errorInfo__={"type":"ERROR_CODE_NO_ITEM"}</script>'
            "<p>Sorry We can't find this Item. Please check your Item#.</p>"
        ),
        "content_type": "text/html",
        "tier": 0,
    }
    cache._db.execute(
        "insert into entries(key,url,payload,tier,created,size_bytes) values(?,?,?,?,?,?)",
        (_key(url), url, json.dumps(row), 0, time.time(), 100),
    )
    cache._db.commit()
    assert cache.get(url) is None
    assert cache.get(url, stale_for=86400) is None
    assert cache._db.execute("select count(*) from entries").fetchone()[0] == 0
    cache.close()


@pytest.mark.asyncio
async def test_marketplace_page_meta_offer_is_verified_not_snippet_fallback():
    from searchio.models import Doc

    url = "https://www.amazon.co.uk/dp/B09XS7JWHH"
    body = (
        "<html><head>"
        '<meta property="og:price:amount" content="349.00">'
        '<meta property="og:price:currency" content="GBP">'
        "</head><body><h1>Sony WH-1000XM5</h1></body></html>"
    )
    doc = Doc(url=url, title="Sony WH-1000XM5", snippet="$9 shipping", source="yahoo")
    items = await MarketplaceItems()._one(
        doc, _ctx(_StubLadder(lambda _url, _kw: _FakeRes(body=body, final_url=url))),
        allowed=("amazon.co.uk",),
    )
    assert len(items) == 1
    assert items[0].price.amount == 349.0
    assert items[0].price.currency == "GBP"
    assert items[0].verified is True
    assert items[0].meta["extraction"] == "meta"


@pytest.mark.asyncio
async def test_marketplace_drops_priceless_unverified_snippet_shell():
    from searchio.models import Doc

    url = "https://www.idealo.de/preisvergleich/OffersOfProduct/12345678/laptop.html"
    doc = Doc(url=url, title="Laptop Core i5 16GB", snippet="No offer price", source="yahoo")
    items = await MarketplaceItems()._one(
        doc, _ctx(_StubLadder(lambda _url, _kw: _FakeRes(body="<h1>Laptop Core i5 16GB</h1>", final_url=url))),
        allowed=("idealo.de",),
    )
    assert items == []


@pytest.mark.asyncio
async def test_engine_find_items_browser_fallback_shares_one_total_deadline():
    import asyncio
    import time
    from types import SimpleNamespace

    from searchio.engine import Engine

    class Empty:
        async def find_items(self, q, ctx):
            return []

    class Slow:
        async def find_items(self, q, ctx):
            await asyncio.sleep(0.5)
            return []

    settings = Settings(max_tier=2, items_timeout_s=0.05)
    eng = Engine.__new__(Engine)
    eng.s = settings
    eng.ladder = SimpleNamespace(session_id="test")
    eng.router = None
    eng.registry = SimpleNamespace(
        get=lambda name: Empty() if name == "marketplace" else Slow()
    )
    started = time.monotonic()
    assert await eng.find_items("sony wh-1000xm5") == []
    assert time.monotonic() - started < 0.3


# ── 9. Generalized wall, SKU, extraction, and transport contracts ─────────────


def test_compact_amazon_form_and_flexible_next_captcha_markup():
    small = '<form action="/errors/validateCaptcha"><button>Continue shopping</button></form>'
    verdict = blocks.classify(200, {"content-type": "text/html"}, small)
    assert verdict.blocked and verdict.vendor == "amazon"

    for state in (
        '{"page": "/captcha"}',
        'self.__next_f.push("{\\"page\\":\\"/captcha\\"}")',
        '{"page":"/en/captcha/"}',
    ):
        html = f'<div id="__next"></div><script>{state}</script>'
        assert blocks.classify(200, {"content-type": "text/html"}, html).blocked

    article = (
        '<html><head><title>Security measures for your account</title></head><body><p>'
        + "ordinary documentation " * 400
        + "</p><code>&lt;form action=/errors/validatecaptcha&gt;</code></body></html>"
    )
    assert blocks.classify(200, {"content-type": "text/html"}, article).ok


def test_item_not_found_shell_is_a_soft_404_not_a_wall_or_offer():
    state = '<script>window.__errorInfo__={"type":"ERROR_CODE_NO_ITEM"}</script>'
    message = "<p>Sorry We can't find this Item. Please check your Item#.</p>"
    navigation = "<p>" + "store navigation recommendations " * 180 + "</p>"
    html = state + message + navigation
    verdict = blocks.classify(200, {"content-type": "text/html"}, html)
    assert verdict.ok is False
    assert verdict.blocked is False
    assert verdict.reason == "http_404"

    # Hydration can place the machine-readable error well beyond the first
    # 600 KB, after unrelated recommendation modules.
    late = "<p>" + "navigation " * 90000 + "</p>" + state + message
    assert blocks.classify(200, {"content-type": "text/html"}, late).reason == "http_404"

    # A long technical document may use the same visible wording as an example.
    article = message + "<p>" + "detailed technical documentation " * 700 + "</p>"
    assert blocks.classify(200, {"content-type": "text/html"}, article).ok


@pytest.mark.asyncio
async def test_not_found_page_never_extracts_recommendation_card_prices():
    from searchio.models import Doc

    url = "https://www.newegg.com/p/0TH-000U-00DF2"
    body = (
        '<script>window.__errorInfo__={"type":"ERROR_CODE_NO_ITEM"}</script>'
        "<p>Sorry We can't find this Item. Please check your Item#.</p>"
        '<script type="application/ld+json">{"@type":"Product","name":"Unrelated headphones",'
        '"offers":{"price":"999","priceCurrency":"USD"}}</script>'
        + "<p>related recommendations " * 200
    )
    doc = Doc(url=url, title="Requested item", source="bing")
    from searchio.errors import NotFound

    with pytest.raises(NotFound) as caught:
        await MarketplaceItems()._one(
            doc,
            _ctx(_StubLadder(lambda _url, _kw: _FakeRes(body=body, final_url=url))),
            allowed=("newegg.com",),
        )
    assert caught.value.status == 404


def test_generalized_product_and_non_product_url_shapes():
    assert is_product_url("https://www.newegg.com/p/0TH-000U-00DF2")
    assert is_product_url("https://electronics.sony.com/audio/headphones/headband/p/wh1000xm5-b")
    assert is_product_url("https://www.idealo.de/preisvergleich/OffersOfProduct/201234567_-sony.html")
    assert is_product_url("https://www.idealo.co.uk/compare/12345678/sony-wh-1000xm5.html")
    assert is_product_url("https://shop.de/produkte/lenovo-thinkpad-e14-123456")
    assert is_product_url("https://www.bhphotovideo.com/c/product/1706394-REG/sony_wh1000xm5.html")
    for url in (
        "https://www.idealo.de/cat/123456.html",
        "https://www.bestbuy.com/site/computers/abcat0502000.c?id=abcat0502000",
        "https://www.interdiscount.ch/de/laptop--c511000",
        "https://www.ebay.co.uk/shop/i5-16gb-laptop",
        "https://www.amazon.com/clp/B09XS7JWHH",
        "https://www.chip.de/test/sony-wh-1000xm5_184252915.html",
    ):
        assert not is_product_url(url), url


@pytest.mark.asyncio
async def test_final_captcha_url_is_blocked_and_never_cached(tmp_path):
    from searchio.errors import SidecarUnavailable
    from searchio.server import _http_error

    class CaptchaLadder(Ladder):
        async def _try_tier(self, tier, url, **_kw):
            if tier == 2:
                raise SidecarUnavailable("browser_sidecar.py not found")
            body = '<html><body><div id="root"></div></body></html>'
            return 200, {"content-type": "text/html"}, body, "text/html", "https://shop.example/de/captcha"

    settings = Settings(
        state_dir=tmp_path,
        max_tier=2,
        warm_pool_size=0,
        robots_policy="off",
        sidecar_engine=False,
        sidecar_autostart=False,
    )
    lad = CaptchaLadder(settings)
    try:
        with pytest.raises(Blocked) as caught:
            await lad.fetch("https://shop.example/product/123456")
        assert caught.value.reason == "url:captcha"
        assert _http_error(caught.value).status_code == 451
        assert lad.cache.get("https://shop.example/product/123456") is None
    finally:
        await lad.close()


def test_broken_warm_pool_is_not_used(tmp_path):
    from types import SimpleNamespace

    lad = Ladder(Settings(state_dir=tmp_path, warm_pool_size=0))
    lad.warmpool = SimpleNamespace(enabled=True, unavailable_reason="browser_sidecar.py not found")
    assert lad._warm_usable(2, None) is False


@pytest.mark.asyncio
async def test_detail_budget_returns_completed_items_and_cancels_slow_reads():
    import asyncio
    import time

    from searchio.models import Item, Price

    class Partial(MarketplaceItems):
        async def _discover(self, q, ctx):
            from searchio.models import Doc

            return [
                Doc(url="https://www.amazon.com/dp/B09XS7JWHH", title="Sony WH-1000XM5"),
                Doc(url="https://www.bestbuy.com/site/sony/6505727.p", title="Sony WH-1000XM5 slow"),
            ]

        async def _one(self, doc, ctx, **_kw):
            if "bestbuy" in doc.url:
                await asyncio.sleep(0.5)
                return []
            return [Item(
                title="Sony WH-1000XM5",
                url=doc.url,
                price=Price(amount=348, currency="USD"),
                verified=True,
            )]

    settings = Settings(max_tier=1, items_timeout_s=0.05)
    started = time.monotonic()
    items = await Partial().find_items(
        Query(text="sony wh-1000xm5", intent="shopping"),
        _ctx(None, settings),
    )
    assert len(items) == 1 and items[0].verified
    assert time.monotonic() - started < 0.3

    class AllSlow(Partial):
        async def _one(self, doc, ctx, **_kw):
            await asyncio.sleep(0.5)
            return []

    started = time.monotonic()
    with pytest.raises(ProviderError, match="all 2 product pages failed"):
        await AllSlow().find_items(
            Query(text="sony wh-1000xm5", intent="shopping"),
            _ctx(None, settings),
        )
    assert time.monotonic() - started < 0.3


@pytest.mark.asyncio
async def test_find_items_cues_set_region_without_polluting_query():
    from types import SimpleNamespace
    from searchio.engine import Engine

    captured = {}

    class Capture:
        async def find_items(self, q, ctx):
            captured["q"] = q
            return []

    settings = Settings(max_tier=1, items_timeout_s=1.0)
    eng = Engine.__new__(Engine)
    eng.s = settings
    eng.ladder = SimpleNamespace(session_id="test")
    eng.router = None
    eng.registry = SimpleNamespace(get=lambda _name: Capture())
    assert await eng.find_items("laptop core i5 16gb ram UK") == []
    q = captured["q"]
    assert q.text == "laptop core i5 16gb ram"
    assert q.locale == "en-GB" and q.region == "gb"
    assert _infer_locale("laptop Great Britain") == "en-GB"


@pytest.mark.asyncio
async def test_ddg_receives_regional_market():
    lad = _StubLadder(lambda _url, _kw: (_ for _ in ()).throw(Blocked("captcha")))
    with pytest.raises(ProviderError):
        await DuckDuckGo().search(
            Query(text="laptop", locale="de-DE", region="de"),
            _ctx(lad),
        )
    assert "kl=de-de" in lad.urls[0]


@pytest.mark.asyncio
async def test_jsonld_uses_market_currency_when_offer_omits_it():
    from searchio.models import Doc

    url = "https://www.amazon.de/dp/B09Y2LL45F"
    body = (
        '<script type="application/ld+json">{"@type":"Product",'
        '"name":"Sony WH-1000XM5","offers":{"price":"209.00"}}</script>'
    )
    items = await MarketplaceItems()._one(
        Doc(url=url, title="Sony WH-1000XM5"),
        _ctx(_StubLadder(lambda _url, _kw: _FakeRes(body=body, final_url=url))),
        query="sony wh-1000xm5",
        default_currency="EUR",
    )
    assert len(items) == 1
    assert items[0].verified and items[0].price.currency == "EUR"


@pytest.mark.asyncio
async def test_detail_offer_rejects_unrequested_accessory():
    from searchio.models import Doc

    url = "https://www.amazon.de/dp/B0F38PL24W"
    body = (
        '<script type="application/ld+json">{"@type":"Product",'
        '"name":"Sony WH-1000XM5 Schutzhülle","offers":{"price":"29","priceCurrency":"EUR"}}</script>'
    )
    assert await MarketplaceItems()._one(
        Doc(url=url, title="Sony WH-1000XM5 Schutzhülle"),
        _ctx(_StubLadder(lambda _url, _kw: _FakeRes(body=body, final_url=url))),
        query="sony wh-1000xm5",
        default_currency="EUR",
    ) == []


@pytest.mark.asyncio
async def test_sidecar_fetch_forwards_generic_auto_clear_flags():
    from searchio.net.sidecar import SidecarClient

    client = SidecarClient(url="http://127.0.0.1:1", autostart=False)
    calls = []

    async def fake_call(verb, params, **kw):
        calls.append((verb, params, kw))
        return {"ok": True}

    client.call = fake_call
    await client.fetch(
        "https://shop.example/p/12345",
        auto_clear=True,
        auto_clear_budget_ms=9000,
        no_relaunch=True,
        extra={"custom": "kept"},
    )
    _verb, params, _kw = calls[0]
    assert params["auto_clear_challenge"] is True
    assert params["auto_clear_budget_ms"] == 9000
    assert params["no_relaunch"] is True
    assert params["custom"] == "kept"


def test_release_image_requires_complete_browser_sidecar():
    from pathlib import Path

    root = Path(__file__).parents[1]
    dockerfile = (root / "Dockerfile").read_text()
    workflow = (root / ".github/workflows/image.yml").read_text()
    assert "ARG REQUIRE_BROWSER_SIDECAR=1" in dockerfile
    assert 'elif [ "${REQUIRE_BROWSER_SIDECAR}" = "1" ]; then' in dockerfile
    assert "test -s /opt/swarm-sidecar/browser_sidecar.py" in dockerfile
    assert "test -s /opt/swarm-sidecar/_sidecar_kernel.py" in dockerfile
    assert "REQUIRE_BROWSER_SIDECAR=1" in workflow
    assert "swarm_token=$SWARM_TOKEN" in workflow


# ── 10. Live-found discovery and health regressions ──────────────────────────


@pytest.mark.asyncio
async def test_discovery_all_cooling_is_a_refusal_not_an_empty_answer():
    from searchio.router import RouteResult

    class CoolingRouter:
        async def search(self, q, *, allow_expensive=False):
            return RouteResult(
                docs=[], used=[], failed={},
                skipped={"bing": "circuit open", "yahoo": "circuit open"},
            )

    with pytest.raises(ProviderError, match="skipped=.*bing"):
        await MarketplaceItems()._discover(
            Query(text="laptop", intent="shopping"),
            _ctx(None, router=CoolingRouter()),
        )


@pytest.mark.asyncio
async def test_browser_detail_fallback_reuses_discovery_without_refanout():
    from searchio.models import Doc
    from searchio.providers.marketplace import SidecarListings

    url = "https://www.amazon.com/dp/B09XS7JWHH"
    docs = [Doc(url=url, title="Sony WH-1000XM5", source="bing")]
    body = (
        '<script type="application/ld+json">{"@type":"Product",'
        '"name":"Sony WH-1000XM5","offers":{"price":"348","priceCurrency":"USD"}}</script>'
    )

    class NoSearch:
        async def search(self, *_args, **_kw):
            raise AssertionError("browser detail fallback must not repeat discovery")

    ctx = _ctx(
        _StubLadder(lambda _url, _kw: _FakeRes(body=body, final_url=url, tier=2)),
        router=NoSearch(),
    )
    ctx.extra["product_discovery_docs"] = docs
    items = await SidecarListings()._engine_items(
        Query(text="sony wh-1000xm5", intent="shopping", domains=["amazon.com"]),
        ctx,
    )
    assert len(items) == 1 and items[0].verified
    assert items[0].price.amount == 348


@pytest.mark.asyncio
async def test_rendered_detail_candidates_are_bounded_per_domain():
    import asyncio

    from searchio.models import Doc

    docs = [
        Doc(url=f"https://{host}/product/{sku}", title="Sony WH-1000XM5")
        for host, sku in (
            ("a.example", "123451"),
            ("a.example", "123452"),
            ("b.example", "123453"),
            ("a.example", "123454"),
        )
    ]
    prov = MarketplaceItems(max_pages=8, detail_tier=2)

    async def discover(*_args):
        return docs

    active: dict[str, int] = {}
    peaks = {"domain": 0, "total": 0}

    async def no_items(doc, _ctx, **_kw):
        dom = doc.domain
        active[dom] = active.get(dom, 0) + 1
        peaks["domain"] = max(peaks["domain"], active[dom])
        peaks["total"] = max(peaks["total"], sum(active.values()))
        try:
            await asyncio.sleep(0.03)
            return []
        finally:
            active[dom] -= 1

    prov._discover = discover
    prov._one = no_items
    ctx = _ctx(None, settings=Settings(max_tier=2))
    items = await prov.find_items(
        Query(text="sony wh-1000xm5", intent="shopping", domains=["a.example", "b.example"]),
        ctx,
    )
    assert items == []
    assert peaks == {"domain": 1, "total": 2}


@pytest.mark.asyncio
async def test_provider_escalation_skips_only_its_first_domain_permit(tmp_path):
    from searchio.net.ladder import ESCALATION_NO_WAIT

    settings = Settings(
        state_dir=tmp_path,
        cache_enabled=False,
        robots_policy="off",
        warm_pool_size=0,
        tier1_pool=False,
        tier1_async=False,
        sidecar_engine=False,
        sidecar_autostart=False,
        clearance_enabled=False,
        escalate_no_wait=True,
    )
    ladder = Ladder(settings)
    acquire_calls = []
    original_acquire = ladder.limiter.acquire

    async def acquire(*args):
        acquire_calls.append(args)
        return await original_acquire(*args)

    ladder.limiter.acquire = acquire
    body = "<html><body><p>" + "genuine product details " * 100 + "</p></body></html>"

    async def rendered(_tier, url, **_kw):
        return 200, {"content-type": "text/html"}, body, "text/html", url

    ladder._try_tier = rendered
    url = "https://challenge.example/product/12345"
    try:
        await ladder.fetch(url, force_tier=2, use_cache=False)
        assert len(acquire_calls) == 1  # an ordinary new request keeps pacing

        acquire_calls.clear()
        token = ESCALATION_NO_WAIT.set(True)
        try:
            result = await ladder.fetch(url, force_tier=2, use_cache=False)
        finally:
            ESCALATION_NO_WAIT.reset(token)
        assert result.status == 200 and acquire_calls == []
    finally:
        await ladder.close()


@pytest.mark.asyncio
async def test_discovery_failure_is_not_retried_by_browser_detail_fallback():
    class NoSearch:
        async def search(self, *_args, **_kw):
            raise AssertionError("failed discovery must not be retried in the same lookup")

    ctx = _ctx(None, router=NoSearch())
    ctx.extra["product_discovery_error"] = ProviderError("marketplace", "discovery failed")
    with pytest.raises(ProviderError, match="already failed"):
        await MarketplaceItems()._discover(Query(text="laptop"), ctx)


def test_engine_wire_query_caps_exclusions_without_relaxing_postfilter_scope():
    from searchio.providers.engines import _apply_operators

    q = Query(text="laptop", exclude_domains=[f"bad{i}.example" for i in range(12)])
    wired = _apply_operators(q)
    assert wired.count("-site:") == 4
    assert q.exclude_domains == [f"bad{i}.example" for i in range(12)]


@pytest.mark.asyncio
async def test_homepage_bounce_is_a_soft_wall_and_not_cached(tmp_path):
    class BounceLadder(Ladder):
        async def _try_tier(self, tier, url, **_kw):
            body = "<html><body><p>" + "homepage content " * 40 + "</p></body></html>"
            return 200, {"content-type": "text/html"}, body, "text/html", "https://shop.example/"

    lad = BounceLadder(Settings(
        state_dir=tmp_path, max_tier=0, warm_pool_size=0, robots_policy="off"
    ))
    try:
        with pytest.raises(Blocked) as caught:
            await lad.fetch("https://shop.example/product/123456")
        assert caught.value.reason == "soft_landing:homepage"
        assert lad.cache.get("https://shop.example/product/123456") is None
    finally:
        await lad.close()


@pytest.mark.asyncio
async def test_empty_plus_failed_detail_pages_are_incomplete_not_honest_empty():
    from searchio.models import Doc

    class Mixed(MarketplaceItems):
        async def _discover(self, q, ctx):
            return [
                Doc(url="https://www.amazon.com/dp/B09XS7JWHH", title="Sony WH-1000XM5"),
                Doc(url="https://www.bestbuy.com/site/sony/6505727.p", title="Sony WH-1000XM5"),
            ]

        async def _one(self, doc, ctx, **_kw):
            if "bestbuy" in doc.url:
                raise Blocked("http_403", vendor="cloudflare", status=403)
            return []

    with pytest.raises(ProviderError, match="no priced offers; 1 of 2"):
        await Mixed().find_items(
            Query(text="sony wh-1000xm5", intent="shopping"),
            _ctx(None, Settings(max_tier=1, items_timeout_s=1.0)),
        )
