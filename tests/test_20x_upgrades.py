"""Regression & performance tests for the 20x performance and search-ability upgrades."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from searchio import extract
from searchio.config import Settings
from searchio.engine import Engine, classify_intent, distill_keywords
from searchio.errors import Blocked, SidecarUnavailable
from searchio.fuse import fuse, rerank_docs
from searchio.models import Doc, FetchResult, Item, Price, Query, ResearchPlan, SubTask
from searchio.router import RouteResult
from searchio.net import blocks
from searchio.net.cache import CLASSIFIER_VERSION, Cache
from searchio.net.ladder import Ladder
from searchio.net.profiles import DomainStore
from searchio.providers.apis import GoogleNewsRSS, SearXNG, Wikipedia
from searchio.providers.base import ProviderContext
from searchio.providers.engines import (
    BraveHTML,
    Mojeek,
    parse_brave_html,
    parse_mojeek,
)
from searchio.providers.marketplace import MarketplaceItems, is_product_url
from searchio.providers.sitediscovery import (
    DirectSiteDiscovery,
    parse_llms_txt,
    parse_sitemap_xml,
)
from searchio.swarm.budget import Budget
from searchio.swarm.orchestrator import Orchestrator


# ── 1. Cache hot LRU, classifier-version skip, and StateBackend wiring ───────


def test_cache_hot_lru_and_cver_skip_reclassify(tmp_path, monkeypatch):
    calls = 0
    orig_classify = blocks.classify

    def spy_classify(*a, **kw):
        nonlocal calls
        calls += 1
        return orig_classify(*a, **kw)

    monkeypatch.setattr(blocks, "classify", spy_classify)

    c = Cache(tmp_path / "cache.sqlite", ttl_s=3600, compress=True)
    try:
        payload = {
            "url": "https://example.com/a",
            "final_url": "https://example.com/a",
            "status": 200,
            "body": "<html><body><p>" + ("Hello world " * 50) + "</p></body></html>",
            "content_type": "text/html",
        }
        c.put("https://example.com/a", payload, verified_clean=True)
        assert calls == 0

        # Hot LRU hit: zero classify, zero SQLite
        got = c.get("https://example.com/a")
        assert got is not None and got["status"] == 200
        assert calls == 0

        # Cold SQLite hit (clear hot LRU): cver == CLASSIFIER_VERSION -> skips classify
        c._hot.clear()
        got2 = c.get("https://example.com/a")
        assert got2 is not None
        assert calls == 0

        # Legacy row (cver = 0): still re-classified and self-heals walls
        c._hot.clear()
        with c._db.transaction():
            c._db.execute("UPDATE entries SET cver = 0")
        got3 = c.get("https://example.com/a")
        assert got3 is not None
        assert calls == 1
    finally:
        c.close()


def test_ladder_wires_memory_state_backend(tmp_path):
    lad = Ladder(Settings(
        _env_file=None, state_dir=tmp_path, state_backend="memory",
        warm_pool_size=0, sidecar_autostart=False,
    ))
    try:
        assert lad._state_backend is not None
        assert lad._state_backend.kind == "memory"
        lad.cache.put("https://mem.example/p", {"status": 200, "body": "ok"}, verified_clean=True)
        lad.cache._hot.clear()
        assert lad.cache.get("https://mem.example/p")["body"] == "ok"

        lad.profiles.record_item_yield("shop.example", 2, platform="shopify")
        lad.profiles._mem.clear()
        prof = lad.profiles.get("shop.example")
        assert prof.items_found == 1 and prof.store_platform == "shopify"
    finally:
        asyncio.run(lad.close())


# ── 2. Tier-1 via pooled Rust se-serve engine ────────────────────────────────


async def test_tier1_via_engine_routes_and_falls_back(tmp_path):
    class FakeEngineSidecar:
        binary = tmp_path / "se-serve"
        available = True

        def __init__(self, fail: bool = False):
            self.fail = fail
            self.calls = 0

        async def fetch(self, url, **kw):
            self.calls += 1
            if self.fail:
                raise SidecarUnavailable("down")
            return {
                "ok": True, "status": 200, "url": url,
                "content_type": "text/html",
                "html": "<html><body><p>" + ("Pooled BoringSSL engine body " * 20) + "</p></body></html>",
            }

        async def call(self, verb, params, **kw):
            return {"ok": True}

        async def close(self):
            pass

    sc = FakeEngineSidecar()
    lad = Ladder(
        Settings(
            _env_file=None, state_dir=tmp_path, sidecar_engine=True,
            tier1_via_engine=True, warm_pool_size=0, robots_policy="off",
        ),
        sidecar=sc,
    )
    try:
        status, _hdrs, body, _ct, final_url = await lad._tier1("https://shop.example/p/1")
        assert status == 200 and "Pooled BoringSSL" in body and final_url == "https://shop.example/p/1"
        assert sc.calls == 1
        assert lad.stats()["tiers"].get("tier1_via_engine") == 1
    finally:
        await lad.close()


# ── 3. Single-pass extraction, fast selectolax markdown, passage extraction ──


def test_single_pass_detail_and_fast_markdown_and_passages(monkeypatch):
    calls = 0
    orig = extract.embedded_items_from_html

    def spy(*a, **kw):
        nonlocal calls
        calls += 1
        return orig(*a, **kw)

    monkeypatch.setattr(extract, "embedded_items_from_html", spy)
    html = (
        "<html><head><title>Sony WH-1000XM5 Headphones</title></head><body>"
        "<div class='product-price'>$348.00</div></body></html>"
    )
    res = extract.extract_detail_page(html, "https://shop.example/product/sony-wh-1000xm5")
    assert res["stage"] == "detail_page"
    assert res["price"].amount == 348.0
    assert calls == 1  # embedded_items_from_html runs at most ONCE, never twice

    # Fast selectolax semantic-article markdown
    article = (
        "<html><body><nav>Menu</nav><article><h1>Distributed Consensus</h1>"
        + "".join(f"<p>Paragraph {i}: Raft consensus protocol achieves fault tolerance across replicas.</p>" for i in range(6))
        + "</article><footer>Footer</footer></body></html>"
    )
    md = extract._fast_article_markdown(article)
    assert "# Distributed Consensus" in md and "Raft consensus" in md and "Menu" not in md

    # Query-focused BM25 passage extraction
    long_doc = "\n\n".join(
        [f"Intro filler section {i} discussing unrelated background history and notes." * 5 for i in range(15)]
        + ["## Latency Optimization\n\nEnabling HTTP/2 multiplexing with BoringSSL cuts Tier-1 TLS latency by 8x."]
        + [f"Trailing boilerplate appendix {i} with legal disclaimers." * 5 for i in range(10)]
    )
    passages = extract.extract_passages(long_doc, "BoringSSL HTTP/2 TLS latency", max_chars=400)
    assert "BoringSSL" in passages and len(passages) <= 400


# ── 4. Quorum early-exit + item cache + clean-slug URLs + Shopify JSON ───────


def test_clean_slug_product_urls_accepted_categories_rejected():
    for ok_url in (
        "https://www.logitech.com/en-us/shop/p/mx-master-3s",
        "https://www.apple.com/shop/buy-mac/macbook-air",
        "https://www.nike.com/t/air-max-90/CN8490-002",
        "https://store.example.de/artikel/thinkpad-x1-carbon",
    ):
        assert is_product_url(ok_url), ok_url
    for bad_url in (
        "https://www.bestbuy.com/site/logitech/computer-accessories",
        "https://www.ebay.co.uk/shop/i5-16gb-laptop",
        "https://www.logitech.com/en-us/products",
        "https://shop.example.com/p/all",
    ):
        assert not is_product_url(bad_url), bad_url


async def test_find_items_quorum_early_exit_and_item_cache(tmp_path):
    """When 3 fast hosts return verified offers, a hung 4th host must NOT stall find_items."""
    fast_body = lambda name, p, u: (
        '<html><head><title>' + name + '</title></head><body>'
        '<script type="application/ld+json">'
        + json.dumps({
            "@type": "Product", "name": name, "url": u,
            "offers": {"@type": "Offer", "price": p, "priceCurrency": "USD", "url": u},
        })
        + "</script></body></html>"
    )

    class FakeLadder:
        session_id = "s1"
        profiles = DomainStore(tmp_path / "p.db")

        async def fetch(self, url, **kw):
            if "slow-hung.example" in url:
                await asyncio.sleep(10.0)
            p = 329 if "shop1" in url else (339 if "shop2" in url else 349)
            r = FetchResult(
                url=url, final_url=url, status=200,
                body=fast_body("Sony WH-1000XM5", p, url),
                content_type="text/html", tier=1, via="impersonate",
            )
            r._classified_ok = True
            return r

    cands = [
        Doc(url="https://shop1.example/product/sony-wh-1000xm5", title="Sony WH-1000XM5", source="ddg"),
        Doc(url="https://shop2.example/product/sony-wh-1000xm5", title="Sony WH-1000XM5", source="yahoo"),
        Doc(url="https://shop3.example/product/sony-wh-1000xm5", title="Sony WH-1000XM5", source="bing"),
        Doc(url="https://slow-hung.example/product/sony-wh-1000xm5", title="Sony WH-1000XM5", source="ddg"),
    ]

    class FakeRouter:
        _background: set = set()

        async def search(self, q, **kw):
            return SimpleNamespace(docs=cands, used=["ddg"], failed={}, skipped={})

    settings = Settings(
        _env_file=None, state_dir=tmp_path, items_timeout_s=15.0,
        items_quorum_grace_s=0.1, warm_pool_size=0, sidecar_autostart=False,
    )
    prov = MarketplaceItems(max_pages=4)
    ctx = ProviderContext(ladder=FakeLadder(), settings=settings, router=FakeRouter())

    t0 = time.perf_counter()
    items = await prov.find_items(Query(text="sony wh-1000xm5", intent="shopping", k=5), ctx)
    dt = time.perf_counter() - t0
    assert len(items) >= 3
    assert dt < 2.0, f"expected quorum early exit < 2s, took {dt:.2f}s"

    # Engine.find_items item-level cache hit
    eng = Engine(settings)
    calls = {"n": 0}
    real_prov = eng.registry.get("marketplace")

    async def fake_find(q, c):
        calls["n"] += 1
        return list(items)

    real_prov.find_items = fake_find  # type: ignore[method-assign]
    try:
        out1 = await eng.find_items("sony wh-1000xm5", k=5)
        out2 = await eng.find_items("Sony  WH-1000XM5", k=5)
        assert len(out1) >= 1 and len(out2) == len(out1)
        assert calls["n"] == 1  # second call served from item cache
    finally:
        await eng.close()


async def test_shopify_json_fast_path_and_multi_offer_comparison(tmp_path):
    profiles = DomainStore(tmp_path / "p.db")
    profiles.record_item_yield("brand.example", 1, platform="shopify")

    class FakeLadder:
        def __init__(self):
            self.profiles = profiles
            self.seen_urls: list[str] = []

        async def fetch(self, url, **kw):
            self.seen_urls.append(url)
            if url.endswith(".json"):
                return FetchResult(
                    url=url, final_url=url, status=200,
                    content_type="application/json", tier=0, via="http",
                    body=json.dumps({
                        "product": {
                            "title": "Acme Widget X9",
                            "vendor": "Acme",
                            "variants": [{"price": "79.99", "available": True, "sku": "X9-BLK"}],
                        }
                    }),
                )
            # Multi-offer comparison page
            r = FetchResult(
                url=url, final_url=url, status=200, content_type="text/html", tier=1,
                body=(
                    '<html><head><title>Compare Sony WH-1000XM5</title></head><body>'
                    '<script type="application/ld+json">'
                    + json.dumps([
                        {"@type": "Product", "name": "Sony WH-1000XM5", "url": "https://a.example/p/1",
                         "offers": {"price": "329", "priceCurrency": "EUR", "seller": {"name": "ShopA"}}},
                        {"@type": "Product", "name": "Sony WH-1000XM5", "url": "https://b.example/p/2",
                         "offers": {"price": "339", "priceCurrency": "EUR", "seller": {"name": "ShopB"}}},
                    ])
                    + "</script></body></html>"
                ),
            )
            r._classified_ok = True
            return r

    lad = FakeLadder()
    prov = MarketplaceItems()
    ctx = ProviderContext(ladder=lad, settings=Settings(_env_file=None, state_dir=tmp_path))

    # Shopify .json fast-path hits directly
    sh = await prov._one(
        Doc(url="https://brand.example/products/acme-widget-x9", title="Acme Widget X9", source="ddg"),
        ctx, query="acme widget x9",
    )
    assert len(sh) == 1 and sh[0].price.amount == 79.99 and sh[0].meta["extraction"] == "shopify_json"
    assert lad.seen_urls[0].endswith(".json")

    # Multi-offer comparison page harvests all matching offers instead of returning []
    comp = await prov._one(
        Doc(url="https://pricecheck.de/compare/12345678/sony-wh-1000xm5.html",
            title="Sony WH-1000XM5", source="yahoo"),
        ctx, query="sony wh-1000xm5", default_currency="EUR",
    )
    assert len(comp) == 2 and {it.price.amount for it in comp} == {329.0, 339.0}


# ── 5. Independent providers, locale Wikipedia, DirectSiteDiscovery ──────────


def test_parsers_brave_mojeek_llms_sitemap():
    brave_html = (
        '<div class="snippet" data-type="web">'
        '<a class="heading-serpresult" href="https://docs.rs/tokio"><span class="title">Tokio Docs</span></a>'
        '<p class="snippet-description">Async runtime for Rust.</p></div>'
    )
    assert parse_brave_html(brave_html, 5)[0][:2] == ("https://docs.rs/tokio", "Tokio Docs")

    mojeek_html = (
        '<ul class="results-standard"><li>'
        '<a class="title" href="https://sqlite.org/wal.html">SQLite WAL</a>'
        '<p class="s">Write-Ahead Logging mode.</p></li></ul>'
    )
    assert parse_mojeek(mojeek_html, 5)[0][:2] == ("https://sqlite.org/wal.html", "SQLite WAL")

    llms = "# Docs\n- [Auth Guide](/docs/auth): OAuth2 and session cookies\n- [Billing](https://ex.io/billing) - Invoices"
    entries = parse_llms_txt(llms, "https://ex.io")
    assert len(entries) == 2 and entries[0][0] == "https://ex.io/docs/auth"

    sm = "<urlset><url><loc>https://ex.io/blog/postgres-vacuum</loc><lastmod>2026-12-01</lastmod></url></urlset>"
    sm_rows = parse_sitemap_xml(sm)
    assert len(sm_rows) == 1 and sm_rows[0][3] == "2026-12-01"


async def test_locale_wikipedia_google_news_searxng_and_site_discovery(tmp_path):
    seen: list[str] = []

    class FakeLadder:
        async def fetch(self, url, **kw):
            seen.append(url)
            if "de.wikipedia.org" in url:
                return FetchResult(
                    url=url, status=200, content_type="application/json",
                    body=json.dumps({"query": {"search": [{"title": "Wärmepumpe", "snippet": "Heizung"}]}}),
                )
            if "news.google.com" in url:
                return FetchResult(
                    url=url, status=200, content_type="application/xml",
                    body="<rss><channel><item><title>AI Chip Launch</title>"
                         "<link>https://news.example/chip</link>"
                         "<pubDate>Mon, 28 Dec 2026 12:00:00 GMT</pubDate></item></channel></rss>",
                )
            if "searx.local" in url:
                return FetchResult(
                    url=url, status=200, content_type="application/json",
                    body=json.dumps({"results": [{"url": "https://r.example/1", "title": "SearX Hit", "content": "desc"}]}),
                )
            if url.endswith("/llms.txt"):
                return FetchResult(
                    url=url, status=200, content_type="text/plain",
                    body="- [Postgres Indexes](/docs/postgres-gin): GIN index tuning guide\n",
                )
            return FetchResult(url=url, status=404, body="")

    s = Settings(_env_file=None, state_dir=tmp_path, searxng_urls="https://searx.local")
    ctx = ProviderContext(ladder=FakeLadder(), settings=s)

    wiki = await Wikipedia().search(Query(text="Wärmepumpe", locale="de-DE", region="de"), ctx)
    assert wiki and wiki[0].url.startswith("https://de.wikipedia.org/")

    gnews = await GoogleNewsRSS().search(Query(text="AI chip", intent="news", freshness="week"), ctx)
    assert gnews and gnews[0].published == "2026-12-28"

    sx = await SearXNG().search(Query(text="rust async"), ctx)
    assert sx and sx[0].title == "SearX Hit"

    sd = await DirectSiteDiscovery().search(Query(text="postgres gin index", domains=["docs.example.com"]), ctx)
    assert sd and sd[0].url == "https://docs.example.com/docs/postgres-gin"


# ── 6. Query intelligence, BM25F hybrid reranking, search_and_read, archive ──


def test_query_intelligence_and_hybrid_rerank():
    assert classify_intent("TypeError: cannot unpack non-iterable in python asyncio") == "code"
    assert classify_intent("arxiv meta-analysis transformer scaling paper") == "academic"
    assert classify_intent("where to buy sony wh-1000xm5 best price") == "shopping"
    assert len(distill_keywords("can you please explain how postgres vacuum prevents transaction id wraparound").split()) <= 6

    docs = [
        Doc(url="https://spam.example/1", title="Generic news homepage", snippet="latest updates", score=0.05),
        Doc(url="https://docs.example/wh1000xm5", title="Sony WH-1000XM5 Specs", snippet="Full specs for WH1000XM5 headphones", score=0.03),
    ]
    ranked = rerank_docs("sony wh-1000xm5 specs", docs)
    assert ranked[0].url == "https://docs.example/wh1000xm5"


async def test_search_and_read_and_wayback_fallback(tmp_path):
    s = Settings(
        _env_file=None, state_dir=tmp_path, warm_pool_size=0,
        sidecar_autostart=False, archive_fallback=True,
    )
    eng = Engine(s)
    try:
        eng.search = AsyncMock(return_value=SimpleNamespace(
            docs=[Doc(url="https://docs.example/guide", title="Guide", snippet="...", source="ddg")],
            used=["ddg"], failed={}, elapsed_ms=10,
        ))
        eng.read_many = AsyncMock(return_value=[
            Doc(
                url="https://docs.example/guide",
                title="Guide",
                text=("Irrelevant intro paragraph. " * 40) + "\n\n"
                     + "Key fact: BoringSSL HTTP/2 pooling reduces handshake latency by 8x.\n\n"
                     + ("Trailing appendix text. " * 40),
                fetched_via="http",
            )
        ])
        res = await eng.search_and_read("BoringSSL HTTP/2 latency", read_top_k=1, max_passage_chars=300)
        assert res.docs[0].meta.get("passages") is True
        assert "BoringSSL" in res.docs[0].text and len(res.docs[0].text) <= 300

        # Wayback archive fallback when origin raises Blocked
        async def fake_fetch(url, **kw):
            if "archive.org/wayback/available" in url:
                return FetchResult(
                    url=url, status=200, content_type="application/json",
                    body=json.dumps({"archived_snapshots": {"closest": {
                        "available": True, "url": "https://web.archive.org/web/2026/https://walled.example/art",
                        "timestamp": "20261201",
                    }}}),
                )
            if "web.archive.org" in url:
                return FetchResult(
                    url=url, status=200, content_type="text/html",
                    body="<html><head><title>Archived</title></head><body><article><h1>Archived</h1>"
                         + "".join(
                             f"<p>Saved real article body paragraph {i} with distinct technical facts about distributed systems.</p>"
                             for i in range(6)
                         )
                         + "</article></body></html>",
                )
            raise Blocked("http_403", "cloudflare", 403)

        eng.ladder.fetch = fake_fetch  # type: ignore[method-assign]
        doc = await eng.read("https://walled.example/art")
        assert doc.fetched_via == "wayback" and "Saved real article body" in doc.text
    finally:
        await eng.close()


# ── 7. Swarm recon, worker_model tiering, shared sibling reads, streaming ────


async def test_swarm_recon_worker_model_shared_reads_and_streaming(tmp_path):
    models_seen: list[str] = []
    plan_prompts: list[str] = []
    read_calls = {"n": 0}
    events: list[tuple[str, dict]] = []

    class FakeStream:
        def __init__(self):
            self._deltas = ["Hello ", "world!"]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        @property
        def text_stream(self):
            async def _gen():
                for d in self._deltas:
                    yield d
            return _gen()

        async def get_final_message(self):
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="Hello world!")],
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=50, output_tokens=10),
            )

    class FakeClient:
        class _Msgs:
            async def create(self, **kw):
                models_seen.append(kw["model"])
                if kw.get("output_config", {}).get("format"):
                    plan_prompts.append(kw["messages"][0]["content"])
                    return SimpleNamespace(
                        content=[SimpleNamespace(type="text", text=json.dumps({
                            "interpretation": "test",
                            "subtasks": [
                                {"id": "s1", "objective": "Angle A", "intent": "web", "queries": ["q1"], "success_criteria": "ok"},
                                {"id": "s2", "objective": "Angle B", "intent": "web", "queries": ["q2"], "success_criteria": "ok"},
                            ],
                        }))],
                        stop_reason="end_turn",
                        usage=SimpleNamespace(input_tokens=40, output_tokens=30),
                    )
                # Worker turn 1: read same URL; turn 2: submit_report
                if len(kw["messages"]) == 1:
                    return SimpleNamespace(
                        content=[SimpleNamespace(type="tool_use", id="tu1", name="read_page",
                                                 input={"url": "https://shared.example/doc"})],
                        stop_reason="tool_use",
                        usage=SimpleNamespace(input_tokens=30, output_tokens=15),
                    )
                return SimpleNamespace(
                    content=[SimpleNamespace(type="tool_use", id="tu2", name="submit_report",
                                             input={"summary": "done", "findings": [], "gaps": []})],
                    stop_reason="tool_use",
                    usage=SimpleNamespace(input_tokens=30, output_tokens=15),
                )

            def stream(self, **kw):
                models_seen.append(kw["model"])
                return FakeStream()

        messages = _Msgs()

    s = Settings(
        _env_file=None, state_dir=tmp_path, warm_pool_size=0, sidecar_autostart=False,
        model="claude-opus-5", worker_model="claude-haiku-4-5",
        swarm_recon=True, worker_concurrency=1,
    )
    eng = Engine(s)
    eng.search = AsyncMock(return_value=SimpleNamespace(
        docs=[Doc(url="https://recon.example/1", title="Recon Title", snippet="Recon facts", source="ddg")],
        used=["ddg"], failed={},
    ))

    async def fake_read(url):
        read_calls["n"] += 1
        return Doc(url=url, title="Shared", text="Shared article content.", fetched_via="http")

    eng.read = fake_read  # type: ignore[method-assign]
    try:
        orch = Orchestrator(eng, FakeClient(), progress=lambda e, d: events.append((e, d)))
        res = await orch.run("What is new in distributed search?")
        assert "Recon Title" in plan_prompts[0]
        assert "claude-haiku-4-5" in models_seen and "claude-opus-5" in models_seen
        assert read_calls["n"] == 1  # second worker reused shared_reads instead of re-fetching
        assert any(e == "synth_delta" for e, _ in events)
        assert res.answer == "Hello world!"
    finally:
        await eng.close()


# ── Round-2 10x Upgrades ─────────────────────────────────────────────────────


async def test_sitediscovery_sitemap_index_gzip_feeds_and_manifest_cache(tmp_path):
    import gzip as _gzip
    from searchio.providers.sitediscovery import DirectSiteDiscovery, clear_manifest_cache

    clear_manifest_cache()
    calls: list[str] = []

    index_xml = (
        '<?xml version="1.0"?><sitemapindex>'
        '<sitemap><loc>https://docs.acme.test/sitemap-images.xml</loc></sitemap>'
        '<sitemap><loc>https://docs.acme.test/sitemap-docs.xml.gz</loc></sitemap>'
        '</sitemapindex>'
    )
    child_xml = (
        '<?xml version="1.0"?><urlset>'
        '<url><loc>https://docs.acme.test/guide/http2-connection-pooling</loc><lastmod>2026-12-01</lastmod></url>'
        '<url><loc>https://docs.acme.test/guide/billing-faq</loc></url>'
        '</urlset>'
    )
    gz_bytes = _gzip.compress(child_xml.encode("utf-8"))
    rss_xml = (
        '<rss><channel><item><title>Release 2.5 HTTP/2 Pooling</title>'
        '<link>https://docs.acme.test/news/release-2-5</link>'
        '<description>Major pooling upgrade</description></item></channel></rss>'
    )

    class _Lad:
        async def fetch(self, url, **kw):
            calls.append(url)
            if url.endswith("/robots.txt"):
                return FetchResult(url=url, status=200, body="Sitemap: https://docs.acme.test/sitemap.xml\n")
            if url.endswith("/sitemap.xml"):
                return FetchResult(url=url, status=200, body=index_xml)
            if url.endswith("/sitemap-docs.xml.gz"):
                return FetchResult(url=url, status=200, body=gz_bytes.decode("latin-1"))
            if url.endswith("/feed.xml"):
                return FetchResult(url=url, status=200, body=rss_xml)
            return FetchResult(url=url, status=404, body="")

    prov = DirectSiteDiscovery()
    ctx = ProviderContext(ladder=_Lad(), settings=Settings(state_dir=tmp_path))
    docs1 = await prov.search(
        Query(text="http2 connection pooling", intent="news", freshness="week", domains=["docs.acme.test"], k=5),
        ctx,
    )
    urls1 = [d.url for d in docs1]
    assert "https://docs.acme.test/guide/http2-connection-pooling" in urls1
    assert "https://docs.acme.test/news/release-2-5" in urls1
    first_call_count = len(calls)

    # Second search on same domain hits in-memory manifest cache (0 extra network calls!)
    docs2 = await prov.search(
        Query(text="billing faq", intent="news", freshness="week", domains=["docs.acme.test"], k=5),
        ctx,
    )
    assert any("billing-faq" in d.url for d in docs2)
    assert len(calls) == first_call_count
    clear_manifest_cache()


async def test_storefront_shopify_suggest_and_woocommerce_store_api(tmp_path):
    from searchio.net.profiles import DomainStore
    from searchio.providers.marketplace import MarketplaceItems

    profiles = DomainStore(tmp_path / "p.sqlite3")
    profiles.record_item_yield("beans.example", 2, platform="shopify")
    profiles.record_item_yield("roast.example", 2, platform="woocommerce")

    class _Lad:
        def __init__(self):
            self.profiles = profiles
            self.urls: list[str] = []

        async def fetch(self, url, **kw):
            self.urls.append(url)
            if "beans.example/search/suggest.json" in url:
                return FetchResult(
                    url=url, status=200, content_type="application/json",
                    body=json.dumps({
                        "resources": {"results": {"products": [{
                            "title": "Fellow Ode Gen 2 Grinder",
                            "url": "/products/fellow-ode-gen-2",
                            "price": "345.00",
                            "available": True,
                            "vendor": "Fellow",
                        }]}}
                    }),
                )
            if "roast.example/wp-json/wc/store/v1/products" in url:
                return FetchResult(
                    url=url, status=200, content_type="application/json",
                    body=json.dumps([{
                        "name": "Fellow Ode Gen 2 Grinder",
                        "permalink": "https://roast.example/product/fellow-ode-gen-2/",
                        "is_in_stock": True,
                        "sku": "ODE-G2",
                        "prices": {"price": "32900", "currency_code": "USD", "currency_minor_unit": 2},
                    }]),
                )
            return FetchResult(url=url, status=404, body="")

    lad = _Lad()
    mp = MarketplaceItems()
    try:
        items = await mp.find_items(
            Query(text="Fellow Ode Gen 2 Grinder", intent="shopping", domains=["beans.example", "roast.example"], k=2),
            ProviderContext(ladder=lad, settings=Settings(state_dir=tmp_path)),
        )
        assert len(items) == 2
        extractions = {it.meta.get("extraction") for it in items}
        assert extractions == {"shopify_suggest", "woocommerce_api"}
        prices = sorted(it.price.amount for it in items)
        assert prices == [329.0, 345.0]
    finally:
        profiles.close()


async def test_serp_snippet_ranking_and_zero_fetch_fallback(tmp_path):
    from searchio.providers.marketplace import MarketplaceItems, _rank_candidates

    # Snippet-priced candidate should rank ahead of unpriced candidate on same health tier
    cands = [
        Doc(url="https://shop-a.example/p/sony-wh-1000xm5", title="Sony WH-1000XM5", snippet="Great headphones", source="bing"),
        Doc(url="https://shop-b.example/p/sony-wh-1000xm5", title="Sony WH-1000XM5", snippet="In stock $348.00", source="bing"),
    ]
    ctx = ProviderContext(ladder=object(), settings=Settings(state_dir=tmp_path, items_snippet_fallback=True))
    ranked = _rank_candidates(cands, ctx, frozenset({"sony", "xm5"}))
    assert ranked[0].url == "https://shop-b.example/p/sony-wh-1000xm5"

    # When detail page blocks and items_snippet_fallback=True, emit unverified snippet offer
    class _BlockedLad:
        async def fetch(self, url, **kw):
            raise Blocked("http_403", "cloudflare", 403)

    class _FakeRouter:
        async def search(self, q, **kw):
            return RouteResult(docs=[cands[1]])

    mp = MarketplaceItems()
    items = await mp.find_items(
        Query(text="Sony WH-1000XM5", intent="shopping", k=3),
        ProviderContext(
            ladder=_BlockedLad(),
            settings=Settings(state_dir=tmp_path, items_snippet_fallback=True),
            router=_FakeRouter(),
        ),
    )
    assert len(items) == 1
    assert items[0].price.amount == 348.0
    assert items[0].verified is False
    assert items[0].meta.get("extraction") == "serp_snippet"


async def test_query_decompose_and_relax_query(tmp_path):
    from searchio.engine import decompose_query, relax_query

    assert decompose_query("Redis vs Valkey latency benchmark 2026") == [
        "Redis latency benchmark 2026",
        "Valkey latency benchmark 2026",
    ]
    assert decompose_query("Compare PostgreSQL and DuckDB analytics") == [
        "PostgreSQL",
        "DuckDB analytics",
    ]
    assert relax_query('"obscure exact quoted phrase" 2026') == "obscure exact quoted phrase 2026"

    seen: list[str] = []
    eng = Engine(Settings(state_dir=tmp_path, warmup_on_start=False, query_decompose=True))

    async def fake_route(q, **kw):
        seen.append(q.text)
        return RouteResult(
            docs=[Doc(url=f"https://ex.test/{len(seen)}", title=q.text, snippet=q.text, source="bing")],
            used=["bing"],
        )

    eng.router.search = fake_route  # type: ignore[method-assign]
    try:
        res = await eng.search("Redis vs Valkey latency benchmark 2026", k=6)
        assert len(seen) == 3
        assert "Redis latency benchmark 2026" in seen
        assert "Valkey latency benchmark 2026" in seen
        assert len(res.docs) == 3
    finally:
        await eng.close()


async def test_swarm_worker_search_and_read_tool_and_shared_reads(tmp_path):
    from searchio.swarm.tools import ToolBridge, tool_defs

    assert any(t["name"] == "search_and_read" for t in tool_defs())
    shared: dict[str, Doc] = {}

    class _FakeEng:
        s = Settings(state_dir=tmp_path)

        async def search_and_read(self, text, **kw):
            return RouteResult(
                docs=[
                    Doc(
                        url="https://docs.example/pool",
                        title="HTTP/2 Pooling",
                        text="Pooled BoringSSL keeps connections warm across requests.",
                        source="brave_html",
                    )
                ],
                used=["brave_html"],
            )

    bridge = ToolBridge(_FakeEng(), subtask_id="s1", shared_reads=shared)
    out, is_err = await bridge.dispatch("search_and_read", {"query": "HTTP/2 pooling", "intent": "web"})
    assert not is_err
    assert "Pooled BoringSSL" in out
    assert "https://docs.example/pool" in shared


async def test_deep_search_speculative_parallel_pagination(tmp_path):
    from searchio.deepsearch import deep_search

    def _page_html(p: int) -> str:
        items = [
            {"id": f"item-{p}-{i}", "name": f"Cabin {p}-{i}", "price": 100 + p * 10 + i,
             "url": f"https://stay.test/room/{p}-{i}"}
            for i in range(3)
        ]
        nxt = f'<a rel="next" href="https://stay.test/search?page={p + 1}">Next</a>' if p < 4 else ""
        return (
            f'<html><body>{nxt}'
            f'<script id="__NEXT_DATA__" type="application/json">{json.dumps({"items": items})}</script>'
            f'</body></html>'
        )

    in_flight = {"cur": 0, "peak": 0}

    class _FakeEng:
        s = Settings(
            state_dir=tmp_path,
            deep_search_page_delay_s=0.0,
            deep_search_detail_delay_s=0.0,
            deep_search_parallel_pages=True,
            max_tier=1,
        )

        async def fetch(self, url, **kw):
            in_flight["cur"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["cur"])
            await asyncio.sleep(0.05)
            in_flight["cur"] -= 1
            p = 1
            if "page=" in url:
                p = int(url.split("page=")[1].split("&")[0])
            return FetchResult(url=url, final_url=url, status=200, body=_page_html(p), via="http")

    out = await deep_search(_FakeEng(), "https://stay.test/search?page=1", max_pages=4, detail=0)
    assert out["ok"] is True
    assert len(out["pages"]) == 4
    assert len(out["rows"]) == 12
    # Pages 2, 3, 4 ran in parallel (peak concurrency >= 2)
    assert in_flight["peak"] >= 2


def test_fastjson_roundtrip_and_bounded_blocks_classify():
    from searchio import _fastjson
    from searchio.net.blocks import classify

    payload = {"k": "v", "nums": [1, 2, 3], "nested": {"ok": True}}
    assert _fastjson.loads(_fastjson.dumps_bytes(payload)) == payload
    assert _fastjson.loads(_fastjson.dumps(payload)) == payload

    big_ok = "<html><head><title>Healthy Product Page</title></head><body>" + ("<p>Real spec content. </p>" * 30000) + "</body></html>"
    v = classify(200, {"content-type": "text/html"}, big_ok)
    assert v.ok is True and v.blocked is False
