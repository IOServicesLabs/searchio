"""Comprehensive tests for Waves 3-6 optimizations (#18-#100)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from searchio import _fastjson, embedded, extract, fastcli, fuse, leanread, paging, transcripts
from searchio.config import Settings
from searchio.engine import Engine
from searchio.models import Doc, FetchResult, Item, Price, Query, Transcript, TranscriptSegment
from searchio.net import blocks, charset, dnsrace, pdf, persona, ratelimit
from searchio.net.ladder import _header_charset, domain_of
from searchio.providers.apis import OpenAlex, PubMed
from searchio.providers.base import ProviderContext
from searchio.providers.engines import _clean, _is_self_redirect
from searchio.providers.marketplace import _url_locale_region, is_product_url
from searchio.providers.youtube import extract_initial_data
from searchio.router import RouteResult, Router, _drop_stale
from searchio.swarm.budget import Budget


# ── Wave 3: Extraction, embedded, PDF, charset, paging, leanread ────────────


def test_fast_article_markdown_tables_and_zero_copy_guard():
    html = (
        "<html><body><article><h1>Benchmark Summary</h1>"
        "<p>Connection pooling and C-speed HTML extraction reduce CPU and tail latency across large search pipelines.</p>"
        "<table><tr><th>Metric</th><th>Before</th><th>After</th></tr>"
        "<tr><td>Cache Hit</td><td>2.00 ms</td><td>0.013 ms</td></tr>"
        "<tr><td>Markdown</td><td>4.81 ms</td><td>0.79 ms</td></tr></table>"
        "<p>All measurements were captured across repeated warm iterations with zero regressions across the full suite.</p>"
        "</article></body></html>"
    )
    md = extract._fast_article_markdown(html)
    assert "| Metric | Before | After |" in md
    assert "| Cache Hit | 2.00 ms | 0.013 ms |" in md
    assert extract._fast_article_markdown("<html><body><div>No semantic container</div></body></html>") == ""


def test_amount_lru_cache_and_identity_for():
    assert extract._amount("1.299,00") == 1299.0
    assert extract._amount("1'234.50") == 1234.5
    assert extract._amount.cache_info().currsize >= 2
    assert extract.identity_for(brand="Sony", title="WH-1000XM5 Wireless") == "model:1000xm5"


def test_embedded_kflags_and_skip_non_state_scripts():
    assert embedded._kflags("saleprice") & 2
    assert embedded._kflags("originalprice") & 4
    html = (
        '<html><body><script>var analytics = 123; console.log("hi");</script>'
        '<script id="__NEXT_DATA__" type="application/json">'
        '{"items":[{"id":"1","name":"Espresso Grinder","price":"$299.00","url":"/p/grinder-1"},'
        '{"id":"2","name":"Pour Over Kettle","price":"$149.00","url":"/p/kettle-2"}]}'
        "</script></body></html>"
    )
    rows = embedded.listing_rows(html, "https://shop.test")
    assert len(rows) == 2
    assert {r["price"] for r in rows} == {299.0, 149.0}


def test_paging_idf_focus_passages_and_page_links_guard():
    text = (
        "Common intro words common words common words.\n\n"
        "Another paragraph with common words and generic overview.\n\n"
        "The BoringSSL JA4 fingerprint handshake resolves Cloudflare challenges cleanly."
    )
    passages, matched = paging.focus_passages(text, "common BoringSSL JA4 handshake", max_chars=400)
    assert matched >= 1
    assert "BoringSSL JA4" in passages
    assert paging.page_links("<html><body><p>no links</p></body></html>", "https://ex.test") == []


def test_leanread_pypi_rewrite():
    s = Settings(lean_read_pypi=True)
    targets = leanread.lean_targets("https://pypi.org/project/httpx/", s)
    assert targets and targets[0][0] == "https://pypi.org/pypi/httpx/json"
    title, md = targets[0][1](json.dumps({
        "info": {
            "name": "httpx",
            "version": "0.28.1",
            "summary": "The next generation HTTP client.",
            "requires_python": ">=3.8",
            "license": "BSD-3-Clause",
            "description": "Async HTTP/2 client for Python.",
        }
    }))
    assert "httpx 0.28.1" in title
    assert "Async HTTP/2 client" in md


def test_charset_utf8_fastpath_and_pdf_magic_precheck():
    charset._ON[0] = True
    try:
        assert charset.decode(b"hello utf8", "UTF-8", "text/html") == "hello utf8"
        assert charset.decode(b"\xef\xbb\xbfbom text", "utf-8", "text/html") == "bom text"
    finally:
        charset._ON[0] = False
    with pytest.raises(pdf.PdfUnreadable, match="not a PDF"):
        pdf.extract_text_isolated(b"<html>not a pdf</html>")


def test_blocks_compiled_regex_markers():
    v = blocks.classify(200, {"content-type": "text/html"}, "<html><title>Just a moment...</title><body></body></html>")
    assert v.blocked and "title:just a moment" in v.reason
    v2 = blocks.classify(200, {"content-type": "text/html"}, "<html><body>We couldn't find that item</body></html>")
    assert not v2.ok and v2.reason == "http_404"


# ── Wave 4: Persona, ladder caches, DNS qname, limiter, robots ──────────────


def test_persona_ladder_dns_and_limiter_optimizations():
    p1 = persona.for_domain("example.com", session="s1")
    p2 = persona.for_domain("example.com", session="s1")
    assert p1 is p2
    assert persona.by_name("chrome-win").platform == "Windows"
    assert persona.hints_for_ua(p1.ua)["sec-ch-ua-platform"] == f'"{p1.platform}"'

    assert domain_of("https://www.Example.COM:443/path?a=1") == "example.com"
    assert _header_charset("text/html; charset=UTF-8") == "utf-8"
    assert _header_charset("application/json") is None

    tid1, pkt1 = dnsrace._query("example.com")
    tid2, pkt2 = dnsrace._query("example.com")
    assert pkt1[2:] == pkt2[2:]  # cached qname suffix identical

    lim = ratelimit.DomainLimiter(rps=1.0, burst=1)
    assert lim.peek_wait("fresh.test") == 0.0
    lim.record_block("fresh.test")
    assert lim.peek_wait("fresh.test") > 0.0


# ── Wave 5: Fuse ASCII/length-bound/cache, engines, YouTube, Router ─────────


def test_fuse_fast_paths_and_youtube_fast_extract():
    assert fuse._fold_ascii("Hello WORLD 123") == "hello world 123"
    assert fuse._fold_ascii("Müller Café") == "muller cafe"
    assert fuse._jaccard_sets(frozenset({"a"}), frozenset({"a", "b", "c", "d", "e"}), min_threshold=0.82) == 0.0

    # engines fast helpers
    assert _clean("Plain text without tags") == "Plain text without tags"
    assert _is_self_redirect("https://github.com/org/repo") is False
    assert _is_self_redirect("https://duckduckgo.com/y.js?ad=1") is True

    # youtube fast extract_initial_data
    yt_html = '<html><script>var ytInitialData = {"contents": {"ok": true}};</script></html>'
    assert extract_initial_data(yt_html) == {"contents": {"ok": True}}

    # router _drop_stale skips undated cleanly without raising
    kept, dropped = _drop_stale([
        Doc(url="https://a.test/1", title="Undated", source="ddg"),
        Doc(url="https://a.test/2", title="Old", published="2020-01-01", source="bing"),
    ], "week")
    assert len(kept) == 1 and dropped == 1


# ── Wave 6: Models, PubMed, OpenAlex O(N), Budget, Transcripts, FastCLI, HTTP


async def test_pubmed_and_openalex_linear_abstract(tmp_path):
    class _Lad:
        async def fetch(self, url, **kw):
            if "esearch.fcgi" in url:
                return FetchResult(url=url, status=200, body=json.dumps({"esearchresult": {"idlist": ["12345678"]}}))
            if "esummary.fcgi" in url:
                return FetchResult(url=url, status=200, body=json.dumps({
                    "result": {
                        "12345678": {
                            "title": "Randomized trial of caffeine timing.",
                            "fulljournalname": "Sleep Medicine",
                            "pubdate": "2026 May",
                            "authors": [{"name": "Smith J"}],
                        }
                    }
                }))
            if "api.openalex.org" in url:
                return FetchResult(url=url, status=200, body=json.dumps({
                    "results": [{
                        "id": "https://openalex.org/W1",
                        "title": "Fast Index",
                        "abstract_inverted_index": {"fast": [0], "linear": [1], "slots": [2]},
                        "publication_year": 2026,
                    }]
                }))
            return FetchResult(url=url, status=404, body="")

    ctx = ProviderContext(ladder=_Lad(), settings=Settings(state_dir=tmp_path))
    pm_docs = await PubMed().search(Query(text="caffeine timing", intent="academic", k=5), ctx)
    assert len(pm_docs) == 1 and pm_docs[0].url == "https://pubmed.ncbi.nlm.nih.gov/12345678/"
    assert pm_docs[0].published == "2026-12-31"

    oa_docs = await OpenAlex().search(Query(text="fast index", intent="academic", k=5), ctx)
    assert len(oa_docs) == 1 and oa_docs[0].snippet == "fast linear slots"


def test_models_budget_transcripts_fastcli_and_batch_http(tmp_path, monkeypatch):
    # Cached Doc.domain / Item.domain + marketplace caches
    d = Doc(url="https://www.Example.org/a/b", title="t")
    assert d.domain == "example.org"
    it = Item(title="t", url="https://www.Shop.de/p/my-widget-99")
    assert it.domain == "shop.de"
    assert is_product_url(it.url) is True
    assert _url_locale_region(it.url) == "de"

    # Prompt-cache-aware Budget cost
    b = Budget(price_in=5.0, price_out=25.0)
    b.record(1_000_000, 0, cache_read_tokens=900_000)
    # 100k uncached ($0.50) + 900k cached at 10% ($0.45) = $0.95
    assert b.estimated_cost == pytest.approx(0.95)
    assert b.summary()["cache_read_tokens"] == 900_000

    # Timestamped transcript search
    tr = Transcript(
        video_id="dQw4w9WgXcQ",
        language="en",
        segments=[
            TranscriptSegment(start=10.0, end=15.0, text="Welcome to the talk"),
            TranscriptSegment(start=75.0, end=82.0, text="BoringSSL HTTP/2 pooling reduces handshake latency"),
            TranscriptSegment(start=82.0, end=88.0, text="by reusing TCP connections across requests"),
        ],
    )
    hits = transcripts.search_transcript(tr, "BoringSSL pooling latency")
    assert len(hits) == 1 and hits[0]["timestamp"] == "00:10" or hits[0]["timestamp"] == "01:15"
    assert "BoringSSL" in hits[0]["text"]

    # fastcli read & items parsers
    assert fastcli._parse_read(["https://example.com", "--json"]) == {"url": "https://example.com"}
    assert fastcli._parse_items(["coffee grinder", "-k", "5", "--json"]) == {"k": "5", "q": "coffee grinder"}

    # HTTP Server-Timing + /search_many + /read_many batch routes
    import searchio.server as srv

    class _FakeEng:
        s = Settings(state_dir=tmp_path)

        async def search_many(self, queries, **kw):
            return [RouteResult(docs=[Doc(url=f"https://ex.test/{i}", title=q)], used=["bing"]) for i, q in enumerate(queries)]

        async def read_many(self, urls):
            return [Doc(url=u, title="Read", text="Body text", fetched_via="http") for u in urls]

    monkeypatch.setattr(srv, "engine", lambda: _FakeEng())
    client = TestClient(srv.app)
    r1 = client.post("/search_many", json={"queries": ["q1", "q2"]})
    assert r1.status_code == 200 and r1.json()["count"] == 2
    assert "server-timing" in r1.headers
    r2 = client.post("/read_many", json={"urls": ["https://a.test", "https://b.test"]})
    assert r2.status_code == 200 and r2.json()["count"] == 2


def test_cache_concurrent_zstd_threads(tmp_path):
    """Regression: ZstdCompressor/ZstdDecompressor are not thread-safe; concurrent
    write-behind puts and cold reads across worker threads must never race."""
    from concurrent.futures import ThreadPoolExecutor

    from searchio.net.cache import Cache

    c = Cache(tmp_path / "zstd_threads.db", ttl_s=3600, compress=True, max_mb=10)
    assert c.compress is True

    def worker(tid: int) -> int:
        ok = 0
        for i in range(40):
            url = f"https://zstd.example/{tid}/{i}"
            payload = {"status": 200, "url": url, "body": f"thread-{tid}-item-{i} " + ("x" * 4096)}
            c.stage_pending(url, payload, verified_clean=True)
            c.put(url, payload, verified_clean=True)
            # Clear hot cache periodically to force zstd decompress across threads
            with c._mem_lock:
                c._hot.clear()
            got = c.get(url)
            assert got is not None and got["url"] == url
            ok += 1
        return ok

    with ThreadPoolExecutor(max_workers=12) as pool:
        counts = list(pool.map(worker, range(12)))
    assert sum(counts) == 12 * 40
    assert c.errors == 0
    c.close()
