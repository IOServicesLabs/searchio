"""Phase 5 regression tests: multi-IP RESOLVE grouping, Tier-1 header streaming,
fast charset detection, Cache size_bytes & zstd + write-behind, DomainStore
batching, rolling Swarm prompt cache, linear HTML stripping, bounded raw_decode,
transcript caching, anonymous Facebook scroll skip, and lightweight StackExchange."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import http.server
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from searchio import deepsearch, embedded, extract, leanread, paging, sitedata, transcripts
from searchio.config import Settings
from searchio.engine import Engine
from searchio.models import SubTask
from searchio.net import charset as charset_mod
from searchio.net.cache import Cache
from searchio.net.ladder import Ladder, _with_resolve_eviction
from searchio.net.profiles import DomainStore
from searchio.providers.facebook import FacebookMarketplace
from searchio.swarm.budget import Budget
from searchio.swarm.worker import Worker


def test_resolve_eviction_groups_multi_ip_and_skips_unchanged():
    from curl_cffi import CurlOpt

    pins: OrderedDict[str, str] = OrderedDict()
    # Multi-IP list grouped into one multi-address entry with a single removal
    opts = _with_resolve_eviction(
        pins,
        {CurlOpt.RESOLVE: ["cdn.example:443:1.1.1.1", "cdn.example:443:2.2.2.2"]},
    )
    assert opts[CurlOpt.RESOLVE] == ["-cdn.example:443", "cdn.example:443:1.1.1.1,2.2.2.2"]

    # Unchanged IP set does not re-emit eviction/add churn
    opts2 = _with_resolve_eviction(
        pins,
        {CurlOpt.RESOLVE: ["cdn.example:443:1.1.1.1", "cdn.example:443:2.2.2.2"]},
    )
    assert CurlOpt.RESOLVE not in opts2

    # Rotated IP set re-emits a single removal + new multi-IP entry
    opts3 = _with_resolve_eviction(
        pins,
        {CurlOpt.RESOLVE: ["cdn.example:443:3.3.3.3", "cdn.example:443:4.4.4.4"]},
    )
    assert opts3[CurlOpt.RESOLVE] == ["-cdn.example:443", "cdn.example:443:3.3.3.3,4.4.4.4"]


async def test_tier1_async_streams_and_aborts_large_binary_at_headers(tmp_path):
    bytes_sent = {"n": 0}

    class _BigImgHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(20 * 1024 * 1024))
            self.end_headers()
            try:
                for _ in range(320):
                    self.wfile.write(b"\x00" * 65536)
                    self.wfile.flush()
                    bytes_sent["n"] += 65536
                    time.sleep(0.01)
            except OSError:
                pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _BigImgHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    lad = Ladder(Settings(state_dir=str(tmp_path), tier1_async=True, respect_robots=False))
    try:
        t0 = time.perf_counter()
        with pytest.raises(Exception, match="not_html:image/png"):
            await lad.fetch(f"http://127.0.0.1:{srv.server_address[1]}/huge.png", force_tier=1, use_cache=False)
        assert (time.perf_counter() - t0) < 1.0
        # Aborted at headers well before transferring 20 MiB
        assert bytes_sent["n"] < 2 * 1024 * 1024
    finally:
        await lad.close()
        srv.shutdown()
        srv.server_close()


def test_charset_cache_size_bytes_and_profiles_batching(tmp_path):
    # Charset 16 KB slice decodes 250 KB CP1252 accurately without scanning 256 KB
    import charset_normalizer

    seen_lens: list[int] = []
    orig_from_bytes = charset_normalizer.from_bytes

    def _spy(data, *a, **kw):
        seen_lens.append(len(data))
        return orig_from_bytes(data, *a, **kw)

    old_on = charset_mod._ON[0]
    charset_mod._ON[0] = True
    charset_normalizer.from_bytes = _spy
    try:
        raw = ("<html><body>" + ("<p>Caf\xe9 F-150 \u2013 $45,000</p>" * 8000) + "</body></html>").encode("cp1252")
        assert len(raw) > 200_000
        out = charset_mod.decode(raw, "", "text/html")
        assert seen_lens == [16 * 1024]
        assert "Caf\u00e9" in out and "\u2013" in out
    finally:
        charset_normalizer.from_bytes = orig_from_bytes
        charset_mod._ON[0] = old_on

    # Cache stores size_bytes, compresses, supports stage_pending, and evicts cleanly
    c = Cache(tmp_path / "cache.sqlite", ttl_s=60, compress=True, max_mb=1)
    try:
        c.stage_pending("https://a.test/pending", {"v": 1})
        assert c.get("https://a.test/pending") == {"v": 1}
        c.put("https://a.test/big", {"body": "Ford F-150 FX4 " * 500})
        row = c._db.execute("SELECT size_bytes FROM entries").fetchone()
        assert row is not None and row[0] > 0
        assert c.get("https://a.test/big")["body"].startswith("Ford F-150 FX4")
    finally:
        c.close()

    # DomainStore batches repeat non-structural record_success writes and flushes on close()
    p = tmp_path / "profiles.sqlite"
    ds = DomainStore(p)
    try:
        ds.record_success("dealer.example", 0)  # first sighting writes immediately
        for _ in range(5):
            ds.record_success("dealer.example", 0)
        assert ds.get("dealer.example").successes == 6
        assert "dealer.example" in ds._dirty
    finally:
        ds.close()

    ds2 = DomainStore(p)
    try:
        assert ds2.get("dealer.example").successes == 6
    finally:
        ds2.close()


async def test_swarm_rolling_message_cache_and_non_busting_force_submit(tmp_path):
    seen = []

    class AsyncAnthropic:
        class _Msgs:
            async def create(self, **kw):
                # Snapshot deep copy of messages/tools/system so we inspect exact wire payload
                seen.append({
                    "system": kw["system"],
                    "tools": [t["name"] for t in kw["tools"]],
                    "messages": json.loads(json.dumps(kw["messages"], default=str)),
                    "tool_choice": kw.get("tool_choice"),
                })
                turn = len(seen)
                if turn == 1:
                    return SimpleNamespace(
                        content=[SimpleNamespace(type="tool_use", id="tu1", name="web_search", input={"query": "f150"})],
                        stop_reason="tool_use",
                        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
                    )
                if turn == 2:
                    return SimpleNamespace(
                        content=[SimpleNamespace(type="tool_use", id="tu2", name="web_search", input={"query": "fx4"})],
                        stop_reason="tool_use",
                        usage=SimpleNamespace(input_tokens=200, output_tokens=20),
                    )
                return SimpleNamespace(
                    content=[SimpleNamespace(
                        type="tool_use", id="tu3", name="submit_report",
                        input={"summary": "ok", "findings": [], "gaps": []},
                    )],
                    stop_reason="tool_use",
                    usage=SimpleNamespace(input_tokens=250, output_tokens=30),
                )

        messages = _Msgs()

    eng = Engine(Settings(state_dir=tmp_path, sidecar_autostart=False))
    eng.search = AsyncMock(return_value=SimpleNamespace(docs=[], used=[], failed={}))
    try:
        budget = Budget(max_tool_calls_per_worker=2)
        rep = await Worker(eng, AsyncAnthropic(), SubTask(id="s1", objective="f150"), budget, model="claude-opus-5").run()
        assert rep.summary == "ok"
        assert len(seen) == 3
        # Turn 2 user tool_result has rolling cache_control
        assert seen[1]["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        # Turn 3 (_force_submit attempt 1) keeps ALL tools + cached system intact so cache is NOT busted
        assert len(seen[2]["tools"]) > 1 and seen[2]["tool_choice"] == {"type": "tool", "name": "submit_report"}
        assert isinstance(seen[2]["system"], list) and seen[2]["system"][0]["cache_control"] == {"type": "ephemeral"}
        # Previous turn's rolling breakpoint was cleared when Turn 2's tool_result got marked
        assert "cache_control" not in seen[2]["messages"][2]["content"][-1]
        assert seen[2]["messages"][4]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    finally:
        await eng.close()


def test_linear_strip_bounded_decode_price_meta_and_lightweight_stack_html():
    # Unclosed <script> tags stay O(N) fast (not quadratic)
    unclosed = ("<script>var a=1;" * 400) + "<p>Visible article text.</p>"
    t0 = time.perf_counter()
    cleaned = extract._strip_block_tags(unclosed, extract._NOISE_OPEN)
    assert (time.perf_counter() - t0) * 1000 < 20.0
    assert "Visible article text." in cleaned

    # Head-scoped price_from_meta skips scanning multi-MB bodies without itemprop
    big_plain = "<html><head><title>Plain</title></head><body>" + ("<p>hello</p>" * 100_000) + "</body></html>"
    t0 = time.perf_counter()
    assert extract.price_from_meta(big_plain).amount is None
    assert (time.perf_counter() - t0) * 1000 < 20.0

    # Lightweight _stack_html preserves fenced code blocks and paragraphs without trafilatura
    se = "<p>Use <code>asyncio.gather</code>:</p><pre><code>await asyncio.gather(a, b)</code></pre>"
    md = leanread._stack_html(se)
    assert "`asyncio.gather`" in md and "```\nawait asyncio.gather(a, b)\n```" in md

    # detail_facts extracts capacity/rating/price cleanly without calling to_markdown
    detail_html = (
        "<html><head><title>2023 Cabin</title></head><body>"
        "<p>4 guests · 2 bedrooms · 2 baths · rated 4.92 out of 5 (128 reviews)</p>"
        "<p>Total before taxes: $420</p></body></html>"
    )
    facts = deepsearch.detail_facts(detail_html, "https://stay.example/rooms/1")
    assert facts["guests"] == 4 and facts["bedrooms"] == 2 and facts["rating"] == 4.92 and facts["reviews"] == 128

    # Single-pass paging._scan_paging_keys finds cursors and next URL
    blobs = [("state", {"pagination": {"cursors": ["c1", "c2"], "nextPageUrl": "/s?page=2", "totalPages": 5}})]
    cands = paging.next_pages("", "https://shop.example/s?cursor=c1", data=blobs, rows_on_page=20, more_expected=True)
    assert any("cursor=c2" in c["url"] for c in cands)
    assert any("page=2" in c["url"] for c in cands)


async def test_facebook_anonymous_skips_scroll_and_transcript_reuses_cache(monkeypatch):
    # Anonymous FacebookMarketplace skips _scroll
    fb = FacebookMarketplace()
    scrolled = []
    fb._scroll = AsyncMock(side_effect=lambda *a, **kw: scrolled.append(True))
    sc = SimpleNamespace(
        goto=AsyncMock(return_value={"ok": True, "status": 200}),
        read_html=AsyncMock(return_value="<html><body></body></html>"),
    )
    await fb._load_now(sc, "t1", "https://www.facebook.com/marketplace/search/?query=f150", want=20)
    assert scrolled == []

    # Authenticated FacebookMarketplace still scrolls
    fb._session_state = "loaded:ok"
    await fb._load_now(sc, "t1", "https://www.facebook.com/marketplace/search/?query=f150", want=20)
    assert scrolled == [True]

    # Transcript cache + singleflight when using default loader
    import youtube_transcript_api as yta_mod

    transcripts.clear_transcript_cache()
    calls = 0

    class _FakeApi:
        def fetch(self, vid, languages=("en",)):
            nonlocal calls
            calls += 1
            time.sleep(0.03)
            return SimpleNamespace(
                language_code="en",
                language="English",
                snippets=[SimpleNamespace(start=0.0, duration=2.5, text="Hello F-150")],
            )

    monkeypatch.setattr(yta_mod, "YouTubeTranscriptApi", _FakeApi)
    transcripts._API_LOCAL = threading.local()
    try:
        t1, t2 = await asyncio.gather(
            transcripts.fetch_transcript("dQw4w9WgXcQ"),
            transcripts.fetch_transcript("dQw4w9WgXcQ"),
        )
        t3 = await transcripts.fetch_transcript("dQw4w9WgXcQ")
        assert calls == 1
        assert t1.text == t2.text == t3.text == "Hello F-150"
    finally:
        transcripts.clear_transcript_cache()
        transcripts._API_LOCAL = threading.local()
