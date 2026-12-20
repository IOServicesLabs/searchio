"""Phase 2 performance and anti-regression tests."""

from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import struct
import threading
import time
from types import SimpleNamespace

import pytest

from searchio import embedded
from searchio.config import Settings
from searchio.engine import Engine
from searchio.errors import Throttled
from searchio.net import blocks, dnsrace
from searchio.net.cache import Cache
from searchio.net.clearance import ClearanceStore
from searchio.net.ladder import Ladder
from searchio.net.qcachestore import QueryCacheStore
from searchio.net.ratelimit import DomainLimiter
from searchio.net.robots import MAX_ORIGINS, RobotsCache, _allowed, _group_for, parse_robots
from searchio.net.sessions import SessionStore
from searchio.net.warmpool import WarmPool
from searchio.providers.youtube import extract_initial_data


# ── 1. blocks.py fast classify + adversarial web-support parity ──────────────


class TestBlocksFastClassifyParity:
    def test_large_html_classify_is_fast(self):
        chunk = '<div class="card"><h2>2024 Ford F-150 FX4</h2><p>Price $45,000 V8 5.0L</p></div>'
        script = '<script>var x = "' + ("a<b " * 15000) + '";</script>'
        html = f"<html><head><title>Ford F-150</title>{script * 4}</head><body>{chunk * 20000}</body></html>"
        assert len(html) > 1_500_000

        t0 = time.perf_counter()
        v = blocks.classify(200, {"content-type": "text/html"}, html)
        assert v.ok is True and v.reason == "ok"
        assert (time.perf_counter() - t0) * 1000 < 25.0

    def test_padded_300kb_challenge_and_large_mojibake_still_detected(self):
        pad = "<script>" + ("var a = '1<2';\n" * 20000) + "/* istlwashere */</script>"
        walled = (
            f"<html><head><title>Verify</title>{pad}</head>"
            '<body><div id="sec-if-cpt-container"></div><p>Please complete security check</p></body></html>'
        )
        v = blocks.classify(200, {"content-type": "text/html"}, walled)
        assert v.ok is False and v.blocked is True and v.vendor in ("f5", "akamai")

        mojibake = "<html><body>" + ("<p>Normal text paragraph here.</p>" * 1200) + ("<p>" + "\ufffd" * 500 + "</p>") + "</body></html>"
        v2 = blocks.classify(200, {"content-type": "text/html"}, mojibake)
        assert v2.ok is False and v2.reason.startswith("mojibake:")


# ── 2. Header-phase binary short-circuit ─────────────────────────────────────


async def test_binary_image_aborts_at_headers_without_climbing(tmp_path):
    hits = {"requests": 0}

    class _H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits["requests"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(5 * 1024 * 1024))
            self.end_headers()
            try:
                self.wfile.write(b"\x89PNG\r\n\x1a\n" + (b"\x00" * 65536))
            except OSError:
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    lad = Ladder(Settings(state_dir=tmp_path, cache_enabled=False, max_tier=2,
                          robots_policy="off", sidecar_autostart=False))
    try:
        with pytest.raises(Exception, match="not_html:image/png"):
            await lad.fetch(f"http://127.0.0.1:{srv.server_address[1]}/photo.png", use_cache=False)
        assert hits["requests"] == 1
    finally:
        await lad.close()
        srv.shutdown()
        srv.server_close()


# ── 3. Parsing speedups ──────────────────────────────────────────────────────


def test_youtube_raw_decode_and_embedded_norm_cache():
    items = [{"title": f'2024 F-150 FX4 }} review "#{i}"', "id": i} for i in range(4000)]
    html = f"<html><script>var ytInitialData = {json.dumps({'contents': items})};</script></html>"
    t0 = time.perf_counter()
    data = extract_initial_data(html)
    assert data is not None and len(data["contents"]) == 4000
    assert (time.perf_counter() - t0) * 1000 < 100.0

    embedded._norm.cache_clear()
    for _ in range(50):
        assert embedded._norm("Vehicle_Identification-Number") == "vehicleidentificationnumber"
    info = embedded._norm.cache_info()
    assert info.misses == 1 and info.hits == 49


# ── 4. SQLite stores, indexes, ClearanceStore & SessionStore ─────────────────


class TestSqliteAndSessionStores:
    def test_clearance_negative_cache_and_batched_record_use(self, tmp_path):
        p = tmp_path / "clearance.sqlite3"
        st = ClearanceStore(p)
        try:
            assert st.get("never-seen.example") is None
            assert "never-seen.example" in st._misses
            st.put("never-seen.example", {"cf_clearance": "tok1"}, "UA")
            assert "never-seen.example" not in st._misses
            for _ in range(5):
                st.record_use("never-seen.example")
            assert st.get("never-seen.example").uses == 5
        finally:
            st.close()

        st2 = ClearanceStore(p)
        try:
            assert st2.get("never-seen.example").uses == 5
        finally:
            st2.close()

    def test_sqlite_indexes_cache_age_and_warmpool_active_count(self, tmp_path):
        qs = QueryCacheStore(tmp_path / "qcache.sqlite")
        try:
            assert "idx_q_expires" in [r[1] for r in qs._db.execute("PRAGMA index_list(q)").fetchall()]
        finally:
            qs.close()

        c = Cache(tmp_path / "cache.sqlite3", ttl_s=60)
        try:
            c.put("https://ex.test/1", {"hello": "world"})
            val, age = c.get_with_age("https://ex.test/1", max_age=120)
            assert val == {"hello": "world"} and 0.0 <= age < 5.0
        finally:
            c.close()

        pool = WarmPool(Settings(state_dir=tmp_path, sidecar_autostart=False))
        try:
            assert pool._store.open() is True
            assert "idx_hosts_host" in [r[1] for r in pool._store.read("PRAGMA index_list(hosts)")]
            assert "idx_sessions_state_ready" in [r[1] for r in pool._store.read("PRAGMA index_list(sessions)")]
            assert "idx_needs_last" in [r[1] for r in pool._store.read("PRAGMA index_list(needs)")]
            assert pool.active_count() == 0
        finally:
            pool._store.close()

    def test_session_store_empty_fast_path_detects_create_and_delete(self, tmp_path):
        sdir = tmp_path / "sessions"
        sdir.mkdir()
        store = SessionStore(str(sdir), tmp_path / "state")
        assert store.for_host("site.example") is None
        assert store.for_host("site.example") is None  # empty-dir mtime fast path

        f = sdir / "site.json"
        f.write_text(json.dumps({
            "cookies": [{"name": "sid", "value": "v1", "domain": ".site.example", "path": "/"}],
            "origins": [],
        }))
        mt = sdir.stat().st_mtime + 2
        os.utime(sdir, (mt, mt))
        assert store.for_host("site.example") is not None
        f.unlink()
        assert store.for_host("site.example") is None


# ── 5. DNS bounds + single-flight, GCRA DomainLimiter, fast robots.py ────────


class TestDnsLimiterAndRobots:
    @pytest.mark.parametrize(
        "packet",
        [
            struct.pack(">HHHHHH", 0x1234, 0x8180, 1, 1, 0, 0) + b"\x05abc",
            struct.pack(">HHHHHH", 0x1234, 0x8180, 1, 0, 0, 0) + b"\xc0",
            struct.pack(">HHHHHH", 0x1234, 0x8180, 0, 1, 0, 0) + b"\x00" + struct.pack(">HHIH", 1, 1, 60, 4) + b"\x01\x02",
        ],
    )
    def test_dns_parse_a_handles_malformed_packets(self, packet):
        assert dnsrace.parse_a(packet, 0x1234) == []

    def test_dns_resolve_singleflight_coalesces_concurrent_lookups(self, monkeypatch):
        calls, gate, out = 0, threading.Event(), []

        def fake_once(host, port, extra, timeout):
            nonlocal calls
            calls += 1
            gate.wait(2.0)
            return [(2, 1, 6, "", ("93.184.216.34", port))]

        monkeypatch.setattr(dnsrace, "_resolve_once", fake_once)
        ts = [threading.Thread(target=lambda: out.append(dnsrace.resolve("coalesce.example", 443))) for _ in range(6)]
        for t in ts:
            t.start()
        time.sleep(0.05)
        gate.set()
        for t in ts:
            t.join(timeout=3.0)
        assert calls == 1 and len(out) == 6

    async def test_domain_limiter_honours_max_wait_and_refunds_on_cancel(self):
        lim = DomainLimiter(rps=1.0, burst=1)
        await lim.acquire("host.example")
        t1 = asyncio.create_task(lim.acquire("host.example", max_wait=1.5))
        await asyncio.sleep(0.02)
        t0 = time.perf_counter()
        with pytest.raises(Throttled):
            await lim.acquire("host.example", max_wait=1.5)
        assert (time.perf_counter() - t0) < 0.25
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

    async def test_robots_rfc9309_precedence_and_cache_bound(self):
        txt = (
            "User-agent: *\nDisallow: /\nAllow: /cars\n"
            "Disallow: /cars/private\nAllow: /cars/private\nDisallow: /cars/private/secret$\n"
        )
        g = _group_for(parse_robots(txt), "searchio")
        assert _allowed(g, "/other") is False
        assert _allowed(g, "/cars/f150") is True
        assert _allowed(g, "/cars/private/ok") is True
        assert _allowed(g, "/cars/private/secret") is False

        async def _fetch(url):
            return 200, "User-agent: *\nAllow: /\n"

        rc = RobotsCache(_fetch, policy="enforce")
        for i in range(MAX_ORIGINS + 20):
            rc._cache[f"https://h{i}.example"] = SimpleNamespace(group=None, fetched=time.time(), failed=False, present=False)
        await rc.check("https://overflow.example/page")
        assert len(rc._cache) <= MAX_ORIGINS


# ── 6. Swarm prompt caching & persistent LLM client ──────────────────────────


class TestSwarmCachingAndClientReuse:
    async def test_worker_adds_anthropic_prompt_cache_control(self, tmp_path):
        from searchio.models import SubTask
        from searchio.swarm.budget import Budget
        from searchio.swarm.worker import Worker

        seen = []

        class AsyncAnthropic:
            class _Msgs:
                async def create(self, **kw):
                    seen.append(kw)
                    return SimpleNamespace(
                        content=[SimpleNamespace(type="text", text="done")],
                        stop_reason="end_turn",
                        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
                    )
            messages = _Msgs()

        eng = Engine(Settings(state_dir=tmp_path, sidecar_autostart=False))
        try:
            await Worker(eng, AsyncAnthropic(), SubTask(id="s1", objective="f150"), Budget(), model="claude-opus-5").run()
            assert seen[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
            assert seen[0]["tools"][-1]["cache_control"] == {"type": "ephemeral"}
        finally:
            await eng.close()

    async def test_engine_reuses_and_closes_llm_client(self, tmp_path, monkeypatch):
        import searchio.swarm.llm as llm_mod

        closed, made = [], []

        class _Client:
            async def close(self):
                closed.append(True)

        def _make(settings):
            c = _Client()
            made.append(c)
            return c, "test-model"

        monkeypatch.setattr(llm_mod, "make_client", _make)
        eng = Engine(Settings(state_dir=tmp_path, sidecar_autostart=False))
        c1, _ = eng._llm()
        c2, _ = eng._llm()
        assert c1 is c2 and len(made) == 1
        await eng.close()
        assert closed == [True]
