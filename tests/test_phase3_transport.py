"""Phase 3 tests: native AsyncSession Tier-1 pooling, bounded RESOLVE eviction,
process-isolated multi-core PDFium extraction with crash recovery, and
off-loop HTML extraction responsiveness."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import concurrent.futures
from concurrent.futures.process import BrokenProcessPool
import http.server
import threading
import time

import pytest

from searchio.config import Settings
from searchio.engine import Engine
from searchio.net import pdf as pdf_mod
from searchio.net.ladder import (
    Ladder,
    _CUR_CURL_OPTIONS,
    _MAX_PINNED_RESOLVE,
    _make_async_cffi_session,
    _with_resolve_eviction,
)


class _TestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def _send(self, raw: bytes, ct: str = "text/html; charset=utf-8", extra: dict | None = None):
        self.send_response(200)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(raw)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        host = self.headers.get("Host", "")
        cookie = self.headers.get("Cookie", "")
        if self.path == "/set-cookie":
            self._send(
                f"<html><body><p>set cookie {host} {'x' * 200}</p></body></html>".encode(),
                extra={"Set-Cookie": "leak=secret_session_val; Path=/"},
            )
        elif self.path == "/echo-cookie":
            self._send(f"<html><body><p>COOKIE={cookie} HOST={host} {'y' * 200}</p></body></html>".encode())
        elif self.path == "/stall":
            time.sleep(5.0)
            try:
                self._send(b"late")
            except OSError:
                pass
        elif self.path == "/huge":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            try:
                for _ in range(32):
                    self.wfile.write(b"A" * 16384)
                    self.wfile.flush()
            except OSError:
                pass
        elif self.path == "/image":
            self._send(b"\x89PNG\r\n\x1a\n" + b"\x00" * 1024, ct="image/png")
        elif self.path == "/sample.pdf":
            raw = pdf_mod.build_pdf(["Phase three isolated PDF page one", "Second page text"])
            self._send(raw, ct="application/pdf")
        else:
            self._send(f"<html><head><title>{host}</title></head><body><p>OK {host} {self.path} {'z' * 200}</p></body></html>".encode())


@pytest.fixture(scope="module")
def local_port():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


def test_phase3_settings_defaults():
    s = Settings()
    assert s.tier1_async is False  # native async cancellation crash; explicit opt-in only
    assert s.pdf_process_isolation is True
    assert s.read_offloop_bytes == 32768
    assert s.parse_offloop is True
    assert s.fast_title is True
    assert s.extract_strip_scripts is True


def test_resolve_eviction_prepends_remove_and_bounds_lru():
    from curl_cffi import CurlOpt

    pins: OrderedDict[str, None] = OrderedDict()
    opts = _with_resolve_eviction(pins, {CurlOpt.RESOLVE: ["a.example:443:1.2.3.4"]})
    assert opts[CurlOpt.RESOLVE] == ["-a.example:443", "a.example:443:1.2.3.4"]

    for i in range(_MAX_PINNED_RESOLVE + 10):
        opts = _with_resolve_eviction(pins, {CurlOpt.RESOLVE: [f"h{i}.example:443:1.2.3.4"]})
    assert len(pins) == _MAX_PINNED_RESOLVE
    assert "a.example:443" not in pins and f"h{_MAX_PINNED_RESOLVE + 9}.example:443" in pins
    assert any(e.startswith("-h") for e in opts[CurlOpt.RESOLVE])


async def test_pinned_async_session_concurrent_resolve_isolation(local_port):
    from curl_cffi import CurlOpt

    sess = _make_async_cffi_session("chrome", max_clients=24)
    try:
        async def hit(idx: int) -> tuple[int, str]:
            host = f"host{idx}.unit.test"
            opts = _with_resolve_eviction(
                sess._searchio_resolve_pins,
                {CurlOpt.RESOLVE: [f"{host}:{local_port}:127.0.0.1"]},
            )
            tok = _CUR_CURL_OPTIONS.set(opts)
            try:
                r = await sess.get(f"http://{host}:{local_port}/p{idx}", timeout=5.0)
                return r.status_code, r.text
            finally:
                _CUR_CURL_OPTIONS.reset(tok)

        for idx, (status, text) in enumerate(await asyncio.gather(*(hit(i) for i in range(12)))):
            assert status == 200 and f"host{idx}.unit.test" in text and f"/p{idx}" in text
    finally:
        await sess.close()


async def test_tier1_async_cancel_cookies_cap_binary_and_pdf_reuse(tmp_path, local_port):
    lad = Ladder(Settings(
        state_dir=str(tmp_path), tier1_async=True, tier1_timeout_s=10.0,
        respect_robots=False, max_body_bytes=65536,
        per_domain_rps=100.0, per_domain_burst=100,
    ))
    try:
        # 1. Prompt task cancellation on a 5s stalled server
        t0 = time.monotonic()
        task = asyncio.create_task(
            lad.fetch(f"http://127.0.0.1:{local_port}/stall", force_tier=1, use_cache=False)
        )
        await asyncio.sleep(0.06)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (time.monotonic() - t0) < 0.8

        # 2. Cookie isolation across tenants (discard_cookies=True)
        r1 = await lad.fetch(f"http://127.0.0.1:{local_port}/set-cookie", force_tier=1, use_cache=False, session="tenant_a")
        r2 = await lad.fetch(f"http://127.0.0.1:{local_port}/echo-cookie", force_tier=1, use_cache=False, session="tenant_b")
        assert r1.status == 200 and r2.status == 200 and "secret_session_val" not in r2.body

        # 3. Body cap & binary short-circuit
        with pytest.raises(Exception):
            await lad.fetch(f"http://127.0.0.1:{local_port}/huge", force_tier=1, use_cache=False)
        with pytest.raises(Exception):
            await lad.fetch(f"http://127.0.0.1:{local_port}/image", force_tier=1, use_cache=False)

        # 4. Tier-1 PDF raw-byte reuse
        res = await lad.fetch(f"http://127.0.0.1:{local_port}/sample.pdf", force_tier=1, use_cache=False)
        assert "Phase three isolated PDF page one" in res.body and "Second page text" in res.body
        assert lad._stats.get("pdf_bytes_reused", 0) >= 1
    finally:
        await lad.close()


async def test_pdf_isolated_multicore_and_crash_recovery(monkeypatch):
    data = pdf_mod.build_pdf(["alpha isolated", "beta isolated", "gamma isolated"])
    text, used, total = await pdf_mod.extract_text_isolated_async(data, max_pages=2, fast=True)
    assert (used, total) == (2, 3) and "beta isolated" in text and "gamma isolated" not in text

    outs = await asyncio.gather(*(pdf_mod.extract_text_isolated_async(data, max_pages=3, fast=True) for _ in range(4)))
    assert all(u == 3 and t == 3 and "gamma isolated" in txt for txt, u, t in outs)

    with pytest.raises(pdf_mod.PdfUnreadable):
        await pdf_mod.extract_text_isolated_async(b"%PDF-1.4 corrupt", fast=True)

    # Simulated BrokenProcessPool resets pool and transparently recovers on next call
    class _BrokenPool:
        shutdown_called = False

        def submit(self, *a, **kw):
            f: concurrent.futures.Future = concurrent.futures.Future()
            f.set_exception(BrokenProcessPool("simulated segfault"))
            return f

        def shutdown(self, wait=False, cancel_futures=True):
            self.shutdown_called = True

    broken, orig_pool = _BrokenPool(), pdf_mod._PDF_POOL
    monkeypatch.setattr(pdf_mod, "_PDF_POOL", broken)
    try:
        with pytest.raises(pdf_mod.PdfUnreadable, match="crashed"):
            await pdf_mod.extract_text_isolated_async(data, fast=True)
        assert broken.shutdown_called and pdf_mod._PDF_POOL is None

        text2, used2, total2 = await pdf_mod.extract_text_isolated_async(data, max_pages=3, fast=True)
        assert (used2, total2) == (3, 3) and "alpha isolated" in text2
    finally:
        if orig_pool is not None and pdf_mod._PDF_POOL is not orig_pool:
            pdf_mod.shutdown_pdf_pool(wait=True)
            monkeypatch.setattr(pdf_mod, "_PDF_POOL", orig_pool)


async def test_large_html_extraction_keeps_event_loop_responsive(tmp_path):
    html = (
        "<html><head><title>F-150 FX4 Deals</title>"
        "<script>window.__STATE__ = '" + ("x" * 250_000) + "';</script>"
        '<script type="application/ld+json">{"@type":"Car","name":"2023 Ford F-150 XLT FX4 3.5L V6",'
        '"vehicleIdentificationNumber":"1FTFW1E89PFA12345",'
        '"offers":{"@type":"Offer","price":"42995","priceCurrency":"USD"}}</script>'
        "</head><body><article>"
        + "".join(f"<p>Paragraph {i} describes a clean 2023 Ford F-150 FX4 near 37363.</p>" for i in range(60))
        + "</article></body></html>"
    )
    eng = Engine(Settings(state_dir=str(tmp_path)))
    max_lag_ms, stop = 0.0, False

    async def monitor():
        nonlocal max_lag_ms
        while not stop:
            t0 = time.perf_counter()
            await asyncio.sleep(0.01)
            max_lag_ms = max(max_lag_ms, (time.perf_counter() - t0 - 0.01) * 1000.0)

    mon = asyncio.create_task(monitor())
    try:
        docs = await asyncio.gather(*(eng._extract(f"https://example.com/truck/{i}", html) for i in range(4)))
    finally:
        stop = True
        await mon
        await eng.close()

    assert all(d.title == "F-150 FX4 Deals" and "1FTFW1E89PFA12345" in d.text and "Paragraph 59" in d.text for d in docs)
    assert max_lag_ms < 250.0
