# Changelog

All notable changes to `searchio` are documented in this file.

## [0.6.1] - 2026-12-29
- **Bugfix (`Cache` thread safety)**: Move `zstandard.ZstdCompressor` / `ZstdDecompressor` contexts to `threading.local()` and guard `Cache._hot` / `Cache._pending` with a lock so concurrent write-behind `put()` calls and reads across worker threads cannot race inside `zstandard`'s native C backend.

---

## [0.6.0] - 2026-12-29

Major performance, keyless search diversity, and agentic workflow release (verified with 2,640 passing tests, 0 failures, and live end-to-end web, academic, news, and international shopping verification).

### Highlights
- **Transport, Caching & Storage**: Pooled Rust BoringSSL HTTP/2 Tier-1 via `se-serve` (`tier1_via_engine`), shared HTTP/2 API client, hot in-memory `Cache` LRU with `CLASSIFIER_VERSION` skip (up to **166×** faster hot reads), `orjson`-accelerated JSON shim (`_fastjson`), `StateBackend` wiring across `Cache` & `DomainStore`, SQLite memory/page-cache pragmas + `executemany` batch writes, and cross-process `qcache.sqlite` `k`-superset persistence.
- **Keyless Search Diversity & Ranking**: Added `BraveHTML`, `Mojeek`, `GoogleNewsRSS`, `PubMed` (NCBI E-utilities), `SearXNG` (opt-in), locale-aware `Wikipedia`, and `DirectSiteDiscovery` (`/llms.txt`, recursive `<sitemapindex>`, `.xml.gz`, MkDocs `/search/search_index.json`, RSS/Atom, and 10-min host manifest cache). Added Hybrid BM25F + RRF reranking (`rerank_docs`), `decompose_query()` parallel comparison fan-out, and `relax_query()` low-recall fallback.
- **Shopping & Extraction**: Adaptive quorum early-exit + item TTL/SWR cache + streaming detail soft-cap, zero-HTML Shopify (`/search/suggest.json`, `<url>.json`) & WooCommerce (`/wp-json/wc/store/v1/products`) JSON fast-paths, SERP-snippet price ranking & opt-in fallback, single-pass `extract_detail_page()`, `selectolax` fast article+table markdown (**6×** faster), `lean_read_pypi`, compiled `blocks.classify()` alternations, and cached embedded key bitmasks.
- **Agentic, Swarm & API Surfaces**: One-shot `search_and_read` with BM25 query-focused passages across Engine, HTTP (`/search_read`), MCP, and Swarm workers; batch `POST /search_many` & `POST /read_many` HTTP endpoints with `Server-Timing`; extended `fastcli` daemon forwarding (`read`, `items`); parallel `deep_search` pagination; Swarm pre-plan `_recon()`, `worker_model` tiering, cross-worker `shared_reads`, prompt-cache cost accounting, and streaming `synth_delta` synthesis.

---

## [0.5.0] - 2026-12-28
- Generalized international shopping & retrieval without hardcoded country/retailer lists, improved WAF/block classification, and hardened transport failover.

---

## [0.4.0] - 2026-12-20

Major performance, stability, and enterprise readiness release (verified with 2,501 passing tests, 0 failures, 0 warnings, and controlled A/B extraction parity checks).

### Highlights

| Area | Key Improvements | Verified Impact |
|---|---|---|
| **Transport, TLS & DNS** | Native `curl_cffi.AsyncSession` Tier-1 pooling with `ContextVar` isolation, multi-IP `CURLOPT_RESOLVE` grouping + LRU eviction, true `stream=True` binary header abort (`astream_task.cancel()`), 16 KB `charset_normalizer` slice, and instance-scoped 60 s DNS cache. | **8.3×** Tier-1 concurrency, **221×** faster stalled close drain, **~100×** faster 20 MB binary abort, **59×** faster charset detection, identical JA4 + Akamai H2. |
| **Extraction, DeepSearch & PDF** | O(N) block classifier (`blocks.classify`), linear `_strip_block_tags()`, unrolled `_JS_STR`, bounded `raw_decode`, head-scoped `price_from_meta()`, heavy-catalog/YouTube/X `trafilatura` bypass, `detail_facts()` without wasted `to_markdown()`, single-pass `paging`/`ytInitialData`/`embedded` pruning, off-loop HTML extraction, and process-isolated multi-core PDFium. | **159×** faster `blocks.classify`, **64.9×** faster script-heavy `to_markdown()`, **4.55×** faster AutoTrader F-150 FX4 extraction (exact VIN/package parity), **8.4×** faster `detail_facts()`, **28.9×** faster `price_from_meta()`, **1.63×** faster multi-PDF + crash isolation. |
| **Storage, Caching & Providers** | SQLite WAL + `busy_timeout=5000` + indexes (`qcache`, `warmpool`), zstd `Cache` compression + `size_bytes` eviction, `ClearanceStore` negative cache + batched writes, `DomainStore` batched non-structural writes + bounded `_mem`, stop rewriting active `redirects.json`, `transcripts` TTL cache + singleflight, lightweight StackExchange converter, and skip anonymous Facebook scroll loop. | **10.1×** faster clearance misses, **10.3×** faster clearance writes, **4–10×** smaller cache on disk, **100–1,000×** faster cache eviction, **3–12 s** saved per anonymous Facebook query, **500–1,000×** faster repeat transcripts. |
| **Swarm & Agentic Efficiency** | Rolling Anthropic `cache_control: {"type": "ephemeral"}` on `system`, `tools`, and latest `user` turn; non-cache-busting `_force_submit()`; reusable `Engine._llm()` client; and off-loop `read_page_rendered` extraction. | **4–8×** lower multi-turn Anthropic input token cost, **2–5×** faster TTFT, and zero 2–10 s event-loop stalls across sibling workers. |
| **Lifecycle, Concurrency & Stability** | Win32 Job Objects + full-tree native teardown + POSIX `killpg`, `adopt_existing=False` + auto-generated per-sidecar bearer tokens, async off-loop sidecar close, `Ladder.close()` pool drain, `WarmPool` cold-launch semaphore + per-egress `refuses()`, and fixed races across `FacebookMarketplace`, `extract`, `Router` singleflight, `LoginManager`, `RobotsCache`, and `FormManager`. | **~15–100×** faster process-tree teardown (no orphaned Chromium processes), zero cross-request state corruption, and bounded browser concurrency under load. |
| **Enterprise Security & Cluster Readiness** | Fail-closed MCP `PaymentGate` + fixed `searchio://health` secret leak, screenshot/handoff path confinement, Docker BoringSSL `ENGINE_FEATURES=impersonate`, opt-in strict SSRF policy (`SEARCHIO_ALLOW_PRIVATE_NETWORKS=false`), multi-tenant isolation (`_read_memo`, `_pdf_raw`, `ClearanceStore`, `FormManager` tabs), proxy credential redaction on disk, pure-ASGI auth/request-ID/JSON logs + `/readyz` + disconnect cancellation, pluggable `StateBackend` (`src/searchio/net/state_backend.py`), and `docs/CLUSTER_DEPLOYMENT.md`. | Zero-config single-node default preserved; enterprise multi-tenant & multi-worker cluster deployment ready out of the box. |

### Added
- Pluggable `StateBackend` protocol (`SqliteStateBackend`, `MemoryStateBackend`, `register_state_backend()`, `build_state_backend()`) in `src/searchio/net/state_backend.py`.
- Multi-worker & multi-tenant cluster deployment guide in `docs/CLUSTER_DEPLOYMENT.md`.
- Enterprise HTTP server controls: `SEARCHIO_ALLOW_PRIVATE_NETWORKS`, `SEARCHIO_SERVER_API_KEY`, `SEARCHIO_SERVER_JSON_LOGS`, `SEARCHIO_STATE_BACKEND`, `SEARCHIO_STATE_BACKEND_URL`, `SEARCHIO_WARM_POOL_MAX_COLD_LAUNCHES`, `/readyz` readiness probe, and `X-Request-Id` propagation via pure-ASGI middleware.
- Process-isolated multi-core PDFium extraction (`pdf_process_isolation=True`) with automatic `BrokenProcessPool` recovery.
- Native `curl_cffi.AsyncSession` Tier-1 pooling (`tier1_async=True`) with per-task `ContextVar` `CURLOPT_RESOLVE` isolation.

### Changed
- Enabled fast/safe defaults: `tier1_async=True`, `pdf_process_isolation=True`, `dns_cache_ttl_s=60.0` (instance-scoped), `cache_compress=True`, `read_offloop_bytes=32768`, `parse_offloop=True`, `fast_title=True`, `extract_strip_scripts=True`.
- `Dockerfile` now defaults `ARG ENGINE_FEATURES=impersonate` with BoringSSL build dependencies so containerized `se-serve` ships Chrome JA4/H2 impersonation.
- `WarmPool` persists only opaque `px-xxxxxxxx` egress labels in `pool.sqlite3` instead of plaintext proxy credentials and scopes `refuses()` per egress.

### Fixed
- MCP `searchio://health` no longer leaks `static:<secret>` payment tokens; `PaymentGate.verify()` now fails closed with `hmac.compare_digest` and guards `stats`, `session_pool`, `site_login`, and `flow`.
- Eliminated path traversal in `FormManager` screenshots and `apply_to_engine()` session handoff; moved credential vault init lock out of shared `/tmp` and added `O_NOFOLLOW` to `InterProcessLock`.
- Fixed concurrency races in `FacebookMarketplace` city state, `extract.with_listings()` package toggles, `Router` singleflight `k`-superset truncation, `LoginManager._auto_login()` thundering herd, `RobotsCache` cancellation propagation, `Ladder.close()` executor drain, and `FormManager._enter()` lease cleanup on cancel.

---

## [0.3.0] - 2026-12-05
- Added warm browser session pool (`WarmPool`), `deep_search`, encrypted site login store + TUI/CLI, and recorded browser flows.
- Added cross-process file locking and fail-closed encrypted credential store protection.

## [0.2.0] - 2026-11-25
- Added YouTube channel/results and X/Twitter site extractors, vehicle listing rows (trim, packages, mileage, history), read paging/focus, charset detection, `pypdfium2` fast PDF extraction, engine render rung, and parallel swarm tool execution.

## [0.1.0] - 2026-10-15
- Initial release of `searchio`: keyless multi-provider search fan-out, tiered anti-bot acquisition ladder, structured listing extraction, HTTP API, CLI, and MCP server.
