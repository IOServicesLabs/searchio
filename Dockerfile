# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────────────────────
# searchio all-in-one image.
#
#   One container = the Python acquisition ladder + MCP server + the Rust
#   engine sidecar + a real Chromium (patchright) for the challenge tier.
#
#   stdio MCP (Claude Desktop, Cursor, any LLM client):
#       docker run -i --rm ghcr.io/ioserviceslabs/searchio-mcp
#
#   SSE/HTTP MCP (remote clients):
#       docker run -p 8080:8080 ghcr.io/ioserviceslabs/searchio-mcp \
#         searchio-mcp --transport sse --host 0.0.0.0 --port 8080
#
#   Keep clearance, cookies and the warm session pool across restarts:
#       docker run -i --rm -v searchio-state:/root/.searchio ...
#   One container per state volume: the pool tracks its browsers by process id.
#
#   The warm session pool (five browser profiles, see README section 10) runs
#   in this image as it does on a desktop: the servers fill it in the
#   background. Give the container 4 GB of memory and --shm-size=1g.
#
# The engine is built from the searchio-engine repo. The repo is private for
# now: mount a read token as the BuildKit secret `engine_token` and the clone
# authenticates via an http extraHeader (never a URL, never an image layer;
# basic x-access-token, which every GitHub token kind accepts).
#   GitHub Actions: image.yml passes the ENGINE_CLONE_TOKEN repo secret.
#   Local: docker build --secret id=engine_token,env=ENGINE_CLONE_TOKEN ...
# Once the repo is public, drop the secret and the anonymous clone just works.
# ARG ENGINE_REF pins an engine tag/branch (a release tag once they exist).
#
# The browser sidecar (the script that drives Chromium for the challenge tier,
# the warm session pool and the form tools) comes from the SwarmIO repo, also
# private for now: the secret `swarm_token` (or `engine_token` when one token
# reads both repos) authenticates that clone the same way. Without access the
# build fails rather than publishing a silently degraded browser tier. An
# intentional browserless build requires --build-arg REQUIRE_BROWSER_SIDECAR=0.
#   Local: docker build --secret id=engine_token,env=GH_TOKEN \
#                       --secret id=swarm_token,env=GH_TOKEN -t searchio .
#
ARG PYTHON_VERSION=3.12
ARG ENGINE_REF=main
ARG SWARM_REF=main

# ── Stage 0: browser sidecar script ──────────────────────────────────────────
FROM debian:bookworm-slim AS swarm
ARG SWARM_REF
ARG REQUIRE_BROWSER_SIDECAR=1
RUN --mount=type=secret,id=swarm_token,required=false \
    --mount=type=secret,id=engine_token,required=false \
    set -eu; \
    apt-get update; \
    apt-get install -y --no-install-recommends git ca-certificates; \
    rm -rf /var/lib/apt/lists/*; \
    mkdir -p /opt/swarm-sidecar; \
    tok=""; \
    for f in /run/secrets/swarm_token /run/secrets/engine_token; do \
      if [ -z "$tok" ] && [ -s "$f" ]; then tok="$(cat "$f")"; fi; \
    done; \
    set -- clone --depth 1 --branch "${SWARM_REF}" --filter=blob:none --sparse \
      https://github.com/IOServicesLabs/SwarmIO /swarm; \
    if [ -n "$tok" ]; then \
      auth="AUTHORIZATION: basic $(printf 'x-access-token:%s' "$tok" | base64 -w0)"; \
      git -c "http.extraHeader=$auth" "$@" \
        && git -C /swarm -c "http.extraHeader=$auth" \
        sparse-checkout set crates/swarm-tools/python || true; \
    else \
      GIT_TERMINAL_PROMPT=0 git "$@" \
        && git -C /swarm sparse-checkout set crates/swarm-tools/python || true; \
    fi; \
    src=/swarm/crates/swarm-tools/python; \
    if [ -s "$src/browser_sidecar.py" ] && [ -s "$src/_sidecar_kernel.py" ]; then \
      cp "$src/browser_sidecar.py" "$src/_sidecar_kernel.py" /opt/swarm-sidecar/; \
      echo "browser sidecar: included"; \
    elif [ "${REQUIRE_BROWSER_SIDECAR}" = "1" ]; then \
      echo "ERROR: SwarmIO browser sidecar is required but was not readable" >&2; \
      exit 1; \
    else \
      echo "WARNING: explicit browserless build: NO browser tier, warm pool or form tools"; \
    fi

# ── Stage 1: Rust engine sidecar ─────────────────────────────────────────────
FROM rust:1-bookworm AS engine
ARG ENGINE_REF
# BoringSSL Chrome JA4/H2 impersonation (#217, engine_tls_impersonate=True)
# requires the `impersonate` Cargo feature; building without it silently falls
# back to rustls fingerprints in Docker.
ARG ENGINE_FEATURES=impersonate
RUN --mount=type=secret,id=engine_token,required=false \
    set -eu; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
      git ca-certificates cmake clang libclang-dev perl pkg-config; \
    rm -rf /var/lib/apt/lists/*; \
    if [ -s /run/secrets/engine_token ]; then \
      auth="AUTHORIZATION: basic $(printf 'x-access-token:%s' "$(cat /run/secrets/engine_token)" | base64 -w0)"; \
      git -c "http.extraHeader=$auth" \
        clone --depth 1 --branch "${ENGINE_REF}" \
        https://github.com/IOServicesLabs/searchio-engine /engine; \
    else \
      git clone --depth 1 --branch "${ENGINE_REF}" \
        https://github.com/IOServicesLabs/searchio-engine /engine; \
    fi
WORKDIR /engine
RUN if [ -n "${ENGINE_FEATURES}" ]; then \
      cargo build --release --features "${ENGINE_FEATURES}" --bin se-serve; \
    else \
      cargo build --release --bin se-serve; \
    fi

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-bookworm
ARG REQUIRE_BROWSER_SIDECAR=1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Engine is the primary tier-2 backend; the container boots it lazily on
    # first escalation. The challenge tier (patchright) is configured via
    # SEARCHIO_SIDECAR_* env at run time if wanted.
    SEARCHIO_SIDECAR_ENGINE=1 \
    SEARCHIO_SIDECAR_AUTOSTART=1 \
    SEARCHIO_ENGINE_BIN=/usr/local/bin/se-serve \
    # Production throughput optimizations (pooled Rust BoringSSL Tier-1,
    # endpoint learning, lean API payloads, and clearance-aware tiering).
    SEARCHIO_TIER1_VIA_ENGINE=1 \
    SEARCHIO_CACHE_WRITE_BEHIND=1 \
    SEARCHIO_ENDPOINT_LEARNING=1 \
    SEARCHIO_LEAN_API_FIELDS=1 \
    SEARCHIO_LEAN_SKIP_CROSSREF=1 \
    SEARCHIO_CLEARANCE_START_TIER=1 \
    SEARCHIO_CLEARANCE_SKIP_TIER0=1 \
    SEARCHIO_ITEMS_SNIPPET_FALLBACK=1 \
    SEARCHIO_BACKUP_PROVIDER_MS=450 \
    SEARCHIO_HALFOPEN_SINGLE=1 \
    SEARCHIO_ROBOTS_SKIP_APIS=1 \
    # The browser sidecar script (challenge tier, warm pool, forms). Strict
    # builds verify both required files below; browserless builds are explicit.
    SEARCHIO_SIDECAR_SCRIPT=/opt/swarm-sidecar/browser_sidecar.py \
    # Warm two sessions at a time here, not three: a Chromium in a container
    # renders in software, and three warms at once filled a 4 GB container.
    SEARCHIO_WARM_POOL_PARALLEL=2 \
    # The challenge sidecar's browser: headed (on Xvfb, see CMD), no
    # user-namespace sandbox in a container.
    SWARM_BROWSER_HEADLESS=0 \
    SWARM_BROWSER_NO_SANDBOX=1

# The challenge tier's Chromium system libraries are installed by patchright
# itself (--with-deps installs the distro set; bookworm is supported), so the
# list stays correct as Chromium's needs change. Fonts are for readable
# screenshots. The sidecar adds --no-sandbox/--disable-dev-shm-usage itself
# when it detects a container.
# Xvfb: the challenge tier runs Chromium HEADED on a virtual display.
# Cloudflare, DataDome and Akamai fingerprint headless Chromium; in a
# container A/B (bench/browserprobe.py, 6 walled pages x 2 passes) headed
# loaded 10/12 and headless 2/12 (both of those via tier 1, not the browser).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates fonts-liberation fonts-noto-color-emoji xvfb xauth tini \
 && rm -rf /var/lib/apt/lists/*

COPY --from=engine /engine/target/release/se-serve /usr/local/bin/se-serve
COPY --from=swarm /opt/swarm-sidecar /opt/swarm-sidecar
RUN if [ "${REQUIRE_BROWSER_SIDECAR}" = "1" ]; then \
      test -s /opt/swarm-sidecar/browser_sidecar.py && \
      test -s /opt/swarm-sidecar/_sidecar_kernel.py; \
    fi

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir '.[mcp,fast]' patchright \
 && patchright install --with-deps chromium

# Clearance bank + tenant sessions live under ~/.searchio; mount a volume to
# keep them across container restarts.
VOLUME /root/.searchio

# stdio MCP by default (pair with `docker run -i`). Every command runs on a
# virtual display -- the default one, `searchio serve`, `searchio warm`, an
# SSE server -- so the challenge tier and the warm pool can run Chromium
# headed whichever one the operator starts. The entry script starts Xvfb and
# then exec()s the command, so under tini the server itself receives a
# `docker stop` and closes its browsers and their profiles cleanly (give it
# time: `docker stop -t 60`).
COPY docker/searchio-entry.sh /usr/local/bin/searchio-entry
RUN sed -i 's/\r$//' /usr/local/bin/searchio-entry && chmod +x /usr/local/bin/searchio-entry
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/searchio-entry"]
CMD ["searchio-mcp"]
