"""The acquisition ladder: climb only as far as the page forces you to.

Three tiers, cheapest first:

  0. **plain** -- httpx over HTTP/2. Milliseconds. Answers most of the web,
     including every well-behaved JSON API.
  1. **impersonate** -- curl_cffi with a real browser TLS/JA3 and HTTP/2
     fingerprint. Still no browser, still fast. This is the tier that matters
     most in practice: modern WAFs inspect the TLS handshake before a single
     header is read, so a stock Python client is refused before its beautifully
     crafted User-Agent is ever looked at. Presenting a genuine Chrome
     handshake clears a large share of "bot" blocks at roughly the cost of a
     plain GET.
  2. **browser** -- a sidecar speaking the JSON-RPC verb table: SwarmIO's
     patchright script by default, or the Rust searchio-engine ``se-serve``
     binary with ``SEARCHIO_SIDECAR_ENGINE=1``. Seconds and (for patchright)
     hundreds of megabytes, but it executes JavaScript, solves managed
     challenges, and carries a persistent profile. Reserved for pages that
     genuinely need it.

Tier 2 can hold **both** backends at once. The primary sidecar (chosen by
``sidecar_engine``) takes every ordinary tier-2 climb; a second *challenge*
sidecar (``sidecar_challenge``, default patchright) is built lazily and only
touches a URL in two cases: an explicit ``rendered=True`` fetch, which routes
tier 2 straight to it, and the one-shot auto-rescue -- when the engine comes
back from tier 2 with a JS shell (or a managed-challenge block), the same tier
is retried once through the fidelity browser before the ladder gives up. The
rescue is the reason the composition stays cheap: patchright is never booted
for a page the engine can already read, and ``rendered`` results carry
``FetchResult.rendered=True`` so callers can see exactly which backend served
them.

The escalation rule is the whole design: climb on *refusal or unreadability*,
never on a network flake. Escalating on a timeout converts one slow request
into one slow request plus a browser launch, and it is the single easiest way
to make a scraper both expensive and conspicuous.

Two things make this cheaper over time. :mod:`searchio.net.profiles` remembers
the tier that actually worked per domain so we stop paying rediscovery costs,
and :mod:`searchio.net.cache` means a repeated URL costs nothing at all.
"""

from __future__ import annotations

import asyncio
import contextvars
import base64
from functools import lru_cache
import uuid
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict, deque
import ipaddress
import json
import os
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from ..config import Settings, get_settings
from ..errors import (
    Blocked,
    NavErrorPage,
    NotFound,
    RateLimited,
    SearchioError,
    SidecarUnavailable,
    TargetRefused,
    TransientError,
)
from ..models import FetchResult
from . import charset as charset_mod
from . import pdf as pdf_mod
from . import persona as persona_mod
from .blocks import Verdict, _looks_like_challenge, classify, is_captcha_url, is_homepage_bounce
from .cache import Cache
from .clearance import (
    CLEARANCE_COOKIES,
    RETAINED_COOKIES,
    TRUST_COOKIES,
    ClearanceStore,
    cookie_expiry,
    parent_scoped,
    relevant_cookies,
)
from .profiles import DomainStore
from .ratelimit import DomainLimiter
from .robots import RobotsCache, RobotsInfo
from .sessions import SessionStore, SiteSession
from .sidecar import SidecarClient, default_engine_path

TIER_NAMES = {0: "http", 1: "impersonate", 2: "browser"}

#: Reasons whose tier-2 engine failure is always worth one patchright retry:
#: the page honestly answered, but with nothing a parse-only backend can
#: read -- exactly the class of failure a real browser fixes. ``too_thin``
#: only joins them when the body carries render-could-help evidence (a script
#: or a mount): a genuinely tiny page (nowsecure.nl serves 64 characters) is
#: thin for a browser too, and rescuing it burns a 10-second render to
#: re-discover the same 64 characters.
_RESCUE_REASONS = ("js_required", "empty_mount")

#: classify verdicts that mean "these bytes are a PDF". Either the origin
#: labeled it honestly (not_html) or the body magic outranked a text-ish lie
#: (binary:). Both trigger one bounded extraction attempt per fetch.
_PDF_REASONS = ("not_html:application/pdf", "binary:application/pdf")


@lru_cache(maxsize=512)
def _header_charset(content_type: str) -> str | None:
    """The charset= parameter of a content-type value, lowercased."""
    if not content_type or ("charset" not in content_type and "CHARSET" not in content_type and "charset" not in content_type.lower()):
        return None
    for part in content_type.split(";")[1:]:
        k, _, v = part.partition("=")
        if k.strip().lower() == "charset":
            return v.strip().strip('"').lower() or None
    return None


#: Statuses that carry a Location the ladder will chase. 300 Multiple
#: Choices is excluded on purpose: it is a page, not a hop.
_REDIRECT_STATUSES = frozenset((301, 302, 303, 307, 308))


_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_ULA_NET = ipaddress.ip_network("fc00::/7")
_PRIVATE_HOST_SUFFIXES = (".localhost", ".local", ".internal")


class _LadderNetCtx:
    """Instance-scoped DNS cache, resolution settings, and SSRF policy.

    Keeps separate Ladder instances (and unit tests) completely isolated from
    one another instead of leaking through process-wide mutable globals.
    """

    __slots__ = (
        "dns_cache",
        "dns_ttl",
        "dns_last",
        "dns_stale",
        "dns_race",
        "dns_race_extra",
        "host_addrs",
        "preresolved",
        "meta_strict",
        "allow_private_networks",
        "sidecar_ports",
    )

    def __init__(
        self,
        *,
        dns_ttl: float = 0.0,
        dns_stale: bool = False,
        dns_race: bool = False,
        dns_race_extra: list[str] | None = None,
        meta_strict: bool = False,
        allow_private_networks: bool = True,
        sidecar_ports: frozenset[int] = frozenset(),
    ) -> None:
        self.dns_cache: dict[tuple[str, int], tuple[float, list]] = {}
        self.dns_ttl: float = float(dns_ttl)
        self.dns_last: dict[tuple[str, int], list] = {}
        self.dns_stale: bool = bool(dns_stale)
        self.dns_race: bool = bool(dns_race)
        self.dns_race_extra: list[str] = list(dns_race_extra or ())
        self.host_addrs: dict[str, tuple] = {}
        self.preresolved: dict[tuple[str, int], tuple[float, list]] = {}
        self.meta_strict: bool = bool(meta_strict)
        self.allow_private_networks: bool = bool(allow_private_networks)
        self.sidecar_ports: frozenset[int] = sidecar_ports


_CUR_NET_CTX: contextvars.ContextVar[_LadderNetCtx | None] = contextvars.ContextVar(
    "_searchio_net_ctx", default=None
)


def _refused_target(
    url: str,
    *,
    allow_private: bool | None = None,
    sidecar_ports: frozenset[int] | None = None,
) -> str | None:
    """Policy refusal for a fetch or redirect target, ``None`` if allowed.

    Blocks at the URL-literal boundary:
    * non-http(s) schemes (file:, javascript:, gopher:, ftp:, ...);
    * link-local and unspecified IP literals (169.254.169.254, fe80::/10,
      0.0.0.0, ::, and IPv4-mapped IPv6 equivalents);
    * when ``allow_private=False`` (enterprise/multi-tenant SSRF mode):
      also refuses loopback, RFC1918, CGNAT (100.64/10), IPv6 ULA (fc00::/7),
      multicast/reserved IPs, ``localhost`` / ``*.localhost`` / ``*.local`` /
      ``*.internal`` hostnames, and local sidecar ports.
    """
    ctx = _CUR_NET_CTX.get()
    if allow_private is None:
        allow_private = ctx.allow_private_networks if ctx is not None else True
    if sidecar_ports is None and ctx is not None:
        sidecar_ports = ctx.sidecar_ports
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return f"scheme:{parts.scheme or 'none'}"
    host = (parts.hostname or "").strip().lower().rstrip(".")
    if not host:
        return None
    if not allow_private:
        if host == "localhost" or host.endswith(_PRIVATE_HOST_SUFFIXES):
            return f"private_host:{host}"
    try:
        ip: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(host)
    except ValueError:
        return None  # a hostname, not an IP literal
    why = _refused_ip(ip, allow_private=allow_private)
    if why:
        return why
    if sidecar_ports and ip.is_loopback and parts.port in sidecar_ports and not allow_private:
        return f"sidecar_port:{parts.port}"
    return None


def _refused_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    allow_private: bool | None = None,
) -> str | None:
    """The address classes no fetch may dial, ``None`` if allowed.

    Shared by the URL-literal guard (``_refused_target``) and the
    connect-time resolution guard (``_resolve_checked``): an IPv4-mapped
    IPv6 address is unwrapped first, link-local (169.254/16, fe80::/10) is
    the cloud-metadata SSRF class, unspecified (0.0.0.0, ::) is not a
    routable destination. When ``allow_private=False``, loopback, RFC1918,
    CGNAT (100.64.0.0/10), IPv6 ULA (fc00::/7), multicast, and reserved
    ranges are refused as well.
    """
    if allow_private is None:
        ctx = _CUR_NET_CTX.get()
        allow_private = ctx.allow_private_networks if ctx is not None else True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_link_local:
        return f"link_local:{ip}"
    if ip.is_unspecified:
        return f"unspecified:{ip}"
    if not allow_private:
        if ip.is_loopback:
            return f"loopback:{ip}"
        if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET:
            return f"cgnat:{ip}"
        if isinstance(ip, ipaddress.IPv6Address) and ip in _ULA_NET:
            return f"ula:{ip}"
        if ip.is_private:
            return f"private:{ip}"
        if ip.is_multicast:
            return f"multicast:{ip}"
        if ip.is_reserved:
            return f"reserved:{ip}"
    return None


#: Client-side navigation (iteration 25): a <meta http-equiv="refresh"
#: content="0; url=..."> in a 200 HTML head is a redirect the server never
#: sent -- the squeeze/parked/affiliate-interstitial class routes through
#: it, and a stack that ignores the tag serves the interstitial as content
#: or boots a browser for a page one GET away. The contract below is
#: mirrored EXACTLY by the engine (se-net's navigate); span control rows
#: 100-118 pin both stacks over the wire.
#: Per-task curl_options for _PinnedAsyncSession so concurrent coroutines
#: awaiting pop_curl() never race on session.curl_options.
_CUR_CURL_OPTIONS: contextvars.ContextVar[dict] = contextvars.ContextVar(
    "_searchio_curl_options", default={}
)

_MAX_PINNED_RESOLVE = 256


def _with_resolve_eviction(pins: OrderedDict, opts: dict | None) -> dict:
    """Group multi-IP RESOLVE entries per host:port into libcurl's multi-address
    format (``host:port:ip1,ip2``), emit ``-host:port`` at most once when the
    pinned IP set changes (preserving Happy Eyeballs / dual-stack failover),
    and evict LRU entries past _MAX_PINNED_RESOLVE."""
    if not opts:
        return {}
    from curl_cffi import CurlOpt

    entries = opts.get(CurlOpt.RESOLVE)
    if not entries:
        return dict(opts)
    grouped: OrderedDict[str, list[str]] = OrderedDict()
    passthrough: list[str] = []
    for item in entries:
        parts = item.rsplit(":", 2)
        if len(parts) == 3 and not parts[0].startswith("-"):
            hp = f"{parts[0]}:{parts[1]}"
            ip_val = parts[2]
            ips = grouped.setdefault(hp, [])
            if ip_val not in ips:
                ips.append(ip_val)
        else:
            passthrough.append(item)
    out_entries: list[str] = list(passthrough)
    for hp, ips in grouped.items():
        ips_csv = ",".join(ips)
        prev = pins.get(hp)
        if prev != ips_csv:
            out_entries.append(f"-{hp}")
            out_entries.append(f"{hp}:{ips_csv}")
            pins[hp] = ips_csv
        pins.move_to_end(hp)
    while len(pins) > _MAX_PINNED_RESOLVE:
        old_hp, _ = pins.popitem(last=False)
        out_entries.append(f"-{old_hp}")
    merged = dict(opts)
    if out_entries:
        merged[CurlOpt.RESOLVE] = out_entries
    else:
        merged.pop(CurlOpt.RESOLVE, None)
    return merged


def _make_async_cffi_session(target: str, max_clients: int):
    import warnings

    from curl_cffi.requests import AsyncSession
    try:
        from curl_cffi.requests.exceptions import CurlCffiWarning
    except Exception:
        CurlCffiWarning = UserWarning

    class _PinnedAsyncSession(AsyncSession):
        @property
        def curl_options(self) -> dict:
            return _CUR_CURL_OPTIONS.get()

        @curl_options.setter
        def curl_options(self, value: dict) -> None:
            pass

    warnings.filterwarnings(
        "ignore",
        message=r"(?s).*Proactor.*",
        category=CurlCffiWarning,
    )
    sess = _PinnedAsyncSession(
        impersonate=target,
        discard_cookies=True,
        max_clients=max(24, max_clients),
    )
    sess._searchio_resolve_pins = OrderedDict()
    return sess


_META_REFRESH_MAX_HOPS = 10    # mirrors the HTTP redirect budget
_META_REFRESH_MAX_DELAY_S = 5.0  # above this the interstitial IS the document
_META_HEAD_BYTES = 65536       # the refresh contract lives in the head window
_META_TAG_RE = re.compile(r"<meta\b[^>]*>", re.I)
#: meta_refresh_strict (set by the Ladder): comments and script bodies are
#: blanked before the scan.
_META_STRICT = [False]
_NON_MARKUP_RE = re.compile(
    r"<!--.*?(?:-->|\Z)|(<script\b[^>]*>)(.*?)(?=</script|\Z)", re.I | re.S)


def _mask_non_markup(head: str) -> str:
    def blank(m: re.Match) -> str:
        if m.group(1) is None:
            return " " * len(m.group(0))
        return m.group(1) + " " * len(m.group(2))
    return _NON_MARKUP_RE.sub(blank, head)
_META_ATTR_RE = r"\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+))"


def _meta_attr(tag: str, name: str) -> str | None:
    """One attribute's value from a meta tag (any quote style, or bare)."""
    m = re.search(r"(?:^|\s)" + re.escape(name) + _META_ATTR_RE, tag, re.I)
    if not m:
        return None
    return next(g for g in m.groups() if g is not None)


def _meta_refresh_target(
    status: int, content_type: str, text: str, final_url: str
) -> str | None:
    """The navigation a document's first meta-refresh tag asks for.

    Returns the absolute target URL, or ``None`` when the document is
    served as-is. The contract (mirrored by se-net's navigate):

    * only a 200 with an html content-type navigates -- a JSON body whose
      text carries a refresh-looking string is data, not a page;
    * the tag must live in the head window (first 64 KiB);
    * the FIRST refresh tag decides, even a broken one (Chrome's rule --
      scanning for the first *followable* tag hops where a browser would
      not);
    * delay <= 5s is followed IMMEDIATELY -- a search engine never sleeps
      for a redirect (Google treats an instant refresh as a 301-class
      hop); above the bound the interstitial is the document;
    * no url= is a self-reload (the polling pattern): a no-op;
    * the target resolves against the document's final URL.
    """
    if status != 200 or "html" not in content_type.lower():
        return None
    head = text[:_META_HEAD_BYTES]
    _ctx = _CUR_NET_CTX.get()
    if (_ctx.meta_strict if _ctx is not None else _META_STRICT[0]):
        head = _mask_non_markup(head)
    for m in _META_TAG_RE.finditer(head):
        tag = m.group(0)
        equiv = _meta_attr(tag, "http-equiv")
        if equiv is None or equiv.strip().lower() != "refresh":
            continue
        content = _meta_attr(tag, "content")
        if content is None:
            return None
        # WHATWG-lenient: leading delay, an optional ; or , separator, an
        # optional case-insensitive url= prefix, then the URL (any quoting).
        pm = re.match(r"\s*(\d+(?:\.\d+)?)\s*(?:[;,]\s*(.*))?$",
                      content, re.S)
        if not pm:
            return None
        delay = float(pm.group(1))
        rest = pm.group(2)
        if rest is None:
            return None  # bare delay = reload this page
        um = re.match(r"url\s*=\s*(.*)$", rest, re.I | re.S)
        raw = (um.group(1) if um else rest).strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
            raw = raw[1:-1].strip()
        if not raw or delay > _META_REFRESH_MAX_DELAY_S:
            return None
        return urljoin(final_url, raw)
    return None


def _resolve_checked(host: str, port: int, *, ctx: _LadderNetCtx | None = None) -> list:
    """getaddrinfo answers for ``host:port``, refusing a poisoned answer set.

    Bug 27: the URL-literal guard never sees a hostname's ADDRESS, so a
    name that resolves to a link-local/unspecified address (the DNS-
    rebinding shape) dialed the refused target at every tier. Resolution
    happens here, in Python, BEFORE any dial: every answer passes
    ``_refused_ip`` and ANY refused answer poisons the whole set (a legit
    name never answers link-local). The checked answers are what callers
    then dial -- tier0's guarded backend dials them directly, tier1 pins
    them via CURLOPT_RESOLVE -- so a flipped second resolution (TOCTOU)
    never reaches the wire. gaierror (NXDOMAIN and friends) propagates as
    the transport failure it is.

    When called inside a Ladder fetch (``ctx`` or ``_CUR_NET_CTX``), caching
    and egress policy are strictly scoped to that Ladder instance so separate
    instances never contaminate one another.
    """
    if ctx is None:
        ctx = _CUR_NET_CTX.get()
    if ctx is not None:
        dns_ttl = ctx.dns_ttl
        dns_cache = ctx.dns_cache
        dns_stale = ctx.dns_stale
        dns_last = ctx.dns_last
        dns_race = ctx.dns_race
        dns_race_extra = ctx.dns_race_extra
        host_addrs = ctx.host_addrs
        preresolved = ctx.preresolved
        allow_private = ctx.allow_private_networks
    else:
        dns_ttl = _DNS_TTL[0]
        dns_cache = _DNS_CACHE
        dns_stale = _DNS_STALE[0]
        dns_last = _DNS_LAST
        dns_race = _DNS_RACE[0]
        dns_race_extra = _DNS_RACE_EXTRA
        host_addrs = _HOST_ADDRS
        preresolved = _PRERESOLVED
        allow_private = True

    if dns_ttl > 0:
        hit = dns_cache.get((host, port))
        if hit is not None and hit[0] > time.monotonic():
            return hit[1]
    pre = preresolved.pop((host, port), None) if preresolved else None
    if pre is not None and pre[0] > time.monotonic():
        return pre[1]  # vetted moments ago by addrset_tier_memo's lookup
    try:
        if dns_race:
            # dns_race: the configured servers asked directly, alongside the
            # OS resolver; the vetting below applies to whichever answers.
            from .dnsrace import resolve

            infos = resolve(host, port, dns_race_extra)
        else:
            infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    except (socket.gaierror, OSError):
        # dns_stale_if_error: a resolver that times out on a spotty link is
        # not an answer that the host moved -- dial the last vetted set.
        last = dns_last.get((host, port)) if dns_stale else None
        if last is None:
            raise
        return last
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0].split("%", 1)[0])
        except ValueError:
            continue  # unparseable answer -- the dial errors honestly anyway
        why = _refused_ip(ip, allow_private=allow_private)
        if why:
            raise TargetRefused(
                f"target_refused: dns:{host} -> {why}")
    if len(host_addrs) >= _DNS_MAX:
        host_addrs.clear()
    host_addrs[host] = tuple(sorted({str(i[4][0]) for i in infos}))
    if dns_ttl > 0:
        if len(dns_cache) >= _DNS_MAX:
            dns_cache.clear()
        dns_cache[(host, port)] = (time.monotonic() + dns_ttl, infos)
    if dns_stale:
        if len(dns_last) >= _DNS_MAX:
            dns_last.clear()
        dns_last[(host, port)] = infos
    return infos


#: addrset_tier_memo: host -> the exact address set it last resolved to.
_HOST_ADDRS: dict[str, tuple] = {}
#: addrset_tier_memo: a lookup made to choose the start tier, handed to the
#: fetch's own dial once (within 10 s) instead of resolving the name twice.
_PRERESOLVED: dict[tuple[str, int], tuple[float, list]] = {}
#: Vetted getaddrinfo answers, (host, port) -> (expires, infos). Process-wide
#: like the resolver it fronts; the TTL is set by the most recent Ladder.
_DNS_CACHE: dict[tuple[str, int], tuple[float, list]] = {}
_DNS_TTL = [0.0]
_DNS_MAX = 1024
#: dns_stale_if_error: the last vetted answer per (host, port), any age.
_DNS_LAST: dict[tuple[str, int], list] = {}
_DNS_STALE = [False]
#: dns_race (set by the most recent Ladder, like the TTL) + extra servers.
_DNS_RACE = [False]
_DNS_RACE_EXTRA: list[str] = []
#: dead_ip_ttl_s: ip -> until when it is skipped. An address lands here when
#: its TCP connect TIMED OUT while the link was demonstrably up (some dial
#: succeeded within _LINK_ALIVE_S) -- a filtered destination, not a spotty
#: link. Without it every read of such a host paid each tier's connect
#: timeout and the same-tier retry (~44 s) and learned nothing for the next.
_DEAD_IPS: dict[str, float] = {}  # ip -> time.time() expiry
_DEAD_TTL = [0.0]
_LAST_DIAL_OK = [0.0]
_LINK_ALIVE_S = 60.0
#: (ip, port) of the last address that connected: the link-up probe target.
_LAST_OK_ADDR: list = [None]
#: How long the link-up probe may take before the link counts as down.
_PROBE_S = 1.5
#: dead_ip_persist: state_dir/dead_ips.json, so a new process (a CLI run, a
#: restarted server) does not relearn each dead host with a connect timeout.
_DEAD_PATH: list[Path | None] = [None]


def _link_alive(now: float) -> bool:
    last = _LAST_DIAL_OK[0]
    if _DEAD_PATH[0] is not None:
        # A configured remote DNS server answering (dns_race) proves the
        # link too -- the only proof a fresh process has before its first dial.
        from . import dnsrace

        last = max(last, dnsrace.LAST_UDP_OK[0])
    return now - last < _LINK_ALIVE_S


def _note_dial(ip: str, ok: bool, port: int = 443) -> None:
    now = time.monotonic()
    if ok:
        _LAST_DIAL_OK[0] = now
        _LAST_OK_ADDR[0] = (ip, port)
        if _DEAD_IPS.pop(ip, None) is not None:
            _save_dead()
    elif _DEAD_TTL[0] > 0 and _link_alive(now):
        if len(_DEAD_IPS) >= _DNS_MAX:
            _DEAD_IPS.clear()
        _DEAD_IPS[ip] = time.time() + _DEAD_TTL[0]
        _save_dead()


#: dead_host_memo: host -> time.time() expiry. A host whose EVERY offered
#: address timed out (link proven up) is dead as a NAME too: a CDN rotating
#: its DNS answers (Akamai: a new address set per query) otherwise handed
#: the same-tier retry and tier 1 fresh, unmarked addresses -- 8 s each.
_DEAD_HOSTS: dict[str, float] = {}
_DEAD_HOST_ON = [False]
#: link_probe: (host, port) asked when this process has no known-good address
#: yet -- a fresh CLI run never marked anything, so a dead host cost every
#: tier's connect timeout and the retries (45 s, b29).
_LINK_PROBE: list[tuple[str, int] | None] = [None]
#: link_probe may name SEVERAL targets: all are dialed at once and the first
#: handshake proves the link (one filtered target -- 1.1.1.1 on this network,
#: #129 -- cannot sink the proof).
_LINK_PROBES: list[tuple[str, int]] = []


async def _mark_dead_confirmed(ips: list[str], *, proven: bool = False,
                               host: str | None = None) -> None:
    """Mark connect-timed-out addresses dead -- only once the link is shown
    to be up NOW. A recent success is not enough on a spotty link: a drop
    times out every dial at once, and a CDN address shared by dozens of
    sites, marked during a drop, failed all of them for the TTL (found live).
    ``proven``: another address just connected (the host's own fallback)."""
    if _DEAD_TTL[0] <= 0 or not ips:
        return
    if not proven:
        probe = _LAST_OK_ADDR[0]
        targets = [probe] if probe is not None else list(_LINK_PROBES)
        targets = [p for p in targets if p[0] not in ips]
        if not targets:
            return  # nothing known-good to ask: never mark blind
        if not await _any_handshake(targets):
            return  # the link itself is down: mark nothing
        _LAST_DIAL_OK[0] = time.monotonic()
    for ip in ips:
        _note_dial(ip, False)
    if host and not proven and _DEAD_HOST_ON[0]:
        if len(_DEAD_HOSTS) >= _DNS_MAX:
            _DEAD_HOSTS.clear()
        _DEAD_HOSTS[host.lower()] = time.time() + _DEAD_TTL[0]


async def _any_handshake(targets: list[tuple[str, int]]) -> bool:
    """True as soon as ANY target completes a TCP handshake within _PROBE_S."""
    import anyio

    async def one(t):
        s = await anyio.connect_tcp(t[0], t[1])
        await s.aclose()

    tasks = [asyncio.ensure_future(one(t)) for t in targets]
    try:
        pending = set(tasks)
        end = time.monotonic() + _PROBE_S
        while pending:
            done, pending = await asyncio.wait(
                pending, timeout=max(0.0, end - time.monotonic()),
                return_when=asyncio.FIRST_COMPLETED)
            if not done:
                return False
            if any(not d.cancelled() and d.exception() is None for d in done):
                return True
        return False
    finally:
        for t in tasks:
            t.cancel()


def _save_dead() -> None:
    path = _DEAD_PATH[0]
    if path is None:
        return
    now = time.time()
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({ip: exp for ip, exp in _DEAD_IPS.items() if exp > now}),
                       encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass  # a read-only state dir costs the persistence, never the fetch


def _load_dead(path: Path) -> None:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    now = time.time()
    for ip, exp in (saved.items() if isinstance(saved, dict) else ()):
        if isinstance(exp, (int, float)) and exp > now:
            _DEAD_IPS[str(ip)] = min(float(exp), now + _DEAD_TTL[0])


def _live_infos(host: str, infos: list) -> list:
    """The answers minus recently dead addresses; none left -> TransientError
    now (every address of the host timed out moments ago)."""
    if _DEAD_TTL[0] <= 0 or not (_DEAD_IPS or _DEAD_HOSTS):
        return infos
    now = time.time()
    if _DEAD_HOSTS.get(host.lower(), 0.0) > now:
        raise TransientError(
            f"unreachable: every address of {host} timed out on connect "
            f"within the last {int(_DEAD_TTL[0])} s (dead_ip_ttl_s)")
    live = [i for i in infos if _DEAD_IPS.get(i[4][0].split("%", 1)[0], 0.0) <= now]
    if not live and infos:
        raise TransientError(
            f"unreachable: every address of {host} timed out on connect "
            f"within the last {int(_DEAD_TTL[0])} s (dead_ip_ttl_s)")
    return live


def _resolve_pin(host: str, port: int) -> dict | None:
    """CURLOPT_RESOLVE option pinning ``host:port`` to checked answers.

    tier1's libcurl resolves in C, out of the guard's reach -- so the hop
    loop resolves in Python first (``_resolve_checked``, which raises
    TargetRefused on a poisoned set) and hands libcurl exactly those
    addresses. Returns None for an IP-literal host: no resolution happens
    and the literal guard already vetted it.
    """
    try:
        ipaddress.ip_address(host)
        return None
    except ValueError:
        pass
    from curl_cffi import CurlOpt  # local like the tier1 import (optional dep)
    entries = []
    for info in _live_infos(host, _resolve_checked(host, port)):
        ip = info[4][0].split("%", 1)[0]
        entries.append(
            f"{host}:{port}:[{ip}]" if ":" in ip else f"{host}:{port}:{ip}")
    return {CurlOpt.RESOLVE: entries} if entries else None

def _rate_limit_wait(status: int, headers) -> float | None:
    """Seconds until a rate-limited host may be asked again, or None when
    this response is not a rate limit (ratelimit_aware).

    429 honors Retry-After (seconds or an HTTP date; 60 s when absent). A
    403 counts only with x-ratelimit-remaining 0 -- GitHub's shape -- and
    then waits for x-ratelimit-reset (epoch seconds). Clamped to 1 s..1 h.
    """
    h = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    wait: float | None = None
    if status == 429:
        ra = h.get("retry-after", "").strip()
        wait = 60.0
        if ra.isdigit():
            wait = float(ra)
        elif ra:
            from email.utils import parsedate_to_datetime

            try:
                wait = parsedate_to_datetime(ra).timestamp() - time.time()
            except (TypeError, ValueError):
                pass
    elif status == 403 and h.get("x-ratelimit-remaining", "").strip() == "0":
        try:
            wait = float(h.get("x-ratelimit-reset", "")) - time.time()
        except ValueError:
            wait = 60.0
    if wait is None:
        return None
    return min(max(wait, 1.0), 3600.0)


#: api_rate_table: documented per-IP rates (requests/s, burst) for the API
#: hosts the providers query. The generic 0.75 rps / burst 3 made a burst of
#: six searches wait seconds on Wikipedia, which allows far more -- and let
#: arXiv (1 request per 3 s) and GitHub search (10/min) be over-asked.
API_RATES: dict[str, tuple[float, int]] = {
    "en.wikipedia.org": (10.0, 10),
    "hn.algolia.com": (2.5, 8),
    "api.openalex.org": (8.0, 10),
    "api.crossref.org": (5.0, 8),
    "api.stackexchange.com": (3.0, 6),
    "api.github.com": (10 / 60, 10),
    "export.arxiv.org": (1 / 3, 1),
    "api.marginalia.nu": (1.0, 2),
}

#: Scraped keyless SERP hosts that immediately trip burst-blocking (e.g. DDG
#: HTTP 202 anomaly-modal) when 2-3 requests fire with zero gap under the
#: default burst=3. Applied only at ordinary runtime rates so offline tests
#: with per_domain_rps=1000 stay instant.
SERP_RATES: dict[str, tuple[float, int]] = {
    "html.duckduckgo.com": (0.45, 1),
    "lite.duckduckgo.com": (0.45, 1),
}


#: serp_tier_hints: hosts whose tier 0 (httpx's TLS fingerprint) is walled
#: on sight, and the tier that passes them. DDG answers httpx with the
#: anomaly modal (HTTP 202) on the first request from a fresh profile.
SERP_TIER_HINTS: dict[str, int] = {
    "html.duckduckgo.com": 1,
    "lite.duckduckgo.com": 1,
}


def _first_use_imports() -> None:
    """The lazy imports a process's first fetches pay, for a worker thread
    (Ladder.warm, offloop_imports). HTTP/2 first: tier 0 needs it soonest."""
    import h2.connection  # noqa: F401 -- first-request lazy imports
    import selectolax.parser  # noqa: F401
    try:
        import curl_cffi.requests  # noqa: F401
    except ImportError:
        pass


# Headers that authenticate the CALLER to one origin. On a redirect hop to
# a different host (or port -- a different service on the same box), they
# must not ride: the credential belongs to the origin it was built for.
# The set mirrors reqwest's remove_sensitive_headers (vendored
# redirect.rs:239) exactly, so every tier strips the same list.
_SENSITIVE_HOP_HEADERS = frozenset(
    ("cookie", "authorization", "proxy-authorization", "www-authenticate"))


def _origin_key(url: str) -> tuple[str, int]:
    """(host, effective port) -- the redirect-strip boundary.

    RFC 6265 scopes cookies by host alone, but a caller-supplied credential
    header is only known to belong to the origin it was sent to; reqwest
    and httpx both treat a port change as crossing (a different service on
    the same host is a different trust domain), and so does this ladder.
    """
    p = urlsplit(url)
    return (p.hostname or "").lower(), p.port or (443 if p.scheme == "https" else 80)


def _hop_headers(headers: dict[str, str], entry_url: str, current: str) -> dict[str, str]:
    """Caller-supplied headers as one redirect hop may send them.

    Same origin as the entry URL: unchanged. Crossed host/port -- or an
    https->http DOWNGRADE (cleartext must never receive a credential that
    was built for an encrypted origin; httpx's follow has the same nuance,
    keeping Authorization only on the upgrade direction): the sensitive set
    is stripped. This is what the clients' own auto-follow did before
    redirects were followed by hand (bug 25) -- httpx pops Cookie on EVERY
    hop and rebuilds it jar-scoped, reqwest strips the four-name set on
    host|port change; the manual loops (bug 26) forwarded the whole dict
    verbatim, leaking clearance cookies and Authorization across hosts.
    """
    p_entry, p_cur = urlsplit(entry_url), urlsplit(current)
    downgrade = p_entry.scheme == "https" and p_cur.scheme == "http"
    if not downgrade and _origin_key(current) == _origin_key(entry_url):
        return headers
    return {k: v for k, v in headers.items()
            if k.lower() not in _SENSITIVE_HOP_HEADERS}


#: The tenant of the fetch in progress (bug 135). One server process serves
#: every agent that talks to it; the cheap tier's ONE long-lived client
#: deposited every response cookie into ONE jar, so a session cookie banked
#: by tenant A's read rode along on tenant B's read of the same host. A
#: task-local variable (not an instance attribute: concurrent fetches on one
#: ladder must not see each other's tenant) names the jar; nested internal
#: refetches inherit it.
_FETCH_SESSION: contextvars.ContextVar[str] = contextvars.ContextVar("searchio_fetch_session", default="")
#: Site login: set while the login hook runs a fetch, so the fetch it makes
#: does not enter the hook again.
_IN_LOGIN_HOOK: contextvars.ContextVar[bool] = contextvars.ContextVar("searchio_in_login_hook", default=False)
#: serp_max_wait_s: the longest a fetch in this context may sleep on the
#: per-domain limiter before failing Throttled (set by the router around
#: provider calls; None = wait as long as the limiter says).
MAX_LIMITER_WAIT: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "searchio_max_limiter_wait", default=None)
#: Set only around a provider's higher-tier continuation of an earlier cheap
#: attempt. The first permit of each candidate rescue belongs to the same
#: logical request, so the cheap wall's backoff must not consume its deadline.
ESCALATION_NO_WAIT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "searchio_escalation_no_wait", default=False)
#: serp_swr_s for fetches in this context (set by the router around provider
#: calls only -- a page read never gets a stale body).
SERP_SWR: contextvars.ContextVar[float] = contextvars.ContextVar("searchio_serp_swr", default=0.0)
#: read_slow_kbps: a soft body cap (bytes) for this task's fetches, and a
#: holder the read marks when it stopped early -- a cut body is never cached.
#: revalidate_cache: conditional-request headers for this fetch's tier-0 GET.
COND_HEADERS: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "searchio_cond_headers", default=None)
BODY_SOFT_CAP: contextvars.ContextVar[tuple[int, list] | None] = contextvars.ContextVar(
    "searchio_body_soft_cap", default=None)
#: accept_markdown: this task's tier-0 GETs ask for text/markdown first (a
#: page read only). Sites that negotiate answer with their markdown source;
#: the rest ignore it and send the HTML. Its own cache variant, so a markdown
#: body never answers a fetch that did not ask for one.
ACCEPT_MD: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "searchio_accept_md", default=False)
#: pdf_read_budget: a page READ keeps only the first ~20 000 characters, so
#: its PDF extraction stops once it has this many (pypdf spends ~100 ms a
#: page; an 18-page paper took 2.3 s). A body cut short is never cached --
#: fetch() and later reads still get, and cache, the whole text.
PDF_CHAR_BUDGET: contextvars.ContextVar[int] = contextvars.ContextVar(
    "searchio_pdf_char_budget", default=0)
_MD_ACCEPT = ("text/markdown,text/html;q=0.9,application/xhtml+xml;q=0.9,"
              "application/xml;q=0.8,*/*;q=0.7")
_JARS_MAX = 256


class _HopCookies:
    """Minimal RFC 6265 jar for tier 1's manual redirect loop.

    The flat name=value dict it replaces (bug 26) had two holes: it
    ACCEPTED a cookie whose Domain attribute the setting host had no right
    to (127.0.0.1 setting Domain=localhost -- s5.3 says reject outright),
    and it ignored Secure (an https-only cookie would ride an http hop).
    Host scoping itself was already handled by libcurl's cookie engine,
    which attributes each dict entry to the request URL's host and refuses
    cross-host sends -- verified by span ctl.cookie_cross_not_leaked_tier1
    and a direct probe. This jar keeps the same forwarding contract
    (``for_host`` returns a plain dict for the next one-shot get) while
    validating Domain and honoring Secure at collection time. Path and
    expiry stay unscoped by design: a fetch chain is seconds long, and
    path-scoped cookies on one host are a nuance, not a boundary.
    """

    def __init__(self) -> None:
        # (name, scope-domain) -> (value, host_only, secure)
        self._cookies: dict[tuple[str, str], tuple[str, bool, bool]] = {}

    #: Public suffixes a cookie may never be scoped to (RFC 6265 s5.3 rule 5,
    #: the public-suffix rule; bug 91): a.com setting Domain=com used to
    #: ride to evil.com on the next redirect hop. A full PSL is a dependency
    #: this jar does not need -- it lives for one fetch's redirect chain --
    #: so: no dot means a TLD, and the common two-label registries are
    #: listed.
    _PUBLIC_SUFFIXES = frozenset({
        "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "ltd.uk", "plc.uk",
        "com.au", "net.au", "org.au", "edu.au", "gov.au", "co.nz", "org.nz",
        "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp", "co.kr", "or.kr",
        "com.br", "net.br", "org.br", "com.cn", "net.cn", "org.cn", "com.tw",
        "co.in", "net.in", "org.in", "com.mx", "com.tr", "com.ar", "com.sg",
        "co.za", "com.hk", "com.my", "co.id", "com.ph", "com.vn", "com.eg",
        "github.io", "herokuapp.com", "azurewebsites.net", "cloudfront.net",
        "amazonaws.com", "netlify.app", "vercel.app", "pages.dev", "workers.dev",
    })

    @staticmethod
    def _domain_matches(host: str, domain: str) -> bool:
        return host == domain or host.endswith("." + domain)

    @classmethod
    def _is_public_suffix(cls, domain: str) -> bool:
        return "." not in domain or domain in cls._PUBLIC_SUFFIXES

    def set_cookie(self, header: str, setting_host: str) -> None:
        """Collect one Set-Cookie value, validating it RFC 6265-style."""
        try:
            segs = header.split(";")
            name, eq, value = segs[0].partition("=")
            name, value = name.strip(), value.strip()
            if not name or not eq:
                # s5.2: no "=" means the NAME is empty (the string is the
                # value); s5.3 requires a non-empty name. Both drop.
                return
            domain_attr, secure = "", False
            for attr in segs[1:]:
                k, _, v = attr.partition("=")
                if k.strip().lower() == "domain":
                    domain_attr = v.strip().lstrip(".").lower()
                elif k.strip().lower() == "secure":
                    secure = True
            host = setting_host.lower()
            if domain_attr:
                # The setter may only name its own host or a parent domain;
                # anything else is rejected outright (s5.3 rule 5) -- and a
                # public suffix is nobody's parent domain (bug 91).
                if not self._domain_matches(host, domain_attr) or self._is_public_suffix(domain_attr):
                    return
                scope, host_only = domain_attr, False
            else:
                scope, host_only = host, True
            self._cookies[(name, scope)] = (value, host_only, secure)
        except Exception:  # noqa: BLE001 -- a cookie is never worth a fetch
            return

    def for_host(self, host: str, scheme: str) -> dict[str, str]:
        """The cookies a request to (host, scheme) may carry."""
        host = host.lower()
        out: dict[str, str] = {}
        for (name, scope), (value, host_only, secure) in self._cookies.items():
            if secure and scheme != "https":
                continue
            if host_only and host != scope:
                continue
            if not host_only and not self._domain_matches(host, scope):
                continue
            out[name] = value
        return out


#: connect_stagger_ms (seconds): 0 = dial the checked answers one by one.
_CONNECT_STAGGER = [0.0]


async def _staggered_connect(infos, port, timeout, local_address, socket_options,
                             connect_error, connect_timeout, host=None):
    """connect_stagger_ms: race dials, a new one every stagger interval.

    The serial loop gave each address the whole connect timeout, and a lost
    SYN costs the OS retransmit timer (1-3 s) before even the first retry. On
    a spotty link a second socket, started a few hundred ms later, usually
    connects at once. The candidates cycle through the CHECKED answers (the
    same address again when there is one), at most four dials; the first
    connected stream wins, the rest are cancelled or closed.
    """
    import anyio

    stagger = _CONNECT_STAGGER[0]
    hosts = [info[4][0].split("%", 1)[0] for info in infos]
    order = [hosts[i % len(hosts)] for i in range(4)]

    async def dial(addr):
        stream = await anyio.connect_tcp(remote_host=addr, remote_port=port,
                                         local_host=local_address)
        for option in (socket_options or []):
            stream._raw_socket.setsockopt(*option)
        _note_dial(addr, True, port)
        return stream

    dialed: list[str] = []

    loop = asyncio.get_running_loop()
    end = loop.time() + timeout if timeout else None
    tasks: list[asyncio.Task] = []
    errors: list[BaseException] = []
    tasks_started = 0.0
    try:
        while True:
            if order and (not tasks or len(errors) == len(tasks)
                          or loop.time() >= tasks_started + stagger):
                dialed.append(order[0])
                tasks.append(asyncio.ensure_future(dial(order.pop(0))))
                tasks_started = loop.time()
            live = [t for t in tasks if not t.done()]
            if not live and not order:
                break
            marks = [m for m in ((tasks_started + stagger) if order else None, end)
                     if m is not None]
            wait = max(0.0, min(marks) - loop.time()) if marks else None
            done, _ = await asyncio.wait(live or tasks, timeout=wait,
                                         return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t.exception() is None:
                    winner = t.result()
                    for other in tasks:
                        if other is not t:
                            other.cancel()
                            other.add_done_callback(_aclose_stream_quietly)
                    return winner
                if t.exception() not in errors:
                    errors.append(t.exception())
            if end is not None and loop.time() >= end:
                undone = [addr for t, addr in zip(tasks, dialed) if not t.done()]
                # The host is dead as a name only when every dial made timed
                # out (no refusal: a RST proves something is listening there).
                whole = bool(undone) and not errors and len(undone) == len(dialed)
                await _mark_dead_confirmed(undone, host=host if whole else None)
                raise connect_timeout(f"connect timed out after {timeout}s")
    except BaseException:
        for t in tasks:
            t.cancel()
            t.add_done_callback(_aclose_stream_quietly)
        raise
    raise connect_error(str(errors[-1]) if errors else "no usable addresses")


def _aclose_stream_quietly(t: "asyncio.Future") -> None:
    if t.cancelled() or t.exception() is not None:
        return
    asyncio.ensure_future(t.result().aclose())


def _guarded_async_backend(net_ctx: _LadderNetCtx | None = None):
    """httpcore's anyio backend with the refused-answer guard on the dial.

    Bug 27: a hostname's address exists only after resolution, so the
    URL-literal guard never saw a rebound name. ``connect_tcp`` resolves
    via ``_resolve_checked`` (every answer vetted, any refused answer
    poisons the set -- TargetRefused escapes BEFORE any dial, unmapped, so
    the tier loop's terminal-refusal semantics apply) and then dials the
    CHECKED addresses directly: the dial cannot observe a flipped second
    resolution (no TOCTOU window), and TLS still validates against the
    origin hostname because httpcore takes server_hostname from the
    origin, not from the dialed address. The class is built here so the
    private httpcore import fails at guarded-client construction (loud in
    every test), never at ladder import.
    """
    from httpcore import ConnectError, ConnectTimeout
    from httpcore._backends.anyio import AnyIOBackend, AnyIOStream

    class _GuardedAsyncBackend(AnyIOBackend):
        async def connect_tcp(self, host, port, timeout=None,
                              local_address=None, socket_options=None):
            import anyio

            def _resolve_in_ctx():
                if net_ctx is not None:
                    tok = _CUR_NET_CTX.set(net_ctx)
                    try:
                        return _resolve_checked(host, port)
                    finally:
                        _CUR_NET_CTX.reset(tok)
                return _resolve_checked(host, port)

            infos = await anyio.to_thread.run_sync(_resolve_in_ctx)
            try:
                infos = _live_infos(host, infos)
            except TransientError as exc:
                raise ConnectError(str(exc)) from None
            if _CONNECT_STAGGER[0] > 0 and infos:
                return AnyIOStream(await _staggered_connect(
                    infos, port, timeout, local_address, socket_options,
                    ConnectError, ConnectTimeout, host=host))
            last_exc: OSError | None = None
            timed_out: list[str] = []
            for info in infos:
                addr = info[4][0].split("%", 1)[0]
                try:
                    with anyio.fail_after(timeout):
                        stream = await anyio.connect_tcp(
                            remote_host=addr,
                            remote_port=port,
                            local_host=local_address,
                        )
                    for option in (socket_options or []):
                        stream._raw_socket.setsockopt(*option)
                    _note_dial(addr, True, port)
                    await _mark_dead_confirmed(timed_out, proven=True)
                    return AnyIOStream(stream)
                except (OSError, anyio.BrokenResourceError,
                        TimeoutError) as exc:
                    if isinstance(exc, TimeoutError):
                        timed_out.append(addr)
                    last_exc = exc
            await _mark_dead_confirmed(
                timed_out, host=host if infos and len(timed_out) == len(infos) else None)
            if last_exc is None:
                raise ConnectError(f"no usable addresses for {host}:{port}")
            if isinstance(last_exc, TimeoutError):
                raise ConnectTimeout(str(last_exc))
            raise ConnectError(str(last_exc))

    return _GuardedAsyncBackend()


def _header(headers: dict, name: str) -> str:
    """Case-insensitive header read (tier 1 keeps the wire's casing)."""
    for k, v in (headers or {}).items():
        if k.lower() == name:
            return str(v)[:300]
    return ""


def _close_quietly(t: "asyncio.Future") -> None:
    """A hedge loser that still produced a response: close its stream."""
    if t.cancelled() or t.exception() is not None:
        return
    asyncio.ensure_future(t.result().aclose())


class _GuardedTransport(httpx.AsyncHTTPTransport):
    """AsyncHTTPTransport whose pool dials through the guarded backend.

    httpx's constructor does not expose httpcore's ``network_backend``
    param, so the pool's backend is swapped after construction (the pool
    hands its backend to each connection as it is created, so a
    pre-first-request swap is complete). Proxy pools are left as-is: with
    a proxy the dial targets the PROXY and the target name resolves
    proxy-side (the URL-literal guard still applies to the target
    string). The private reach is pinned by TestGuardedBackend -- an
    httpx/httpcore upgrade that reshapes the pool fails there loudly.
    """

    def __init__(self, *args, net_ctx: _LadderNetCtx | None = None, **kwargs):
        import httpcore
        super().__init__(*args, **kwargs)
        pool = getattr(self, "_pool", None)
        if isinstance(pool, httpcore.AsyncConnectionPool):
            pool._network_backend = _guarded_async_backend(net_ctx=net_ctx)

_RENDER_COULD_HELP = (
    "<script",
    'id="root"', "id='root'", 'id="app"', "id='app'",
    'id="__next"', 'id="__nuxt"', "data-reactroot",
)


def _with_captcha_url(verdict: Verdict, url: str, *, vendor: str = "") -> Verdict:
    """Overlay a final-URL wall without running the HTML classifier twice."""
    if verdict.blocked or verdict.ok or not is_captcha_url(url):
        return verdict
    return Verdict(
        False,
        blocked=True,
        vendor=verdict.vendor or vendor or None,
        reason="url:captcha",
        text_len=verdict.text_len,
    )


def _with_soft_landing(verdict: Verdict, url: str, final_url: str, *, vendor: str = "") -> Verdict:
    """Reject a homepage bounce without re-running the HTML classifier."""
    if not verdict.ok or not is_homepage_bounce(url, final_url):
        return verdict
    return Verdict(
        False,
        blocked=True,
        vendor=verdict.vendor or vendor or None,
        reason="soft_landing:homepage",
        text_len=verdict.text_len,
    )


def _default_engine_binary() -> Path:
    """Resolution order for the se-serve binary, shared by the primary and
    challenge engine clients: explicit env var, then a sibling checkout."""
    found = default_engine_path()
    if found:
        return found
    return (
        Path.home()
        / "Documents"
        / "searchio-engine"
        / "target"
        / "debug"
        / ("se-serve.exe" if os.name == "nt" else "se-serve")
    )

#: Floor on the raw body before a thin page may be accepted as a result.
#: Small enough to admit a genuinely minimal page, large enough to reject
#: an empty response dressed up as one.
MIN_THIN_BODY = 512


#: Certificate VERIFICATION failures as the three stacks word them (httpx /
#: OpenSSL, curl, reqwest / rustls). A protocol-version or cipher alert is
#: not in the list on purpose: tier 1's different TLS stack can genuinely
#: succeed where tier 0's handshake failed, and that climb is fair.
_CERT_FAILURE_MARKERS = (
    "certificate_verify_failed", "certificate verify failed", "certificate problem",
    "self signed certificate", "self-signed certificate", "invalid peer certificate",
    "unable to get local issuer certificate", "certificate subject name",
    "hostname mismatch", "unknownissuer", "certificate has expired", "certificate is not yet valid",
)


def _is_cert_failure(msg: str) -> bool:
    """Whether a transport error is a certificate that will never verify."""
    low = (msg or "").lower()
    return any(m in low for m in _CERT_FAILURE_MARKERS)


@lru_cache(maxsize=4096)
def domain_of(url: str) -> str:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    # The scheme's default port is no port (bug 151): "example.com:443"
    # keyed a second limiter bucket, profile and clearance entry beside
    # "example.com" -- one host, two rate budgets, and a clearance banked
    # under one spelling never replayed for the other. A trailing dot is
    # the same host too. Userinfo never keys anything.
    try:
        port = parts.port
    except ValueError:
        port = None
    if port and port != (443 if parts.scheme == "https" else 80):
        host = f"{host}:{port}"
    # Strip a "www." label only when a registrable name remains: www.com is
    # a site, and keying it under "com" merged its profile, limiter bucket
    # and clearance with every other TLD-only miss (iteration 51 rider).
    if host.startswith("www.") and host.count(".") >= 2:
        host = host[4:]
    return host


def _nav_error_landing(res: dict) -> str:
    """The nav_error_page refusal, recognized from either sidecar generation.

    A page-initiated navigation (page script or meta refresh) is followed
    NATIVELY by a real browser, and when the followed target is unreachable
    the tab commits Chromium's network-error page. Fixed sidecars refuse with
    the contractual ``nav_error_page`` token in the error text; an older
    patchright script still answers ok with the tab sitting on the error
    page, where the landed URL betrays it (``chrome-error://…``) — the belt.
    Either way the caller gets one honest refusal and the error-page DOM
    never ships as content (bug 32).
    """
    err = str(res.get("error") or "")
    if "nav_error_page" in err:
        return err
    landed = str(res.get("final_url") or res.get("url") or "")
    if landed.startswith("chrome-error://"):
        return f"nav_error_page: the tab committed the browser error page ({landed})"
    return ""


class Ladder:
    """Fetches URLs, escalating through transports until something readable comes back."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        sidecar: SidecarClient | None = None,
        challenge_sidecar: SidecarClient | None = None,
        session_id: str = "",
    ) -> None:
        self.s = settings or get_settings()
        self.s.ensure_state_dir()
        self.session_id = session_id or str(int(time.time()))
        #: Per-tenant cheap-tier cookie jars, LRU-bounded (bug 135).
        self._jars: OrderedDict[str, httpx.Cookies] = OrderedDict()
        self._closed = False
        #: Threads for the blocking tiers (bug 140): tier 1 and PDF
        #: extraction ran on the loop's DEFAULT executor -- 8 threads on a
        #: 4-core host for 24 concurrency slots, shared with DNS checks -- so
        #: fetches serialized behind each other. Sized to this ladder's own
        #: concurrency; closed with it.
        self._pool = ThreadPoolExecutor(
            max_workers=max(4, int(self.s.global_concurrency)), thread_name_prefix="searchio-blocking")

        self._state_backend = None
        sb_kind = str(getattr(self.s, "state_backend", "sqlite") or "sqlite").strip().lower()
        if sb_kind != "sqlite":
            from .state_backend import build_state_backend

            self._state_backend = build_state_backend(
                sb_kind,
                url=str(getattr(self.s, "state_backend_url", "") or ""),
                state_dir=self.s.state_dir,
            )

        self.cache = Cache(
            self.s.cache_path(), self.s.cache_ttl_s, self.s.cache_enabled,
            compress=bool(getattr(self.s, "cache_compress", False)),
            purge_on_open=bool(getattr(self.s, "cache_purge_on_open", False)),
            max_mb=int(getattr(self.s, "cache_max_mb", 0) or 0),
            backend=self._state_backend,
        )
        self.profiles = DomainStore(self.s.profile_path(), backend=self._state_backend)
        self.clearance = ClearanceStore(
            self.s.clearance_path(), self.s.clearance_enabled, self.s.clearance_ttl_s,
            max_ttl_s=(int(getattr(self.s, "clearance_max_ttl_s", 0) or 0)
                       if getattr(self.s, "clearance_cookie_expiry", False) else 0),
            domain_scope=bool(getattr(self.s, "clearance_domain_scope", False)),
        )
        # Seeded browser sessions (docs/SESSIONS.md): the platform's login
        # jars. An unset sessions_dir is a store that always misses -- nothing
        # in searchio changes behaviour until the directory exists.
        self.sessions = SessionStore(self.s.sessions_dir, self.s.state_dir)
        #: Site login: set by the Engine (searchio.login.LoginManager); None
        #: leaves every fetch exactly as it was.
        self.login_hook: Any = None
        # Warm session pool (net/warmpool.py): independent, pre-warmed browser
        # identities leased when a vendor refuses the one challenge browser.
        # Built only when enabled, so a default install opens no pool store
        # and imports nothing; its maintainer starts with warm() or on the
        # first lease, never at construction (no running loop here).
        self.warmpool: Any = None
        if int(getattr(self.s, "warm_pool_size", 0) or 0) > 0:
            from .warmpool import WarmPool

            self.warmpool = WarmPool(self.s)
            self.warmpool.prime_fn = self._warm_prime
        #: warm_pool_first_ttl_s: host -> monotonic expiry of "opens on a warm
        #: session", set when only a warm session's pass got the host through.
        self._warm_first: dict[str, float] = {}
        #: host -> monotonic expiry of "a warm pass banked a challenge cookie
        #: here": the cheap tiers get one try at replaying it (_warm_learn).
        self._warm_banked: dict[str, float] = {}
        self.limiter = DomainLimiter(
            rps=self.s.per_domain_rps,
            burst=self.s.per_domain_burst,
            max_rps=self.s.per_domain_max_rps,
            concurrency=self.s.global_concurrency,
        )
        if getattr(self.s, "api_rate_table", False):
            for host, (rps, burst) in API_RATES.items():
                self.limiter.configure(host, rps=rps, burst=burst)
        if self.s.per_domain_rps <= 4.0 and self.s.per_domain_burst <= 10:
            for host, (rps, burst) in SERP_RATES.items():
                self.limiter.configure(host, rps=rps, burst=burst)
        #: persist_rates: rates learned by earlier processes seed the limiter.
        self._rates = None
        if getattr(self.s, "persist_rates", False):
            from .ratelimit import RateStore

            self._rates = RateStore(self.s.state_dir / "rates.sqlite")
            self._rates.load_into(self.limiter)
        self.robots = RobotsCache(
            self._raw_get, policy=self.s.robots_policy,
            store_path=(self.s.state_dir / "robots.sqlite") if self.s.robots_persist else None,
            nonblocking=self.s.robots_nonblocking,
        )
        if self.s.sqlite_fast:
            for store in (self.cache, self.profiles, self.clearance, self.robots):
                db = getattr(store, "_db", None)
                if db is not None:
                    try:
                        db.execute("PRAGMA synchronous=NORMAL")
                    except Exception:  # noqa: BLE001 -- a pragma is never worth a startup
                        pass
        #: singleflight: identical concurrent fetches share one climb.
        self._inflight: dict[tuple, asyncio.Future] = {}
        #: Background refreshes (serp_swr_s), held against GC; cancelled on close.
        self._bg: set[asyncio.Task] = set()
        race_extra = [x.strip() for x in str(getattr(self.s, "dns_race_servers", "")).split(",")
                      if x.strip()]
        sidecar_ports = frozenset(
            p for p in (
                getattr(self.s, "sidecar_port", 0),
                getattr(self.s, "sidecar_challenge_port", 0),
                getattr(self.s, "sidecar_engine_port", 0),
            ) if isinstance(p, int) and p > 0
        )
        self._net_ctx = _LadderNetCtx(
            dns_ttl=float(self.s.dns_cache_ttl_s),
            dns_stale=bool(self.s.dns_stale_if_error),
            dns_race=bool(getattr(self.s, "dns_race", False)),
            dns_race_extra=race_extra,
            meta_strict=bool(getattr(self.s, "meta_refresh_strict", False)),
            allow_private_networks=bool(getattr(self.s, "allow_private_networks", True)),
            sidecar_ports=sidecar_ports,
        )
        # Keep _DNS_RACE synced for direct unit tests that instantiate Ladder(dns_race=True)
        # and then invoke _resolve_checked() directly without Ladder.fetch().
        # Do NOT touch _DNS_TTL[0] here so direct unit calls stay isolated from Ladder defaults.
        _DNS_RACE[0] = self._net_ctx.dns_race
        _DNS_RACE_EXTRA[:] = race_extra
        _CONNECT_STAGGER[0] = max(0.0, float(self.s.connect_stagger_ms) / 1000.0)
        _DEAD_TTL[0] = max(0.0, float(getattr(self.s, "dead_ip_ttl_s", 0) or 0))
        _DEAD_HOST_ON[0] = bool(getattr(self.s, "dead_host_memo", False))
        from . import sidecar as _sc

        _sc._FAST_PROBE[0] = bool(getattr(self.s, "sidecar_fast_probe", False))
        _sc._FAST_BOOT[0] = bool(getattr(self.s, "sidecar_fast_boot", False))
        persona_mod._REFRESH[0] = bool(getattr(self.s, "persona_refresh", False))
        persona_mod._HOST_OS[0] = bool(getattr(self.s, "persona_host_os", False))
        pdf_mod._FAST[0] = bool(getattr(self.s, "pdf_fast_extract", False))
        charset_mod._ON[0] = bool(getattr(self.s, "charset_detect", False))
        _sc._ENGINE_ENV["SE_CHARSET_DETECT"] = "1" if charset_mod._ON[0] else ""
        _sc._ENGINE_ENV["SE_TLS_IMPERSONATE"] = (
            "1" if getattr(self.s, "engine_tls_impersonate", False) else "")
        iso = int(getattr(self.s, "engine_isolates", 1) or 1)
        _sc._ENGINE_ENV["SE_JS_ISOLATES"] = str(min(iso, 8)) if iso > 1 else ""
        # engine_code_cache: the engine's own scripts keep their compiled
        # form between processes, beside the rest of the state.
        _sc._ENGINE_ENV["SE_CODE_CACHE_DIR"] = (
            str(self.s.state_dir / "engine-code-cache")
            if getattr(self.s, "engine_code_cache", False) else "")
        _sc._ENGINE_PROXY[0] = (
            (self.s.browser_proxy or self.s.proxy) if getattr(self.s, "engine_proxy", False) else "")
        from . import dnsrace as _dr

        _dr.NX_FAST[0] = bool(getattr(self.s, "dns_nx_fast", False))
        _dr.SERVFAIL_FAST[0] = bool(getattr(self.s, "dns_servfail_fast", False))
        _LINK_PROBE[0] = None
        _LINK_PROBES.clear()
        for lp in str(getattr(self.s, "link_probe", "") or "").split(","):
            lp = lp.strip()
            if not lp:
                continue
            h, _, p = lp.rpartition(":")
            try:
                _LINK_PROBES.append((h or lp, int(p) if h else 443))
            except ValueError:
                continue
        _LINK_PROBE[0] = _LINK_PROBES[0] if _LINK_PROBES else None
        _DEAD_PATH[0] = None
        if _DEAD_TTL[0] > 0 and getattr(self.s, "dead_ip_persist", False):
            _DEAD_PATH[0] = Path(self.s.state_dir) / "dead_ips.json"
            _load_dead(_DEAD_PATH[0])
        #: tier1_pool: curl_cffi Sessions, one per (worker thread, target).
        self._cffi_local = threading.local()
        self._cffi_sessions: list = []
        #: tier1_async: shared AsyncSessions, one per impersonation target.
        self._async_cffi: dict[str, Any] = {}
        #: offloop_imports: the first-use imports, already running on a
        #: worker thread while the process builds the rest and fans out.
        self._preimport = (self._pool.submit(_first_use_imports)
                           if getattr(self.s, "offloop_imports", False) else None)
        if self.s.sidecar_engine:
            # Engine tier 2. A missing binary must surface as a loud,
            # actionable "engine binary not found" at escalation time, never
            # as a silent fallback to patchright -- so when resolution fails
            # we still hand the client the path we WOULD have used, letting
            # ensure() raise its not-found reason naming it.
            # A client the caller handed us is the caller's to close (bug
            # 103): closing it here killed the span suite's shared engine
            # after every control row, and autostart quietly respawned it.
            self._owns_sidecar = sidecar is None
            self.sidecar = sidecar or SidecarClient(
                url=self.s.sidecar_url,
                binary=_default_engine_binary(),
                port=self.s.sidecar_port,
                autostart=self.s.sidecar_autostart,
                boot_timeout_s=self.s.sidecar_boot_timeout_s,
                request_timeout_s=self.s.tier2_timeout_s,
            )
        else:
            # A client the caller handed us is the caller's to close (bug
            # 103): closing it here killed the span suite's shared engine
            # after every control row, and autostart quietly respawned it.
            self._owns_sidecar = sidecar is None
            self.sidecar = sidecar or SidecarClient(
                url=self.s.sidecar_url,
                script=self.s.sidecar_script,
                port=self.s.sidecar_port,
                token=self.s.sidecar_token,
                python=self.s.sidecar_python,
                proxy=self.s.browser_proxy or self.s.proxy,
                autostart=self.s.sidecar_autostart,
                boot_timeout_s=self.s.sidecar_boot_timeout_s,
                request_timeout_s=self.s.tier2_timeout_s,
            )

        # Challenge/fidelity sidecar (the other backend). Built lazily on the
        # first rendered fetch or auto-rescue -- a plain run must never pay
        # for a browser (or a second engine) it never needed.
        self._challenge: SidecarClient | None = challenge_sidecar

        self._http: httpx.AsyncClient | None = None
        #: stall_hedge_ms: a second client with its own pool, so a hedge
        #: dials a fresh connection instead of queueing behind the stalled one.
        self._hedge_http: httpx.AsyncClient | None = None
        #: stall_hedge_ms: per-host time-to-headers EMA (seconds).
        self._ttfb: dict[str, float] = {}
        self._stats: dict[str, int] = {}
        #: Bounded ring of the last few clearance-capture outcomes, names and
        #: domains only (never values -- cookies are credentials). The 2026-09-18
        #: realtor opener pass banked nothing while fourteen other domains bank
        #: fine; the old silent return left no way to tell a timing miss from a
        #: jar-snapshot gap, so every non-banking capture now leaves a note.
        self._capture_notes: deque[str] = deque(maxlen=8)
        #: crawl_delay_interval: per domain, the earliest next request time.
        self._crawl_next: dict[str, float] = {}
        #: pdf_reuse_bytes: tier-0 PDF bodies (url -> bytes), newest last.
        self._pdf_raw: dict[str, bytes] = {}

    # ── public API ───────────────────────────────────────────────────────────

    def _cache_variant(self, rendered: bool) -> str:
        """The cache key's variant: rendered/plain, and the TENANT for a
        tenant-scoped fetch (bug 138: keyed by URL alone, a body fetched under
        tenant A's cookies -- A's private page -- was served from cache to
        tenant B and to the default tenant). The default tenant's cache stays
        shared, as before."""
        base = "rendered" if rendered else ""
        if ACCEPT_MD.get():
            base = f"{base}|md" if base else "md"
        sid = _FETCH_SESSION.get()
        if sid and sid != self.session_id:
            return f"{base}|s:{sid}" if base else f"s:{sid}"
        return base

    def _jar(self) -> httpx.Cookies:
        """The cookie jar of the tenant whose fetch is in progress."""
        sid = _FETCH_SESSION.get() or self.session_id
        jar = self._jars.get(sid)
        if jar is None:
            jar = self._jars[sid] = httpx.Cookies()
        self._jars.move_to_end(sid)
        while len(self._jars) > _JARS_MAX:
            self._jars.popitem(last=False)
        return jar

    async def fetch(
        self,
        url: str,
        *,
        max_tier: int | None = None,
        force_tier: int | None = None,
        use_cache: bool = True,
        referer: str = "",
        rendered: bool = False,
        session: str = "",
    ) -> FetchResult:
        """Retrieve ``url`` for one tenant; see :meth:`_fetch_shared`.

        stale_if_error_s: a fetch the NETWORK failed (a transient error --
        never a block, a robots refusal or a policy refusal) is answered
        from an expired cache entry up to that many seconds past its TTL.
        On a link that drops out, a page read an hour ago beats an error.
        """
        # Site login (searchio.login): a read of a site the user listed that
        # comes back logged out signs in again once, then reads again. The
        # hook calls back into this method; the flag keeps that call plain.
        hook = getattr(self, "login_hook", None)
        if hook is not None and not _IN_LOGIN_HOOK.get() and hook.covers(url):
            tok_login = _IN_LOGIN_HOOK.set(True)
            try:
                return await hook.read(
                    self.fetch, url, max_tier=max_tier, force_tier=force_tier,
                    use_cache=use_cache, referer=referer, rendered=rendered, session=session)
            finally:
                _IN_LOGIN_HOOK.reset(tok_login)
        try:
            return await self._fetch_shared(
                url, max_tier=max_tier, force_tier=force_tier, use_cache=use_cache,
                referer=referer, rendered=rendered, session=session)
        except TransientError as exc:
            grace = self.s.stale_if_error_s
            if (grace <= 0 or not use_cache or isinstance(exc, (TargetRefused, RateLimited))):
                raise
            stale = self.cache.get(url, variant=self._cache_variant(rendered), stale_for=grace)
            if not stale:
                raise
            self._bump("cache_stale_if_error")
            return FetchResult(**{**stale, "from_cache": True, "via": "cache-stale-error"})

    async def _fetch_shared(
        self,
        url: str,
        *,
        max_tier: int | None = None,
        force_tier: int | None = None,
        use_cache: bool = True,
        referer: str = "",
        rendered: bool = False,
        session: str = "",
    ) -> FetchResult:
        """Retrieve ``url`` for one tenant; see :meth:`_fetch`.

        ``session`` names the tenant whose cheap-tier cookie jar this fetch
        reads and deposits into (bug 135). Empty inherits the enclosing
        fetch's tenant (internal refetches) or the ladder's own session.
        """
        if self._closed:
            # A closed ladder used to recreate its client lazily and keep
            # serving -- resources nobody closes again (bug 137, the shape
            # of bug 103 from the other side).
            raise RuntimeError("Ladder is closed")
        tok = _FETCH_SESSION.set(session or _FETCH_SESSION.get() or self.session_id)
        net_tok = _CUR_NET_CTX.set(self._net_ctx)
        try:
            # A host with a seeded session is never coalesced: each request
            # under a login jar may rotate it (docs/SESSIONS.md 3.5), and
            # merging N fetches into one would drop N-1 rotations.
            if not self.s.singleflight or self.sessions.for_host(domain_of(url)) is not None:
                return await self._fetch(url, max_tier=max_tier, force_tier=force_tier,
                                         use_cache=use_cache, referer=referer,
                                         rendered=rendered)
            # Identical concurrent fetches -- same URL, same tenant, same
            # knobs -- share one climb: a swarm's workers searching the same
            # thing used to send the same SERP request N times, each paying
            # the limiter and each a fresh block signal.
            # The task-scoped variants are part of the identity too: a
            # plain fetch that joined an in-flight markdown-negotiated one
            # received the markdown body (and a budget-cut PDF, a soft-capped
            # page). A soft cap reports through its own out-list, so it never
            # shares at all.
            soft = BODY_SOFT_CAP.get()
            key = (url, max_tier, force_tier, use_cache, referer, rendered,
                   _FETCH_SESSION.get(), bool(ACCEPT_MD.get()), PDF_CHAR_BUDGET.get(),
                   id(soft) if soft is not None else 0, bool(COND_HEADERS.get()))
            while True:
                fut = self._inflight.get(key)
                if fut is None:
                    break
                # wait(), not shield(): a LEADER that was cancelled (a hedge
                # loser, a timed-out provider) must not cancel its waiters --
                # they take the climb over themselves.
                await asyncio.wait({fut})
                if not fut.cancelled():
                    return fut.result().model_copy(deep=True)
            fut = asyncio.get_running_loop().create_future()
            self._inflight[key] = fut
            try:
                res = await self._fetch(url, max_tier=max_tier, force_tier=force_tier,
                                        use_cache=use_cache, referer=referer,
                                        rendered=rendered)
            except asyncio.CancelledError:
                fut.cancel()
                raise
            except BaseException as exc:
                if not fut.done():
                    fut.set_exception(exc)
                    fut.exception()  # retrieved: no waiter is not an error
                raise
            finally:
                self._inflight.pop(key, None)
            if not fut.done():
                fut.set_result(res)
            return res
        finally:
            _CUR_NET_CTX.reset(net_tok)
            _FETCH_SESSION.reset(tok)

    async def _fetch(
        self,
        url: str,
        *,
        max_tier: int | None = None,
        force_tier: int | None = None,
        use_cache: bool = True,
        referer: str = "",
        rendered: bool = False,
    ) -> FetchResult:
        """Retrieve ``url``, climbing tiers until the content is readable.

        Raises :class:`Blocked` if every permitted tier was refused, or
        :class:`TransientError` if the network never cooperated.

        ``rendered=True`` routes tier 2 through the challenge/fidelity
        sidecar (a real browser when the primary is the engine) instead of
        the primary sidecar -- the explicit, expensive "just render it" knob.
        With the default configuration (engine primary, patchright
        challenge) an unreadable engine tier-2 answer is also retried once
        through the challenge sidecar automatically; disable with
        ``sidecar_challenge_auto=False``.

        Domains in ``Settings.rendered_first_domains`` (the adaptive class:
        hosts that 429 the initial document and serve content only after
        browser-grade behavior) open directly on the challenge sidecar
        instead of the cheap tiers, with the normal climb as the fallback
        when the browser pass fails; see :meth:`_rendered_first`.
        """
        started = time.monotonic()
        # Policy gate on the request itself, before any tier, cache, or
        # robots work: link-local/unspecified IP literals and non-http(s)
        # schemes are never fetched (bug 25 -- a 302 to the cloud metadata
        # endpoint rode every stack's auto-follow before this guard).
        why = _refused_target(url)
        if why:
            raise TargetRefused(f"target_refused: {why} ({url[:120]})")
        dom = domain_of(url)
        ceiling = self.s.max_tier if max_tier is None else min(max_tier, self.s.max_tier)

        cached_row: tuple[Any, float] | None = None
        if use_cache:
            # Rendered requests cache under their own variant: a cheap-tier
            # body (e.g. an Amazon shell read_page returned) must never answer
            # read_page_rendered -- the caller paid for browser fidelity and
            # getting the shell back from cache both lies about the stamp and
            # invites the model to retry the same doomed call.
            variant = self._cache_variant(rendered)
            swr = SERP_SWR.get()
            max_window = self.cache.ttl_s + max(
                swr if swr > 0 else 0.0,
                self.s.revalidate_max_age_s if self.s.revalidate_cache else 0.0,
            )
            get_age = getattr(self.cache, "get_with_age", None)
            if callable(get_age):
                cached_row = get_age(url, variant=variant, max_age=max_window)
                if cached_row is not None and cached_row[1] <= self.cache.ttl_s:
                    out = FetchResult(**{**cached_row[0], "from_cache": True, "via": "cache"})
                    out._classified_ok = True
                    return out
                if cached_row is not None and swr > 0 and cached_row[1] <= self.cache.ttl_s + swr:
                    stale = cached_row[0]
                else:
                    stale = None
            else:
                hit = self.cache.get(url, variant=variant)
                if hit:
                    out = FetchResult(**{**hit, "from_cache": True, "via": "cache"})
                    out._classified_ok = True
                    return out
                stale = (self.cache.get(url, variant=variant, stale_for=swr) if swr > 0 else None)
            if stale:
                # Stale-while-revalidate (search fetches only): the
                # expired SERP answers now; a background refetch -- same
                # tenant, same knobs, via the singleflight path so a
                # burst refreshes once -- replaces it for the next ask.
                self._bump("cache_stale_served")

                async def refresh() -> None:
                    # A normal cached fetch with SWR off in this task's
                    # context: the fresh read misses (expired), the climb
                    # runs, and the success path writes the cache.
                    SERP_SWR.set(0.0)
                    await self.fetch(url, max_tier=max_tier, force_tier=force_tier,
                                     referer=referer, rendered=rendered)

                t = asyncio.ensure_future(refresh())
                self._bg.add(t)
                t.add_done_callback(self._bg_done)
                return FetchResult(**{**stale, "from_cache": True, "via": "cache-stale"})

        if (self.s.robots_skip_apis and self.s.robots_policy != "enforce"
                and dom in API_RATES):
            # A documented JSON API is called as its docs say, not crawled:
            # its robots.txt (often a 404, or a site-wide file that only
            # annotates under warn) is not worth a request on first contact.
            rinfo = RobotsInfo(allowed=True, checked=False, reason="api_host")
        else:
            rinfo = await self.robots.check(url)
        # revalidate_cache: an expired entry with validators is re-asked
        # conditionally (tier 0); a 304 below answers from it.
        cond_stale = None
        cond_tok = None
        if use_cache and self.s.revalidate_cache:
            if cached_row is not None and cached_row[1] <= self.cache.ttl_s + self.s.revalidate_max_age_s:
                old = cached_row[0]
            elif getattr(self.cache, "get_with_age", None) is None:
                old = self.cache.get(url, variant=self._cache_variant(rendered),
                                     stale_for=self.s.revalidate_max_age_s)
            else:
                old = None
            if old and (old.get("etag") or old.get("last_modified")):
                cond = {}
                if old.get("etag"):
                    cond["If-None-Match"] = old["etag"]
                if old.get("last_modified"):
                    cond["If-Modified-Since"] = old["last_modified"]
                cond_stale = old
                cond_tok = COND_HEADERS.set(cond)
        try:
            if self._warm_opens(dom, ceiling, force_tier, rinfo):
                # A warm session got this host through recently: open there
                # instead of paying the whole refused climb first. A miss
                # unlearns the host and falls through to the normal climb.
                res = await self._warm_pass(url, dom, started=started, use_cache=use_cache,
                                            rendered=rendered, esc=["warm_first"], paid=False)
                if res is not None:
                    return res
                self._warm_first.pop(dom, None)
            try:
                res = await self._climb(url, dom, ceiling, rinfo, max_tier=max_tier,
                                        force_tier=force_tier, use_cache=use_cache,
                                        referer=referer, rendered=rendered, started=started,
                                        cond_stale=cond_stale)
            except (Blocked, TransientError) as exc:
                # Every tier this fetch may use was refused. The refusal
                # judged ONE identity (the cheap tiers' fingerprint, then the
                # shared challenge browser); a warm session is another one.
                # A climb that ended without content AFTER a wall counts too:
                # _climb names the wall the rescue browser was launched over.
                blk = exc if isinstance(exc, Blocked) else getattr(exc, "superseded_block", None)

                async def public_fallback() -> FetchResult | None:
                    if blk is not None:
                        return await self._x_public_oembed(url, blk, started)
                    return None

                if blk is None or not self._warm_rescues(blk, ceiling, force_tier):
                    recovered = await public_fallback()
                    if recovered is not None:
                        return recovered
                    raise
                esc = list(getattr(blk, "escalations", None) or [f"blocked:{blk.reason}"])
                res = await self._warm_pass(url, dom, started=started, use_cache=use_cache,
                                            rendered=rendered, esc=esc, paid=True)
                if res is None:
                    recovered = await public_fallback()
                    if recovered is not None:
                        return recovered
                    raise
            if getattr(self.s, "addrset_tier_memo", False) and not res.from_cache:
                self._addrset_learn(url, res)
            if (res.tier < 2 and not res.from_cache and self.warmpool is not None
                    and "tier2:warm_session" not in res.escalations):
                cheap = getattr(self.warmpool, "need_cheap", None)
                if cheap is not None:
                    cheap(dom)  # a cheap tier reads it again: stop opening it on the pool
            return res
        finally:
            if cond_tok is not None:
                COND_HEADERS.reset(cond_tok)

    async def _x_public_oembed(self, url: str, exc: Blocked, started: float) -> FetchResult | None:
        """Recover a refused public status through X's own oEmbed endpoint.

        Full-page acquisition (and any eligible warm identity) runs first.
        This path is anonymous even when the refused read was tenant-scoped,
        and never turns an oEmbed failure into a different terminal error.
        """
        if exc.status != 403 or not getattr(self.s, "x_public_oembed_fallback", False):
            return None
        from ..leanread import x_oembed_fallback

        candidate = x_oembed_fallback(url)
        if candidate is None:
            return None
        api, build = candidate
        # A tenant's cookies must not ride an anonymous recovery request.
        tok = _FETCH_SESSION.set(self.session_id)
        try:
            res = await self.fetch(api, max_tier=1)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 -- the original refusal remains authoritative
            return None
        finally:
            _FETCH_SESSION.reset(tok)
        if res.status != 200:
            return None
        try:
            built = build(res.body or "")
        except Exception:  # noqa: BLE001 -- malformed upstream data is a miss
            return None
        if built is None:
            return None
        _title, markup = built
        esc = list(getattr(exc, "escalations", None) or ()) + ["x_public_oembed"]
        return FetchResult(
            url=url,
            final_url=url,
            status=200,
            body=markup,
            content_type="text/html; charset=utf-8",
            tier=res.tier,
            via=f"{res.via}+x-oembed",
            elapsed_ms=int((time.monotonic() - started) * 1000),
            escalations=esc,
            rendered=False,
        )

    async def _climb(self, url, dom, ceiling, rinfo, *, max_tier, force_tier, use_cache,
                     referer, rendered, started, cond_stale):
        if not self.robots.permits(rinfo):
            raise Blocked("disallowed_by_robots", vendor="robots")

        async def robots_landing_gate(final: str, esc: list[str]) -> None:
            """robots.txt applies to the URL actually served (bug 95): a
            redirect to a disallowed path used to be fetched and served
            under enforce, and went unannotated under warn."""
            if not final or urlsplit(final)[:3] == urlsplit(url)[:3]:
                return
            info = await self.robots.check(final)
            if info.allowed:
                return
            esc.append("robots:disallowed_redirect_target")
            if not self.robots.permits(info):
                raise Blocked("disallowed_by_robots", vendor="robots")

        start = force_tier if force_tier is not None else self.profiles.start_tier(dom, ceiling)
        #: Whether this climb opened on tier 1 to replay a banked challenge
        #: cookie (clearance_start_tier): the render-first memo is learned
        #: only once that cheaper route was tried and refused.
        clearance_replayed = False
        if force_tier is None and getattr(self.s, "serp_tier_hints", False):
            start = self._hinted_start(dom, start, ceiling)
        if (force_tier is None and start == 0 and ceiling >= 1 and not rendered
                and getattr(self.s, "addrset_tier_memo", False)):
            start = await self._addrset_start(url, dom)
        if force_tier is None and _FETCH_SESSION.get() not in ("", self.session_id) and start > 0:
            # A tenant-scoped fetch starts at the ISOLATED tiers (bug 136):
            # the domain profile learns to begin at the browser after a
            # wall, and the browser's cookie store is one per process --
            # so every tenant's later read of that host, plain pages
            # included, rode through shared cookies. Tier 0/1 keep per-
            # tenant jars; the browser is reached only when actually refused.
            start = 0
        if (force_tier is None and start == 2 and not rendered
                and getattr(self.s, "clearance_start_tier", False)
                and not self._rendered_first(dom) and not self._learned_first(dom)):
            # clearance_start_tier: the profile opens this host at the
            # browser because the cheap tiers drew a wall -- but a challenge
            # cookie banked since is exactly what makes tier 1 pass. Without
            # this the cookie was only ever replayed on the 1-in-12 probe.
            banked = self._clearance_get(dom)
            if banked is not None and banked.has_challenge_cookie():
                start = 1
                clearance_replayed = True
                self._bump("clearance_start_tier1")
        #: Adaptive-host opener (probe ec52690, config comment on
        #: ``rendered_first_domains``): hosts in that class 429 the initial
        #: document and serve content only after browser-grade behavior, so
        #: the cheap tiers can never pass them -- and iteration 19's honest
        #: 429 means no unaided fetch ever reaches the browser. Open these
        #: directly on the challenge sidecar; when that pass fails, hand off
        #: to the normal climb (advance()) rather than exhausting above it.
        #: Skipped for explicit force_tier/rendered requests, a ceiling below
        #: 2, a profile that already opens at tier 2, and tenant-scoped
        #: fetches (the browser jar is per-process; bug 136).
        opener = (
            force_tier is None
            and not rendered
            and 2 <= ceiling
            and _FETCH_SESSION.get() in ("", self.session_id)
            and ((start < 2 and self._rendered_first(dom)) or self._learned_first(dom))
        )
        #: The opener came from the learned memo, not the operator's list.
        memo_opener = opener and not (start < 2 and self._rendered_first(dom))

        def advance() -> None:
            """Move to the next tier -- or, after a failed opener, hand off
            to the normal climb at the profile's starting tier."""
            nonlocal tier, rendered_pass, fallback_pending
            if fallback_pending:
                fallback_pending = False
                if memo_opener and self.profiles.forget_render_first(dom):
                    # The render stopped serving this host: unlearn, so the
                    # next read climbs (and may end on the warm pool).
                    self._bump("render_first_unlearned")
                tier, rendered_pass = start, bool(rendered)
            else:
                tier += 1

        escalations: list[str] = []
        if memo_opener:
            escalations.append("tier2:render_first")
            self._bump("render_first_open")
        last_block: Blocked | None = None
        #: The tier that drew the most recent block: a thin page from a
        #: HIGHER tier got past that wall and outranks it (iteration 31).
        last_block_tier = -1
        last_transient: Exception | None = None
        #: The block verdict a rescue pass was launched over (bug 74): if the
        #: rescue's own infrastructure then fails, the SITE's refusal is
        #: still the answer, not "try again".
        rescued_block: Blocked | None = None
        #: The anti-bot vendor any tier identified (bug 166): the cheap
        #: tiers see the origin's headers, a browser-backed tier often does
        #: not, and the Blocked the caller gets is the LAST tier's -- so a
        #: wall two tiers named came out as "blocked by unknown". The first
        #: identification stands for the whole climb.
        seen_vendor: str | None = None
        #: Best 2xx body that failed only a content heuristic, kept as a
        #: fallback so a thin page beats no page.
        best: tuple | None = None
        #: The latest attempt's conclusive 404/410. A later tier can still pass,
        #: so the typed terminal error is raised only after the climb settles.
        not_found: NotFound | None = None
        #: PDF extraction fires at most once per fetch -- every tier downloads
        #: the same bytes, so a failed extract is terminal, not climb-worthy.
        pdf_tried = False
        #: Seeded sessions (docs/SESSIONS.md): the site's jar, resolved once
        #: per fetch. A file deleted mid-climb simply stops matching on the
        #: next fetch (acceptance 5).
        sess0: SiteSession | None = self.sessions.for_host(dom)
        #: The session retry fires at most once per fetch and only on a wall:
        #: the anonymous attempt's bookkeeping (clearance drop, record_block)
        #: always runs first, then the SAME tier runs again with the jar.
        session_retried = False
        session: SiteSession | None = None
        if sess0 is not None and getattr(sess0, "eager", False):
            # Site login: a session the user's own sign-in made rides from
            # the first attempt (SiteSession.eager says why).
            session, session_retried = sess0, True
        #: Whether the current tier-2 pass (if tier 2 is where we are) goes
        #: through the challenge sidecar instead of the primary one.
        rendered_pass = bool(rendered) or opener
        engine_render_tried = False
        fallback_pending = opener

        tier = 2 if opener else start
        #: escalate_no_wait: the attempt right after a block (the climb to a
        #: better client, or the jar retry) is the SAME logical request; the
        #: block's backoff governs the host's next fetches, not this one. A
        #: provider-level fallback marks its first attempt through the
        #: task-scoped flag because it begins a new Ladder.fetch call.
        permit_paid = bool(getattr(self.s, "escalate_no_wait", False) and ESCALATION_NO_WAIT.get())
        #: wall_refund: the limiter's state just before this climb's first
        #: block, handed back if a higher tier then passes.
        wall_snap: tuple[float, float] | None = None
        while tier <= ceiling:
            # Only the most recent attempt may supply the terminal outcome.
            not_found = None
            if tier == 2 and getattr(self.s, "skip_dead_tier", False):
                # skip_dead_tier: a sidecar already found unreachable is
                # sticky (SidecarClient.available) -- the attempt would fail
                # at once, so it must not first wait out the host's permit
                # (~2.7 s after a block) to learn that again.
                client = self._client_for(rendered_pass)
                if not client.available:
                    escalations.append(f"tier{tier}:sidecar_unavailable")
                    last_transient = SidecarUnavailable(client._unavailable_reason)
                    advance()
                    continue
            # The per-domain permit and the crawl delay come BEFORE the global
            # slot (bug 139): held inside it, callers queued on one throttled
            # host occupied every slot while they slept, and an unrelated
            # host waited seconds for nothing. The slot bounds in-flight
            # network work only.
            # The bound rides only when set: test doubles override acquire
            # with the old one-argument signature (the conditional-kwarg rule).
            max_wait = MAX_LIMITER_WAIT.get()
            if permit_paid:
                permit_paid = False
            elif max_wait is None:
                await self.limiter.acquire(dom)
            else:
                await self.limiter.acquire(dom, max_wait)
            if rinfo.crawl_delay:
                # A host that states a crawl-delay has told us its price.
                delay = min(rinfo.crawl_delay, 10.0)
                if getattr(self.s, "crawl_delay_interval", False):
                    # crawl_delay_interval: the delay is the GAP between two
                    # requests to the host, not a toll on each one. The slot
                    # is reserved before sleeping, so concurrent fetches queue
                    # one delay apart -- the same rate cap, no idle first wait.
                    now = time.monotonic()
                    nxt = self._crawl_next.get(dom, 0.0)
                    self._crawl_next[dom] = max(now, nxt) + delay
                    if nxt > now:
                        await asyncio.sleep(nxt - now)
                else:
                    await asyncio.sleep(delay)
            attempt_started = time.time()
            async with self.limiter.slot():
                try:
                    # The session kwarg only exists once a wall set it: five
                    # test suites override _try_tier with the old narrow
                    # signature, and none of them needs to know about jars.
                    sess_kw = {"session": session} if session is not None else {}
                    res = await self._try_tier(tier, url, referer=referer, rendered=rendered_pass, **sess_kw)
                except TargetRefused:
                    # A policy refusal is PERMANENT: no tier can fetch a
                    # refused target, so retrying and climbing are both
                    # pure waste (and the climb drowned the refusal text
                    # under the last tier's unrelated error -- bug 25's
                    # suite shape). Out of the loop, at once.
                    raise
                except NavErrorPage:
                    # The browser followed a page-initiated navigation into
                    # its network-error page. Like a policy refusal this
                    # fetch is decided: the shell fetch proved the network,
                    # and re-fetching the shell re-follows the same script
                    # into the same dead end -- no same-tier retry, and tier
                    # 2 is the ceiling so there is nothing to climb to
                    # (bug 32).
                    raise
                except TransientError as exc:
                    if _is_cert_failure(str(exc)):
                        # A certificate that does not verify is a DECIDED
                        # fetch (bug 157): no retry can change the chain, no
                        # tier can make it valid, and the climb used to
                        # replace this reason with the engine's "request
                        # failed" -- an agent could not tell a bad cert from
                        # a dead host. Out of the loop with the reason kept.
                        escalations.append(f"tier{tier}:tls_invalid_cert")
                        raise TransientError(f"tls_invalid_cert: {exc}") from exc
                    # Network trouble is not refusal. Retry this same tier once,
                    # then give up on it. Climbing to the next CHEAP tier is
                    # fair -- tier 1's different TLS stack genuinely dodges
                    # selective connection resets -- but a flake must never be
                    # what boots a real browser: when tier 2 IS a browser
                    # (patchright primary), stop here. Engine tier 2 is cheap,
                    # so climbing to it stays allowed. The comment above used
                    # to say "do NOT escalate" while the code climbed into the
                    # browser anyway -- bench/span.py ctl.timeout_not_escalated
                    # caught the contradiction. Escape hatch for a host that
                    # only answers the browser: force_tier/rendered=True.
                    last_transient = exc
                    try:
                        sess_kw = {"session": session} if session is not None else {}
                        res = await self._try_tier(tier, url, referer=referer, rendered=rendered_pass, **sess_kw)
                    except TransientError as exc2:
                        last_transient = exc2
                        escalations.append(f"tier{tier}:transient")
                        if tier + 1 == 2 and self._primary_kind() == "patchright":
                            break
                        advance()
                        continue
                    except SidecarUnavailable as exc2:
                        # The retry found the sidecar gone (a flake, then
                        # sticky-unavailable): the same bookkeeping the
                        # first-attempt branch below does -- not an escape
                        # past the loop with no stamp and no exhaustion
                        # message (iteration 31).
                        escalations.append(f"tier{tier}:sidecar_unavailable")
                        last_transient = exc2
                        advance()
                        continue
                except SidecarUnavailable as exc:
                    escalations.append(f"tier{tier}:sidecar_unavailable")
                    last_transient = exc
                    advance()
                    continue

            status, headers, body, ctype, final_url = res
            if status == 304 and cond_stale is not None:
                # Unchanged: the cached body is current. Re-put it so its
                # TTL restarts, and answer without a body on the wire.
                self._bump("cache_revalidated")
                self._cache_put(url, {**cond_stale}, variant=self._cache_variant(rendered),
                                tier=cond_stale.get("tier", 0))
                return FetchResult(**{**cond_stale, "from_cache": True,
                                      "via": "cache-revalidated"})
            verdict = classify(
                status, headers, body, content_type=ctype, min_text=self.s.min_text_chars
            )
            verdict = _with_captcha_url(verdict, final_url or url, vendor=seen_vendor or "")
            verdict = _with_soft_landing(verdict, url, final_url or url, vendor=seen_vendor or "")
            if status == 200 and verdict.reason == "http_404":
                # A hydrated item-not-found shell can carry a 200 transport
                # status. Normalize it before the decisive-404 and final-error
                # paths so the caller sees not-found, never a generic success.
                status = 404
            seen_vendor = seen_vendor or verdict.vendor
            if (
                tier == 0
                and not verdict.ok
                and not verdict.blocked
                and ACCEPT_MD.get()
                and getattr(self.s, "md_stub_passthrough", False)
                and 200 <= status < 300
                and "markdown" in (ctype or "").lower()
                and verdict.reason.startswith(("too_thin", "empty_mount"))
            ):
                # md_stub_passthrough: a host that negotiates markdown can
                # answer an index page with a stub ("# Get started", 16 bytes
                # on docs.docker.com, whose HTML is 182 KB). That is not a JS
                # shell -- the HTML variant is complete -- so hand the stub
                # to the caller (Engine.read re-reads as HTML) instead of
                # climbing to tiers that would ask for the same markdown.
                # Never cached: the md variant must not pin a stub.
                self._bump("md_stub_passthrough")
                return FetchResult(
                    url=url, final_url=final_url or url, status=status, body=body,
                    content_type=ctype, tier=tier, via=TIER_NAMES.get(tier, str(tier)),
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                    escalations=escalations + [f"tier{tier}:{verdict.reason}", "md_stub"],
                    rendered=False,
                )
            if getattr(self.s, "ratelimit_aware", False) and (
                    dom in API_RATES or MAX_LIMITER_WAIT.get() is not None
                    or not getattr(self.s, "ratelimit_api_only", False)):
                # ratelimit_api_only: a documented API's or a search
                # provider's 429/503 is a quota (providers bound their permit
                # wait, MAX_LIMITER_WAIT). A PAGE read's 429 may be an anti-
                # bot challenge (the rendered-first opener class serves
                # content only after browser-grade behavior), so page reads
                # keep the climb and per-tier backoff.
                wait = _rate_limit_wait(status, headers)
                if (wait is None and status == 503 and getattr(self.s, "ratelimit_503", False)
                        and not verdict.blocked and "challenge" not in verdict.reason):
                    # ratelimit_503: a 503 that states Retry-After is "come
                    # back in N s" (Wikimedia's per-IP API limit: 503 +
                    # Retry-After 41, found live) -- every tier asks the same
                    # server, so climbing only re-asks a host that said wait.
                    ra = next((str(v).strip() for k, v in (headers or {}).items()
                               if str(k).lower() == "retry-after"), "")
                    if ra.isdigit():
                        wait = min(max(float(ra), 1.0), 3600.0)
                if wait is not None:
                    # A per-IP quota: every tier draws the same answer, and a
                    # 403 must not pin the host's profile above tier 0.
                    self.limiter.record_block(dom)
                    self._bump(f"tier{tier}_rate_limited")
                    raise RateLimited(f"rate_limited: {dom} ({status}), retry in {wait:.0f}s",
                                      retry_after=wait)

            # PDF interception: classify just told us the bytes are a PDF
            # (envelope content-type or body magic). The tier contract hands
            # us a decoded str, which PDF bytes do not survive, so the text
            # comes from a dedicated bounded byte re-fetch (see _pdf_text).
            # Once per fetch: every tier downloads the same file, so a failed
            # extract is terminal for this fetch, not a reason to climb.
            if (
                not verdict.ok
                and verdict.reason in _PDF_REASONS
                and not pdf_tried
                and self.s.pdf_extraction
            ):
                pdf_tried = True
                if tier == 2:
                    # The browser that reached the PDF may have cleared a
                    # wall to get there; the extraction refetch rides the
                    # tier-0 client with the BANKED clearance, so bank it
                    # now -- the ok path only banks after classify, and a
                    # gated PDF's refetch drew the wall again
                    # (pdf_text:refetch_failed; iteration 31).
                    await self._bank_clearance(dom, self._client_for(rendered_pass))
                text, stamp = await self._pdf_text(final_url or url)
                if text is not None:
                    self.limiter.record_success(dom)
                    self.profiles.record_success(dom, tier)
                    self._bump(f"tier{tier}_ok")
                    self._bump("pdf_text_ok")
                    out = FetchResult(
                        url=url,
                        final_url=final_url or url,
                        status=status,
                        body=text,
                        content_type=ctype,
                        tier=tier,
                        via=TIER_NAMES.get(tier, str(tier)),
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                        escalations=escalations + [f"tier{tier}:{verdict.reason}", stamp],
                        rendered=False,
                    )
                    # A jar ever attached means this body was read as a
                    # logged-in identity: private page, never shared-cache
                    # material (bug 138's shape, one tier up).
                    budget_cut = PDF_CHAR_BUDGET.get() > 0 and stamp.endswith(":capped")
                    if use_cache and session is None and not budget_cut:
                        self._cache_put(url, out.model_dump(exclude={"from_cache"}),
                                        variant=self._cache_variant(rendered), tier=tier)
                    return out
                # Extraction failed (scanned, rotten, oversized, refetch drew
                # a wall): record the honest reason and climb. PDF reasons
                # are not in _RESCUE_REASONS, so no browser pass fires.
                escalations.append(f"tier{tier}:{verdict.reason}/{stamp}")
                advance()
                continue

            if verdict.ok:
                if wall_snap is not None and tier > last_block_tier:
                    # A better client passed the wall the cheaper one drew:
                    # that 403 judged the fingerprint, not our pace, and must
                    # not tax the host's next reads (~2 s each at tier 1).
                    self.limiter.refund(dom, wall_snap)
                    wall_snap = None
                self.limiter.record_success(dom)
                self.profiles.record_success(dom, tier)
                self._bump(f"tier{tier}_ok")
                # rendered_pass is a *request* knob; the cheap tiers can
                # still answer it. Only a tier-2 pass actually went through
                # the challenge sidecar, so only those results may carry
                # the fidelity stamp (and the stat) -- and only when the
                # challenge backend is a real browser: an engine challenge
                # answers rendered=True with parse-only output (the ladder
                # never sends render:true -- iteration 26), so stamping it
                # rendered would claim a browser pass that never happened
                # (bug 36). A rendered=True request served from tier 0 must
                # not claim a browser pass either -- the mislabel teaches
                # the caller that rendering was spent and invites wasted
                # escalation.
                served_rendered = (
                    rendered_pass and tier == 2 and self._challenge_is_browser()
                )
                if served_rendered:
                    self._bump("tier2_rendered")
                elif (force_tier is None and ceiling >= 2
                        and getattr(self.s, "learn_rendered_first", False)
                        and self.profiles.forget_render_first(dom)):
                    # A cheaper rung reads this host again (the memo expired
                    # into a normal climb, or a tenant's own climb passed).
                    self._bump("render_first_unlearned")
                if tier == 2:
                    # The browser just paid for a challenge. Bank the cookie
                    # so the next page on this host costs a tier-1 request.
                    await self._bank_clearance(dom, self._client_for(rendered_pass))
                if (served_rendered and getattr(self.s, "learn_rendered_first", False)
                        and (memo_opener or "tier2:auto_rendered" in escalations)):
                    # learn_rendered_first: only the real browser's render got
                    # this host through, so its next reads open there. One
                    # exception: a challenge cookie banked just now gives tier
                    # 1 one chance to replay it (clearance_start_tier) -- a
                    # tier-1 request costs a fraction of a render. A host that
                    # refused that replay in this very climb is learned.
                    banked = self._clearance_get(dom) if self.clearance.enabled else None
                    replay_open = (banked is not None and banked.has_challenge_cookie()
                                   and getattr(self.s, "clearance_start_tier", False)
                                   and not clearance_replayed and not memo_opener)
                    if not replay_open:
                        self.profiles.note_render_first(
                            dom, float(self.s.learn_rendered_first_ttl_s))
                        self._bump("render_first_learned")
                await robots_landing_gate(final_url, escalations)
                out = FetchResult(
                    url=url,
                    final_url=final_url or url,
                    status=status,
                    body=body,
                    content_type=ctype,
                    tier=tier,
                    via=TIER_NAMES.get(tier, str(tier)),
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                    escalations=escalations,
                    rendered=served_rendered,
                    etag=_header(headers, "etag"),
                    last_modified=_header(headers, "last-modified"),
                )
                out._classified_ok = True
                # A jar ever attached means this body was read as a logged-in
                # identity: private page, never shared-cache material (bug
                # 138's shape, one tier up).
                if use_cache and session is None:
                    self._cache_put(url, out.model_dump(exclude={"from_cache"}),
                                    variant=self._cache_variant(rendered), tier=tier,
                                    verified_clean=True)
                return out

            escalations.append(f"tier{tier}:{verdict.reason}")
            if status in (404, 410) and not verdict.blocked:
                not_found = NotFound(
                    final_url or url,
                    status=status,
                    escalations=escalations,
                )

            if (
                getattr(self.s, "embedded_state_rung", False)
                and not verdict.blocked
                and 200 <= status < 300
                and not (tier == 2 and rendered_pass)
                and verdict.reason.startswith(("too_thin", "empty_mount", "js_required"))
            ):
                # embedded_state_rung: the shell's content is usually already
                # in the document as the framework's serialised state. Read
                # it there before paying a browser to turn it into DOM.
                from .embedded import embedded_state_html

                state_html = await asyncio.get_running_loop().run_in_executor(
                    self._pool, embedded_state_html, body,
                    int(getattr(self.s, "embedded_state_min_chars", 600)))
                if state_html:
                    self.limiter.record_success(dom)
                    self.profiles.record_success(dom, tier)
                    self._bump("embedded_state_ok")
                    escalations.append(f"tier{tier}:embedded_state")
                    await robots_landing_gate(final_url, escalations)
                    out = FetchResult(
                        url=url,
                        final_url=final_url or url,
                        status=status,
                        body=state_html,
                        content_type="text/html; charset=utf-8",
                        tier=tier,
                        via=TIER_NAMES.get(tier, str(tier)),
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                        escalations=escalations,
                        rendered=False,
                    )
                    if use_cache and session is None:
                        self._cache_put(url, out.model_dump(exclude={"from_cache"}),
                                        variant=self._cache_variant(rendered), tier=tier)
                    return out

            if (
                tier == 2
                and not rendered_pass
                and not engine_render_tried
                and not verdict.blocked
                and getattr(self.s, "engine_render_rung", False)
                and self._primary_kind() == "engine"
                and verdict.reason.startswith(("too_thin", "empty_mount", "js_required"))
            ):
                # engine_render_rung: run the page's own scripts in the engine
                # (tens of ms, no browser) before paying for Chromium. One
                # try per fetch; a miss falls through to the rescue below.
                engine_render_tried = True
                got = await self._engine_render(url)
                if got is not None:
                    r_status, r_body, r_ctype, r_final = got
                    v2 = classify(r_status, {"content-type": r_ctype}, r_body,
                                  content_type=r_ctype, min_text=self.s.min_text_chars)
                    if v2.ok:
                        self.limiter.record_success(dom)
                        self.profiles.record_success(dom, tier)
                        self._bump("engine_render_ok")
                        escalations.append("tier2:engine_rendered")
                        await robots_landing_gate(r_final, escalations)
                        out = FetchResult(
                            url=url,
                            final_url=r_final or url,
                            status=r_status,
                            body=r_body,
                            content_type=r_ctype,
                            tier=tier,
                            via=TIER_NAMES.get(tier, str(tier)),
                            elapsed_ms=int((time.monotonic() - started) * 1000),
                            escalations=escalations,
                            rendered=False,
                        )
                        if use_cache and session is None:
                            self._cache_put(url, out.model_dump(exclude={"from_cache"}),
                                            variant=self._cache_variant(rendered), tier=tier)
                        return out
                self._bump("engine_render_miss")
                escalations.append("tier2:engine_render_miss")

            # One-shot fidelity rescue: the engine answered tier 2 but with a
            # shell (or drew a managed-challenge block) -- classes of failure
            # a real browser fixes. Retry the SAME tier once through the
            # challenge sidecar before any blocked/thin bookkeeping runs.
            # rendered_pass flips, so this can fire at most once per fetch,
            # and only engine->patchright (see _auto_render_active).
            rescue_worthy = verdict.reason.startswith(_RESCUE_REASONS)
            if verdict.blocked:
                # A block buys the browser only on evidence a browser can act
                # on (bug 167): a vendor any tier identified, a challenge
                # signature, or a page with something to render. A bare 403
                # with a 48-byte body and no name at any tier is the origin
                # refusing this client; the browser cannot change its mind,
                # and the rescue cost 80 s per such page live.
                low_headers = {str(k).lower(): (v or "") for k, v in headers.items()}
                blo = body.lower()
                rescue_worthy = bool(
                    verdict.vendor or seen_vendor
                    or verdict.reason.startswith(("widget:", "title:", "url:captcha", "soft_landing:"))
                    or _looks_like_challenge(body, low_headers)
                    or any(m in blo for m in _RENDER_COULD_HELP)
                )
            if not rescue_worthy and verdict.reason.startswith("too_thin"):
                blo = body.lower()
                rescue_worthy = any(m in blo for m in _RENDER_COULD_HELP)
            if (
                tier == 2
                and not rendered_pass
                and self._auto_render_active()
                and rescue_worthy
            ):
                rendered_pass = True
                self._bump("tier2_auto_render")
                escalations.append("tier2:auto_rendered")
                if verdict.blocked:
                    rescued_block = Blocked(verdict.reason, verdict.vendor or seen_vendor, status)
                    if getattr(self.s, "escalate_no_wait", False):
                        # The rescue is the same logical request as the pass
                        # that just drew the wall: it does not wait out the
                        # backoff the cheap tiers' blocks set (5 s live on
                        # yelp.com, between the engine's 403 and the render).
                        permit_paid = True
                continue

            if verdict.blocked:
                # A replayed cookie that draws a 403 is worse than none:
                # it wastes the tier and looks like a stolen session.
                if tier < 2 and not (tier == 0 and self._tier0_withholds(dom)):
                    # Only the clearance this attempt could have replayed
                    # (bug 143): one banked meanwhile by another caller's
                    # rescue is not the one that drew the 403. (And with
                    # clearance_skip_tier0, tier 0 replayed nothing at all.)
                    self._clearance_drop(dom, older_than=attempt_started)
                if (wall_snap is None and getattr(self.s, "wall_refund", False)
                        and hasattr(self.limiter, "snapshot")):
                    wall_snap = self.limiter.snapshot(dom)
                self.limiter.record_block(dom)
                self.profiles.record_block(dom, tier, verdict.vendor or "")
                self._bump(f"tier{tier}_blocked")
                if getattr(self.s, "escalate_no_wait", False):
                    permit_paid = True
                last_block = Blocked(verdict.reason, verdict.vendor or seen_vendor, status)
                last_block_tier = tier
            else:
                self._bump(f"tier{tier}_unusable")
                if verdict.reason.startswith("http_429"):
                    # ratelimit.py's contract is "crossing the line costs one
                    # 429": the AIMD controller backs off on a refusal it
                    # exists to absorb. classify() demoted 429 out of
                    # `blocked` to keep the rescue honest (no challenge boot
                    # at a throttle -- iteration 19), but that demotion also
                    # routed every 429 around record_block: since then a host
                    # that started refusing kept being probed at an un-halved
                    # rate, which is both a politeness failure and the exact
                    # traffic pattern that gets an IP noticed. Found live:
                    # realtor.com 429'd all three tiers and the limiter never
                    # learned (2026-09-16). Back off the limiter; leave
                    # profiles alone (a 429 names no vendor and teaches no
                    # tier lesson) and leave the no-rescue demotion as is.
                    self.limiter.record_block(dom)
                # Keep the best thin-but-real answer. Some pages genuinely have
                # almost no text -- nowsecure.nl serves 64 characters -- and the
                # min_text floor cannot tell those from an empty SPA shell.
                # Rather than let a heuristic discard a page we successfully
                # fetched, remember it and hand it back if nothing better turns
                # up and no tier at or above it refused us.
                if (
                    200 <= status < 300
                    # Only a THIN page is thin (bug 92): the exclusion list
                    # let a login wall (auth_required_*), a bot-marker page
                    # or a mojibake body through as "thin-but-real".
                    and verdict.reason.startswith("too_thin")
                    # There has to be *something* on the page. A body with zero
                    # visible text is not a thin page, it is no page -- and
                    # accepting one is exactly the silent false-ok this module
                    # exists to prevent. Observed: a sidecar reply came back in
                    # 31 ms with an empty body and was scored as a retrieval.
                    and verdict.text_len > 0
                    and len(body) >= MIN_THIN_BODY
                    and (best is None or len(body) > len(best[2]))
                ):
                    best = (status, headers, body, ctype, final_url, tier, verdict.reason,
                            rendered_pass and tier == 2)

            # Seeded-session retry (docs/SESSIONS.md 3.3): the anonymous
            # attempt hit a wall and a jar exists for this host, so the SAME
            # tier runs again with the jar before any escalation. A logged-in
            # read that still costs a Chromium launch throws away the reason
            # searchio is fast; the cheap tiers carry a Cookie header fine.
            # The trigger is a real block or a login wall: classify stamps
            # 401/402/407 as auth_required_* (non-blocked by design, blocks.py
            # L302) and a login wall is exactly the case the jar exists for.
            # 429 throttles and js-shell verdicts never attach an identity.
            # The bookkeeping above already ran for the anonymous attempt, so
            # a failed retry still ends in an honest Blocked -- and the climb
            # then continues to tier 2 with the jar in hand.
            if (
                tier < 2
                and not session_retried
                and sess0 is not None
                and (verdict.blocked or verdict.reason.startswith("auth_required"))
            ):
                session_retried = True
                session = sess0
                escalations.append(f"tier{tier}:session_retry")
                self._bump("session_retry")
                continue

            if (
                tier == 0
                and not fallback_pending
                and getattr(self.s, "thin_skip_tier1", False)
                and not verdict.blocked
                and 200 <= status < 300
                and verdict.reason.startswith(("too_thin", "empty_mount"))
            ):
                # thin_skip_tier1: a 2xx JS shell is the same shell to every
                # client that does not run JS -- 0 of 35 thin tier-0 pages in
                # a 412-URL corpus scan read better at tier 1 (2026-10-27).
                # Straight to the browser (or the thin fallback); no tier-1
                # round trip, no tier-1 permit.
                escalations.append("tier1:skipped_js_shell")
                tier = 1

            if (
                200 <= status < 300
                and not verdict.blocked
                and verdict.reason.startswith("not_html:")
                and verdict.reason not in _PDF_REASONS
            ):
                # A 2xx binary asset (image, video, zip, etc.) is the same
                # binary at tier 1 and tier 2 -- stop instead of downloading
                # up to 32 MiB three times.
                escalations.append(f"tier{tier}:{verdict.reason}")
                break

            if (
                tier == 0
                and not fallback_pending
                and getattr(self.s, "decisive_404", False)
                and status in (404, 410)
                and not verdict.blocked
                and (not (verdict.vendor or seen_vendor)
                     or (getattr(self.s, "decisive_404_cdn", False)
                         and not _looks_like_challenge(
                             body, {str(k).lower(): (v or "") for k, v in headers.items()})))
            ):
                # decisive_404_cdn: a CDN name on a 404 is mostly just the
                # Server header (134 cloudflare, 6 akamai, 1 datadome in a
                # 460-host scan) -- 141 of 141 answered tier 1 the same.
                # decisive_404: the page does not exist. A plain 404/410 (no
                # wall vendor) is the site's answer to every client -- 73 of
                # 73 hosts in a scan answered tier 1 the same (2026-10-27);
                # climbing only bought a browser launch for a missing page.
                break

            advance()

        if not_found is not None:
            # The latest origin answer is conclusive, even if an earlier cheap
            # identity was challenged. Do not turn a missing item into a wall,
            # a thin fallback, or a generic transient failure.
            self.limiter.record_success(dom)
            raise not_found

        # A block only outranks the thin page when it came from the thin
        # page's own tier or above. A HIGHER tier's 2xx got PAST the wall the
        # cheap tiers drew -- and refusing to serve it because "somebody was
        # blocked" reported Blocked with the browser's success in hand: the
        # nowsecure.nl shape the comment above cites, defeated by its own
        # condition (iteration 31). A block at or above the thin tier is the
        # later word and still refuses.
        if (
            best is not None
            and (last_block is None or best[5] > last_block_tier)
            # A rescue that never answered leaves the site's refusal standing
            # (bug 96, bug 74's sibling): a thin page from a LOWER tier is
            # not the later word over a tier-2 block whose rescue died.
            and not (rescued_block is not None and last_transient is not None)
        ):
            status, headers, body, ctype, final_url, tier, reason, best_challenge = best
            await robots_landing_gate(final_url, escalations)
            self.profiles.record_success(dom, tier)
            self._bump(f"tier{tier}_thin_ok")
            # best_challenge records that the FALLBACK body came through the
            # challenge sidecar -- which is what picks the clearance client.
            # The fidelity stamp is narrower still: only a real browser may
            # claim it (bug 36 -- an engine challenge serves parse-only).
            best_rendered = best_challenge and self._challenge_is_browser()
            if tier == 2:
                # A browser that got through still earned its cookie, even if
                # the page it returned was too thin for the content heuristic.
                await self._bank_clearance(dom, self._client_for(best_challenge))
            return FetchResult(
                url=url,
                final_url=final_url or url,
                status=status,
                body=body,
                content_type=ctype,
                tier=tier,
                via=TIER_NAMES.get(tier, str(tier)),
                elapsed_ms=int((time.monotonic() - started) * 1000),
                escalations=escalations + [f"accepted_thin:{reason}"],
                rendered=best_rendered,
            )

        if last_block:
            last_block.args = (f"{last_block.args[0]} after {escalations}",)
            # The warm-session pass (see _fetch) continues this history.
            last_block.escalations = escalations
            raise last_block
        if rescued_block is not None and last_transient is not None:
            # The rescue never got an answer (its sidecar died, its network
            # flaked): the 403 it was launched over stands (bug 74). A
            # rescue that DID answer supersedes it above -- content wins,
            # a second block is last_block, thin-but-real is served.
            rescued_block.args = (
                f"{rescued_block.args[0]} after {escalations} "
                f"(rescue failed: {last_transient})",)
            rescued_block.escalations = escalations
            raise rescued_block
        if last_transient:
            raise TransientError(f"{url}: {last_transient} (tried {escalations})")
        empty = TransientError(f"{url}: no usable content (tried {escalations})")
        if rescued_block is not None:
            # The rescue browser answered, but not with the page. Seen live
            # on indeed.com: the engine drew Cloudflare's 403, the shared
            # browser then a bare 401 -- neither a wall by the classifier nor
            # content. The 401 is the later word for THIS identity, so the
            # outcome stays "no usable content"; the wall rides along so the
            # warm-session pass (see _fetch) can try another identity.
            rescued_block.escalations = escalations
            empty.superseded_block = rescued_block  # type: ignore[attr-defined]
        raise empty

    async def close(self) -> None:
        self._closed = True
        bg = list(getattr(self, "_bg", ()))
        for t in bg:
            t.cancel()
        if bg:
            await asyncio.gather(*bg, return_exceptions=True)
        # Write-behind puts are already on a thread: let them land before
        # the cache connection closes under them.
        writes = list(getattr(self, "_writes", ()))
        if writes:
            await asyncio.gather(*writes, return_exceptions=True)
        # Wait briefly for in-flight tier-1/PDF executor threads to exit before
        # closing native curl_cffi handles (closing an active curl_easy handle
        # from another thread is a C-level use-after-free / segfault).
        pool_drained = False
        try:
            await asyncio.wait_for(asyncio.to_thread(self._pool.shutdown, True), timeout=3.0)
            pool_drained = True
        except (asyncio.TimeoutError, Exception):  # noqa: BLE001
            self._pool.shutdown(wait=False)
        sessions = getattr(self, "_cffi_sessions", [])
        if pool_drained:
            for sess in sessions:
                try:
                    sess.close()
                except Exception:  # noqa: BLE001 -- closing a keep-alive is best effort
                    pass
        sessions.clear()
        async_cffi = getattr(self, "_async_cffi", None)
        if async_cffi:
            for sess in list(async_cffi.values()):
                try:
                    await sess.close()
                except Exception:  # noqa: BLE001
                    pass
            async_cffi.clear()
        close_robots = getattr(self.robots, "close", None)
        if close_robots:
            close_robots()
        if self._http:
            await self._http.aclose()
            self._http = None
        if self._hedge_http:
            await self._hedge_http.aclose()
            self._hedge_http = None
        # The challenge sidecar is only ever ours when it is a distinct
        # client; when it de-duplicates to the primary, one close suffices.
        if self._challenge is not None and self._challenge is not self.sidecar:
            await self._challenge.close()
            self._challenge = None
        if getattr(self, "_owns_sidecar", True):
            await self.sidecar.close()
        pool = getattr(self, "warmpool", None)
        if pool is not None:
            # Flushes each warm browser's profile to disk before the kill;
            # a hard stop would lose the cookies it had not yet written.
            try:
                await pool.close()
            except Exception:  # noqa: BLE001 -- shutdown is best effort
                pass
        rates = getattr(self, "_rates", None)
        if rates is not None:
            rates.save(self.limiter)
            rates.close()
        self.cache.close()
        self.profiles.close()
        self.clearance.close()
        self.sessions.close()
        if getattr(self, "_state_backend", None) is not None:
            try:
                self._state_backend.close()
            except Exception:  # noqa: BLE001
                pass
            self._state_backend = None

    def _addrset_learn(self, url: str, res) -> None:
        """addrset_tier_memo: tally, per exact address set, hosts whose tier-0
        GET was refused (403/429) and tier 1 served vs hosts tier 0 served."""
        host = urlsplit(url).hostname or ""
        key = self._net_ctx.host_addrs.get(host) or _HOST_ADDRS.get(host)
        if not key:
            return
        memo = self.__dict__.setdefault("_addrsets", {})
        if len(memo) >= 1024:
            memo.clear()
        tally = memo.setdefault(key, [set(), set()])
        if res.tier == 1 and any(e in ("tier0:http_403", "tier0:http_429", "tier0:http_429_challenge")
                                 for e in res.escalations):
            tally[0].add(host)
        elif res.tier == 0:
            tally[1].add(host)

    async def _addrset_start(self, url: str, dom: str) -> int:
        """addrset_tier_memo: a host never seen before, on the exact address
        set where >=2 other hosts drew a tier-0 403 that tier 1 passed (and
        none was served at tier 0), opens at tier 1. One CDN zone fronting a
        publisher's whole network (22 Dotdash Meredith sites share one
        Cloudflare pair in a 460-host scan, all 22 tier-0 403 -> tier 1 ok)
        refuses tier 0 identically; a mixed set never triggers."""
        memo = self.__dict__.get("_addrsets")
        if not memo or not any(len(a) >= 2 and not b for a, b in memo.values()):
            return 0
        p = self.profiles.get(dom)
        if p.successes or p.blocks:
            return 0  # its own history rules
        parts = urlsplit(url)
        host = parts.hostname or ""
        key = self._net_ctx.host_addrs.get(host) or _HOST_ADDRS.get(host)
        if key is None:
            port = parts.port or (443 if parts.scheme == "https" else 80)
            try:
                tok = _CUR_NET_CTX.set(self._net_ctx)
                try:
                    infos = await asyncio.to_thread(_resolve_checked, host, port)
                finally:
                    _CUR_NET_CTX.reset(tok)
            except Exception:  # noqa: BLE001 -- the dial reports it honestly
                return 0
            if len(self._net_ctx.preresolved) >= 64:
                self._net_ctx.preresolved.clear()
            self._net_ctx.preresolved[(host, port)] = (time.monotonic() + 10.0, infos)
            key = self._net_ctx.host_addrs.get(host)
        tally = memo.get(key) if key else None
        if tally and len(tally[0] - {host}) >= 2 and not tally[1]:
            self._bump("addrset_tier1")
            return 1
        return 0

    def _hinted_start(self, dom: str, start: int, ceiling: int) -> int:
        """serp_tier_hints: a host in SERP_TIER_HINTS starts at its hinted
        tier until its own profile has seen it at all. Once the profile has
        a success or a block, the learned answer (and its probes) rules."""
        hint = SERP_TIER_HINTS.get(dom, 0)
        if not hint and (dom == "search.yahoo.com" or dom.endswith(".search.yahoo.com")):
            hint = 1
        if hint <= start or hint > ceiling:
            return start
        p = self.profiles.get(dom)
        if p.successes or p.blocks:
            return start
        return hint

    def _cache_put(
        self, url: str, value, variant: str, tier: int, *, verified_clean: bool = False
    ) -> None:
        soft = BODY_SOFT_CAP.get()
        if soft is not None and soft[1]:
            return  # a soft-capped body is a partial page: never cached
        """Store a fetched page; with ``cache_write_behind`` the SQLite
        write (JSON encode + INSERT + commit, ~1-5 ms for a large SERP)
        runs on a worker thread instead of holding the loop while the
        other providers' responses wait to be handled."""
        if not getattr(self.s, "cache_write_behind", False):
            self.cache.put(url, value, variant=variant, tier=tier, verified_clean=verified_clean)
            return
        self.cache.stage_pending(url, value, variant=variant, verified_clean=verified_clean)
        writes = self.__dict__.setdefault("_writes", set())
        t = asyncio.ensure_future(
            asyncio.to_thread(self.cache.put, url, value, variant, tier, verified_clean=verified_clean))
        writes.add(t)
        t.add_done_callback(writes.discard)

    def _bg_done(self, t: asyncio.Task) -> None:
        self._bg.discard(t)
        if not t.cancelled():
            t.exception()  # a failed refresh leaves the stale entry; never "unretrieved"

    def _note_ttfb(self, dom: str, seconds: float) -> None:
        prev = self._ttfb.get(dom)
        self._ttfb[dom] = seconds if prev is None else 0.7 * prev + 0.3 * seconds

    #: Link throughput estimate (KB/s EMA from tier-0 body transfers), or
    #: None before a body large enough to measure has arrived.
    link_kbps: float | None = None

    def _note_transfer(self, nbytes: int, seconds: float) -> None:
        """Bodies of 32 KB+ time the link itself (headers already in hand,
        so server think-time is excluded); smaller ones are all latency."""
        if nbytes < 32 * 1024 or seconds <= 0.005:
            return
        kbps = nbytes / 1024 / seconds
        self.link_kbps = kbps if self.link_kbps is None else 0.6 * self.link_kbps + 0.4 * kbps

    async def warm(self, origins: list[str]) -> None:
        """Pay first-use costs before the first fetch needs them.

        The first fetch of a process used to block the loop ~250 ms on lazy
        imports and TLS-context construction while the other providers'
        calls waited to start, then pay a serial robots.txt round trip and a
        TLS handshake per host. Here: the client is built, the parsers are
        imported, and every origin's robots.txt is read -- through the same
        pooled client, so each host is left holding a live connection the
        first real request reuses (within ``http_keepalive_s``). Best
        effort: a failure here is a cold first fetch, never an error.
        """
        try:
            await asyncio.get_running_loop().run_in_executor(self._pool, _first_use_imports)
            await self._client()
            jobs = [self.robots.check(o.rstrip("/") + "/") for o in origins]
            if (getattr(self.s, "warm_sidecar", False) and self.s.max_tier >= 2
                    and self.s.sidecar_autostart
                    and getattr(self.sidecar, "binary", None) is not None):
                # warm_sidecar: the engine boots in milliseconds; spawning it
                # here takes that (and the health round trip) off the first
                # tier-2 read. Engine only -- a Chromium launch is not a
                # cost to pay on spec.
                jobs.append(self.sidecar.ensure())
            if self.warmpool is not None:
                # Long-lived processes start the pool's maintainer here, so
                # sessions are warming before the first wall asks for one.
                jobs.append(self.warmpool.start())
            await asyncio.gather(*jobs, return_exceptions=True)
        except Exception:  # noqa: BLE001 -- warm-up is an optimization
            pass

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "tiers": dict(self._stats),
            "cache": self.cache.stats(),
            "sidecar_available": self.sidecar.available,
            "challenge_configured": self.s.sidecar_challenge,
            "challenge_built": self._challenge is not None,
            "capture_notes": list(self._capture_notes),
        }
        if self.warmpool is not None:
            try:
                out["warm_pool"] = self.warmpool.status()
            except Exception:  # noqa: BLE001 -- a status read never fails stats
                out["warm_pool"] = {"enabled": True, "available": False}
        return out

    # ── tiers ────────────────────────────────────────────────────────────────

    async def _try_tier(
        self, tier: int, url: str, *, referer: str = "", rendered: bool = False,
        session: SiteSession | None = None,
    ) -> tuple[int, dict[str, str], str, str, str]:
        # The session kwarg reaches a tier ONLY when one is in play: the test
        # suite's narrow tier overrides (def _tier0(self, url, *, referer=""))
        # predate the parameter -- the conditional-kwarg rule.
        if tier == 0:
            if session is not None:
                return await self._tier0(url, referer=referer, session=session)
            return await self._tier0(url, referer=referer)
        if tier == 1:
            if session is not None:
                return await self._tier1(url, referer=referer, session=session)
            return await self._tier1(url, referer=referer)
        if session is not None:
            return await self._tier2(url, rendered=rendered, session=session)
        return await self._tier2(url, rendered=rendered)

    def _client_for(self, rendered: bool) -> SidecarClient:
        """Which sidecar serves a tier-2 pass: the primary, or the lazily
        built challenge sidecar for an explicit/rendered or rescued pass."""
        if not rendered:
            return self.sidecar
        ch = self._challenge
        if ch is None:
            ch = self._build_challenge()
            self._challenge = ch
        return ch

    def fidelity_sidecar(self) -> SidecarClient:
        """The sidecar for the patchright script's composite verbs
        (``search_engine_results`` and friends).

        A patchright primary serves them directly. With an engine primary
        they belong to the challenge sidecar -- that fidelity pairing is
        exactly why the second backend exists. With engine on both knobs
        there is no patchright to serve them: the primary comes back,
        ``backend_kind()`` says ``engine``, and the caller fails honestly
        before sending a verb the wire would reject with "Unknown method".
        """
        if self._primary_kind() == "patchright":
            return self.sidecar
        return self._client_for(True)

    def _primary_kind(self) -> str:
        """Which backend the primary sidecar is: the configured kind, with
        the binary attribute as the honest tell when a client was injected
        (tests, benches) with settings that don't describe it."""
        if getattr(self.sidecar, "binary", None) is not None:
            return "engine"
        return "engine" if self.s.sidecar_engine else "patchright"

    def _challenge_is_browser(self) -> bool:
        """Whether a rendered tier-2 pass goes through a REAL browser.

        The rendered fidelity stamp may be True only then: an engine
        challenge sidecar answers rendered=True with parse-only output (the
        ladder never sends render:true -- iteration 26), so stamping it
        rendered would claim a browser pass that never happened (bug 36).
        The kind logic mirrors _build_challenge's de-duplication exactly:
        same-kind-and-no-URL means the challenge IS the primary.
        """
        kind = (self.s.sidecar_challenge or "patchright").strip().lower()
        if kind == self._primary_kind() and not self.s.sidecar_challenge_url:
            return self._primary_kind() == "patchright"
        return kind == "patchright"

    def _auto_render_active(self) -> bool:
        """Whether an unreadable engine tier-2 answer earns one patchright
        retry. Directional on purpose: only engine -> patchright. A
        patchright primary is already the fidelity backend, and downgrading
        a real browser's failure to the engine would be escalation in name
        only."""
        return (
            self.s.sidecar_challenge_auto
            and self._primary_kind() == "engine"
            and (self.s.sidecar_challenge or "patchright").strip().lower() == "patchright"
        )

    def _learned_first(self, dom: str) -> bool:
        """learn_rendered_first: this host's last read got through only on
        the challenge browser's rescue, recently enough to open there. The
        memo lives in the domain-profile store, so it outlasts the process."""
        if not getattr(self.s, "learn_rendered_first", False):
            return False
        return self.profiles.render_first(dom)

    def _rendered_first(self, dom: str) -> bool:
        """Whether this domain opens on the challenge sidecar (Settings'
        ``rendered_first_domains``; the adaptive class, see the config
        comment). Subdomain match: an entry "realtor.com" covers
        www.realtor.com; "notrealtor.com" never matches it."""
        for entry in self.s.rendered_first_domains:
            e = entry.strip().lstrip(".").lower()
            if e and (dom == e or dom.endswith("." + e)):
                return True
        return False

    # ── warm session pool ────────────────────────────────────────────────────

    #: Block reasons that carry a challenge signature (blocks.classify): the
    #: page served WAS a wall, whether or not a vendor named itself.
    _WARM_REASONS = ("widget:", "title:", "url:captcha", "soft_landing:", "marker:", "weak:", "edge_ref", "http_503_challenge",
                     "http_429_challenge", "http_401_challenge", "waf_action:")

    def _warm_usable(self, ceiling: int, force_tier: int | None) -> bool:
        """Whether this fetch may spend a warm session at all: the pool is
        on, the caller's tier ceiling permits a browser, and no cheap tier
        was forced (a tier-0/1 probe asked for exactly that tier's answer)."""
        pool = self.warmpool
        return (pool is not None and bool(getattr(pool, "enabled", False))
                and not getattr(pool, "unavailable_reason", "")
                and ceiling >= 2 and force_tier in (None, 2))

    def _warm_opens(self, dom: str, ceiling: int, force_tier: int | None,
                    rinfo: RobotsInfo) -> bool:
        """warm_pool_first_ttl_s: this host's last read got through only on
        a warm session, recently enough to open there."""
        if force_tier is not None:
            return False
        if not self._warm_usable(ceiling, force_tier):
            return False
        if _FETCH_SESSION.get() not in ("", self.session_id):
            # A tenant-scoped fetch opens on the isolated tiers (bug 136): a
            # warm profile's cookie store is shared, so a tenant reaches one
            # only after its own request was actually refused.
            return False
        exp = self._warm_first.get(dom)
        if exp is not None and exp <= time.monotonic():
            self._warm_first.pop(dom, None)
            exp = None
        if exp is None:
            # The pool's own list (kept on disk): a host that only a warm
            # session ever got through opens there from the first read of
            # this process on. A host whose clearance the cheap tiers are
            # trying to replay right now keeps that one chance.
            if self._warm_banked.get(dom, 0.0) > time.monotonic():
                return False
            needs = getattr(self.warmpool, "needs", None)
            if needs is None or not needs(dom):
                return False
        # robots.txt outranks every route to a page: a disallowed URL falls
        # through to the climb, which refuses it by name.
        return self.robots.permits(rinfo)

    def _warm_rescues(self, blk: Blocked, ceiling: int, force_tier: int | None) -> bool:
        """Whether a climb's final Blocked earns one pass on a warm session.

        A robots refusal never does. Under the default ``vendor`` policy the
        block must be one a different IDENTITY can change: a named anti-bot
        vendor, or a challenge page. A bare 403 nobody signed is the origin
        refusing the request itself (bug 167's class), and a second browser
        from the same address would draw it again.
        """
        if not self._warm_usable(ceiling, force_tier):
            return False
        mode = str(getattr(self.s, "warm_pool_rescue", "vendor") or "vendor").strip().lower()
        if mode == "off" or blk.vendor == "robots" or blk.reason == "disallowed_by_robots":
            return False
        if mode == "any":
            return True
        return bool(blk.vendor) or str(blk.reason).startswith(self._WARM_REASONS)

    async def _warm_lease(self, dom: str, *, wait: bool = True) -> Any:
        """A warm session for ``dom``, waiting briefly for a busy one.

        The pool itself never waits (a warm takes minutes; a fetch must not).
        The short wait here covers the other case: every session exists but
        is on another fetch or resting between two leases.
        """
        pool = self.warmpool
        lease = await pool.acquire(dom)
        wait_s = float(getattr(self.s, "warm_pool_wait_s", 0.0) or 0.0) if wait else 0.0
        if lease is not None or wait_s <= 0:
            return lease
        try:
            refuses = getattr(pool, "refuses", None)
            if refuses is not None and refuses(dom):
                # The host turned several identities away and let none in:
                # it judges the address. Waiting cannot produce a session.
                self._bump("warm_pool_hard_host")
                return None
            active_fn = getattr(pool, "active_count", None)
            if callable(active_fn):
                held = int(active_fn())
            else:
                counts = pool.status().get("counts") or {}
                held = int(counts.get("ready", 0) or 0) + int(counts.get("leased", 0) or 0)
        except Exception:  # noqa: BLE001 -- a status read never fails a fetch
            return None
        if held <= 0:
            return None  # nothing warmed yet: waiting cannot produce a session
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            await asyncio.sleep(0.5)
            lease = await pool.acquire(dom)
            if lease is not None:
                self._bump("warm_pool_waited")
                return lease
        return None

    async def _warm_prime(self, client: Any, url: str) -> str:
        """The pool's prime: read a learned host's front page on a session
        ahead of need. ``pass`` banks the clearance it earned, so the cheap
        tiers can replay it on the first real read."""
        dom = domain_of(url)
        try:
            info = await self.robots.check(url)
            if not self.robots.permits(info):
                return "neutral"
            await self.limiter.acquire(dom, 30.0)
            async with self.limiter.slot():
                status, headers, body, ctype, _final = await self._tier2_via(client, url)
            verdict = classify(status, headers, body, content_type=ctype,
                               min_text=self.s.min_text_chars)
            verdict = _with_captcha_url(verdict, _final or url)
            verdict = _with_soft_landing(verdict, url, _final or url)
            if verdict.blocked:
                self._bump("warm_pool_prime_block")
                return "block"
            self._bump("warm_pool_prime_pass")
            own_egress = (getattr(client, "proxy", "") or "") != (
                self.s.browser_proxy or self.s.proxy or "")
            if self.clearance.enabled and not own_egress:
                await self._capture_clearance(dom, client, phase="first")
            return "pass"
        except SidecarUnavailable:
            return "error"
        except Exception:  # noqa: BLE001 -- a prime is an optimization
            return "neutral"

    def _warm_learn(self, dom: str, replayable: bool) -> bool:
        """Decide where this host's next read opens, after a warm pass.

        A pass that banked a challenge cookie gives the cheap tiers one
        chance to replay it: a tier-1 request with the cookie costs a
        fraction of a browser pass (Cloudflare's managed challenge works
        this way). A host that is back here inside the window refused that
        replay -- its clearance is tied to the browser itself (DataDome,
        PerimeterX) -- so from then on it opens on the pool.
        """
        ttl = float(getattr(self.s, "warm_pool_first_ttl_s", 0.0) or 0.0)
        if ttl <= 0:
            return False
        now = time.monotonic()
        if replayable and dom not in self._warm_first and self._warm_banked.get(dom, 0.0) <= now:
            self._warm_banked[dom] = now + ttl
            while len(self._warm_banked) > 512:
                self._warm_banked.pop(next(iter(self._warm_banked)))
            return False
        self._warm_first[dom] = now + ttl
        while len(self._warm_first) > 512:
            self._warm_first.pop(next(iter(self._warm_first)))
        return True

    async def _landing_gate(self, url: str, final: str, esc: list[str]) -> None:
        """robots.txt applies to the URL actually served (bug 95): the
        climb's own gate, for a pass that runs outside the climb."""
        if not final or urlsplit(final)[:3] == urlsplit(url)[:3]:
            return
        info = await self.robots.check(final)
        if info.allowed:
            return
        esc.append("robots:disallowed_redirect_target")
        if not self.robots.permits(info):
            raise Blocked("disallowed_by_robots", vendor="robots")

    #: Identities one fetch may try. The second is only reached when the
    #: site refused the first: the pool then offers a different one (the
    #: refused session is kept away from that host).
    _WARM_ATTEMPTS = 2

    async def _warm_pass(self, url: str, dom: str, *, started: float, use_cache: bool,
                         rendered: bool, esc: list[str], paid: bool) -> FetchResult | None:
        """Read ``url`` on a leased warm session.

        Returns the page, or None when no session was free or none served it
        -- the caller's own outcome then stands, so a pool that cannot help
        never turns a Blocked into a different error.

        ``paid`` marks a pass that continues a climb that just drew its
        block: the same logical request, so it does not wait out the backoff
        that block set (the escalate_no_wait rule). An opening pass pays the
        host's permit like any first request.
        """
        if not paid:
            max_wait = MAX_LIMITER_WAIT.get()
            if max_wait is None:
                await self.limiter.acquire(dom)
            else:
                await self.limiter.acquire(dom, max_wait)
        for attempt in range(self._WARM_ATTEMPTS):
            res, refused = await self._warm_once(
                url, dom, started=started, use_cache=use_cache, rendered=rendered,
                esc=esc if attempt == 0 else esc + ["tier2:warm_session_blocked"],
                wait=attempt == 0)
            if res is not None or not refused:
                return res
        return None

    async def _warm_once(self, url: str, dom: str, *, started: float, use_cache: bool,
                         rendered: bool, esc: list[str],
                         wait: bool) -> tuple[FetchResult | None, bool]:
        """One identity's try: ``(page, False)``, or ``(None, refused)`` where
        ``refused`` says the SITE turned this identity away (so another one
        is worth a try) rather than no session being free or the page being
        unusable for everyone.

        The session is released with what the site said to it. ``block``
        keeps this identity away from this host for a while. ``pass`` makes
        it a preferred identity for the host: its profile now holds the
        host's clearance. A cancelled fetch or a navigation that died says
        nothing about the identity (``neutral``); a sidecar that stopped
        answering is ``error`` and the pool drops that browser.
        """
        pool = self.warmpool
        lease = await self._warm_lease(dom, wait=wait)
        if lease is None:
            self._bump("warm_pool_miss")
            return None, False
        self._bump("warm_pool_lease")
        outcome, vendor = "neutral", ""
        try:
            async with self.limiter.slot():
                status, headers, body, ctype, final_url = await self._tier2_via(lease.client, url)
            verdict = classify(status, headers, body, content_type=ctype,
                               min_text=self.s.min_text_chars)
            verdict = _with_captcha_url(verdict, final_url or url)
            verdict = _with_soft_landing(verdict, url, final_url or url)
            vendor = verdict.vendor or ""
            if verdict.blocked:
                outcome = "block"
                self._bump("warm_pool_block")
                return None, True
            # Not refused: whatever the page turns out to be, the identity passed.
            outcome = "pass"
            thin = (200 <= status < 300 and verdict.reason.startswith("too_thin")
                    and verdict.text_len > 0 and len(body) >= MIN_THIN_BODY)
            if not verdict.ok and not thin:
                self._bump("warm_pool_unusable")
                return None, False
            esc = esc + ["tier2:warm_session"]
            if not verdict.ok:
                esc.append(f"accepted_thin:{verdict.reason}")
            await self._landing_gate(url, final_url, esc)
            self.limiter.record_success(dom)
            self._bump("warm_pool_pass")
            replayable = False
            own_egress = (getattr(lease.client, "proxy", "") or "") != (
                self.s.browser_proxy or self.s.proxy or "")
            if self.clearance.enabled and not own_egress:
                # Same egress as the shared browser, so the clearance this
                # pass earned is replayable by the cheap tiers. A session
                # with an egress of its own keeps its cookies in its own
                # profile: clearance is bound to the address that earned it.
                # One inline jar read, no background settle: the lease ends
                # with this call and the pool may close that browser.
                if await self._capture_clearance(dom, lease.client, phase="first") == "banked":
                    banked = self._clearance_get(dom)
                    replayable = banked is not None and banked.has_challenge_cookie()
            listed = getattr(pool, "needs", None)
            if replayable and listed is not None and listed(dom):
                # The list says the cheap tiers could not replay this host's
                # clearance before: no second chance for every new process.
                replayable = False
            opens = self._warm_learn(dom, replayable)
            note = getattr(pool, "note_need", None)
            if note is not None:
                # Kept on disk: the next process opens this host on the pool
                # too, and every session visits it ahead of need.
                parts = urlsplit(final_url or url)
                note(dom, origin=f"{parts.scheme}://{parts.netloc}/", replay=not opens)
            out = FetchResult(
                url=url,
                final_url=final_url or url,
                status=status,
                body=body,
                content_type=ctype,
                tier=2,
                via=TIER_NAMES[2],
                elapsed_ms=int((time.monotonic() - started) * 1000),
                escalations=esc,
                rendered=True,
            )
            if verdict.ok:
                out._classified_ok = True
            if use_cache and verdict.ok:
                # Thin fallbacks are not cached on the ordinary climb either;
                # a warm identity must not turn a stub into a persistent page.
                self._cache_put(url, out.model_dump(exclude={"from_cache"}),
                                variant=self._cache_variant(rendered), tier=2,
                                verified_clean=True)
            return out, False
        except SidecarUnavailable:
            outcome = "error"
            self._bump("warm_pool_error")
            return None, False
        except Blocked:
            raise  # the landing gate's robots refusal; the identity itself passed
        except TargetRefused:
            raise  # a policy refusal is permanent and outranks every other answer
        except SearchioError:
            # A dead navigation, an oversized body, a verb the sidecar failed:
            # the fetch's problem, not the identity's.
            self._bump("warm_pool_error")
            return None, False
        finally:
            try:
                # Shielded: a fetch cancelled mid-pass (a provider timeout, a
                # hedge loser) must still hand the session back.
                await asyncio.shield(pool.release(lease, outcome, vendor=vendor))
            except Exception:  # noqa: BLE001 -- bookkeeping never fails a fetch
                self._bump("warm_pool_release_error")

    def _build_challenge(self) -> SidecarClient:
        """Construct (never spawn) the challenge sidecar from settings.

        De-duplicates to the primary client when both knobs name the same
        backend and no separate URL was configured -- two clients would
        otherwise boot two copies of the same browser for zero capability.
        """
        kind = (self.s.sidecar_challenge or "patchright").strip().lower()
        url = self.s.sidecar_challenge_url
        if kind == self._primary_kind() and not url:
            return self.sidecar
        if kind == "engine":
            return SidecarClient(
                url=url,
                binary=_default_engine_binary(),
                port=self.s.sidecar_challenge_port,
                autostart=self.s.sidecar_autostart,
                boot_timeout_s=self.s.sidecar_boot_timeout_s,
                request_timeout_s=self.s.tier2_timeout_s,
            )
        return SidecarClient(
            url=url,
            script=self.s.sidecar_script,
            port=self.s.sidecar_challenge_port,
            token=self.s.sidecar_token,
            python=self.s.sidecar_python,
            proxy=self.s.browser_proxy or self.s.proxy,
            autostart=self.s.sidecar_autostart,
            boot_timeout_s=self.s.sidecar_boot_timeout_s,
            request_timeout_s=self.s.tier2_timeout_s,
        )

    async def _check_hop_hook(self, request: httpx.Request) -> None:
        """Enforce target egress policy on every Tier-0 hop, including redirects
        and proxied requests where _GuardedTransport does not dial directly."""
        url_str = str(request.url)
        why = _refused_target(
            url_str,
            allow_private=self._net_ctx.allow_private_networks,
            sidecar_ports=self._net_ctx.sidecar_ports,
        )
        if why:
            raise TargetRefused(f"target_refused: {why} ({url_str[:120]})")
        # When proxied with strict egress (allow_private_networks=False), still
        # vet hostname DNS answers locally so a redirect to an internal hostname
        # cannot pivot through the proxy into RFC1918/loopback/metadata.
        if self.s.proxy and not self._net_ctx.allow_private_networks:
            host = request.url.host
            port = request.url.port or (443 if request.url.scheme == "https" else 80)
            if host:
                try:
                    ipaddress.ip_address(host)
                except ValueError:
                    tok = _CUR_NET_CTX.set(self._net_ctx)
                    try:
                        await asyncio.to_thread(_resolve_checked, host, port)
                    finally:
                        _CUR_NET_CTX.reset(tok)

    def _build_client(self, *, http2: bool) -> httpx.AsyncClient:
        timeout: float | httpx.Timeout = self.s.tier0_timeout_s
        if self.s.connect_timeout_s > 0 or self.s.read_stall_s > 0:
            cap = self.s.tier0_timeout_s
            timeout = httpx.Timeout(
                cap,
                connect=min(self.s.connect_timeout_s or cap, cap),
                # read_stall_s: the gap allowed between body chunks. A body
                # stalled mid-transfer on a spotty link fails fast into the
                # ladder's immediate same-tier retry on a new connection.
                read=min(self.s.read_stall_s or cap, cap))
        return httpx.AsyncClient(
            transport=_GuardedTransport(
                http2=http2, proxy=self.s.proxy or None,
                retries=max(0, int(self.s.connect_retries)),
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=64,
                                    keepalive_expiry=self.s.http_keepalive_s),
                net_ctx=self._net_ctx),
            follow_redirects=True,
            max_redirects=self.s.max_redirects,
            timeout=timeout,
            event_hooks={"request": [self._check_hop_hook]},
        )

    async def _hedge_client(self) -> httpx.AsyncClient:
        if self._hedge_http is None:
            # Same protocol as the main client (a Chrome persona over
            # HTTP/1.1 draws 403s -- Wikimedia), but its own pool: the
            # hedge cannot queue behind the stalled connection.
            self._hedge_http = self._build_client(http2=bool(self.s.tier0_http2))
        return self._hedge_http

    async def _client(self) -> httpx.AsyncClient:
        if (self.s.tier0_http2 is False or self.s.connect_timeout_s > 0
                or self.s.connect_retries > 0 or self.s.read_stall_s > 0):
            if self._http is None:
                self._http = self._build_client(http2=bool(self.s.tier0_http2))
            return self._http
        if self._http is None:
            # The guarded transport owns the dial (bug 27): every hop of
            # every tier-0 request resolves through _resolve_checked and
            # dials only vetted answers. http2/proxy move to the transport
            # -- httpx ignores (or conflicts on) them when a transport is
            # supplied; timeout/redirect policy stay client-level.
            self._http = httpx.AsyncClient(
                transport=_GuardedTransport(
                    http2=True, proxy=self.s.proxy or None,
                    limits=httpx.Limits(max_connections=100, max_keepalive_connections=64,
                                        keepalive_expiry=self.s.http_keepalive_s),
                    net_ctx=self._net_ctx),
                follow_redirects=True,
                max_redirects=self.s.max_redirects,
                timeout=self.s.tier0_timeout_s,
                event_hooks={"request": [self._check_hop_hook]},
            )
        return self._http

    async def _pdf_text(self, url: str) -> tuple[str | None, str]:
        """Extract text from the PDF at ``url``, or explain why not.

        Returns ``(text, stamp)`` on success -- stamp records the page usage
        (``pdf_text:used/total[:capped]``) for the escalations trail. On any
        failure returns ``(None, reason)`` where reason is the honest stamp
        the ladder appends before climbing: the fetch already happened, the
        caller deserves to know exactly which step refused.
        """
        try:
            tenant = _FETCH_SESSION.get() or self.session_id
            data = self._pdf_raw.pop((tenant, url), None)
            if data is None:
                data = self._pdf_raw.pop(url, None)
            if data is not None:
                # Drop any alias key pointing to the same bytes object so up to
                # 25 MiB does not stay pinned under the pre-redirect URL.
                for k in [k for k, v in self._pdf_raw.items() if v is data]:
                    self._pdf_raw.pop(k, None)
                self._bump("pdf_bytes_reused")
            else:
                data = await self._fetch_bytes(url)
        except pdf_mod.PdfTooLarge:
            return None, "pdf_text:too_large"
        except TargetRefused:
            # A policy refusal is permanent (bug 94): stamping it
            # refetch_failed sent the ladder up two more tiers to redraw
            # the same refusal and end in "no usable content".
            raise
        except Exception:
            return None, "pdf_text:refetch_failed"
        if not pdf_mod.looks_like_pdf(data):
            # The re-fetch drew a login wall or an HTML error page instead of
            # the file -- feeding it to pypdf would only confuse the error.
            return None, "pdf_text:not_pdf_bytes"
        try:
            if (getattr(self.s, "pdf_process_isolation", False)
                    and pdf_mod.extract_text is pdf_mod._ORIG_EXTRACT_TEXT):
                text, used, total = await pdf_mod.extract_text_isolated_async(
                    data, self.s.pdf_max_pages, PDF_CHAR_BUDGET.get(),
                    fast=bool(getattr(self.s, "pdf_fast_extract", False)),
                )
            else:
                text, used, total = await asyncio.get_running_loop().run_in_executor(
                    self._pool, pdf_mod.extract_text, data, self.s.pdf_max_pages,
                    PDF_CHAR_BUDGET.get())
        except pdf_mod.PdfUnreadable:
            return None, "pdf_text:unreadable"
        if not text.strip():
            # Scanned/images-only PDF: parseable but textless, and no tier
            # in the ladder can OCR. The honest answer is a refusal.
            return None, "pdf_text:no_text"
        stamp = f"pdf_text:{used}/{total}" + (":capped" if total > used else "")
        return text, stamp

    async def _fetch_bytes(self, url: str) -> bytes:
        """Bounded raw-byte GET for the PDF re-fetch.

        The tier contract hands decoded ``str`` (PDF bytes do not survive
        it) and the engine's body bytes never cross the se-serve JSON
        envelope, so extraction re-downloads through the tier-0 client with
        the same persona/clearance headers. The byte cap is enforced twice:
        on the Content-Length header when present (refuse before reading)
        and on the streamed total (a lying header does not get us OOM'd).
        """
        dom = domain_of(url)
        p = persona_mod.for_domain(dom, session=self.session_id)
        headers = persona_mod.safari_headers_fix(
            p, p.headers(contact=self.s.user_agent_contact)
        )
        headers = self._clearance_headers(dom, headers, url)
        cap = self.s.pdf_max_bytes
        r = await self._open_stream(url, headers, self.s.tier0_timeout_s)
        try:
            if r.status_code < 200 or r.status_code >= 300:
                raise TransientError(f"pdf refetch http_{r.status_code}")
            ce = r.headers.get("content-encoding", "").lower()
            cl = r.headers.get("content-length", "")
            # Only an unencoded body's wire length equals its decoded length.
            if ce in ("", "identity") and cl.isdigit() and int(cl) > cap:
                raise pdf_mod.PdfTooLarge(f"content-length {cl} > {cap}")
            chunks: list[bytes] = []
            total = 0
            async for chunk in r.aiter_bytes(65536):
                total += len(chunk)
                if total > cap:
                    raise pdf_mod.PdfTooLarge(f"streamed {total} > {cap}")
                chunks.append(chunk)
        finally:
            await r.aclose()
        return b"".join(chunks)

    async def _read_capped(self, r: httpx.Response, cap: int) -> bytes:
        """Read at most ``cap`` DECODED bytes of a streaming response.

        The cap binds the decoded stream, never the wire: a gzip bomb is
        kilobytes on the wire and gigabytes in memory -- precisely the shape
        that must never materialize. Over the cap is an honest too_large
        refusal, not a silent truncation served as a page.
        """
        ce = r.headers.get("content-encoding", "").lower()
        cl = r.headers.get("content-length", "")
        if ce in ("", "identity") and cl.isdigit() and int(cl) > cap:
            raise TransientError(
                f"too_large: content-length {cl} exceeds cap {cap}")
        chunks: list[bytes] = []
        total = 0
        soft = BODY_SOFT_CAP.get()
        async for chunk in r.aiter_bytes(65536):
            total += len(chunk)
            if total > cap:
                raise TransientError(
                    f"too_large: decoded body exceeds cap {cap}")
            chunks.append(chunk)
            if soft is not None and total >= soft[0]:
                # A slow link and a long page: the article is near the top,
                # and the rest would cost seconds per 100 KB.
                soft[1].append(total)
                self._bump("body_soft_capped")
                break
        return b"".join(chunks)

    async def _open_hedged(self, url: str, headers: dict, timeout: float) -> httpx.Response:
        """stall_hedge_ms: when no response headers arrive in time, send the
        same GET again on the hedge client's fresh connection and keep the
        first answer. On a lossy link one dropped packet stalls a TCP stream
        -- and with HTTP/2 every request multiplexed on it -- for a
        retransmit timeout or the whole tier timeout; a new connection
        usually answers at once. The loser is cancelled or closed."""
        wait = self.s.stall_hedge_ms / 1000.0
        if wait <= 0:
            return await self._open_stream(url, headers, timeout)
        dom = domain_of(url)
        ttfb = self._ttfb.get(dom)
        if ttfb is not None:
            # A host that always thinks for 2 s (Crossref) is slow, not
            # stalled: hedge only well past ITS normal time to headers.
            wait = max(wait, 2.5 * ttfb)
        t0 = time.monotonic()
        first = asyncio.ensure_future(self._open_stream(url, headers, timeout))
        done, _ = await asyncio.wait({first}, timeout=wait)
        if done:
            if first.exception() is None:
                self._note_ttfb(dom, time.monotonic() - t0)
            return first.result()
        self._bump("stall_hedge")
        second = asyncio.ensure_future(
            self._open_stream(url, headers, timeout, client=await self._hedge_client()))
        racers = {first, second}
        error: BaseException | None = None
        try:
            while racers:
                done, racers = await asyncio.wait(racers, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    if t.exception() is None:
                        winner = t.result()
                        if t is second:
                            self._bump("stall_hedge_won")
                        for other in racers:
                            other.cancel()
                            other.add_done_callback(_close_quietly)
                        return winner
                    error = error or t.exception()
        except BaseException:
            for t in (first, second):
                t.cancel()
                t.add_done_callback(_close_quietly)
            raise
        assert error is not None
        raise error

    async def _open_stream(self, url: str, headers: dict, timeout: float,
                           client: httpx.AsyncClient | None = None) -> httpx.Response:
        """GET ``url`` following redirects hop by hop, policy-checking each.

        Auto-follow was replaced by this manual loop because no client
        exposes a per-hop hook: a 302 can point anywhere, and the guard
        (``_refused_target``) only works if it sees every Location before
        the client commits a connection to it. Returns the final streaming
        response; the caller consumes and closes it. Hop budget matches the
        old client-level follow (initial + ``max_redirects`` follows).
        """
        c = client or await self._client()
        if isinstance(timeout, (int, float)) and (
                self.s.connect_timeout_s > 0 or self.s.read_stall_s > 0):
            # A per-request float REPLACES the client's httpx.Timeout, so the
            # connect/read-stall knobs were silently off on every tier-0 GET
            # (found 2026-10-27: #59 and #72 measured a no-op). Rebuild them.
            timeout = httpx.Timeout(
                timeout,
                connect=min(self.s.connect_timeout_s or timeout, timeout),
                read=min(self.s.read_stall_s or timeout, timeout))
        current = url
        for _hop in range(self.s.max_redirects + 1):
            why = _refused_target(current)
            if why:
                raise TargetRefused(f"target_refused: {why} ({current[:120]})")
            # Caller headers (clearance Cookie, Authorization) belong to the
            # entry origin; a host/port change strips them (bug 26). Cookies
            # DEPOSITED mid-chain ride through the client jar, which scopes
            # by host on its own.
            jar = self._jar()
            try:
                r = await c.send(
                    c.build_request("GET", current,
                                    headers=_hop_headers(headers, url, current),
                                    timeout=timeout, cookies=jar),
                    stream=True,
                    follow_redirects=False,
                )
            except (httpx.InvalidURL, httpx.UnsupportedProtocol) as exc:
                # httpx (0.28) builds the redirect request eagerly even with
                # follow_redirects=False, and chokes on an opaque-scheme
                # Location -- javascript:, data: -- BEFORE returning the 3xx,
                # so the _refused_target guard on the next hop never sees it.
                # A redirect the client cannot even construct is a non-http(s)
                # target: refuse it with the contract's exception, not a raw
                # httpx InvalidURL (bug 169 -- the iteration-76 false-green
                # suite review found the cheap-tier javascript: redirect
                # passing only because the oracle accepted ANY exception;
                # file:/ftp: reached the guard because httpx CAN build them).
                raise TargetRefused(
                    "target_refused: scheme:non_http_redirect "
                    f"(unbuildable redirect from {current[:120]})"
                ) from exc
            # Deposit into the TENANT's jar, never the shared client's (bug
            # 135); the client jar is kept empty so nothing rides across
            # tenants.
            jar.extract_cookies(r)
            c.cookies.clear()
            if r.status_code in _REDIRECT_STATUSES and r.headers.get("location"):
                target = urljoin(current, r.headers["location"])
                await r.aclose()
                current = target
                continue
            return r
        raise TransientError(
            f"redirect_loop: exceeded {self.s.max_redirects} hops ({url[:100]})")

    async def _tier0(self, url: str, *, referer: str = "",
                     session: SiteSession | None = None) -> tuple[int, dict, str, str, str]:
        """Meta-refresh loop over one-document fetches (iteration 25).

        A followed refresh is a client-side redirect: the target passes the
        same _refused_target guard an HTTP Location would (with the hop's
        provenance in the token), the referer chains off the previous hop's
        final URL exactly like a 302, and exceeding the HTTP redirect budget
        is the same honest redirect_loop. The persona/clearance rebuild per
        hop happens inside _tier0_document -- a cross-domain hop arrives with
        the NEW domain's headers, never the old entry's credential. The seeded
        session (when a wall put one in play) re-evaluates per hop the same
        way.
        """
        current = url
        ref = referer
        for _meta in range(_META_REFRESH_MAX_HOPS + 1):
            out = await self._tier0_document(current, referer=ref, session=session)
            target = _meta_refresh_target(out[0], out[3], out[2], out[4])
            if not target:
                return out
            why = _refused_target(target)
            if why:
                raise TargetRefused(
                    f"target_refused: meta refresh: {why} ({target[:120]})")
            ref = out[4]
            current = target
        raise TransientError(
            f"redirect_loop: meta-refresh chain exceeded "
            f"{_META_REFRESH_MAX_HOPS} hops ({url[:100]})")

    async def _tier0_document(self, url: str, *, referer: str = "",
                              session: SiteSession | None = None) -> tuple[int, dict, str, str, str]:
        """Plain HTTP/2. Honest headers, no impersonation."""
        dom = domain_of(url)
        p = persona_mod.for_domain(dom, session=self.session_id)
        headers = persona_mod.safari_headers_fix(
            p, p.headers(referer=referer, contact=self.s.user_agent_contact)
        )
        if session is not None and self.sessions.attachable(session, url):
            # A jar-carrying request carries exactly one identity: the jar's
            # pinned UA, and NO clearance -- see _session_headers.
            headers = self._session_headers(session, headers, url)
        elif not self._tier0_withholds(dom, count=True):
            headers = self._clearance_headers(dom, headers, url)
        cond = COND_HEADERS.get()
        if cond:
            headers = {**headers, **cond}
        if ACCEPT_MD.get():
            headers = {**headers, "Accept": _MD_ACCEPT}
        try:
            r = await self._open_hedged(url, headers, self.s.tier0_timeout_s)
            try:
                ct_hdr = (r.headers.get("content-type", "") or "").lower().split(";", 1)[0].strip()
                if (200 <= r.status_code < 300
                        and ct_hdr.startswith(("image/", "video/", "audio/", "font/",
                                               "application/zip", "application/gzip",
                                               "application/x-tar", "application/wasm"))):
                    # Definite non-HTML/non-PDF binary: refuse at headers
                    # without streaming up to 32 MiB into RAM.
                    return r.status_code, dict(r.headers), "", r.headers.get("content-type", ""), str(r.url)
                t_body = time.monotonic()
                soft = BODY_SOFT_CAP.get()
                n_cut = len(soft[1]) if soft is not None else 0
                raw = await self._read_capped(r, self.s.max_body_bytes)
                self._note_transfer(getattr(r, "num_bytes_downloaded", len(raw)),
                                    time.monotonic() - t_body)
                is_pdf = pdf_mod.looks_like_pdf(raw)
                if (getattr(self.s, "pdf_reuse_bytes", False)
                        and (soft is None or len(soft[1]) == n_cut)
                        and len(raw) <= self.s.pdf_max_bytes
                        and is_pdf):
                    # pdf_reuse_bytes: the whole file is in hand -- the
                    # extraction takes these bytes instead of downloading
                    # the PDF a second time (_fetch_bytes).
                    _pt = _FETCH_SESSION.get() or self.session_id
                    self._pdf_raw[(_pt, str(r.url))] = raw
                    self._pdf_raw[(_pt, url)] = raw
                    while len(self._pdf_raw) > 4:
                        self._pdf_raw.pop(next(iter(self._pdf_raw)))
                # Skip lossy UTF-8 decoding of up to 25 MiB PDFs: classify()
                # only needs the %PDF- magic prefix (or application/pdf ctype).
                if is_pdf:
                    text = "%PDF-"
                else:
                    # Match r.text's behavior on the cheap tiers: header charset
                    # wins, utf-8-lossy otherwise (a meta-only charset mojibakes
                    # here -- classify's guard refuses it and the climb reaches
                    # the engine tier whose meta prescan decodes; bug-23 shape).
                    # charset_detect (#214) adds BOM, the meta prescan and a
                    # detector here, so the page is read without the climb.
                    text = charset_mod.decode(raw, r.charset_encoding,
                                              r.headers.get("content-type", ""))
                # Bank any trust/clearance names this response set, so the
                # next fetch on this host opens warm (trust-cookie jar). The
                # request UA -- persona or clearance-pinned -- is what the
                # origin bound the cookies to.
                self._harvest_trust(
                    str(r.url),
                    self._jar_from_set_cookie(
                        r.headers.get_list("set-cookie"),
                        urlsplit(str(r.url)).hostname or ""),
                    headers.get("User-Agent", ""),
                )
                # Rotation write-back (docs/SESSIONS.md 3.5): a response to a
                # jar-carrying request may rotate the jar's own names. This
                # stays at the response site because only get_list() reaches
                # duplicate Set-Cookie -- a headers dict collapses them.
                if session is not None and self.sessions.attachable(session, str(r.url)):
                    fin = urlsplit(str(r.url))
                    if self.sessions.apply_response(
                            session, r.headers.get_list("set-cookie"),
                            fin.hostname or "", fin.scheme):
                        self._bump("session_rotated")
                        self.sessions.request_writeback(session)
                return (
                    r.status_code,
                    dict(r.headers),
                    text,
                    r.headers.get("content-type", ""),
                    str(r.url),
                )
            finally:
                await r.aclose()
        except TransientError:
            raise
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPError) as exc:
            raise TransientError(f"tier0 {type(exc).__name__}: {exc}") from exc

    async def _tier1(self, url: str, *, referer: str = "",
                     session: SiteSession | None = None) -> tuple[int, dict, str, str, str]:
        """curl_cffi with a genuine browser TLS + HTTP/2 fingerprint.

        The import is local so curl_cffi stays an optional dependency: without
        it the ladder simply skips this tier rather than failing to import.
        """
        if (
            getattr(self.s, "tier1_via_engine", False)
            and session is None
            and not getattr(self.s, "tier1_async", False)
            and not getattr(self.s, "tier1_pool", False)
            and self._primary_kind() == "engine"
            and self.sidecar is not None
            and self.sidecar.available
        ):
            try:
                res = await self._tier2_via(self.sidecar, url)
                self._bump("tier1_via_engine")
                return res
            except SidecarUnavailable:
                pass  # engine binary missing/down: fall through cleanly to curl_cffi

        pre = getattr(self, "_preimport", None)
        if pre is not None:
            # Wait for the worker's import instead of running it here: on
            # the loop, the first tier-1 fetch froze every other provider.
            await asyncio.wrap_future(pre)
        try:
            from curl_cffi import requests as cffi_requests
        except ImportError as exc:
            raise TransientError(f"tier1 unavailable: {exc}") from exc

        if getattr(self.s, "tier1_async", False):
            return await self._tier1_async(url, referer=referer, session=session)

        def _blocking() -> tuple[int, dict, str, str, str]:
            cap = self.s.max_body_bytes
            # Redirects followed by hand (allow_redirects=False) so every
            # Location passes _refused_target before a connection is
            # committed to it -- module-level curl_cffi has no per-hop hook.
            # Two bug-26 rules ride along: caller credential headers are
            # stripped on any host/port change (_hop_headers, mirroring
            # reqwest's strip set), and collected Set-Cookies go through
            # _HopCookies so a Domain the setter had no right to is rejected
            # and Secure stays on https. (Host scoping of the FORWARDED
            # cookies is libcurl's own cookie engine -- it attributes each
            # dict entry to the request host and will not send cross-host;
            # probed directly, pinned by ctl.cookie_cross_not_leaked_tier1.)
            # The jar lives ABOVE the meta-refresh loop (iteration 25): a
            # refresh hop rides the squeeze's cookies exactly like a 302 hop.
            jar = _HopCookies()

            def fetch_doc(doc_url: str, doc_ref: str) -> tuple[int, dict, str, str, str]:
                """One document: the manual 302 loop, then the capped read.

                Persona, impersonation target and clearance are rebuilt for
                THIS document's domain -- a cross-domain meta hop must arrive
                with the new domain's headers; the old entry's credential
                never enters this dict at all.
                """
                dom = domain_of(doc_url)
                p = persona_mod.for_domain(dom, session=self.session_id)
                hdrs = persona_mod.safari_headers_fix(p, p.headers(referer=doc_ref))
                # The persona UA the impersonation target will speak -- kept
                # for the trust-cookie harvest below: the response's cookies
                # are bound to the UA on the wire, which is either this one
                # or the clearance pin's if _clearance_headers replaced it.
                persona_ua = hdrs.get("User-Agent", "")
                # curl_cffi sets its own UA/hints to match the impersonation
                # target; ours would only risk contradicting it.
                hdrs.pop("User-Agent", None)
                hdrs.pop("sec-ch-ua", None)
                # Clearance goes on last, and its UA pin wins: the cookie is
                # bound to the browser's UA, so that pairing has to survive
                # intact even though everything else here defers to the
                # impersonation target. A seeded session instead goes on as
                # the request's ONLY identity -- jar pin, no clearance.
                if session is not None and self.sessions.attachable(session, doc_url):
                    hdrs = self._session_headers(session, hdrs, doc_url)
                else:
                    hdrs = self._clearance_headers(dom, hdrs, doc_url)
                current = doc_url
                r = None
                for _hop in range(self.s.max_redirects + 1):
                    why = _refused_target(current)
                    if why:
                        raise TargetRefused(
                            f"target_refused: {why} ({current[:120]})")
                    cur_parts = urlsplit(current)
                    hop_cookies = jar.for_host(cur_parts.hostname or "",
                                               cur_parts.scheme)
                    # Bug 27: curl_cffi resolves in C (never sees a Python
                    # getaddrinfo patch, and its answer would be unvetted), so
                    # the hop's addresses are checked+pinned up front --
                    # _resolve_pin raises TargetRefused on a refused answer and
                    # otherwise hands libcurl a CurlOpt.RESOLVE entry, making
                    # the dial reuse the SAME vetted answers (no TOCTOU).
                    hop_hdrs = _hop_headers(hdrs, doc_url, current)
                    # The fingerprint follows the UA on the wire (bug 141):
                    # a clearance replay pins the browser's UA, and the
                    # persona's own UA maps back to its own target.
                    target = persona_mod.impersonate_for_ua(
                        hop_hdrs.get("User-Agent", ""), p.impersonate)
                    kw = dict(
                        headers=hop_hdrs,
                        impersonate=target,
                        # tier1_connect_timeout_s: (connect, read) -- a lost
                        # SYN fails over in seconds, not the whole tier budget.
                        timeout=((min(self.s.tier1_connect_timeout_s, self.s.tier1_timeout_s),
                                  self.s.tier1_timeout_s)
                                 if self.s.tier1_connect_timeout_s > 0
                                 else self.s.tier1_timeout_s),
                        allow_redirects=False,
                        cookies=hop_cookies or None,
                        curl_options=_resolve_pin(
                            cur_parts.hostname or "",
                            cur_parts.port
                            or (443 if cur_parts.scheme == "https" else 80)),
                        proxies={"http": self.s.proxy, "https": self.s.proxy} if self.s.proxy else None,
                    )
                    if self.s.tier1_pool:
                        r = self._pooled_get(current, target, cap, **kw)
                    else:
                        r = cffi_requests.get(current, stream=True, **kw)
                    if r.status_code in _REDIRECT_STATUSES and r.headers.get("location"):
                        try:
                            for sc_hdr in r.headers.get_list("set-cookie"):
                                jar.set_cookie(sc_hdr, cur_parts.hostname or "")
                        except Exception:  # noqa: BLE001 -- a cookie is never worth a fetch
                            pass
                        target = urljoin(current, r.headers["location"])
                        r.close()
                        current = target
                        continue
                    break
                else:
                    raise TransientError(
                        f"redirect_loop: exceeded {self.s.max_redirects} hops ({doc_url[:100]})")
                try:
                    # A FINAL response can set cookies too -- bank them so a
                    # meta-refresh hop below rides them like a 302 hop's.
                    try:
                        for sc_hdr in r.headers.get_list("set-cookie"):
                            jar.set_cookie(sc_hdr, cur_parts.hostname or "")
                    except Exception:  # noqa: BLE001 -- same rule
                        pass
                    # The chain-validated jar now holds every hop's names;
                    # contribute the retained ones (trust + clearance) to the
                    # per-domain store so the NEXT fetch on this host opens
                    # warm. UA: the clearance pin's if one rode, else the
                    # impersonation target's persona UA captured above.
                    self._harvest_trust(
                        str(r.url), jar,
                        hdrs.get("User-Agent") or persona_ua)
                    # Rotation write-back: same contract as tier 0's, at the
                    # one place duplicate Set-Cookie headers survive.
                    if session is not None and self.sessions.attachable(session, str(r.url)):
                        fin = urlsplit(str(r.url))
                        if self.sessions.apply_response(
                                session, r.headers.get_list("set-cookie"),
                                fin.hostname or "", fin.scheme):
                            self._bump("session_rotated")
                            self.sessions.request_writeback(session)
                    ct = r.headers.get("content-type", "")
                    ct_low = ct.lower().split(";", 1)[0].strip()
                    if (200 <= r.status_code < 300
                            and ct_low.startswith(("image/", "video/", "audio/", "font/",
                                                   "application/zip", "application/gzip",
                                                   "application/x-tar", "application/wasm"))):
                        return r.status_code, dict(r.headers), "", ct, str(r.url)
                    # Same cap contract as tier 0, on the decoded stream: the
                    # wire-length pre-check is only valid unencoded (compressed
                    # bodies DECODE larger, so the streamed total owns those).
                    ce = r.headers.get("content-encoding", "").lower()
                    cl = r.headers.get("content-length", "")
                    if ce in ("", "identity") and cl.isdigit() and int(cl) > cap:
                        raise TransientError(
                            f"too_large: content-length {cl} exceeds cap {cap}")
                    chunks: list[bytes] = []
                    total = 0
                    pooled_body = getattr(r, "_searchio_body", None)
                    for chunk in ([pooled_body] if pooled_body is not None
                                  else r.iter_content()):
                        total += len(chunk)
                        if total > cap:
                            raise TransientError(
                                f"too_large: decoded body exceeds cap {cap}")
                        chunks.append(chunk)
                    raw = b"".join(chunks)
                    if pdf_mod.looks_like_pdf(raw):
                        if getattr(self.s, "pdf_reuse_bytes", False) and len(raw) <= self.s.pdf_max_bytes:
                            # Tier-1 WAF-protected PDFs can now extract directly
                            # from the bytes already fetched instead of failing
                            # on a Tier-0 refetch.
                            _pt = _FETCH_SESSION.get() or self.session_id
                            self._pdf_raw[(_pt, str(r.url))] = raw
                            self._pdf_raw[(_pt, doc_url)] = raw
                            while len(self._pdf_raw) > 4:
                                self._pdf_raw.pop(next(iter(self._pdf_raw)))
                        text = "%PDF-"
                    else:
                        text = charset_mod.decode(raw, _header_charset(ct), ct)
                    return (
                        r.status_code,
                        dict(r.headers),
                        text,
                        ct,
                        str(r.url),
                    )
                finally:
                    r.close()

            # The meta-refresh loop mirrors _tier0's: same guard, same
            # referer chaining, same budget as the HTTP redirects.
            current = url
            ref = referer
            for _meta in range(_META_REFRESH_MAX_HOPS + 1):
                out = fetch_doc(current, ref)
                target = _meta_refresh_target(out[0], out[3], out[2], out[4])
                if not target:
                    return out
                why = _refused_target(target)
                if why:
                    raise TargetRefused(
                        f"target_refused: meta refresh: {why} ({target[:120]})")
                ref = out[4]
                current = target
            raise TransientError(
                f"redirect_loop: meta-refresh chain exceeded "
                f"{_META_REFRESH_MAX_HOPS} hops ({url[:100]})")

        try:
            ctx_copy = contextvars.copy_context()
            return await asyncio.get_running_loop().run_in_executor(
                self._pool, ctx_copy.run, _blocking
            )
        except TransientError:
            raise
        except Exception as exc:
            name = type(exc).__name__
            # Transport weather keeps the retryable class BY ORIGIN: curl's
            # own RequestsError is an OSError on curl_cffi's MRO, and so are
            # the socket/DNS layer's failures. Anything else escaping
            # _blocking -- a ValueError/TypeError/KeyError from the hop
            # machinery -- is a permanent LOGIC failure: calling it
            # transient retries a deterministic re-fail and can climb the
            # fetch into a tier-2 spend that "answers" it, hiding the dead
            # tier forever (the expensive mistake the taxonomy exists to
            # prevent). It escapes as a plain SearchioError instead:
            # in-family for callers, outside the tier loop's retry/climb
            # net. (The keyword-matching if/else here used to raise the
            # identical TransientError from BOTH branches -- bug 35.)
            if isinstance(exc, OSError):
                raise TransientError(f"tier1 {name}: {exc}") from exc
            raise SearchioError(f"tier1 {name}: {exc}") from exc

    async def _tier1_async(self, url: str, *, referer: str = "",
                           session: SiteSession | None = None) -> tuple[int, dict, str, str, str]:
        """Native async Tier-1 via shared curl_cffi.AsyncSession pools (1 per
        impersonation target). Preserves identical BoringSSL JA4/HTTP2
        fingerprints, per-hop SSRF/cookie/header isolation, and bounded
        CURLOPT_RESOLVE eviction while enabling true HTTP/2 multiplexing and
        sub-millisecond task cancellation."""
        from curl_cffi.curl import CURL_WRITEFUNC_ERROR

        cap = self.s.max_body_bytes
        jar = _HopCookies()
        async_cffi = self.__dict__.setdefault("_async_cffi", {})
        max_clients = max(24, int(getattr(self.s, "global_concurrency", 24) or 24))

        def _session_for(target: str):
            sess = async_cffi.get(target)
            if sess is None:
                sess = async_cffi[target] = _make_async_cffi_session(target, max_clients)
            return sess

        async def fetch_doc(doc_url: str, doc_ref: str) -> tuple[int, dict, str, str, str]:
            dom = domain_of(doc_url)
            p = persona_mod.for_domain(dom, session=self.session_id)
            hdrs = persona_mod.safari_headers_fix(p, p.headers(referer=doc_ref))
            persona_ua = hdrs.get("User-Agent", "")
            hdrs.pop("User-Agent", None)
            hdrs.pop("sec-ch-ua", None)
            if session is not None and self.sessions.attachable(session, doc_url):
                hdrs = self._session_headers(session, hdrs, doc_url)
            else:
                hdrs = self._clearance_headers(dom, hdrs, doc_url)
            current = doc_url
            r = None
            raw = b""
            for _hop in range(self.s.max_redirects + 1):
                why = _refused_target(current)
                if why:
                    raise TargetRefused(f"target_refused: {why} ({current[:120]})")
                cur_parts = urlsplit(current)
                hop_cookies = jar.for_host(cur_parts.hostname or "", cur_parts.scheme)
                hop_hdrs = _hop_headers(hdrs, doc_url, current)
                target = persona_mod.impersonate_for_ua(
                    hop_hdrs.get("User-Agent", ""), p.impersonate
                )
                resolve_opts = await asyncio.to_thread(
                    _resolve_pin,
                    cur_parts.hostname or "",
                    cur_parts.port or (443 if cur_parts.scheme == "https" else 80),
                )
                sess = _session_for(target)
                pinned_opts = _with_resolve_eviction(sess._searchio_resolve_pins, resolve_opts)
                timeout_val = (
                    (min(self.s.tier1_connect_timeout_s, self.s.tier1_timeout_s),
                     self.s.tier1_timeout_s)
                    if self.s.tier1_connect_timeout_s > 0
                    else self.s.tier1_timeout_s
                )
                tok = _CUR_CURL_OPTIONS.set(pinned_opts)
                try:
                    r = await sess.get(
                        current,
                        headers=hop_hdrs,
                        impersonate=target,
                        timeout=timeout_val,
                        allow_redirects=False,
                        cookies=hop_cookies or None,
                        proxies={"http": self.s.proxy, "https": self.s.proxy} if self.s.proxy else None,
                        stream=True,
                        discard_cookies=True,
                    )
                finally:
                    _CUR_CURL_OPTIONS.reset(tok)

                stream_completed = False
                try:
                    if r.status_code in _REDIRECT_STATUSES and r.headers.get("location"):
                        try:
                            for sc_hdr in r.headers.get_list("set-cookie"):
                                jar.set_cookie(sc_hdr, cur_parts.hostname or "")
                        except Exception:  # noqa: BLE001
                            pass
                        current = urljoin(current, r.headers["location"])
                        continue

                    try:
                        for sc_hdr in r.headers.get_list("set-cookie"):
                            jar.set_cookie(sc_hdr, cur_parts.hostname or "")
                    except Exception:  # noqa: BLE001
                        pass
                    resp_url = str(r.url)
                    resp_status = r.status_code
                    resp_headers = dict(r.headers)
                    resp_set_cookies = r.headers.get_list("set-cookie")
                    ct = r.headers.get("content-type", "")
                    ct_low = ct.lower().split(";", 1)[0].strip()

                    # Header-phase binary short-circuit: abort before downloading
                    # multi-MB images/media/archives.
                    if (200 <= resp_status < 300
                            and ct_low.startswith(("image/", "video/", "audio/", "font/",
                                                   "application/zip", "application/gzip",
                                                   "application/x-tar", "application/wasm"))):
                        self._harvest_trust(resp_url, jar, hdrs.get("User-Agent") or persona_ua)
                        if session is not None and self.sessions.attachable(session, resp_url):
                            fin = urlsplit(resp_url)
                            if self.sessions.apply_response(
                                    session, resp_set_cookies,
                                    fin.hostname or "", fin.scheme):
                                self._bump("session_rotated")
                                self.sessions.request_writeback(session)
                        return resp_status, resp_headers, "", ct, resp_url

                    ce = r.headers.get("content-encoding", "").lower()
                    cl = r.headers.get("content-length", "")
                    if ce in ("", "identity") and cl.isdigit() and int(cl) > cap:
                        raise TransientError(f"too_large: content-length {cl} exceeds cap {cap}")

                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in r.aiter_content():
                        total += len(chunk)
                        if total > cap:
                            raise TransientError(f"too_large: decoded body exceeds cap {cap}")
                        chunks.append(chunk)
                    raw = b"".join(chunks)
                    stream_completed = True
                finally:
                    # curl_cffi's Response.aclose() awaits astream_task to EOF,
                    # which would download the whole 20+ MB binary body unless
                    # we cancel astream_task on early abort.
                    stask = getattr(r, "astream_task", None)
                    if not stream_completed and stask is not None and not stask.done():
                        stask.cancel()
                    try:
                        await r.aclose()
                    except asyncio.CancelledError:
                        if stream_completed:
                            raise
                    except Exception:
                        pass
                break
            else:
                raise TransientError(
                    f"redirect_loop: exceeded {self.s.max_redirects} hops ({doc_url[:100]})"
                )

            self._harvest_trust(resp_url, jar, hdrs.get("User-Agent") or persona_ua)
            if session is not None and self.sessions.attachable(session, resp_url):
                fin = urlsplit(resp_url)
                if self.sessions.apply_response(
                        session, resp_set_cookies,
                        fin.hostname or "", fin.scheme):
                    self._bump("session_rotated")
                    self.sessions.request_writeback(session)
            if pdf_mod.looks_like_pdf(raw):
                if getattr(self.s, "pdf_reuse_bytes", False) and len(raw) <= self.s.pdf_max_bytes:
                    _pt = _FETCH_SESSION.get() or self.session_id
                    self._pdf_raw[(_pt, resp_url)] = raw
                    self._pdf_raw[(_pt, doc_url)] = raw
                    while len(self._pdf_raw) > 4:
                        self._pdf_raw.pop(next(iter(self._pdf_raw)))
                text = "%PDF-"
            else:
                text = charset_mod.decode(raw, _header_charset(ct), ct)
            return resp_status, resp_headers, text, ct, resp_url

        try:
            current = url
            ref = referer
            for _meta in range(_META_REFRESH_MAX_HOPS + 1):
                out = await fetch_doc(current, ref)
                target = _meta_refresh_target(out[0], out[3], out[2], out[4])
                if not target:
                    return out
                why = _refused_target(target)
                if why:
                    raise TargetRefused(
                        f"target_refused: meta refresh: {why} ({target[:120]})"
                    )
                ref = out[4]
                current = target
            raise TransientError(
                f"redirect_loop: meta-refresh chain exceeded "
                f"{_META_REFRESH_MAX_HOPS} hops ({url[:100]})"
            )
        except (TransientError, TargetRefused, asyncio.CancelledError):
            raise
        except Exception as exc:
            name = type(exc).__name__
            if isinstance(exc, OSError):
                raise TransientError(f"tier1 {name}: {exc}") from exc
            raise SearchioError(f"tier1 {name}: {exc}") from exc

    def _pooled_get(self, url: str, target: str, cap: int, **kw):
        """One tier-1 GET on a kept-alive curl_cffi Session (tier1_pool).

        Runs on a tier-1 worker thread. Each (thread, impersonation target)
        owns one Session, so a connection is only ever reused under the TLS
        fingerprint that opened it and no handle is shared across threads.
        Nothing identity-bearing survives a request: response cookies are
        discarded (the hop jar above is the only cookie store) and curl_cffi
        flushes the handle's cookie engine before every request. The body is
        collected by a write callback that aborts the transfer past ``cap``
        -- the same decoded-bytes cap the streaming path enforces -- because
        a streamed request duplicates the handle and so never reuses a
        connection.
        """
        from curl_cffi import requests as cffi_requests
        from curl_cffi.curl import CURL_WRITEFUNC_ERROR

        by_target = getattr(self._cffi_local, "by_target", None)
        if by_target is None:
            by_target = self._cffi_local.by_target = {}
        sess = by_target.get(target)
        if sess is None:
            sess = by_target[target] = cffi_requests.Session()
            sess._searchio_resolve_pins = OrderedDict()
            self._cffi_sessions.append(sess)
        chunks: list[bytes] = []
        state = {"total": 0, "over": False}

        def sink(data: bytes):
            state["total"] += len(data)
            if state["total"] > cap:
                state["over"] = True
                return CURL_WRITEFUNC_ERROR
            chunks.append(data)
            return len(data)

        # Session.request() takes no per-request curl_options (curl_cffi
        # 0.17); the session's own dict is merged into every request instead,
        # and this session belongs to this thread alone, so setting it per
        # request pins exactly this request's vetted DNS answers.
        sess.curl_options = _with_resolve_eviction(
            sess._searchio_resolve_pins, kw.pop("curl_options", None) or {}
        )
        try:
            r = sess.get(url, content_callback=sink, discard_cookies=True, **kw)
        except Exception:
            if state["over"]:
                raise TransientError(f"too_large: decoded body exceeds cap {cap}") from None
            raise
        r._searchio_body = b"".join(chunks)
        return r

    async def _tier2(self, url: str, *, rendered: bool = False,
                     session: SiteSession | None = None) -> tuple[int, dict, str, str, str]:
        """A sidecar's browser, with an origin warm-up on refusal.

        ``rendered=True`` sends the pass through the challenge sidecar (the
        fidelity backend) instead of the primary one.

        The sidecar's own ``fetch`` verb is HTTP-first internally and escalates
        to a real page only when the content needs it, so this is the heaviest
        thing we have but not always the slowest.

        The warm-up is the part that matters. A first browser request to a deep
        URL on a hostile host arrives with no cookies, no session, and no
        referer -- which is not what any real visitor looks like, because real
        visitors land on the homepage and click through. Measured on
        upwork.com/freelance-jobs and crunchbase.com/organization: both refused
        the browser on first contact and both succeeded once the profile had
        seen the origin. So on a refusal, navigate the homepage, then ask again.
        """
        return await self._tier2_via(self._client_for(rendered), url, session=session)

    async def _engine_render(self, url: str) -> tuple[int, str, str, str] | None:
        """One engine pass with the page's scripts run: ``(status, html,
        content_type, final_url)``, or None when the pass failed or drew a
        wall. On a tab of its own, closed afterwards."""
        client = self.sidecar
        tab_id = f"render-{uuid.uuid4().hex[:10]}"
        params: dict[str, Any] = {
            "url": url, "tab_id": tab_id, "render": True,
            "settle_ms": int(getattr(self.s, "engine_render_settle_ms", 2500)),
        }
        q = int(getattr(self.s, "engine_render_quiesce", 0) or 0)
        if q > 0:
            params["quiesce"] = q
        if getattr(self.s, "engine_page_referer", False):
            params["page_referer"] = True
        if getattr(self.s, "engine_render_prelude", False):
            params["prelude"] = True
        if getattr(self.s, "engine_script_pipeline", False):
            params["script_pipeline"] = True
        if getattr(self.s, "engine_live_dom", False):
            params["live_dom"] = True
        if getattr(self.s, "engine_fetch_pool", False):
            params["fetch_pool"] = True
        if getattr(self.s, "engine_modules", False):
            params["modules"] = True
        if getattr(self.s, "engine_code_cache", False):
            params["code_cache"] = True
        quiet = int(getattr(self.s, "engine_render_quiet_ms", 0) or 0)
        if quiet > 0:
            params["quiet_ms"] = quiet
        if getattr(self.s, "engine_bot_scoped", False):
            params["bot_scoped"] = True
        try:
            res = await client.call("fetch", params, timeout=self.s.tier2_timeout_s)
        except Exception:  # noqa: BLE001 -- a failed rung is a miss, never a failed fetch
            return None
        finally:
            async def _close_render_tab() -> None:
                try:
                    await client.call("close_tab", {"tab_id": tab_id})
                except Exception:  # noqa: BLE001
                    pass
            try:
                await asyncio.shield(_close_render_tab())
            except asyncio.CancelledError:
                pass
        if not isinstance(res, dict) or self._sidecar_refused(res):
            return None
        html = res.get("html")
        if not isinstance(html, str) or not html:
            return None
        self._stats["engine_render_ms"] = (self._stats.get("engine_render_ms", 0)
                                           + int(res.get("render_ms") or 0))
        ctype = str(res.get("content_type") or "") or "text/html"
        return int(res.get("status") or 200), html, ctype, str(res.get("url") or url)

    async def _tier2_via(self, client: SidecarClient, url: str,
                         session: SiteSession | None = None) -> tuple[int, dict, str, str, str]:
        # One budget, caller-owned: a third of the tier budget per navigation
        # attempt. At the 90 s default this is 30000 ms -- patchright's own
        # built-in default, so production behavior is unchanged -- while a
        # tight test/ctl budget makes stalls deterministic instead of
        # parking the call for two 30 s attempts the agent never agreed to.
        # (The verb may spend two attempts -- the timeout-soften degrade --
        # plus DOM reads inside the call window; a third leaves room.)
        # A tab of its own (bug 159): every tier-2 fetch used to navigate
        # "default", and on the browser rescue -- a goto plus a read on that
        # tab -- two callers at once could hand each other's page back. The
        # tab is closed afterwards so neither backend accumulates pages.
        tab_id = f"fetch-{uuid.uuid4().hex[:10]}"
        # A seeded session rides the browser through the same verb the
        # handoff flow uses (docs/SESSIONS.md 3.3 step 3). Injection and
        # write-back both live in the finally below, on whichever client
        # serves the pass: the challenge sidecar is a DIFFERENT jar than the
        # primary, so close-time read-back through the primary would read
        # the wrong browser.
        injected: SiteSession | None = None
        try:
            if session is not None:
                jar_doc = {"cookies": self.sessions.playwright_records(session),
                           # Site login: a signed-in session carries its origins' localStorage.
                           "origins": (self.sessions.playwright_origins(session)
                                       if getattr(session, "local", False) else [])}
                try:
                    if jar_doc["cookies"] and await client.storage_state_set(jar_doc):
                        injected = session
                        self._bump("session_browser_injected")
                except Exception:  # noqa: BLE001 -- injection never fails a fetch
                    self._bump("session_browser_inject_error")
            return await self._tier2_on_tab(client, url, tab_id)
        finally:
            async def _cleanup_tab() -> None:
                try:
                    if injected is not None:
                        await self._session_browser_writeback(injected, client)
                except Exception:  # noqa: BLE001 -- write-back never fails a fetch
                    self._bump("session_browser_writeback_error")
                try:
                    await client.call("close_tab", {"tab_id": tab_id})
                except Exception:  # noqa: BLE001 -- cleanup never fails a fetch
                    pass
            try:
                await asyncio.shield(_cleanup_tab())
            except asyncio.CancelledError:
                pass

    async def _session_browser_writeback(self, sess: SiteSession,
                                         client: SidecarClient) -> None:
        """Read the jar back after a tier-2 pass that carried it and write
        the rotation home (docs/SESSIONS.md 3.5). Runs before close_tab: the
        tab close does not clear the jar, but the read belongs to the pass.
        Covers blocked and failed passes alike -- a 403 pass can still rotate
        or expire cookies, which is what the logged-out guard exists for.
        """
        state = await client.storage_state_get()
        rotated = self.sessions.site_cookies_from_state(sess, state)
        if rotated != self.sessions.site_records(sess):
            # The browser jar is ground truth: replace wholesale, new names
            # included -- unlike the cheap tiers' known-names-only rule.
            self.sessions.replace_site_records(sess, rotated)
            self._bump("session_rotated")
            self.sessions.request_writeback(sess)

    async def _tier2_on_tab(
        self, client: SidecarClient, url: str, tab_id: str
    ) -> tuple[int, dict, str, str, str]:
        origin_first = getattr(self.s, "tier2_origin_first", False)
        if origin_first:
            # tier2_origin_first: arrive the way a visitor does -- homepage,
            # then the deep link -- BEFORE first contact. On some walls the
            # first cold deep hit flags the session and a warm-up after that
            # denial is too late (#176).
            origin = self._origin_of(url)
            if origin and origin != url:
                try:
                    await client.goto(origin, tab_id=tab_id)
                    self._bump("tier2_origin_first")
                    await asyncio.sleep(getattr(self.s, "tier2_origin_dwell_s", 1.5))
                except Exception:
                    pass  # a failed warm-up is not worse than no warm-up
        # tier2_wait_until: how far a real browser's navigation must get
        # before the page is read (the patchright verb's own default is the
        # full load event; its hydration wait covers late client data).
        # The engine backend has no such knob and is never sent one.
        wait = getattr(self.s, "tier2_wait_until", "")
        is_engine = getattr(client, "binary", None) is not None
        kw = {"wait_until": wait} if wait and not is_engine else {}
        if not is_engine:
            # Generic on-demand challenge clearing. Older sidecars ignore the
            # additive fields; the engine backend never receives them.
            kw["auto_clear"] = True
            kw["auto_clear_budget_ms"] = max(
                1000, min(10000, int(self.s.tier2_timeout_s * 1000 / 3))
            )
        nav_ms: int | None = int(self.s.tier2_timeout_s * 1000 / 3)
        if is_engine:
            extra = {}
            if getattr(self.s, "engine_binary_body", False):
                extra["binary"] = True
            if getattr(self.s, "engine_bot_scoped", False):
                extra["bot_scoped"] = True
            if extra:
                kw["extra"] = extra
            if not getattr(self.s, "engine_deadline", False):
                nav_ms = None  # the engine keeps its own client timeouts
        res = await client.fetch(
            url, tab_id=tab_id, timeout=self.s.tier2_timeout_s,
            timeout_ms=nav_ms, **kw,
        )
        b64 = res.get("body_base64") if isinstance(res, dict) else None
        if b64:
            # engine_binary_body: the file as the session received it. Stashed
            # where _pdf_text looks first, so the extract needs no second,
            # cookie-less download.
            try:
                raw = base64.b64decode(b64)
            except Exception:  # noqa: BLE001 -- a bad envelope is not a failed fetch
                raw = b""
            if raw:
                self._bump("engine_binary_body")
                _pt = _FETCH_SESSION.get() or self.session_id
                for key in {url, str(res.get("url") or url)}:
                    self._pdf_raw[(_pt, key)] = raw
                while len(self._pdf_raw) > 4:
                    self._pdf_raw.pop(next(iter(self._pdf_raw)))

        nav_err = _nav_error_landing(res)
        if nav_err:
            # The tab committed the browser's network-error page after a
            # page-initiated navigation: permanent for this fetch and never
            # curable by an origin warmup, so raise before the warmup dance
            # would spend a second browser navigation on it (bug 32). The
            # exact type matters: the tier loop treats NavErrorPage as
            # terminal, so its generic same-tier retry doesn't spend a
            # second navigation reaching the identical dead end either.
            raise NavErrorPage(f"tier2: {nav_err}")

        if res.get("bot_detected") and self._bot_walled(res):
            # The browser sidecar judged the page a challenge wall. It has
            # already spent its own escalations on it and now answers every
            # navigation to this host -- the origin included -- from its
            # negative cache for minutes, with no page. So no warm-up here:
            # the wall is reported as one (below).
            self._bump("tier2_bot_wall")
        elif await self._challenge_cleared(client, url, res):
            # The first document was the vendor's challenge (403) and the
            # browser then solved it: the reply holds the real page under
            # the challenge's status. No warm-up, no second navigation. A
            # confirmed item-not-found body keeps its 404 instead of being
            # stamped as a successful generic landing page.
            cleared_body = str(res.get("html") or "")
            not_found = classify(
                200, {}, cleared_body, min_text=self.s.min_text_chars
            ).reason == "http_404"
            res = {**res, "status": 404 if not_found else 200}
            self._bump("tier2_challenge_cleared")
        elif self._sidecar_refused(res) or (
                getattr(self.s, "tier2_warmup_on_wall", False) and self._wall_page(res)):
            origin = self._origin_of(url)
            if origin and origin != url:
                try:
                    # On the call's OWN tab (rider of bug 159, found by the
                    # iteration-74 review): a fixed "warmup" tab was shared
                    # by every concurrent tier-2 rescue -- and priming a
                    # different tab than the refetch then used did not even
                    # help it. The warm-up now primes the exact tab the
                    # refetch navigates.
                    await client.goto(origin, tab_id=tab_id)
                    self._bump("tier2_warmup")
                except Exception:
                    pass  # a failed warm-up is not worse than no warm-up
                # On the same private tab as the first attempt (rider of
                # bug 159): the refetch used to navigate "default" again.
                res = await client.fetch(
                    url, tab_id=tab_id, timeout=self.s.tier2_timeout_s,
                    timeout_ms=nav_ms, **kw,
                )
                nav_err = _nav_error_landing(res)
                if nav_err:
                    # The refetch can land on the error page just like the
                    # first fetch (bug 93): the check above only guarded the
                    # first, so the dino page shipped through this side door.
                    raise NavErrorPage(f"tier2: {nav_err}")

        # The origin's headers, when the backend reports them: the vendor
        # tell for classify (a 503 carrying cf-mitigated is a challenge, a
        # bare 503 is an outage) and the content-type for the ok path.
        env_headers = res.get("headers") if isinstance(res.get("headers"), dict) else {}
        env_low = {str(k).lower(): str(v) for k, v in env_headers.items()}
        if self._sidecar_refused(res):
            reason = str(res.get("error") or res.get("bot_reason") or "browser_failed")
            if reason == "browser_crash":
                # The sidecar's browser died under this navigation. That says
                # nothing about the site or the identity.
                raise TransientError("tier2: browser_crash")
            if self._bot_walled(res):
                # Report as a real response so classify() sees the block. The
                # challenge page rides along when the sidecar kept it, so the
                # vendor can be named; a reply from the sidecar's negative
                # cache has no page, only the reason.
                status = int(res.get("status") or 0)
                wall = str(res.get("html") or res.get("text") or "") or reason
                if len(wall) > 65536:
                    wall = reason
                return (status if status in (401, 403, 429, 503) else 403,
                        {**env_low, "content-type": "text/html", "x-searchio-sidecar": reason},
                        wall, "text/html", url)
            status = int(res.get("status") or 0)
            if status in (401, 403, 429) or status >= 500:
                # The verb ran; the site said no. Surface the real status so
                # classify() and the blocked bookkeeping see a gate rather
                # than a transient flake -- otherwise a 403 page forced
                # through tier 2 reports as a retryable browser_failed and
                # the caller can never tell "blocked" from "flaky".
                # (Caught live by bench/span.py ctl.blocked_classification.)
                # 5xx joined the list in iteration 31: a 500 was reported as
                # "browser_failed" -- the origin's outage mislabeled as OUR
                # browser breaking -- and retried once for it, and a 503 WAF
                # challenge never reached classify's http_503_challenge
                # verdict, the one that drives the blocked bookkeeping and
                # the challenge rescue. The envelope headers ride along so
                # classify can name the vendor.
                body = str(res.get("html") or res.get("text") or reason)
                return status, {**env_low, "content-type": "text/html"}, body, "text/html", url
            if "target_refused" in reason:
                # The engine's policy guard, riding the error text out of
                # se-serve: same permanent class as the Python-side refusal
                # -- out immediately, no same-tier retry.
                raise TargetRefused(f"tier2: {reason}")
            raise TransientError(f"tier2: {reason}")

        body = res.get("html") or res.get("text") or res.get("content") or ""
        # The decoded-size cap every cheap tier enforces on the stream
        # (iteration 18) and the engine enforces at its source -- but a
        # patchright body arrived here uncapped (iteration 31), so the
        # contract holds at the ladder for whichever backend served it.
        # Refusal, not truncation: a capped prefix served as a page is the
        # silent-garbage defect in a size costume. (The char count is a
        # cheap lower bound on the byte count -- encode only when it is
        # under the cap.)
        cap = self.s.max_body_bytes
        if len(body) > cap or (len(body) > cap // 4 and len(body.encode("utf-8", "surrogatepass")) > cap):
            raise TransientError(f"too_large: tier2 body exceeds cap {cap}")
        # The origin's content-type, when the backend reports it. Synthesizing
        # "text/html" unconditionally was bug 20: a PDF (or any binary) fetched
        # through tier 2 arrived at classify() labeled as a page, and a PDF's
        # ASCII operator stream clears the body heuristics -- control bytes
        # shipped to the agent as an ok page (bench/span.py bulk seed 113).
        # When the envelope stays silent the classify body-magic sniff is the
        # backstop, so the fallback here only names the common case.
        ctype = str(
            res.get("content_type") or res.get("contentType")
            or env_headers.get("content-type") or env_headers.get("Content-Type")
            or ""
        ) or "text/html"
        return (
            int(res.get("status") or 200),
            {"content-type": ctype, "x-searchio-via": str(res.get("via") or "browser")},
            body,
            ctype,
            # A sidecar that followed a page-initiated navigation reports the
            # LANDING url under final_url (patchright iteration 27; the
            # engine's fetch arm already overwrites url itself).
            str(res.get("final_url") or res.get("url") or url),
        )

    @staticmethod
    def _bot_walled(res: dict) -> bool:
        """Whether the sidecar itself judged its reply a bot wall.

        The patchright script answers a wall with ``ok: true`` and
        ``bot_detected: true`` (``bot_reason`` says why). When the page is a
        challenge and nothing else it also stops visiting that host for
        minutes and answers from that negative cache: ``html: ""``,
        ``bot_reason: "domain_blocked:<host>"``, no status. Read as a page,
        that reply was "200, empty" -- found live on crunchbase.com warm
        sessions (2026-12-04): the identity Cloudflare refused was released
        as ``pass``, no other identity was tried, and its next reads of the
        host came back empty in 0 s.

        ``bot_content_usable`` is the script's own exception: a wall marker
        on a page that still rendered real content (a captcha widget in a
        login modal). That reply is a page. A crashed browser
        (``block_class: page``) is not a wall either.
        """
        if res.get("bot_wall") or res.get("blocked"):
            return True
        return bool(res.get("bot_detected") and not res.get("bot_content_usable")
                    and res.get("block_class") != "page"
                    and str(res.get("bot_reason") or "") != "browser_crash")

    async def _challenge_cleared(self, client: SidecarClient, url: str, res: dict) -> bool:
        """tier2_cleared_challenge: a refusing status over a page the browser
        actually reached.

        Cloudflare's managed challenge answers the first document with 403,
        runs in the page, and then loads the real page in its place. The
        sidecar reports the FIRST response's status, so the reply is "403"
        with the real page in it (live: a 1.2 MB crunchbase profile, 14 s).
        Read as a refusal it bought an origin visit and a second navigation,
        30 s more for the same page. Accepted only on all of: the script saw
        no wall and judged the page structurally whole, the page classifies
        as content (or a confirmed item-not-found), and the browser now holds
        ``cf_clearance`` for the host -- the cookie Cloudflare issues when a
        challenge is solved.
        """
        if not getattr(self.s, "tier2_cleared_challenge", False):
            return False
        if not isinstance(res, dict) or not res.get("ok") or res.get("bot_detected"):
            return False
        if int(res.get("status") or 0) not in (403, 503) or res.get("integrity") != "ok":
            return False
        body = str(res.get("html") or "")
        if len(body) < 4096:
            return False
        verdict = classify(200, {}, body, min_text=self.s.min_text_chars)
        if not verdict.ok and verdict.reason != "http_404":
            return False
        try:
            jar = await client.cookies()
        except Exception:  # noqa: BLE001 -- no jar, no shortcut
            return False
        return "cf_clearance" in relevant_cookies(jar, domain_of(url))

    @staticmethod
    def _sidecar_refused(res: dict) -> bool:
        """Whether a sidecar reply is a refusal rather than a page.

        A 4xx carried in an ``ok: true`` envelope still counts: the verb ran
        fine, the *site* said no, and only the status distinguishes them.
        """
        if not res.get("ok") or Ladder._bot_walled(res):
            return True
        if str(res.get("bot_reason") or "") == "browser_crash":
            return True
        status = int(res.get("status") or 200)
        return status in (401, 403, 429) or status >= 500

    @staticmethod
    def _wall_page(res: dict) -> bool:
        """tier2_warmup_on_wall: an ``ok`` reply whose page is a bot wall
        ("Access Denied" served 200 to a real browser). The sidecar does not
        flag it, so the origin warm-up -- the cure for exactly a cold first
        contact -- never ran; the classifier the ladder applies afterwards
        is asked here instead."""
        if not res.get("ok"):
            return False
        body = str(res.get("html") or res.get("text") or "")
        if not body:
            return False
        headers = res.get("headers") if isinstance(res.get("headers"), dict) else {}
        return classify(int(res.get("status") or 200), headers, body).blocked

    @staticmethod
    def _origin_of(url: str) -> str:
        p = urlsplit(url)
        if not p.scheme or not p.netloc:
            return ""
        return f"{p.scheme}://{p.netloc}/"

    # ── helpers ──────────────────────────────────────────────────────────────

    def _clearance_tenant(self) -> str:
        """Non-empty tenant scope when a fetch runs under an explicit session
        different from this Ladder's default session_id."""
        sess = _FETCH_SESSION.get() or ""
        return sess if (sess and sess != self.session_id) else ""

    def _clearance_get(self, domain: str):
        t = self._clearance_tenant()
        return self.clearance.get(domain, tenant=t) if t else self.clearance.get(domain)

    def _clearance_put(self, domain: str, cookies: dict[str, str], ua: str = "", **kw) -> None:
        t = self._clearance_tenant()
        if t:
            self.clearance.put(domain, cookies, ua, tenant=t, **kw)
        else:
            self.clearance.put(domain, cookies, ua, **kw)

    def _clearance_drop(self, domain: str, *, older_than: float | None = None) -> None:
        t = self._clearance_tenant()
        if t:
            self.clearance.drop(domain, older_than=older_than, tenant=t)
        else:
            self.clearance.drop(domain, older_than=older_than)

    def _clearance_record_use(self, domain: str) -> None:
        t = self._clearance_tenant()
        if t:
            self.clearance.record_use(domain, tenant=t)
        else:
            self.clearance.record_use(domain)

    def _tier0_withholds(self, dom: str, *, count: bool = False) -> bool:
        """clearance_skip_tier0: tier 0 presents httpx's TLS under a Chrome
        UA, so a challenge cookie replayed there is judged against the wrong
        client -- and its 403 used to drop a clearance tier 1 would have
        cleared with. True when this host's banked row holds such a cookie
        and the knob is on: tier 0 then neither sends nor discredits it."""
        if not getattr(self.s, "clearance_skip_tier0", False):
            return False
        c = self._clearance_get(dom)
        if c is None or not c.has_challenge_cookie():
            return False
        if count:
            self._bump("clearance_tier0_withheld")
        return True

    async def _bank_clearance(self, domain: str, client: SidecarClient) -> str:
        """The success path's capture. With ``clearance_capture_bg`` the page
        is not held for the 6 s settle: the jar is read once inline (ms), and
        an empty read schedules the settle re-read in the background -- or
        skips it when the pass ran no page scripts (the engine without
        render: nothing can set a cookie after the response)."""
        if not getattr(self.s, "clearance_capture_bg", False):
            return await self._capture_clearance(domain, client)
        if not self.clearance.enabled:
            return "empty"  # nothing can be banked: do not even read the jar
        out = await self._capture_clearance(domain, client, phase="first")
        if out != "pending":
            return out
        if getattr(client, "binary", None) is not None:
            self._bump("clearance_capture_settle_skipped")
            return "empty"
        t = asyncio.ensure_future(self._capture_clearance(domain, client, phase="settle"))
        self._bg.add(t)
        t.add_done_callback(self._bg_done)
        return "pending"

    async def _capture_clearance(self, domain: str, client: SidecarClient,
                                 *, phase: str = "full") -> str:
        """Bank the retained cookies the browser just earned for this host.

        ``phase``: ``full`` reads, and on an empty jar settles 6 s and reads
        again (the original behaviour); ``first`` does the first read only
        and answers ``pending`` when it is empty; ``settle`` does the
        delayed re-read only (see :meth:`_bank_clearance`).

        ``client`` is whichever sidecar served the pass: a cf_clearance
        earned by patchright lives in patchright's jar, not the engine's.
        The jar carries the full RETAINED_COOKIES set -- challenge tokens
        and trust-continuity names alike -- so a browser pass warms the
        same per-domain store the cheap-tier harvest feeds.

        Returns the outcome (``banked`` / ``empty`` / ``error``) and always
        leaves evidence: the 2026-09-18 realtor opener pass banked nothing
        while fourteen other domains bank fine through this same call, and
        the old silent return made the miss untraceable. A non-banking
        capture now bumps a counter and records a note (jar names + domains
        only, never values -- cookies are credentials). The empty branch
        settles 6s and re-snapshots once: Akamai's sensor POST often lands
        just after load-event, so a single load-time snapshot false-empties
        on slow-sensor domains. The note then discriminates what remains:
        ``first_party=0`` = wrong-jar snapshot; retained names in
        ``retained_anywhere`` but not banked = domain-shape bug (check
        ``retained_sites`` name@domain pairs for the scoping); neither =
        the sensor never set them at all.
        """
        try:
            jar: list | None = None
            cookies: dict[str, str] = {}
            if phase != "settle":
                jar = await client.cookies()
                cookies = relevant_cookies(jar, domain)
            settled = False
            if not cookies and phase == "first":
                return "pending"
            if not cookies:
                # Settle retry: cheap (one jar read after 6s), runs only on
                # the empty path, and turns a timing race into a banked row
                # instead of a mystery.
                self._bump("clearance_capture_settle_retry")
                await asyncio.sleep(6.0)
                jar = await client.cookies()
                cookies = relevant_cookies(jar, domain)
                settled = True
            if cookies:
                ua = await client.user_agent()
                self._clearance_put(domain, cookies, ua,
                                    expires=cookie_expiry(jar or [], domain),
                                    scoped=parent_scoped(jar or [], domain))
                self._bump("clearance_captured")
                if settled:
                    self._bump("clearance_capture_banked_after_settle")
                    self._capture_notes.append(
                        f"{domain}: banked after 6s settle (timing race)"
                    )
                return "banked"
            want = domain.removeprefix("www.")
            dom_match = [
                c for c in jar or []
                if (cdom := str(c.get("domain") or "").lstrip(".").removeprefix("www."))
                and (want == cdom or want.endswith("." + cdom))
            ]
            retained_hit = sorted(
                {str(c.get("name") or "") for c in jar or []} & RETAINED_COOKIES
            )
            retained_sites = sorted({
                f"{str(c.get('name') or '')}@{str(c.get('domain') or '')}"
                for c in jar or []
                if str(c.get("name") or "") in RETAINED_COOKIES
            })[:8]
            self._bump("clearance_capture_empty")
            self._capture_notes.append(
                f"{domain}: empty capture; jar={len(jar or [])} "
                f"first_party={len(dom_match)} retained_anywhere={retained_hit} "
                f"retained_sites={retained_sites} "
                f"domains={sorted({str(c.get('domain') or '') for c in jar or []})[:4]}"
            )
            return "empty"
        except Exception as exc:
            # Never let bookkeeping fail a fetch that already succeeded.
            self._bump("clearance_capture_error")
            self._capture_notes.append(
                f"{domain}: capture error {type(exc).__name__}: {exc}"
            )
            return "error"

    def _clearance_headers(self, domain: str, headers: dict[str, str],
                           url: str = "") -> dict[str, str]:
        """Attach banked clearance, pinning the UA it was issued against.

        The UA pin is not optional. Cloudflare binds ``cf_clearance`` to the
        User-Agent that solved the challenge, so sending the cookie under this
        session's rotating persona is a *contradiction* -- the exact failure
        mode :mod:`searchio.net.persona` exists to prevent -- and reads worse
        than sending no cookie at all.
        """
        if url and not url.lower().startswith("https://"):
            # Clearance cookies are Secure: replaying the expensive token
            # over plaintext both leaks it and is a browser-impossible
            # signal (bug 72). The https fetch after the usual redirect
            # gets it.
            return headers
        tenant = self._clearance_tenant() if hasattr(self, "_clearance_tenant") else ""
        c = self.clearance.get(domain, tenant=tenant) if tenant else self.clearance.get(domain)
        if not c:
            return headers
        headers = dict(headers)
        existing = headers.get("Cookie")
        headers["Cookie"] = f"{existing}; {c.header()}" if existing else c.header()
        if c.user_agent:
            # The hints must follow the pinned UA (bug 73): Chrome 143 with
            # the persona's v="131" hints -- or no hints under the Safari
            # persona -- is the contradiction the pin exists to avoid.
            headers = persona_mod.pin_user_agent(headers, c.user_agent)
        if tenant:
            self.clearance.record_use(domain, tenant=tenant)
        else:
            self.clearance.record_use(domain)
        self._bump("clearance_used")
        return headers

    def _session_headers(self, sess: SiteSession, headers: dict[str, str],
                         url: str) -> dict[str, str]:
        """Attach a seeded session jar and pin the site's ONE identity UA
        (docs/SESSIONS.md 3.4).

        Mutual exclusion with clearance: a jar-carrying request carries
        exactly one identity. Two UA-bound credential sets cannot share one
        wire -- cf_clearance under the jar's UA fails at the edge and the
        jar under the clearance UA inverts the same contradiction -- and the
        login identity is the reason the retry exists, so it wins. The wall
        that triggered the retry already dropped the discredited clearance
        row (bug 143's older_than scoping), so on the immediate retry there
        is normally no clearance to forgo anyway; challenge/trust cookies
        earned DURING the session flow are harvested by _harvest_trust under
        the jar pin, producing coherent clearance rows for later anonymous
        fetches.
        """
        headers = dict(headers)
        # The persona machinery steps aside for this host: one frozen UA, with
        # Client Hints rebuilt to agree (bugs 72/73), for every jar-carrying
        # request -- a jar arriving under a rotating fingerprint reads as
        # stolen, which is worse than no jar at all.
        headers = persona_mod.pin_user_agent(headers, self.sessions.pinned_ua(sess))
        parts = urlsplit(url)
        jar_header = self.sessions.cookie_header(sess, parts.hostname or "",
                                                 parts.scheme)
        if jar_header:
            existing = headers.get("Cookie")
            headers["Cookie"] = f"{existing}; {jar_header}" if existing else jar_header
        self._bump("session_attached")
        return headers

    def _harvest_trust(self, url: str, jar: _HopCookies, ua: str) -> None:
        """Bank trust/clearance cookies a cheap-tier response deposited.

        The cookie-retention lever, wired into the ladder: every response on
        the way through contributes the retained names (CLEARANCE_COOKIES +
        TRUST_COOKIES) to the per-domain jar -- 200s included, and challenge
        responses too, which is where vendors set their visitor ids. Tier 0/1
        then arrive at the NEXT fetch looking like a browser that has been
        here before, not a first contact. ``jar`` is a :class:`_HopCookies`
        already fed the response's (or the redirect chain's) raw Set-Cookie
        headers, so Domain validation, the public-suffix rule, and Secure
        all applied at collection; ``for_host`` applies the send-scope here.

        Merge, not replace: an existing fresh row keeps cookies the new
        harvest lacks (a browser-earned cf_clearance must survive a later
        cheap-tier harvest that only carried bm_sz). The row's UA updates
        only when the harvest carries a clearance-class name -- the UA-bound
        tokens (_abck, cf_clearance, bm_sz) were earned by the request whose
        UA we hold -- while a pure trust-name harvest (_pxvid/_pxhd/bm_sv
        are not UA-bound) leaves the bug-72/73 pin untouched. When a merged
        UA does contradict an older cookie, the origin's 403 routes through
        the existing clearance drop() and self-heals; never harvesting at
        all is the old status quo, so the merge can only help.
        """
        try:
            parts = urlsplit(url)
            host = (parts.hostname or "").lower()
            if not host:
                return
            found = jar.for_host(host, parts.scheme or "https")
            new = {k: v for k, v in found.items() if k in RETAINED_COOKIES}
            if not new:
                return
            dom = domain_of(url)
            existing = self._clearance_get(dom)
            if existing:
                merged = {**existing.cookies, **new}
                # A clearance-class name in the harvest means a UA-bound
                # token just changed hands -- the earning request's UA owns
                # the row. A trust-only harvest keeps the existing pin.
                row_ua = ua if (set(new) & CLEARANCE_COOKIES) else (
                    existing.user_agent or ua)
            else:
                merged = new
                row_ua = ua
            self._clearance_put(dom, merged, row_ua)
            self._bump("trust_cookies_captured")
        except Exception:  # noqa: BLE001 -- bookkeeping never fails a fetch
            pass

    @staticmethod
    def _jar_from_set_cookie(set_cookie_headers: list, host: str) -> _HopCookies:
        """A validated one-response jar, for tiers whose response headers are
        only reachable at their own call site (tier 0's live response)."""
        jar = _HopCookies()
        try:
            for sc in set_cookie_headers or []:
                jar.set_cookie(str(sc), host)
        except Exception:  # noqa: BLE001 -- a cookie is never worth a fetch
            pass
        return jar

    async def _raw_get(self, url: str) -> tuple[int, str]:
        """Unpoliced GET used only for robots.txt, which must not recurse.

        Redirects still follow (RFC 9309 allows at least 5 hops), but
        through the same policy-checked loop as the tiers: a hostile origin
        answering /robots.txt with a 302 to the metadata endpoint is the
        same SSRF shape as any page redirect.
        """
        try:
            headers: dict[str, str] = {}
            if getattr(self.s, "robots_persona_headers", False):
                # robots_persona_headers: this request shares the pooled H2
                # connection the persona'd document GET reuses next, so it
                # must not announce "python-httpx" on it first.
                p = persona_mod.for_domain(domain_of(url), session=self.session_id)
                headers = persona_mod.safari_headers_fix(
                    p, p.headers(contact=self.s.user_agent_contact))
            r = await self._open_stream(url, headers, 8.0)
            try:
                # RFC 9309: only the first 500 KiB of a robots.txt is
                # parsed anyway -- truncate there rather than refuse.
                cap = 500 * 1024
                chunks: list[bytes] = []
                total = 0
                async for chunk in r.aiter_bytes(65536):
                    chunks.append(chunk)
                    total += len(chunk)
                    if total > cap:
                        break
                raw = b"".join(chunks)[:cap]
                return r.status_code, raw.decode(
                    r.charset_encoding or "utf-8", errors="replace")
            finally:
                await r.aclose()
        except Exception:
            return 0, ""

    def _bump(self, key: str) -> None:
        self._stats[key] = self._stats.get(key, 0) + 1
