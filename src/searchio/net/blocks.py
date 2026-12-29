"""Deciding whether a response is a page, a wall, or a shell.

Three outcomes matter and they are not the same thing:

* **blocked** — an anti-bot system refused us. A heavier tier may get through.
* **unusable** — the site answered honestly but with nothing readable (an empty
  SPA mount, a login gate, a PDF). A browser may fill it in.
* **ok** — usable content; stop climbing, we are done.

Getting this wrong is expensive in both directions. A false "blocked" burns a
browser launch on a page plain HTTP already answered. A false "ok" hands the
model an empty shell, which it faithfully reports as "this page has no
information" — a silent wrong answer, and much the worse failure.

The vendor identification is not decoration. What to do next genuinely differs:
a Cloudflare managed challenge usually clears in a real browser, while a
DataDome block is often IP reputation, and re-running the same egress through
Chromium just fails slower.
"""

from __future__ import annotations

import html as _html
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

# Vendor signatures, checked against headers+cookies first (cheap and far more
# reliable than body text, which varies by locale and customer template).
_VENDOR_HEADERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cloudflare", ("cf-mitigated", "cf-chl-bypass")),
    ("datadome", ("x-datadome", "x-dd-b")),
    ("incapsula", ("x-iinfo",)),
    # PerimeterX stamps its own block page (live: zillow.com, 2026-12-04: a
    # 403 with this header and no cookie was an anonymous http_403).
    ("perimeterx", ("x-px-blocked",)),
    # Kasada stamps its token headers on what it serves (live sweep,
    # 2026-12-04: chewy.com, hyatt.com, realtor.com). They ride good 200s too
    # (kayak.com), so like every entry here this names, it does not judge.
    ("kasada", ("x-kpsdk-ct", "x-kpsdk-cd")),
    # AWS WAF says what it did: ``x-amzn-waf-action: challenge`` / ``captcha``.
    ("awswaf", ("x-amzn-waf-action",)),
    ("akamai", ("x-akamai-transformed",)),
)

_VENDOR_COOKIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cloudflare", ("__cf_bm", "cf_clearance", "__cfduid")),
    ("datadome", ("datadome",)),
    ("perimeterx", ("_px", "_pxhd", "_pxvid")),
    ("akamai", ("_abck", "bm_sz", "ak_bmsc")),
    ("kasada", ("kp_uidz",)),
    ("awswaf", ("aws-waf-token",)),
)

# Vendor signatures that appear in the BODY, not headers or cookies. Used only
# on small responses: the vendor naming itself IS the wall there. A page big
# enough to merely *mention* the string (docs, a status postmortem) is not a
# block, so the size gate is the load-bearing part of the check.
_VENDOR_BODY: tuple[tuple[str, tuple[str, ...]], ...] = (
    # PerimeterX's hard block answers 403 with a body of exactly
    # "perimeterx_challenge" and no header or cookie tell (live: zillow.com,
    # 2026-09-16 -- the 20-byte body said the vendor's name and classify
    # still reported vendor None, so the ladder recorded an anonymous
    # http_403 where a PerimeterX block -- actionable by the challenge
    # browser -- was owed).
    # Its captcha page (5.8 KB on zillow.com) names itself in markup only.
    ("perimeterx", ("perimeterx_challenge", "_pxappid", "px-captcha")),
    ("datadome", ("captcha-delivery.com",)),
    # Cloudflare's challenge page configures itself inline. A browser
    # sidecar's reply carries the page but not the response headers.
    ("cloudflare", ("_cf_chl_opt",)),
    # Kasada's challenge is a bootstrap script and nothing else (679 bytes on
    # chewy.com): ``window.KPSDK={}`` and its ``ips.js`` loader.
    ("kasada", ("window.kpsdk", "/ips.js?")),
    # AWS WAF's challenge page (booking.com, similarweb.com: a 202 with no
    # visible text) sets these inline before loading challenge.js.
    ("awswaf", ("awswafcookiedomainlist", "window.gokuprops")),
    # Amazon's own robot page: a 503 (or a 200 captcha) whose first bytes are
    # an HTML comment addressed to whoever wrote the client.
    ("amazon", ("automated access to amazon data",)),
    # Akamai Bot Manager's challenge pages (see _BLOCK_MARKUP).
    ("akamai", ("sec-if-cpt-container", "sec-cpt-if")),
    # F5 (Shape) interstitial: one obfuscated script, no text (nordstrom.com).
    ("f5", ("istlwashere",)),
)


def _identify_vendor_body(body: str) -> str | None:
    """Vendor from an unambiguous self-naming string on a SMALL response."""
    if len(body) > 16000:
        return None
    if len(body) > 4000 and len(visible_text(body)[:601]) > 600:
        # Between the two sizes only a page that is all markup counts: a
        # captcha page is scripts with a line of text (zillow's is 5.8 KB),
        # and prose that mentions the vendor is a document.
        return None
    low = body.lower()
    for vendor, markers in _VENDOR_BODY:
        if any(m in low for m in markers):
            return vendor
    return None

# Body markers. Ordered most- to least-specific; the generic ones ("captcha")
# only count when the page is *dominated* by the challenge — see below.
_BLOCK_MARKERS_STRONG: tuple[str, ...] = (
    "just a moment",
    "checking your browser before accessing",
    "enable javascript and cookies to continue",
    "pardon our interruption",
    "please verify you are a human",
    "why have i been blocked",
    "attention required! | cloudflare",
    "request unsuccessful. incapsula incident",
    "access to this page has been denied",
    # A customer-branded Cloudflare challenge (crunchbase.com: <title>One
    # moment, please...</title>, 133 characters of text). Its 403 is a block
    # by status; the same page under a 200 read as content.
    "we must verify your session before you can proceed",
)

# Markers that live in markup rather than visible text -- a challenge widget
# can render almost no words while still being a wall.
#
# `cf-turnstile` is deliberately NOT here. The widget element stays in the DOM
# after the challenge is solved, so its presence says nothing about whether we
# got through: nowsecure.nl serves its success page ("NOWSECURE") with the
# turnstile markup still attached, and treating that as a wall throws away a
# page we had already earned. A real Cloudflare interstitial announces itself
# in visible text ("Just a moment...") and is caught by _BLOCK_MARKERS_STRONG.
_BLOCK_MARKUP: tuple[str, ...] = (
    "anomaly-modal",  # DuckDuckGo
    "px-captcha",  # PerimeterX
    # Markup-only signatures (bug 125): DataDome's challenge is a script src
    # with no visible words and Cloudflare's legacy check is a div id, so
    # checking them against VISIBLE text classified the wall as too_thin --
    # an honest refusal where a block (and its rescue) was owed.
    "captcha-delivery.com",  # DataDome
    "cf-browser-verification",  # Cloudflare (legacy)
    # Anubis (proof-of-work wall; Arch wiki, many forges): a 200 whose only
    # words are "Making sure you're not a bot!" -- read as the page before.
    'id="anubis_challenge"',
    # Live sweep, 2026-12-04 (90 sites, cheap tiers). Each of these answered
    # 2xx with a page that is only the vendor's challenge, and was read as a
    # thin page -- the wrong bookkeeping, no vendor for the rescue policy,
    # and (where a line of text survived) a candidate for accepted_thin.
    # Akamai Bot Manager, behavioral challenge: 2.4-2.8 KB whose only words
    # are "Powered and protected by ... Privacy" (lowes, macys, kohls, aa,
    # marriott, adidas, apartments, loopnet, homes at tier 1).
    "sec-if-cpt-container",
    # Akamai Bot Manager, proof-of-work challenge: <title>Challenge
    # Validation</title> around an iframe (vividseats.com).
    "sec-cpt-if",
    # AWS WAF challenge page: 202, zero visible text (booking.com,
    # similarweb.com).
    "awswafcookiedomainlist",
    "window.gokuprops",
    # Amazon's robot page (also the 200 "enter the characters" captcha).
    "automated access to amazon data",
    # F5 (Shape) interstitial: 250 KB of one script, zero text (nordstrom.com).
    "istlwashere",
)

#: Which vendor a markup signature belongs to, for a response whose headers
#: and cookies named nobody (booking.com's AWS WAF page carries no AWS header).
_MARKUP_VENDOR: dict[str, str] = {
    "anomaly-modal": "duckduckgo",
    "px-captcha": "perimeterx",
    "captcha-delivery.com": "datadome",
    "cf-browser-verification": "cloudflare",
    "sec-if-cpt-container": "akamai",
    "sec-cpt-if": "akamai",
    "awswafcookiedomainlist": "awswaf",
    "window.gokuprops": "awswaf",
    "automated access to amazon data": "amazon",
    "istlwashere": "f5",
}

#: Captcha forms can sit inside a storefront nav/footer shell. Anchor the
#: signature to the actual <form> element so documentation showing an example
#: action remains content. The size gate excludes large real product pages.
_AMAZON_WALL_RES = (
    re.compile(
        r"<form\b[^>]*\baction=[\"'][^\"']*/(?:errors(?:_page)?/validatecaptcha|checkpoint/validate)[^\"']*[\"']",
        re.I,
    ),
    re.compile(r"<form\b[^>]*\bid=[\"']checkpointform[\"']", re.I),
)
#: Next.js / React flight state routed to a captcha page. JSON whitespace and
#: escaped quotes are both accepted; arbitrary prose mentioning captcha is not.
_NEXT_CAPTCHA_RE = re.compile(
    r'\\?"page\\?"\s*:\s*\\?"[^"\\\r\n]{0,80}/captcha(?:[/?#]|\\?")',
    re.I,
)

#: <title> signatures of a wall. The title is the vendor's own label, so it
#: counts at any page size (a padded challenge page is still the wall).
_BLOCK_TITLES: tuple[str, ...] = (
    "just a moment",
    "attention required",
    "access denied",
    "pardon our interruption",
    "request unsuccessful",
    "are you a robot",
    "bot verification",
    "human verification",
    "robot check",
    "robot or human",
)
#: Generic security wording is a wall only on a small/interstitial page, not a
#: bank's security guide or an account-settings document.
_SMALL_BLOCK_TITLES: tuple[str, ...] = (
    "security measure",
    "verify you are human",
    "security check",
)

#: Soft-error pages served with 200: not a wall (no rescue helps), not
#: content either. Gated on a nearly empty page like the weak markers.
_SOFT_ERROR_MARKERS: tuple[str, ...] = (
    "something went wrong",
    "page not found",
    "page you requested was not found",
    "an error occurred",
    "an unexpected error",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
)
#: A storefront can render a full navigation shell and unrelated recommendations
#: around an item-not-found response. These structured states and visible
#: phrases identify the missing item without treating that shell as a wall or
#: as a successful product page. Content-rich documentation is excluded below.
_SOFT_404_TEXT_MARKERS: tuple[str, ...] = (
    "we can't find this item",
    "we can’t find this item",
    "we can't find that item",
    "we can’t find that item",
    "we couldn't find that item",
    "we couldn’t find that item",
    "we could not find that item",
)
# Single-pass compiled C-level alternations for hot-path marker scanning
_BLOCK_MARKUP_RE = re.compile("|".join(re.escape(m) for m in _BLOCK_MARKUP))
_BLOCK_TITLES_RE = re.compile("|".join(re.escape(m) for m in _BLOCK_TITLES))
_SMALL_BLOCK_TITLES_RE = re.compile("|".join(re.escape(m) for m in _SMALL_BLOCK_TITLES))
_BLOCK_STRONG_RE = re.compile("|".join(re.escape(m) for m in _BLOCK_MARKERS_STRONG))
_SOFT_404_TEXT_RE = re.compile("|".join(re.escape(m) for m in _SOFT_404_TEXT_MARKERS))
# Error enums are decisive only as values of structured error fields. A raw
# substring also matches translation tables shipped on healthy products.
_SOFT_404_STATE_RE = re.compile(
    r"\\?[\"'](?:error|error_?code|error_?type|type|code|status)\\?[\"']\s*:\s*"
    r"\\?[\"'](?:error_code_no_item|error_code_item_not_found|"
    r"error_code_product_not_found)\\?[\"']",
    re.I,
)

#: A CDN edge's own refusal ID. Akamai's edge error pages -- "Access Denied"
#: and the 200 "site is currently unavailable" alike -- carry a dotted
#: reference (``Reference #18.2a34d517.1793229018.7253767``, ``Incident
#: Number: 18....``) whatever the customer's template says around it. On a
#: nearly empty page that token IS the refusal, and a browser pass is the
#: cure; read as a page, the ladder served the refusal at tier 0.
_EDGE_REF = re.compile(r"(?:reference\s*#|incident\s+(?:number|id)\s*:?)\s*"
                       r"\d{1,3}\.[0-9a-f]{6,}\.\d{6,}\.[0-9a-f]{4,}", re.I)

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)

_BLOCK_MARKERS_WEAK: tuple[str, ...] = (
    "captcha",
    "unusual traffic",
    "are you a robot",
    "bot detection",
    "ddos protection",
    "access denied",
)

_JS_MARKERS: tuple[str, ...] = (
    "you need to enable javascript",
    "please enable javascript",
    "javascript is required",
    "this app requires javascript",
)

# Framework mount points. An empty one with no prose around it is a shell no
# matter how many kilobytes of inline script shipped with it.
_MOUNTS: tuple[str, ...] = (
    'id="root"',
    "id='root'",
    'id="app"',
    "id='app'",
    'id="__next"',
    'id="__nuxt"',
    "data-reactroot",
)

# Unrolled-loop form, NOT ``.*?</\1>``: the lazy version made every UNCLOSED
# <script> open scan to end-of-body, O(K*N) quadratic on a hostile page within
# the fetch cap (32 MiB since the vinted live fix) -- and classify() runs
# visible_text on every fetched body, so one crafted page wedged the whole
# ladder for minutes (bug 47, iteration 35). This matches the block content as
# [^<] runs plus any '<' that does NOT begin a matching close, then an OPTIONAL
# close so an unclosed tag still strips (consumed once, linearly). Closes on
# any of the three tags rather than the exact one -- fine for a length/keyword
# pass, and it bounds the scan.
_TAG_RE = re.compile(
    r"<(?:script|style|noscript)\b[^>]*>"
    r"[^<]*(?:<(?!/(?:script|style|noscript)\b)[^<]*)*"
    r"(?:</(?:script|style|noscript)\s*>)?",
    re.I | re.S,
)
# ``[^<>]`` not ``[^>]`` (bug 122): with no '>' in sight the old class scanned
# to end-of-body from EVERY '<', so a 2 MB run of '<' (or of unclosed "<a")
# wedged classify() for minutes -- bug 47's shape on the other regex. A tag
# cannot contain '<', so stopping at the next one loses nothing and bounds
# every scan by the distance to the next angle bracket.
_ANYTAG_RE = re.compile(r"<[^<>]+>")
_WS_RE = re.compile(r"\s+")
# C0/C1 controls and DEL are not reader-visible text. A body made of them
# (a corrupt payload, a binary answered as text/html) must measure as zero
# text, not as a page: bench/span.py ctl.garbage_body caught 1200 bytes of
# \x07\x0b\x0e\x1f scored as a clean retrieval. Tab/LF/CR stay -- they are
# ordinary formatting and the whitespace collapse handles them.
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]")


_SKIP_OPEN = {
    "script": re.compile(r"</script\b[^>]*>", re.I),
    "style": re.compile(r"</style\b[^>]*>", re.I),
    "noscript": re.compile(r"</noscript\b[^>]*>", re.I),
}


def _visible_text_bounded(html: str, limit: int) -> tuple[str, bool]:
    """Fast O(prefix) visible-text extractor for classify().

    Scans from the start of ``html`` using C-level ``str.find`` and stops as
    soon as ``limit`` visible characters are collected (skipping <script>,
    <style>, <noscript>, and <...> tags linearly with zero backtracking).
    Returns ``(text, truncated)``. On padded challenge pages (250 KB of
    <script> + 80 visible chars) it reaches EOF with ``truncated=False`` and
    returns the complete visible text so all block/widget checks stay exact.
    """
    n_html = len(html)
    pos = 0
    parts: list[str] = []
    got = 0
    while pos < n_html:
        lt = html.find("<", pos)
        if lt < 0:
            seg = html[pos:]
            if seg:
                clean = _WS_RE.sub(" ", _CTRL_RE.sub(" ", seg)).strip()
                if clean:
                    parts.append(clean)
                    got += len(clean) + 1
            break
        if lt > pos:
            seg = html[pos:lt]
            if seg and not seg.isspace():
                clean = _WS_RE.sub(" ", _CTRL_RE.sub(" ", seg)).strip()
                if clean:
                    parts.append(clean)
                    got += len(clean) + 1
                    if got >= limit + 16:
                        joined = " ".join(parts)
                        if len(joined) >= limit:
                            return joined, True
        # Inspect tag at lt
        gt = html.find(">", lt + 1)
        if gt < 0:
            # Unclosed '<' at EOF: treat rest as text (matches _ANYTAG_RE).
            seg = html[lt:]
            clean = _WS_RE.sub(" ", _CTRL_RE.sub(" ", seg)).strip()
            if clean:
                parts.append(clean)
            break
        nxt_lt = html.find("<", lt + 1, gt)
        if nxt_lt >= 0:
            # Bare '<' before next '<' (not a tag, matches _ANYTAG_RE = <[^<>]+>).
            seg = html[lt:nxt_lt]
            clean = _WS_RE.sub(" ", _CTRL_RE.sub(" ", seg)).strip()
            if clean:
                parts.append(clean)
                got += len(clean) + 1
            pos = nxt_lt
            continue
        # Check for <script / <style / <noscript opening tags.
        head = html[lt + 1:min(lt + 12, gt)].lower()
        skip_tag = ""
        for tag in ("script", "style", "noscript"):
            if head.startswith(tag) and (len(head) == len(tag) or not (head[len(tag)].isalnum() or head[len(tag)] == "_")):
                skip_tag = tag
                break
        if skip_tag:
            m = _SKIP_OPEN[skip_tag].search(html, gt + 1)
            pos = m.end() if m is not None else n_html
        else:
            pos = gt + 1
    return " ".join(parts), False


def visible_text(html: str) -> str:
    """Strip markup, scripts and styles; return roughly what a reader sees.

    Not a parser and not trying to be one — this feeds a length threshold and a
    keyword scan, both of which tolerate a sloppy result. Real extraction is
    :mod:`searchio.extract`'s job.
    """
    body = _TAG_RE.sub(" ", html)
    body = _ANYTAG_RE.sub(" ", body)
    body = _CTRL_RE.sub(" ", body)
    return _WS_RE.sub(" ", body).strip()


@dataclass
class Verdict:
    """The classification of one response."""

    ok: bool
    blocked: bool = False
    vendor: str | None = None
    reason: str = ""
    text_len: int = 0

    @property
    def unusable(self) -> bool:
        return not self.ok and not self.blocked


#: Body magics that outrank a claimed text content-type. A text label can be
#: a lie twice over: origins mislabel downloads, and tier-2 sidecar envelopes
#: historically fabricated ``text/html`` for every body (bench/span.py bulk
#: seed 113 caught two PDFs sailing through tier 2 as ok pages with control
#: bytes -- their ASCII operator streams clear ``min_text``). No real page
#: starts with one of these at byte zero.
_BINARY_MAGIC: tuple[tuple[str, str], ...] = (
    ("%PDF-", "application/pdf"),
    ("PK\x03\x04", "application/zip"),
    ("7z\xbc\xaf\x27\x1c", "application/x-7z-compressed"),
    ("\x89PNG\r\n\x1a\n", "image/png"),
    ("\xff\xd8\xff", "image/jpeg"),
    ("GIF87a", "image/gif"),
    ("GIF89a", "image/gif"),
    ("\x1f\x8b", "application/gzip"),
)

#: Content-type words the magic check is allowed to overrule. A type that
#: already names a binary format needs no sniffing; the lying cases are the
#: text-ish ones (and the missing one).
_TEXTISH = ("html", "text", "json", "xml", "csv", "plain", "javascript")


def identify_vendor(headers: dict[str, str], cookies: str = "") -> str | None:
    """Name the anti-bot system in front of a response, if any is visible.

    Presence of a vendor is *not* by itself a block — most of Cloudflare's
    customers serve normal pages through it, and a ``__cf_bm`` cookie rides
    along with a perfectly good 200. This only answers "who is standing here".
    """
    low = {k.lower(): (v or "") for k, v in headers.items()}
    for vendor, keys in _VENDOR_HEADERS:
        if any(k in low for k in keys):
            return vendor
    blob = (cookies + " " + low.get("set-cookie", "")).lower()
    for vendor, names in _VENDOR_COOKIES:
        if any(n in blob for n in names):
            return vendor
    server = low.get("server", "").lower()
    if "cloudflare" in server or "cf-ray" in low:
        return "cloudflare"
    if server.startswith(("akamaighost", "akamainetstorage")):
        # The edge answered by itself (an origin's reply keeps the origin's
        # Server header): ten of the sweep's unsigned 403s were these.
        return "akamai"
    return None


def _akamai_edge_page(body: str) -> bool:
    """Akamai's own refusal page on a small body: the errors.edgesuite.net
    link or the dotted reference. The edge writes them as character entities
    (``Reference&#32;&#35;18&#46;ea3d...``), so the body is unescaped first."""
    if len(body) > 16000:
        return False
    text = _html.unescape(body)
    return "errors.edgesuite.net" in text.lower() or bool(_EDGE_REF.search(text))


#: Words that make a nearly empty 429 a captcha page rather than a throttle.
_THROTTLE_WALL_WORDS: tuple[str, ...] = ("captcha", "human or a bot", "are you a robot",
                                         "not a robot", "verify you are")


def _throttle_is_wall(vendor: str | None, headers: dict[str, str], body: str) -> bool:
    """Whether a 429 is an anti-bot challenge rather than a rate limit.

    Three vendors answer a refused visitor with 429 (live sweep, 2026-12-04):
    PerimeterX's captcha page (wayfair.com), Kasada's script bootstrap
    (chewy.com, hyatt.com, realtor.com) and the Akamai-fronted "Bot or Not?"
    captcha (expedia.com, hotels.com, vrbo.com). A throttle names no vendor
    and asks for nothing; these name one AND carry a challenge widget. Both
    halves are required, so a plain "Too Many Requests" stays an honest
    http_429 -- and so does a vendor's own rate-limit notice (Cloudflare's
    error 1015 is titled "Access denied"; a denial is not a challenge).
    """
    if not vendor:
        return False
    head = body[:65536].lower()
    if vendor == "kasada":
        return "kpsdk" in head or "/ips.js" in head
    # A captcha page is nearly empty: a title and a line (127 characters on
    # the 124 KB hotels.com page).
    text = visible_text(body)[:801].lower()
    if len(text) > 800 or "rate limit" in text or "too many requests" in text:
        return False
    if any(m in head for m in _BLOCK_MARKUP):
        return True
    low = body[:262144].lower()
    return any(w in low for w in _THROTTLE_WALL_WORDS)


def _looks_like_challenge(body: str, headers: dict[str, str]) -> bool:
    """A challenge signature: the vendor SAYING so (Cloudflare's
    ``cf-mitigated: challenge``) or a wall signature in the first 64 KB of
    raw markup."""
    if any(k.lower() == "cf-mitigated" for k in headers):
        return True
    blow = body[:65536].lower()
    return any(m in blow for m in _BLOCK_MARKERS_STRONG + _BLOCK_MARKUP + _BLOCK_TITLES)


def _challenge_dominant(text: str, marker: str) -> bool:
    """True when the challenge *is* the page, not a mention on a real one.

    A support article titled "How to fix a CAPTCHA loop" is not a block, and an
    e-commerce page with a hidden reCAPTCHA widget in its login modal is not a
    block either. A genuine interstitial is nearly empty: a heading, a line of
    explanation, maybe a ray ID.
    """
    return len(text) < 800


def is_captcha_url(url: str) -> bool:
    """True only for a URL whose final path segment is exactly ``captcha``."""
    if not url:
        return False
    try:
        path = urlsplit(url).path.lower().rstrip("/")
    except ValueError:
        return False
    return path.rsplit("/", 1)[-1] == "captcha"


def is_homepage_bounce(url: str, final_url: str) -> bool:
    """A deep link answered by the site root is a soft landing, not its page."""
    if not url or not final_url:
        return False
    try:
        asked_path = urlsplit(url).path.rstrip("/")
        final_path = urlsplit(final_url).path.rstrip("/")
    except ValueError:
        return False
    # A locale root such as /de can canonically redirect to / without being a
    # delisted deep link. Require at least two path segments for a soft landing.
    return bool(asked_path.count("/") >= 2 and not final_path)


def classify(
    status: int,
    headers: dict[str, str],
    body: str,
    *,
    content_type: str = "",
    min_text: int = 120,
) -> Verdict:
    """Classify one HTTP response.

    Order matters: status first (cheapest and most decisive), then vendor
    signals, then body markers, then the shell heuristics — so we never scan a
    megabyte of HTML to conclude what a 403 already said.
    """
    # Header names are case-insensitive; callers hand over whatever their
    # client produced (rider, iteration 59: "Content-Type: image/png" took
    # the html path and a PNG scored as an ok page).
    headers = {str(k).lower(): (v or "") for k, v in headers.items()}
    vendor = identify_vendor(headers, headers.get("set-cookie", ""))
    ctype = (content_type or headers.get("content-type", "")).lower()

    # ── Status ───────────────────────────────────────────────────────────────
    if status == 401 and len(body) < 16000:
        # DataDome answers a refused visitor with 401, not 403 (live:
        # reuters.com, 2026-12-04: `x-datadome: protected`, a 774-byte body
        # loading captcha-delivery.com). Read as "this page needs a login",
        # the fetch ended as no usable content and no other identity was
        # tried. A small 401 that carries a wall signature is a wall; a 401
        # without one is still a login.
        wall = vendor or _identify_vendor_body(body)
        if wall and _looks_like_challenge(body, headers):
            return Verdict(False, blocked=True, vendor=wall, reason="http_401_challenge")
    if status in (401, 402, 407):
        return Verdict(False, reason=f"auth_required_{status}", vendor=vendor)
    if status in (403,):
        # A 403 answers "no" but says nothing about why, and the why decides
        # what to try next. Headers/cookies told us nothing here -- fall back
        # to a vendor that names itself in a small body (zillow's PX wall is
        # literally the 20-byte string "perimeterx_challenge"), so the block
        # is stamped with a vendor the rescue policy can act on.
        if vendor is None:
            vendor = _identify_vendor_body(body)
        if vendor is None and _akamai_edge_page(body):
            # Akamai's "Access Denied ... Reference #18.x" with every header
            # stripped (aa.com, carmax.com, homes.com).
            vendor = "akamai"
        return Verdict(False, blocked=True, vendor=vendor, reason=f"http_{status}")
    if status == 429:
        wall = vendor or _identify_vendor_body(body)
        if _throttle_is_wall(wall, headers, body):
            return Verdict(False, blocked=True, vendor=wall, reason="http_429_challenge")
        # A rate limit is an instruction (Retry-After), not a wall: booting
        # a challenge browser at it both wastes the render and hammers the
        # origin harder -- the bug-10 class in a polite costume. Refuse
        # honestly, no rescue.
        return Verdict(False, reason="http_429", vendor=vendor)
    if status == 503:
        # 503 from a WAF is a challenge; 503 from an origin is an outage --
        # and a CDN-fronted origin that is DOWN answers 503 with the vendor's
        # headers too (rider, iteration 59): only a body carrying a challenge
        # signature is a challenge, the rest is an outage no rescue can fix.
        # A vendor that names itself only in a small body counts as named
        # (amazon.com's robot page: 2.6 KB, no header, no cookie).
        wall = vendor or _identify_vendor_body(body)
        if wall and _looks_like_challenge(body, headers):
            return Verdict(False, blocked=True, vendor=wall, reason="http_503_challenge")
    if headers.get("x-amzn-waf-action", "").strip().lower() in ("challenge", "captcha"):
        # AWS WAF states its action: 202 for the silent challenge, 405 for
        # the captcha. Neither is the page (similarweb.com, 2026-12-04).
        return Verdict(False, blocked=True, vendor="awswaf",
                       reason=f"waf_action:{headers['x-amzn-waf-action'].strip().lower()}")
    if not 200 <= status < 300:
        return Verdict(False, reason=f"http_{status}", vendor=vendor)

    # ── Content type ─────────────────────────────────────────────────────────
    # Body magic outranks a text-ish claim (see _BINARY_MAGIC). Runs before the
    # structured win below: a PDF mislabeled text/plain is still a PDF.
    if not ctype or any(t in ctype for t in _TEXTISH):
        for magic, real in _BINARY_MAGIC:
            if body.startswith(magic):
                return Verdict(False, reason=f"binary:{real}", vendor=vendor)
    # JSON is a first-class win, not a fallback: a site's own API answers with
    # data a browser render could only ever approximate, and it does not care
    # what our fingerprint looks like.
    if any(t in ctype for t in ("json", "xml", "text/plain", "csv")):
        # A structured body is a first-class win -- but an EMPTY one is not a
        # retrieval, it is a truncated/stub response wearing a data label
        # (bug 48). "[]"/"{}" are non-empty and stay ok (valid empty results);
        # a whitespace-only body falls through to an honest refusal. A SHORT
        # text/plain body is checked for wall words first (rider, iteration
        # 59): "Please complete the CAPTCHA" as text/plain was "structured".
        if "text/plain" in ctype and len(body) < 800:
            plain_low = body.lower()
            for m in _BLOCK_MARKERS_STRONG + _BLOCK_MARKERS_WEAK:
                if m in plain_low:
                    return Verdict(False, blocked=True, vendor=vendor, reason=f"marker:{m}", text_len=len(body))
        if any(not ch.isspace() for ch in body[:4096]) or body.strip():
            return Verdict(True, reason="structured", text_len=len(body))
    if ctype and "html" not in ctype and "text" not in ctype:
        return Verdict(False, reason=f"not_html:{ctype.split(';')[0]}", vendor=vendor)

    # Fast path for large clean HTML bodies (>32 KB with no U+FFFD mojibake in
    # the leading 128 KB window): stop scanning once visible text exceeds
    # max(1500, min_text) since every widget/marker/shell/thin check only runs
    # below 1500 visible chars and <title> only inspects body[:8192].
    need = max(1500, min_text)
    if len(body) > 32768 and "\ufffd" not in body[:131072]:
        text, truncated = _visible_text_bounded(body, need)
    else:
        text = visible_text(body)
        truncated = False
    n = len(text)
    low = text.lower() if n < 1500 else ""
    blow = ""

    # Challenge widgets are identified from markup, not visible text, because a
    # turnstile renders almost no words. But the marker alone is not enough: a
    # 124 KB search results page that merely *references* Turnstile in some
    # unrelated script is plainly not a challenge. Require the page to also be
    # substantively empty, which every real interstitial is.
    if n < 1500:
        blow = body.lower()
        mm = _BLOCK_MARKUP_RE.search(blow)
        if mm:
            m = mm.group(0)
            return Verdict(
                False, blocked=True, vendor=vendor or _MARKUP_VENDOR.get(m),
                reason=f"widget:{m}", text_len=n
            )
    if len(body) < 400000 and n < 4000:
        # This is independent of the small-page branch: a compact Amazon
        # "Continue shopping" form has the same decisive markup as one wrapped
        # in a large storefront navigation menu.
        blow = blow or body.lower()
        if "automated access to amazon data" in blow or any(
            rx.search(body) for rx in _AMAZON_WALL_RES
        ):
            return Verdict(
                False, blocked=True, vendor=vendor or "amazon",
                reason="widget:amazon_captcha", text_len=n,
            )
        if _NEXT_CAPTCHA_RE.search(body):
            return Verdict(
                False, blocked=True, vendor=vendor,
                reason="widget:next_captcha", text_len=n,
            )

    # ── Bot walls ────────────────────────────────────────────────────────────
    # The <title> is the vendor's own label and counts at any size; a body
    # marker counts only on a page that is substantively empty (bug 124: a
    # real article QUOTING "checking your browser before accessing", or
    # containing the everyday "just a moment", was refused as blocked and a
    # rescue launched for a page the cheap tier had already served).
    tm = _TITLE_RE.search(body[:8192])
    title_low = re.sub(r"\s+", " ", tm.group(1)).strip().lower() if tm else ""
    mt = _BLOCK_TITLES_RE.search(title_low)
    if mt:
        return Verdict(False, blocked=True, vendor=vendor, reason=f"title:{mt.group(0)}", text_len=n)
    if n < 4000:
        mst = _SMALL_BLOCK_TITLES_RE.search(title_low)
        if mst:
            return Verdict(False, blocked=True, vendor=vendor, reason=f"title:{mst.group(0)}", text_len=n)
    if n < 1500:
        ms = _BLOCK_STRONG_RE.search(low)
        if ms:
            return Verdict(False, blocked=True, vendor=vendor, reason=f"marker:{ms.group(0)}", text_len=n)
        if _EDGE_REF.search(text):
            return Verdict(False, blocked=True, vendor=vendor or "akamai", reason="edge_ref", text_len=n)
    if n < 800:
        for m in _BLOCK_MARKERS_WEAK:
            if m in low and _challenge_dominant(text, m):
                return Verdict(False, blocked=True, vendor=vendor, reason=f"weak:{m}", text_len=n)
        # A soft error served as 200 (rider): "Sorry! Something went wrong" over
        # a nearly empty page is neither a wall nor content.
        for m in _SOFT_ERROR_MARKERS:
            if m in low or m in title_low:
                return Verdict(False, reason=f"soft_error:{m}", vendor=vendor, text_len=n)

    # A missing item may arrive as a 200 storefront shell, including after a
    # browser clears the vendor's challenge. An explicit machine-readable error
    # state remains decisive after ads/recommendations hydrate around it. The
    # visible-text path is conservative and only examines an untruncated page.
    if len(body) <= 524288:
        _has_err_code = ("ERROR_CODE_" in body or "error_code_" in body)
    else:
        # Check head (256 KB) and tail (256 KB, where __NEXT_DATA__ lives) to
        # avoid scanning megabytes of inline assets on healthy pages.
        _head, _tail = body[:262144], body[-262144:]
        _has_err_code = (
            "ERROR_CODE_" in _head or "error_code_" in _head
            or "ERROR_CODE_" in _tail or "error_code_" in _tail
        )
    if _has_err_code and _SOFT_404_STATE_RE.search(body):
        return Verdict(False, reason="http_404", vendor=vendor, text_len=n)
    if n < 12000 and not truncated:
        tlow = low if low else text.lower()
        if _SOFT_404_TEXT_RE.search(tlow):
            return Verdict(False, reason="http_404", vendor=vendor, text_len=n)

    # ── Mojibake ─────────────────────────────────────────────────────────────
    # A body heavy with U+FFFD replacement chars was decoded against the wrong
    # charset (the classic shape: a Shift_JIS page lossy-UTF-8'd). That is not
    # content, it is a decode failure -- handing it to the agent as an ok page
    # is the same silent-wrong-answer class as the empty shell. After the
    # bot-wall checks on purpose: wall markers are ASCII and survive a wrong
    # decode, and "blocked" drives the more useful behavior (rescue/climb).
    # text_len=0 so the ladder's thin-page fallback cannot resurrect the stew
    # as accepted_thin. Thresholds mirror the bench/span.py bulk mojibake
    # detector: real pages carry zero replacement chars (probed across tiers),
    # so a couple of strays in real prose is a page problem, heavy density is
    # a decode problem. Bug 23, iteration-15 probe: every non-browser tier
    # scored a meta-only-charset page's 156-FFFD body as a clean ok.
    n_fffd = text.count("\ufffd")
    if n and n_fffd >= 3 and n_fffd / n > 0.002:
        return Verdict(False, reason=f"mojibake:{n_fffd}/{n}", vendor=vendor, text_len=0)

    # ── Shells ───────────────────────────────────────────────────────────────
    # A JS notice is a shell only on an EMPTY page (bug 123): every comment
    # widget's footer says "please enable JavaScript", and a rich page that
    # carried one was discarded as a shell and a browser booted for nothing.
    if n < 1500:
        for m in _JS_MARKERS:
            if m in low:
                return Verdict(False, reason="js_required", text_len=n)
    if n <= 200:
        if any(mount in blow for mount in _MOUNTS):
            return Verdict(False, reason="empty_mount", text_len=n)
    if n < min_text:
        return Verdict(False, reason=f"too_thin:{n}", text_len=n)

    return Verdict(True, reason="ok", text_len=n)
