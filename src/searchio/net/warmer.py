"""Organic profile warming: one browsing session, driven through the sidecar.

A factory-fresh browser profile is itself a fingerprint: no cookies, no
consent state, no localStorage, no history, an empty cache. Anti-bot vendors
score that environment before they score a single request, so a profile that
has never been anywhere gets walled where a used one sails through. The warm
pool (``net/warmpool.py``) keeps a set of profiles that each look like a
browser a person has used; this module is the routine that takes ONE running
sidecar, already bound to one profile, through a browsing session and
reports what happened.

The rules that shape everything below:

* **Every cookie is earned by a real page load in the real profile.** Nothing
  is injected into the jar and nothing is copied between profiles: cooked
  timestamps with no matching history rows are detectable, and a shared
  visitor id across "different" browsers is worse than no id at all. Each
  profile therefore draws its OWN seeded subset and order of the curriculum,
  so no two profiles share a history.
* **Warmed cookies stay in the browser.** ``clearance.py``'s retention policy
  is unchanged: ad and analytics names are never replayed by the cheap tiers.
  A curl request wearing a tracker cookie is more distinctive, not less.
* **Guest level only.** The warm never types into a field, never submits a
  form (a search is a navigation to the results URL, which is what an omnibox
  search is), and never clicks a link that smells of login, signup, cart,
  checkout, subscribe, download or delete. Session escalation in the
  sidecar's ``goto`` is opt-in through ``escalation_sessions``; it is passed
  explicitly empty, so no captured login jar and no "Sign in with Google"
  door can ride a warm.
* **A bot wall is a skipped site, never a solve attempt.** Solving walls
  trains nothing and burns the exit address. The host goes to ``walled`` and
  the tab closes.
* **Never log values.** Hosts, cookie NAMES, domains and counts only -- in
  log lines, in the report, in errors.
* **Timing is sampled, never fixed.** A metronome is a fingerprint. Ranges are
  drawn from a seeded RNG, and every wait goes through the injected ``sleep``.
* **One bad site never ends the warm.** ``run_warm`` reports; it does not
  raise (cancellation aside, which closes this run's tabs on the way out).

Sidecar behaviour this code leans on (``browser_sidecar.py``, read-only here):

* ``goto`` paces itself: two navigations to one host wait out an 8-12 s
  cooldown inside the verb, and a search-looking URL first arrives through
  the site's homepage. One ``goto`` can therefore run far longer than its
  ``timeout_ms``, so the RPC bound is generous and plans never put one host
  twice in a row.
* Calls that share a ``tab_id`` serialize; distinct tabs run in parallel.
* A tab nobody touched for 60 s is reaped when the next tab opens, so a long
  dwell is taken in slices with a small scroll between them.
* An exception that reads like a dead page ("execution context was
  destroyed") makes the sidecar relaunch the whole browser. In-page scripts
  here are short and synchronous and a consent click is deferred until its
  ``eval`` has returned, so no script is in flight when a page navigates. A
  tab that comes back blank after such a relaunch is treated as gone.

Differences from ``docs/WARMER.md``, on purpose: the session is driven through
the sidecar instead of a second patchright launch (so the profile the ladder
uses is the profile that was warmed, and the sidecar's own human input paths
do the navigating and clicking); several tabs are open at once, as the quick
recipe asks ("a bunch of tabs, then closes"), with the full curriculum held
to three; and the warmth bookkeeping belongs to the pool, not to this module.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import secrets
import string
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import quote_plus, urlsplit

from .clearance import RETAINED_COOKIES
from .sessions import PUBLIC_SUFFIXES

_logger = logging.getLogger(__name__)

#: Bumped when the curriculum or the behaviour model changes in a way that
#: makes an older warm not comparable to a new one.
CURRICULUM_VERSION = 2

#: Indirection so tests can drive the budget clock without touching the
#: event loop's own ``time.monotonic``.
_monotonic = time.monotonic


# -- public shapes -----------------------------------------------------------


@dataclass(frozen=True)
class WarmSite:
    url: str  # homepage or landing URL
    kind: str  # "search" | "news" | "social" | "video" | "commerce" | "reference"


@dataclass
class WarmStep:
    url: str
    kind: str
    dwell_s: float  # sampled
    scrolls: int  # sampled
    click_internal: bool
    query: str = ""  # for kind == "search": the query whose results page is opened


@dataclass
class WarmPlan:
    seed: int
    mode: str  # "quick" | "full"
    tabs: int  # max tabs open at once
    steps: list[WarmStep]


@dataclass
class WarmReport:
    """What one warm did. Hosts, names and counts only: no cookie value is
    ever stored here, so the report is safe to log and to persist."""

    ok: bool  # at least ``min_ok`` sites loaded without a wall, on the real profile
    mode: str
    seed: int
    curriculum: int
    started: float  # time.time()
    elapsed_s: float
    visited: list[str]  # hosts that loaded
    walled: list[str]  # hosts that drew a bot wall (skipped)
    failed: list[str]  # hosts whose navigation errored
    consent_clicked: int
    internal_clicks: int
    searches: int
    cookies: int  # jar size after the warm
    cookie_domains: int
    census: dict[str, int]  # {"vendor": n, "ad": n, "analytics": n, "first_party": n}
    profile_locked: bool  # health reported profile_locked_fallback
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# -- curriculum (data) -------------------------------------------------------

#: The sites a new browser plausibly visits in its first days. Landing URLs
#: are the form a person ends up on, so no step starts with a redirect hop.
#: Wikipedia lands on the English main page: the bare portal links only to
#: other origins, which leaves nothing same-origin to follow.
#:
#: The list is wide on purpose. Every session of a pool leaves from the same
#: address unless it has a proxy of its own, and a quick warm draws six to
#: eight sites: with a short list ten sessions land on the same few sites in
#: one evening, and those sites start refusing the address.
CURRICULUM: tuple[WarmSite, ...] = (
    WarmSite("https://www.bing.com/", "search"),
    WarmSite("https://duckduckgo.com/", "search"),
    WarmSite("https://www.google.com/", "search"),
    WarmSite("https://search.brave.com/", "search"),
    WarmSite("https://www.ecosia.org/", "search"),
    WarmSite("https://www.cnn.com/", "news"),
    WarmSite("https://www.foxnews.com/", "news"),
    WarmSite("https://www.msn.com/", "news"),
    WarmSite("https://www.bbc.com/", "news"),
    WarmSite("https://www.nytimes.com/", "news"),
    WarmSite("https://www.theguardian.com/", "news"),
    WarmSite("https://www.usatoday.com/", "news"),
    WarmSite("https://apnews.com/", "news"),
    WarmSite("https://www.npr.org/", "news"),
    WarmSite("https://www.forbes.com/", "news"),
    WarmSite("https://www.nbcnews.com/", "news"),
    WarmSite("https://www.cbsnews.com/", "news"),
    WarmSite("https://abcnews.go.com/", "news"),
    WarmSite("https://www.washingtonpost.com/", "news"),
    WarmSite("https://time.com/", "news"),
    WarmSite("https://www.latimes.com/", "news"),
    WarmSite("https://www.theverge.com/", "news"),
    WarmSite("https://www.reddit.com/", "social"),
    WarmSite("https://www.facebook.com/", "social"),
    WarmSite("https://x.com/", "social"),
    WarmSite("https://www.instagram.com/", "social"),
    WarmSite("https://www.pinterest.com/", "social"),
    WarmSite("https://www.linkedin.com/", "social"),
    WarmSite("https://www.tumblr.com/", "social"),
    WarmSite("https://medium.com/", "social"),
    WarmSite("https://www.youtube.com/", "video"),
    WarmSite("https://www.twitch.tv/", "video"),
    WarmSite("https://www.tiktok.com/", "video"),
    WarmSite("https://vimeo.com/", "video"),
    WarmSite("https://www.dailymotion.com/", "video"),
    WarmSite("https://www.amazon.com/", "commerce"),
    WarmSite("https://www.ebay.com/", "commerce"),
    WarmSite("https://www.walmart.com/", "commerce"),
    WarmSite("https://www.target.com/", "commerce"),
    WarmSite("https://www.etsy.com/", "commerce"),
    WarmSite("https://www.bestbuy.com/", "commerce"),
    WarmSite("https://www.homedepot.com/", "commerce"),
    WarmSite("https://www.costco.com/", "commerce"),
    WarmSite("https://www.ikea.com/", "commerce"),
    WarmSite("https://www.newegg.com/", "commerce"),
    WarmSite("https://en.wikipedia.org/wiki/Main_Page", "reference"),
    WarmSite("https://weather.com/", "reference"),
    WarmSite("https://www.imdb.com/", "reference"),
    WarmSite("https://www.espn.com/", "reference"),
    WarmSite("https://github.com/", "reference"),
    WarmSite("https://stackoverflow.com/", "reference"),
    WarmSite("https://www.yahoo.com/", "reference"),
    WarmSite("https://www.microsoft.com/", "reference"),
    WarmSite("https://www.apple.com/", "reference"),
    WarmSite("https://www.webmd.com/", "reference"),
    WarmSite("https://www.healthline.com/", "reference"),
    WarmSite("https://www.allrecipes.com/", "reference"),
    WarmSite("https://www.britannica.com/", "reference"),
    WarmSite("https://www.wikihow.com/", "reference"),
    WarmSite("https://www.nasa.gov/", "reference"),
    WarmSite("https://www.mozilla.org/", "reference"),
    WarmSite("https://archive.org/", "reference"),
    WarmSite("https://www.craigslist.org/", "reference"),
)

#: Results URL per search engine, keyed by the engine's report host. A search
#: step opens this directly: typing a query into the address bar IS a
#: navigation to the results URL, so no form is filled and none is submitted.
_SEARCH_URLS: dict[str, str] = {
    "bing.com": "https://www.bing.com/search?q={q}",
    "duckduckgo.com": "https://duckduckgo.com/?q={q}",
    "google.com": "https://www.google.com/search?q={q}",
    "search.brave.com": "https://search.brave.com/search?q={q}",
    "ecosia.org": "https://www.ecosia.org/search?q={q}",
}

#: Everyday queries: weather, food, scores, how-to, comparisons, local things.
#: Nothing dated and nothing that reads like a product lookup at volume.
QUERIES: tuple[str, ...] = (
    "weather this weekend",
    "10 day weather forecast",
    "what time is sunset today",
    "easy chicken dinner recipes",
    "banana bread recipe",
    "slow cooker chili recipe",
    "healthy lunch ideas for work",
    "how long to boil eggs",
    "cups to grams conversion",
    "how many ounces in a pound",
    "nfl scores today",
    "nba standings",
    "premier league table",
    "mlb schedule this week",
    "how to tie a tie",
    "how to change a flat tire",
    "how to remove a stripped screw",
    "how to unclog a kitchen sink",
    "how to get red wine out of carpet",
    "how to convert pdf to word",
    "how to start a vegetable garden",
    "houseplants that need low light",
    "beginner yoga stretches",
    "best wireless earbuds",
    "iphone vs pixel camera comparison",
    "air fryer vs convection oven",
    "best budget laptops for students",
    "robot vacuum reviews",
    "is a standing desk worth it",
    "electric kettle vs stovetop",
    "coffee shops near me",
    "pizza delivery near me",
    "hardware store hours",
    "farmers market this weekend",
    "movie showtimes near me",
    "hiking trails near me",
    "things to do in chicago",
    "cheap flights to denver",
    "new movies streaming this week",
    "usd to eur exchange rate",
    "when is daylight saving time",
    "public library hours",
)


@dataclass(frozen=True)
class _Pace:
    sites: tuple[int, int]
    dwell_s: tuple[float, float]
    scrolls: tuple[int, int]
    click_p: float  # roughly one in-page click per two or three pages


_PACE: dict[str, _Pace] = {
    "quick": _Pace(sites=(6, 8), dwell_s=(4.0, 12.0), scrolls=(1, 3), click_p=0.4),
    "full": _Pace(sites=(18, 22), dwell_s=(8.0, 35.0), scrolls=(2, 4), click_p=0.45),
}

#: The full curriculum's order -- search, news, social/video, commerce,
#: reference -- with (min, max) sites per stage. The minimums sum to 16 and
#: the maximums to 24, which brackets every total the full pace can draw once
#: the one or two revisits are taken off.
_FULL_STAGES: tuple[tuple[tuple[str, ...], int, int], ...] = (
    (("search",), 2, 3),
    (("news",), 4, 6),
    (("social", "video"), 4, 6),
    (("commerce",), 3, 4),
    (("reference",), 3, 5),
)

#: Stages a full warm comes back to at the end. Return visits are what give a
#: jar its mix of fresh session ids beside month-old visitor ids.
_REVISIT_KINDS = ("news", "social", "video", "commerce")

#: Ceiling on tabs open at once. The sidecar force-evicts least-recently-used
#: tabs at twice its own tab ceiling, whose floor is 4; six warm tabs plus the
#: default tab stays under that on any machine.
_MAX_TABS = 6
_FULL_MAX_TABS = 3

# -- timing ranges (seconds unless named otherwise) --------------------------

_STAGGER_S = (0.4, 2.4)  # between two tab opens
_SETTLE_S = (0.9, 2.4)  # page loaded -> first look at it
_CONSENT_PAUSE_S = (1.4, 3.2)  # banner accepted -> next action (some CMPs reload)
_SCROLL_GAP_S = (0.7, 2.6)
_AIM_S = (0.3, 1.1)  # link chosen -> hand moves
_LAND_S = (1.2, 2.8)  # click navigated -> first look at the new page
_DWELL_SLICE_S = (9.0, 20.0)  # well under the sidecar's 60 s idle-tab reaper
_CONSENT_DELAY_MS = (40, 160)

_NAV_TIMEOUT_MS = 25_000
#: One ``goto`` is more than one navigation: the per-host cooldown, the
#: homepage arrival for search-looking URLs, the wait on a transient
#: interstitial and the hydration read all happen inside the verb.
_GOTO_RPC_S = 90.0
_CLICK_TIMEOUT_MS = 8_000
_CLICK_RPC_S = 30.0
#: Generous on purpose: the sidecar bounds verbs in flight by available
#: memory, so a short script can queue behind other tabs' navigations.
_EVAL_RPC_S = 45.0
_TAB_RPC_S = 30.0
_CTRL_RPC_S = 30.0
_BOOT_RPC_S = 90.0  # first launch of the persistent context
_RPC_GRACE_S = 2.0  # local bound past the client's own timeout

#: Statuses that mean "the site refused this identity" (the sidecar's own
#: list). A refusal page is a wall whether or not a challenge marker showed.
_REFUSED_STATUSES = frozenset({401, 403, 429})

#: How a launch error says "another process holds this profile": the
#: sidecar's strict-lock refusal first, then Chromium's own wordings.
_LOCK_HINT = re.compile(
    r"is locked|LOCK_STRICT|singletonlock|processsingleton|already in use|"
    r"appears to be in use",
    re.I,
)


# -- in-page scripts ---------------------------------------------------------

#: Known consent-banner accept controls, most specific first.
_CONSENT_SELECTORS: tuple[str, ...] = (
    "#onetrust-accept-btn-handler",  # OneTrust
    "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAllChoice",  # Cookiebot
    "#CybotCookiebotDialogBodyButtonAccept",
    "#didomi-notice-agree-button",  # Didomi
    '.qc-cmp2-summary-buttons button[mode="primary"]',  # Quantcast / TCF
    "#truste-consent-button",  # TrustArc
    "button#L2AGLb",  # Google results page
    'form[action*="consent"] button',  # Google consent interstitial
    ".fc-cta-consent",  # Google Funding Choices
    "#sp-cc-accept",  # Amazon
    'button[data-cookiebanner="accept_button"]',  # Facebook
    ".osano-cm-accept-all",  # Osano
)

#: Exact button labels (lowercased, whitespace-collapsed) the fallback may
#: click. A label that does not name cookies itself must also sit inside
#: something that does, so a "Got it" on a feature tooltip is not a consent.
_CONSENT_PHRASES: tuple[str, ...] = (
    "accept all",
    "accept all cookies",
    "accept cookies",
    "accept",
    "i accept",
    "i agree",
    "agree",
    "allow all",
    "allow all cookies",
    "allow cookies",
    "got it",
)

#: What a link must not look like. Tested against the link's path and query,
#: its visible label, and its host when that differs from the page's. Broad on
#: purpose: a missed article costs nothing, a followed "checkout" does. Kept
#: to syntax JavaScript and Python share, so the same source runs in the page
#: and compiles here.
_DENY_SOURCE = (
    r"log[-_ ]?(?:in|out|on|off)|sign[-_ ]?(?:in|up|out|on|off)|regist|account|"
    r"cart|basket|checkout|subscri|download|delete|remove|pay|donat|billing|"
    r"purchase|buy|order|auth|(?:^|[^a-z])sso(?![a-z])|password|join|install|"
    r"upgrade|premium|membership|wallet|"
    r"\.(?:pdf|zip|exe|dmg|msi|apk|pkg|gz|rar|7z|iso)(?![a-z0-9])"
)
_DENY_RE = re.compile(_DENY_SOURCE, re.I)

#: Ad and tracker click-through URLs: never followed, on a results page or
#: anywhere else. An ad click bills someone and pollutes the profile.
_AD_URL_SOURCE = (
    r"doubleclick\.net|googleadservices|googlesyndication|/aclk|[?&]adurl=|"
    r"/pagead/|amazon-adsystem|adsrvr\.org|taboola|outbrain|criteo|/y\.js|"
    r"adclick|clickserve|sponsor|utm_medium=(?:cpc|ppc|paid)"
)
_AD_URL_RE = re.compile(_AD_URL_SOURCE, re.I)

_AD_CONTAINERS = (
    ".b_ad, .b_adTop, .b_adBottom, #tads, #tadsb, #bottomads, [data-text-ad], "
    '[data-testid="ad"], [data-layout="ad"], .result--ad, [data-ad], ins.adsbygoogle, '
    '[id^="google_ads"], [aria-label="Ads"], [aria-label="Sponsored"], '
    '[class*="sponsor" i], [id*="sponsor" i], [class*="advert" i], '
    '[class*="taboola" i], [id*="taboola" i], [class*="outbrain" i]'
)

#: Where organic results live, per engine, then the generic landmarks.
_RESULT_AREAS: tuple[str, ...] = (
    "#b_results",  # Bing
    "#rso",  # Google
    "#search",
    ".react-results--main",  # DuckDuckGo
    "#results",  # Brave
    '[data-testid="mainline"]',
    "#links",
    "main",
    '[role="main"]',
)

#: Same-origin paths that are an engine's click-through wrapper around an
#: organic result (Bing ``/ck/a``, Google ``/url``).
_RESULT_REDIRECT_SOURCE = r"^/(?:ck/a|url)/?$"

#: The window is parked off-screen, so a video that starts with sound would be
#: noise with no visible source. Media is muted the way a person mutes a tab.
_QUIET_SNIPPET = r"""
  try {
    for (const m of document.querySelectorAll('video, audio')) { m.muted = true; }
    document.addEventListener('play', (e) => { try { e.target.muted = true; } catch (x) {} }, true);
  } catch (x) {}
"""

_QUIET_JS = "(() => {" + _QUIET_SNIPPET + "  return true;\n})()"

# The click is deferred with a timer so this script has returned before the
# page can navigate (see the module docstring on dead-page relaunches).
_CONSENT_JS = (
    "(() => {"
    + _QUIET_SNIPPET
    + r"""
  const sels = __SELECTORS__;
  const phrases = __PHRASES__;
  const no = /reject|decline|deny|refuse|manage|settings|options|preferences|customi|necessary|essential|learn more|more info/i;
  const yes = /accept|agree|allow|consent|got it|^ok$|^okay$|^yes/i;
  const ctx = /cookie|consent|gdpr|privacy|cmp/i;
  const txt = (el) => ((el.innerText || el.value || el.getAttribute('aria-label') || '') + '')
    .replace(/\s+/g, ' ').trim().toLowerCase();
  const vis = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) return false;
    const cs = window.getComputedStyle(el);
    return cs.visibility !== 'hidden' && cs.display !== 'none' && Number(cs.opacity) !== 0;
  };
  const typed = (el) => {
    const f = el.closest('form');
    return !!(f && f.querySelector(
      'input[type="password"], input[type="email"], input[type="text"], input[type="tel"]'));
  };
  const fire = (el) => {
    window.setTimeout(() => { try { el.click(); } catch (x) {} }, __DELAY__);
    return true;
  };
  for (const sel of sels) {
    let found = [];
    try { found = Array.from(document.querySelectorAll(sel)).filter(vis); } catch (x) { found = []; }
    found = found.filter((el) => !el.disabled && !typed(el) && !no.test(txt(el)));
    if (!found.length) continue;
    if (found.length === 1) return fire(found[0]);
    const pick = found.find((el) => yes.test(txt(el)));
    if (pick) return fire(pick);
  }
  const btns = document.querySelectorAll('button, [role="button"]');
  const cap = Math.min(btns.length, 600);
  for (let i = 0; i < cap; i++) {
    const el = btns[i];
    const t = txt(el);
    if (!t || t.length > 40 || phrases.indexOf(t) < 0) continue;
    if (el.disabled || !vis(el) || typed(el)) continue;
    let ok = t.indexOf('cookie') >= 0;
    let p = el.parentElement;
    for (let d = 0; !ok && p && p !== document.body && d < 8; d++, p = p.parentElement) {
      const tag = (p.id || '') + ' ' + (typeof p.className === 'string' ? p.className : '');
      const body = p.innerText || '';
      if (ctx.test(tag) || (body.length < 1500 && ctx.test(body))) ok = true;
    }
    if (ok) return fire(el);
  }
  return false;
})()"""
)

_SCROLL_JS = r"""(() => {
  const h = window.innerHeight || 800;
  window.scrollBy({top: Math.round(h * __FRACTION__), left: 0, behavior: 'smooth'});
  return Math.round(window.scrollY || 0);
})()"""

# Chooses ONE link a person could click right now and tags it, so the click
# itself goes through the sidecar's ``click`` verb (a real mouse path) and not
# through a scripted ``el.click()``. Links in view and not covered by an
# overlay win; the rest of the rendered links are the fallback.
_MARK_JS = r"""(() => {
  const deny = new RegExp(__DENY__, 'i');
  const adUrl = new RegExp(__AD_URL__, 'i');
  const hop = new RegExp(__REDIRECT__);
  const results = __RESULTS__;
  const base = document.querySelector('base[target]');
  const baseTarget = base ? (base.getAttribute('target') || '') : '';
  const vh = window.innerHeight || 800;
  const vw = window.innerWidth || 1280;
  const collect = (scope) => {
    const seen = [];
    const rest = [];
    const anchors = scope.querySelectorAll('a[href]');
    const cap = Math.min(anchors.length, 1500);
    for (let i = 0; i < cap; i++) {
      const a = anchors[i];
      const raw = (a.getAttribute('href') || '').trim();
      if (!raw || raw.charAt(0) === '#') continue;
      const target = (a.getAttribute('target') || baseTarget).toLowerCase();
      if (target && target !== '_self' && target !== '_top' && target !== '_parent') continue;
      if (a.hasAttribute('download')) continue;
      let u;
      try { u = new URL(raw, document.baseURI); } catch (x) { continue; }
      if (u.protocol !== 'http:' && u.protocol !== 'https:') continue;
      const same = u.origin === location.origin;
      if (same && u.pathname === location.pathname && (results || u.search === location.search)) continue;
      if (results ? (same && !hop.test(u.pathname)) : !same) continue;
      const where = (u.hostname === location.hostname ? '' : u.hostname) + u.pathname + u.search;
      const label = ((a.innerText || a.textContent || '') + ' ' + (a.getAttribute('aria-label') || '')
        + ' ' + (a.getAttribute('title') || '')).slice(0, 300);
      if (deny.test(where) || deny.test(label) || adUrl.test(u.href)) continue;
      let inAd = false;
      try { inAd = !!a.closest(__AD_CONTAINERS__); } catch (x) { inAd = false; }
      if (inAd) continue;
      const r = a.getBoundingClientRect();
      if (r.width < 6 || r.height < 6) continue;
      const cs = window.getComputedStyle(a);
      if (cs.visibility === 'hidden' || cs.display === 'none' || cs.pointerEvents === 'none'
          || Number(cs.opacity) === 0) continue;
      const cx = r.left + r.width / 2;
      const cy = r.top + r.height / 2;
      if (cx > 0 && cx < vw && cy > 0 && cy < vh) {
        const top = document.elementFromPoint(cx, cy);
        if (top && (top === a || a.contains(top))) seen.push(a);
        continue;
      }
      rest.push(a);
    }
    return seen.length ? seen : rest;
  };
  let pool = [];
  if (results) {
    // The first results area that yields a candidate wins: an engine can
    // carry a landmark of the right name that holds no result at all.
    for (const sel of __AREAS__) {
      let area = null;
      try { area = document.querySelector(sel); } catch (x) { area = null; }
      if (!area) continue;
      pool = collect(area);
      if (pool.length) break;
    }
  } else {
    pool = collect(document);
  }
  if (!pool.length) return false;
  const pick = pool[Math.min(pool.length - 1, Math.floor(__PICK__ * pool.length))];
  pick.setAttribute(__ATTR__, __VALUE__);
  return true;
})()"""


def _render(template: str, **values: Any) -> str:
    """Fill ``__NAME__`` slots with JSON literals (valid JavaScript, ASCII)."""
    out = template
    for name, value in values.items():
        out = out.replace(f"__{name}__", json.dumps(value))
    return out


def _consent_js(delay_ms: int) -> str:
    return _render(
        _CONSENT_JS,
        SELECTORS=list(_CONSENT_SELECTORS),
        PHRASES=list(_CONSENT_PHRASES),
        DELAY=int(delay_ms),
    )


def _scroll_js(fraction: float) -> str:
    return _render(_SCROLL_JS, FRACTION=round(float(fraction), 3))


def _mark_js(attr: str, value: str, pick: float, *, results: bool) -> str:
    return _render(
        _MARK_JS,
        DENY=_DENY_SOURCE,
        AD_URL=_AD_URL_SOURCE,
        REDIRECT=_RESULT_REDIRECT_SOURCE,
        RESULTS=bool(results),
        AREAS=list(_RESULT_AREAS),
        AD_CONTAINERS=_AD_CONTAINERS,
        PICK=round(min(max(float(pick), 0.0), 0.999), 4),
        ATTR=attr,
        VALUE=value,
    )


# -- cookie census -----------------------------------------------------------

#: Anti-bot and CDN names. The clearance store's retained set is the core;
#: the rest are the same vendors' companions and the load-balancer names that
#: travel with them. Vendors suffix several of these with a site id, so every
#: entry of the prefix table also matches as a prefix.
_VENDOR_NAMES: frozenset[str] = RETAINED_COOKIES | frozenset({
    "pxcts", "_cfuvid", "reese84", "_GRECAPTCHA", "sbsd", "sbsd_o", "AKA_A2",
})
_VENDOR_PREFIXES: tuple[str, ...] = (
    "incap_ses", "visid_incap", "nlbi_", "___utmv",  # Imperva / Incapsula
    "_px",  # PerimeterX / HUMAN
    "bm_", "ak_bmsc", "akavpau_", "akaalb_", "akacd_",  # Akamai
    "cf_", "__cf",  # Cloudflare
    "datadome",  # DataDome
    "KP_UIDz",  # Kasada
    "__ddg",  # DDoS-Guard
    "TS0", "BIGipServer",  # F5
    "sucuri_cloudproxy", "aws-waf-token", "AWSALB", "QueueITAccepted",
)

_AD_NAMES: frozenset[str] = frozenset({
    "IDE", "DSID", "test_cookie", "NID", "__gads", "__gpi", "__eoi",  # Google ads
    "TDID", "TDCPM",  # The Trade Desk
    "uuid2", "anj", "XANDR_PANID",  # Xandr
    "MUID", "MUIDB", "ANONCHK", "SRM_B",  # Microsoft
    "fr", "_fbp", "_fbc",  # Meta
    "demdex", "dextp", "dpm", "everest_g_v2",  # Adobe audience
    "khaos", "audit", "PugT", "KADUSERCOOKIE", "tuuid", "tuuid_lu", "bku",
    "rlas3", "pxrc", "obuid", "t_gid", "t_pt_gid", "ad-id", "ad-privacy",
    "A3", "IDSYNC", "tluid", "CMID", "CMPS", "CMPRO",
    "_ttp", "_tt_enable_cookie", "_scid", "_rdt_uuid", "_pin_unauth",
    "_pinterest_ct_ua", "_derived_epik", "personalization_id", "muc_ads",
    "UserMatchHistory", "li_sugr",
})
_AD_PREFIXES: tuple[str, ...] = ("cto_", "KRTBCOOKIE_", "sa-user-id", "_uetmsclkid")

_ANALYTICS_NAMES: frozenset[str] = frozenset({
    "_gid", "s_fid", "s_vi", "s_cc", "s_sq", "s_ecid", "s_nr", "mbox", "RT",
    "_uetsid", "_uetvid", "_clck", "_clsk", "CLID", "__qca", "_mkto_trk",
    "__hstc", "__hssc", "__hssrc", "hubspotutk", "nmstat",
    "optimizelyEndUserId", "AnalyticsSyncHistory", "_dd_s",
})
_ANALYTICS_PREFIXES: tuple[str, ...] = (
    "_ga", "_gcl_", "_dc_gtm_", "__utm", "AMCV_", "AMCVS_",
    "_chartbeat", "_cb", "_hj", "amplitude_id", "amp_", "AMP_", "mp_", "ajs_",
    "_parsely", "_sp_id", "_sp_ses", "_pk_id", "_pk_ses", "_vwo", "_vis_opt",
    "_ym_",
)

#: A third-party id nobody recognises by name is still classed by where it
#: lives: these hosts only ever set ad or measurement cookies.
_AD_DOMAINS: frozenset[str] = frozenset({
    "doubleclick.net", "adsrvr.org", "criteo.com", "adnxs.com", "demdex.net",
    "rubiconproject.com", "pubmatic.com", "taboola.com", "outbrain.com",
    "casalemedia.com", "openx.net", "bidswitch.net", "amazon-adsystem.com",
    "adform.net", "3lift.com", "smartadserver.com", "media.net",
    "bluekai.com", "krxd.net", "rlcdn.com", "agkn.com", "tapad.com",
    "everesttech.net", "mathtag.com", "crwdcntrl.net", "id5-sync.com",
    "liadm.com", "lijit.com", "teads.tv", "sharethrough.com", "yieldmo.com",
    "quantserve.com", "adsymptotic.com", "stackadapt.com",
})
_ANALYTICS_DOMAINS: frozenset[str] = frozenset({
    "scorecardresearch.com", "chartbeat.net", "chartbeat.com",
    "google-analytics.com", "hotjar.com", "clarity.ms", "omtrdc.net",
    "2o7.net", "parsely.com", "segment.io", "mixpanel.com", "amplitude.com",
    "nr-data.net", "newrelic.com",
})

_CENSUS_CLASSES = ("vendor", "ad", "analytics", "first_party")


def _norm_domain(domain: Any) -> str:
    """Cookie domains compare dot- and www.-stripped (the sessions.py rule)."""
    return str(domain or "").lstrip(".").removeprefix("www.").lower()


def _under(domain: str, table: frozenset[str]) -> bool:
    return any(domain == d or domain.endswith("." + d) for d in table)


def _cookie_class(name: str, domain: str) -> str:
    if name in _VENDOR_NAMES or name.startswith(_VENDOR_PREFIXES):
        return "vendor"
    if name in _AD_NAMES or name.startswith(_AD_PREFIXES):
        return "ad"
    if name in _ANALYTICS_NAMES or name.startswith(_ANALYTICS_PREFIXES):
        return "analytics"
    if domain and _under(domain, _AD_DOMAINS):
        return "ad"
    if domain and _under(domain, _ANALYTICS_DOMAINS):
        return "analytics"
    return "first_party"


def census(cookies: list[dict]) -> dict[str, int]:
    """Count a jar by class: anti-bot/CDN ``vendor``, ``ad``, ``analytics``,
    and everything else ``first_party``. Reads names and domains only; a
    record that is not a dict is not a cookie and is not counted."""
    out = dict.fromkeys(_CENSUS_CLASSES, 0)
    for c in cookies or []:
        if not isinstance(c, dict):
            continue
        out[_cookie_class(str(c.get("name") or ""), _norm_domain(c.get("domain")))] += 1
    return out


# -- planning ----------------------------------------------------------------


def _host(url: str) -> str:
    """The name a site goes by in the report and the log: lowercase host,
    ``www.`` dropped."""
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        host = ""
    return host.lower().removeprefix("www.") or str(url).strip().lower()[:80]


def _site_url(entry: Any) -> str:
    """One caller-supplied site as a navigable URL, or ``""`` for garbage.

    A full http(s) URL is kept as given. A bare host the curriculum knows
    takes the curriculum's landing URL; any other bare registrable domain
    gets ``www.`` (the form a person lands on), and a host that already
    names a subdomain is left alone.
    """
    raw = str(entry or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        return ""
    if "://" in raw:
        try:
            parts = urlsplit(raw)
        except ValueError:
            return ""
        return raw if parts.scheme in ("http", "https") and parts.hostname else ""
    host, _, rest = raw.lstrip("/").partition("/")
    host = host.lower()
    if "." not in host.strip("."):
        return ""
    if not rest:
        key = host.removeprefix("www.")
        for site in CURRICULUM:
            known = _host(site.url)
            if known == key or known.endswith("." + key):
                return site.url
    labels = host.split(".")
    if len(labels) == 2 or (len(labels) == 3 and ".".join(labels[1:]) in PUBLIC_SUFFIXES):
        host = "www." + host
    return f"https://{host}/{rest}"


def _spread(urls: list[str]) -> list[str]:
    """Keep one host from landing twice in a row where the list allows it:
    the sidecar would sit out its per-host cooldown inside the second goto."""
    out = list(urls)
    for i in range(1, len(out)):
        if _host(out[i]) != _host(out[i - 1]):
            continue
        for j in range(i + 1, len(out)):
            if _host(out[j]) != _host(out[i - 1]):
                out[i], out[j] = out[j], out[i]
                break
    return out


def _sample_dwell(rng: random.Random, lo: float, hi: float) -> float:
    """Log-normal-ish: most pages get a short look, a few get a long read."""
    return round(lo + (hi - lo) * min(1.0, rng.lognormvariate(-1.1, 0.55)), 2)


def _make_step(rng: random.Random, site: WarmSite, pace: _Pace, query: str = "") -> WarmStep:
    url = site.url
    if site.kind == "search":
        url = _SEARCH_URLS[_host(site.url)].format(q=quote_plus(query))
    return WarmStep(
        url=url,
        kind=site.kind,
        dwell_s=_sample_dwell(rng, *pace.dwell_s),
        scrolls=rng.randint(*pace.scrolls),
        click_internal=rng.random() < pace.click_p,
        query=query if site.kind == "search" else "",
    )


def _pool(*kinds: str) -> list[WarmSite]:
    return [s for s in CURRICULUM if s.kind in kinds]


def _avoid_list(avoid: Any) -> list[str]:
    """``avoid`` as report hosts (lowercase, ``www.`` dropped), in the order
    given and without repeats. A URL is reduced to its host."""
    if not avoid:
        return []
    out: list[str] = []
    for entry in [avoid] if isinstance(avoid, str) else list(avoid):
        raw = str(entry or "").strip().lower()
        if not raw:
            continue
        host = _host(raw) if "://" in raw else raw.split("/", 1)[0].removeprefix("www.")
        if host and host not in out:
            out.append(host)
    return out


def _allowed(sites: list[WarmSite], avoid: list[str], need: int) -> list[WarmSite]:
    """``sites`` without the avoided hosts. When fewer than ``need`` are
    left, avoided ones come back, the least bad first (``avoid`` is worst
    first), so a draw of ``need`` sites always has enough to draw from."""
    if not avoid:
        return sites
    rank = {h: i for i, h in enumerate(avoid)}
    keep = [s for s in sites if _host(s.url) not in rank]
    if len(keep) >= need:
        return keep
    back = sorted((s for s in sites if _host(s.url) in rank), key=lambda s: -rank[_host(s.url)])
    return keep + back[: need - len(keep)]


def _quick_sites(rng: random.Random, pace: _Pace, avoid: list[str]) -> list[WarmSite]:
    """A bunch of common sites in a seeded order: always a search, two news
    and two social/video, the rest drawn from everything that is left."""
    total = rng.randint(*pace.sites)
    picks = [rng.choice(_allowed(_pool("search"), avoid, 1))]
    picks += rng.sample(_allowed(_pool("news"), avoid, 2), 2)
    picks += rng.sample(_allowed(_pool("social", "video"), avoid, 2), 2)
    rest = [s for s in CURRICULUM if s.kind != "search" and s not in picks]
    picks += rng.sample(_allowed(rest, avoid, total - len(picks)), total - len(picks))
    rng.shuffle(picks)
    return picks


def _full_sites(rng: random.Random, pace: _Pace,
                avoid: list[str]) -> tuple[list[WarmSite], list[WarmSite]]:
    """The staged session and its return visits.

    The reference stage (three sites at least) always lies between a first
    visit and its return, so a revisit never directly follows the first visit
    of that host.
    """
    total = rng.randint(*pace.sites)
    back_n = rng.randint(1, 2)
    counts = [lo for _, lo, _ in _FULL_STAGES]
    room = [hi - lo for _, lo, hi in _FULL_STAGES]
    spare = total - back_n - sum(counts)
    while spare > 0 and any(room):
        i = rng.choice([k for k, left in enumerate(room) if left > 0])
        counts[i] += 1
        room[i] -= 1
        spare -= 1
    ordered: list[WarmSite] = []
    for (kinds, _, _), n in zip(_FULL_STAGES, counts):
        ordered += rng.sample(_allowed(_pool(*kinds), avoid, n), n)
    back = rng.sample([s for s in ordered if s.kind in _REVISIT_KINDS], back_n)
    return ordered, back


def build_plan(
    seed: int,
    *,
    mode: str = "quick",
    sites: list[str] | None = None,
    tabs: int = 4,
    max_sites: int = 0,
    avoid: Any = None,
) -> WarmPlan:
    """The browsing session one profile will have, fixed by its seed.

    Deterministic for a given ``(seed, mode, sites, tabs, max_sites, avoid)``,
    and different for a different seed: each profile draws its own subset,
    order, queries and timings, so no two profiles share a history.

    ``avoid`` is hosts to leave out of the draw, worst first: the sites that
    walled recent warms from the same address. A stage that would run short
    takes the least bad of them back, so the plan keeps its size and shape.
    With ``sites`` at least two of the caller's sites are kept.

    ``quick`` is six to eight common sites in a few tabs with short dwells.
    ``full`` is eighteen to twenty-two in the order a first evening with a new
    browser runs -- search, news, social/video, commerce, reference, then one
    or two return visits -- with longer dwells and at most three tabs.
    ``sites`` (non-empty) replaces the curriculum with those URLs or hosts,
    kind ``"custom"``, shuffled by the seed. ``max_sites`` > 0 caps the steps.

    Raises ``ValueError`` for an unknown mode, or for ``sites`` holding
    nothing navigable.
    """
    pace = _PACE.get(mode)
    if pace is None:
        raise ValueError(f"mode must be one of {sorted(_PACE)}, got {mode!r}")
    seed = int(seed)
    rng = random.Random(seed)
    shun = _avoid_list(avoid)
    if sites:
        urls: list[str] = []
        for entry in [sites] if isinstance(sites, str) else list(sites):
            url = _site_url(entry)
            if url and url not in urls:
                urls.append(url)
        if not urls:
            raise ValueError("sites: nothing navigable (want http(s) URLs or hosts)")
        if shun:
            kept = _allowed([WarmSite(u, "custom") for u in urls], shun, min(2, len(urls)))
            urls = [s.url for s in kept]
        rng.shuffle(urls)
        steps = [_make_step(rng, WarmSite(u, "custom"), pace) for u in _spread(urls)]
    else:
        if mode == "quick":
            chosen, back = _quick_sites(rng, pace, shun), []
        else:
            chosen, back = _full_sites(rng, pace, shun)
        queries = iter(rng.sample(QUERIES, sum(1 for s in chosen if s.kind == "search")))
        steps = [
            _make_step(rng, s, pace, next(queries) if s.kind == "search" else "")
            for s in chosen
        ]
        steps += [_make_step(rng, s, pace) for s in back]
    if max_sites and max_sites > 0:
        steps = steps[: int(max_sites)]
    width = max(1, min(int(tabs), _MAX_TABS))
    if mode == "full":
        width = min(width, _FULL_MAX_TABS)
    return WarmPlan(seed=seed, mode=mode, tabs=width, steps=steps)


# -- running -----------------------------------------------------------------


def _brief(err: Any) -> str:
    """One short line of an error, for a log or the report. Sidecar errors
    are exception text (types, selectors, URLs); never a jar. A long one
    keeps both ends: the type leads, and the reason tends to come last
    (a profile path in the middle of a lock refusal is the usual filler)."""
    text = " ".join(str(err or "").split())
    if len(text) > 200:
        text = text[:100] + " ... " + text[-90:]
    return text or "no detail"


def _classify(reply: dict) -> str:
    """A ``goto`` reply as ``"walled"``, ``"failed"`` or ``"visited"``."""
    if reply.get("bot_detected"):
        return "walled"
    if not reply.get("ok"):
        return "failed"
    if reply.get("status") in _REFUSED_STATUSES:
        return "walled"
    return "visited"


def _note(hosts: list[str], host: str) -> None:
    if host not in hosts:
        hosts.append(host)


class _Run:
    """The state of one warm: its counters, the tabs it opened, its budget."""

    def __init__(
        self,
        client: Any,
        plan: WarmPlan,
        sleep: Callable[[float], Awaitable[Any]],
        deadline: float,
        log: Callable[[str], Any] | None,
    ) -> None:
        self.client = client
        self.plan = plan
        self.sleep = sleep
        self.deadline = deadline  # monotonic; 0.0 = no budget
        self.log = log
        self.gate = asyncio.Lock()  # one tab opens at a time, a sampled gap apart
        self.workers: list[asyncio.Future] = []
        self.open_tabs: set[str] = set()
        self.visited: list[str] = []
        self.walled: list[str] = []
        self.failed: list[str] = []
        self.consent_clicked = 0
        self.internal_clicks = 0
        self.searches = 0
        self.cut_short = False

    # .. plumbing ..

    def say(self, line: str) -> None:
        """A progress line: hosts and counts only."""
        if self.log is None:
            _logger.info("%s", line)
            return
        try:
            self.log(line)
        except Exception:
            pass  # a broken log sink never costs the warm

    def spent(self) -> bool:
        return self.deadline > 0 and _monotonic() >= self.deadline

    async def nap(self, seconds: float) -> None:
        """Every wait goes through the injected sleep, clipped to the budget."""
        if self.deadline > 0:
            seconds = min(seconds, self.deadline - _monotonic())
        if seconds > 0:
            await self.sleep(seconds)

    async def call(self, verb: str, params: dict, timeout: float) -> dict:
        """One verb, never raising: a transport failure, a timeout and a
        malformed reply all come back as ``{"ok": False, "error": ...}``,
        the shape the sidecar itself uses for a verb that failed."""
        try:
            reply = await asyncio.wait_for(
                self.client.call(verb, params, timeout=timeout), timeout + _RPC_GRACE_S
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {"ok": False, "error": _brief(f"{type(exc).__name__}: {exc}")}
        return reply if isinstance(reply, dict) else {"ok": False, "error": "malformed_reply"}

    async def evaluate(self, tab_id: str, js: str) -> tuple[bool, Any]:
        """Run a script in a step's tab. ``(False, None)`` means the tab is no
        longer the page this step loaded -- the sidecar flags a blank tab
        (its browser relaunched under us) and errors on a closed one -- and
        the step should stop touching it."""
        reply = await self.call("eval", {"tab_id": tab_id, "js": js}, _EVAL_RPC_S)
        if not reply.get("ok"):
            return False, None
        return True, reply.get("result")

    async def close(self, tab_id: str) -> None:
        await self.call("close_tab", {"tab_id": tab_id}, _TAB_RPC_S)
        self.open_tabs.discard(tab_id)

    async def sweep(self) -> None:
        """Stop the workers and close whatever this run still has open."""
        for worker in self.workers:
            worker.cancel()
        if self.workers:
            await asyncio.gather(*self.workers, return_exceptions=True)
        for tab_id in sorted(self.open_tabs):
            await self.close(tab_id)

    # .. the session ..

    async def drive(self) -> None:
        """Work through the plan with at most ``plan.tabs`` steps in flight."""
        queue = iter(list(enumerate(self.plan.steps)))

        async def worker() -> None:
            # A shared iterator hands each step to exactly one worker: nothing
            # awaits between two pulls on a single-threaded loop.
            for n, step in queue:
                if self.spent():
                    self.cut_short = True
                    return
                await self.step(n, step)

        width = max(1, min(int(self.plan.tabs), _MAX_TABS, len(self.plan.steps)))
        self.workers = [asyncio.ensure_future(worker()) for _ in range(width)]
        await asyncio.gather(*self.workers, return_exceptions=True)

    async def step(self, n: int, step: WarmStep) -> None:
        host = _host(step.url)
        rng = random.Random(f"{self.plan.seed}:{n}")  # behaviour is seeded per step
        tab_id = f"warm-{n}-{secrets.token_hex(3)}"
        loaded = False
        try:
            async with self.gate:
                await self.nap(rng.uniform(*_STAGGER_S))
                if self.spent():
                    self.cut_short = True
                    return
                self.open_tabs.add(tab_id)
                opened = await self.call("new_tab", {"tab_id": tab_id}, _TAB_RPC_S)
            if not opened.get("ok"):
                _note(self.failed, host)
                self.say(f"failed {host}")
                _logger.debug("warm: %s tab did not open: %s", host, _brief(opened.get("error")))
                return
            reply = await self.call(
                "goto",
                {
                    "url": step.url,
                    "tab_id": tab_id,
                    "wait_until": "domcontentloaded",
                    "timeout_ms": _NAV_TIMEOUT_MS,
                    # Escalation is opt-in on these two; pinned empty so no
                    # login jar and no SSO door can ever ride a warm.
                    "escalation_sessions": {},
                    "escalation_scope": "",
                },
                _GOTO_RPC_S,
            )
            verdict = _classify(reply)
            if verdict == "walled":
                _note(self.walled, host)
                self.say(f"walled {host}")
                _logger.debug("warm: %s walled: %s", host,
                              _brief(reply.get("bot_reason") or reply.get("status")))
                return
            if verdict == "failed":
                _note(self.failed, host)
                self.say(f"failed {host}")
                _logger.debug("warm: %s failed: %s", host, _brief(reply.get("error")))
                return
            loaded = True
            _note(self.visited, host)
            if step.kind == "search":
                self.searches += 1
            self.say(f"visited {host}")
            await self.browse(tab_id, step, rng)
        except Exception as exc:
            # One bad site must not end the warm. A page that had already
            # loaded stays visited; anything earlier is a failed host.
            if not loaded:
                _note(self.failed, host)
            _logger.debug("warm: %s step error: %s", host, type(exc).__name__)
        finally:
            if tab_id in self.open_tabs:
                await self.close(tab_id)

    async def browse(self, tab_id: str, step: WarmStep, rng: random.Random) -> None:
        """What a person does on a page that loaded: dismiss the banner, read
        down it, maybe follow one link, stay a while."""
        await self.nap(rng.uniform(*_SETTLE_S))
        alive, agreed = await self.consent(tab_id, rng)
        for i in range(max(0, int(step.scrolls))):
            if not alive or self.spent():
                break
            alive = await self.scroll(tab_id, rng, first=(i == 0))
            await self.nap(rng.uniform(*_SCROLL_GAP_S))
        if alive and not agreed and not self.spent():
            # Banners often arrive after the document: one more look before
            # choosing a link, which an overlay would otherwise cover.
            alive, agreed = await self.consent(tab_id, rng)
        remaining = max(0.0, float(step.dwell_s))
        if alive and not self.spent() and step.kind == "search":
            alive, clicked = await self.follow(tab_id, rng, results=True)
            if clicked:
                alive = await self.landed(tab_id, rng)
                first_read = remaining * rng.uniform(0.35, 0.6)
                alive = await self.dwell(tab_id, rng, first_read, alive)
                remaining -= first_read
        if alive and not self.spent() and step.click_internal:
            alive, clicked = await self.follow(tab_id, rng, results=False)
            if clicked:
                self.internal_clicks += 1
                alive = await self.landed(tab_id, rng)
        await self.dwell(tab_id, rng, remaining, alive)

    async def consent(self, tab_id: str, rng: random.Random) -> tuple[bool, bool]:
        """Accept a consent banner if one is showing. ``(alive, clicked)``."""
        alive, clicked = await self.evaluate(
            tab_id, _consent_js(rng.randint(*_CONSENT_DELAY_MS))
        )
        if alive and clicked is True:
            self.consent_clicked += 1
            await self.nap(rng.uniform(*_CONSENT_PAUSE_S))
            return True, True
        return alive, False

    async def scroll(self, tab_id: str, rng: random.Random, *, first: bool) -> bool:
        """One scroll chunk; now and then a small one back up (people re-read)."""
        if not first and rng.random() < 0.2:
            fraction = -rng.uniform(0.15, 0.4)
        else:
            fraction = rng.uniform(0.35, 0.95)
        alive, _ = await self.evaluate(tab_id, _scroll_js(fraction))
        return alive

    async def follow(self, tab_id: str, rng: random.Random, *, results: bool) -> tuple[bool, bool]:
        """Tag one safe link and click it through the sidecar's mouse path.

        ``results`` picks an organic result on a search page (top results are
        favoured, as people favour them); otherwise a same-origin link.
        ``(alive, clicked)``.
        """
        attr = "data-" + "".join(secrets.choice(string.ascii_lowercase) for _ in range(7))
        value = secrets.token_hex(4)
        pick = rng.random() ** 2 if results else rng.random()
        alive, marked = await self.evaluate(tab_id, _mark_js(attr, value, pick, results=results))
        if not alive or marked is not True:
            return alive, False
        await self.nap(rng.uniform(*_AIM_S))
        reply = await self.call(
            "click",
            {"selector": f'[{attr}="{value}"]', "tab_id": tab_id, "timeout_ms": _CLICK_TIMEOUT_MS},
            _CLICK_RPC_S,
        )
        return True, bool(reply.get("ok"))

    async def landed(self, tab_id: str, rng: random.Random) -> bool:
        """A click navigated: let the new page arrive, then quiet its media."""
        await self.nap(rng.uniform(*_LAND_S))
        if self.spent():
            return True
        alive, _ = await self.evaluate(tab_id, _QUIET_JS)
        return alive

    async def dwell(self, tab_id: str, rng: random.Random, seconds: float, alive: bool) -> bool:
        """Stay on the page, in slices with a small scroll between them: a
        reader moves, and a tab nobody touches for a minute gets reaped. A
        tab that is gone has nothing to stay on, so the wait ends with it."""
        remaining = seconds
        while remaining > 0 and alive and not self.spent():
            part = min(remaining, rng.uniform(*_DWELL_SLICE_S))
            await self.nap(part)
            remaining -= part
            if remaining > 1.0 and alive and not self.spent():
                alive, _ = await self.evaluate(tab_id, _scroll_js(rng.uniform(0.12, 0.45)))
        return alive


def _blank_report(plan: WarmPlan) -> WarmReport:
    return WarmReport(
        ok=False,
        mode=str(plan.mode),
        seed=int(plan.seed),
        curriculum=CURRICULUM_VERSION,
        started=time.time(),
        elapsed_s=0.0,
        visited=[],
        walled=[],
        failed=[],
        consent_clicked=0,
        internal_clicks=0,
        searches=0,
        cookies=0,
        cookie_domains=0,
        census=dict.fromkeys(_CENSUS_CLASSES, 0),
        profile_locked=False,
    )


_LOCKED_ERROR = (
    "profile locked: the sidecar is running a throwaway context "
    "(profile_locked_fallback), so nothing a warm earned would be kept"
)


async def _warm(run: _Run, report: WarmReport, min_ok: int) -> None:
    plan = run.plan
    health = await run.call("health", {}, _CTRL_RPC_S)
    if not health.get("ok"):
        report.error = f"health failed: {_brief(health.get('error'))}"
        return
    if health.get("tabs") == [] and not health.get("profile_locked_fallback"):
        # The browser has not launched yet, and the lock flag is only set at
        # launch. Launch it now (reading the jar does) and ask again, so a
        # locked profile is seen before a single site is visited.
        boot = await run.call("cookies_get", {}, _BOOT_RPC_S)
        if not boot.get("ok"):
            # Under SWARM_BROWSER_LOCK_STRICT=1 a locked profile is a launch
            # error, not a fallback flag. The hint is read from the whole
            # message: its head is a profile path of any length.
            report.profile_locked = bool(_LOCK_HINT.search(str(boot.get("error") or "")))
            report.error = f"browser did not start: {_brief(boot.get('error'))}"
            return
        health = await run.call("health", {}, _CTRL_RPC_S)
    if health.get("profile_locked_fallback"):
        report.profile_locked = True
        report.error = _LOCKED_ERROR
        return

    run.say(f"warm start: mode={plan.mode} seed={plan.seed} "
            f"steps={len(plan.steps)} tabs={plan.tabs}")
    await run.drive()

    report.visited = list(run.visited)
    report.walled = list(run.walled)
    report.failed = list(run.failed)
    report.consent_clicked = run.consent_clicked
    report.internal_clicks = run.internal_clicks
    report.searches = run.searches

    jar = await run.call("cookies_get", {}, _CTRL_RPC_S)
    records = jar.get("cookies") if jar.get("ok") else None
    cookies = [c for c in records if isinstance(c, dict)] if isinstance(records, list) else []
    report.cookies = len(cookies)
    report.cookie_domains = len({d for d in (_norm_domain(c.get("domain")) for c in cookies) if d})
    report.census = census(cookies)

    # A relaunch in the middle of the session (the sidecar does one when a
    # site walls it) can lose the profile lock; the flag is sticky, so one
    # look at the end catches a warm that finished on a throwaway context.
    tail = await run.call("health", {}, _CTRL_RPC_S)
    if tail.get("profile_locked_fallback"):
        report.profile_locked = True

    report.ok = len(report.visited) >= min_ok and not report.profile_locked
    if report.profile_locked:
        report.error = _LOCKED_ERROR
    elif not report.ok:
        report.error = (
            f"{len(report.visited)} of {len(plan.steps)} site(s) loaded, need {min_ok}"
            + ("; budget spent" if run.cut_short else "")
        )
    run.say(
        f"warm done: visited={len(report.visited)} walled={len(report.walled)} "
        f"failed={len(report.failed)} consent={report.consent_clicked} "
        f"clicks={report.internal_clicks} searches={report.searches} "
        f"cookies={report.cookies} domains={report.cookie_domains}"
        + (" (budget spent)" if run.cut_short else "")
    )


async def run_warm(
    client: Any,
    plan: WarmPlan,
    *,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    budget_s: float = 0.0,
    min_ok: int = 2,
    log: Callable[[str], Any] | None = None,
) -> WarmReport:
    """Drive one sidecar through ``plan`` and report what happened.

    ``client`` is duck-typed: anything with ``SidecarClient.call``'s shape,
    ``async call(verb, params, *, timeout=None) -> dict``. ``sleep`` is every
    wait the session takes. ``budget_s`` > 0 is a wall-clock cap for the whole
    run: no step starts once it is spent, steps in flight skip what they had
    left, and the report says what ran. ``log`` receives progress lines (hosts
    and counts only); the default is this module's logger.

    Never raises for a site, a verb or a transport failure -- the report
    carries it. ``asyncio.CancelledError`` propagates, after a best-effort
    close of the tabs this run opened.
    """
    t0 = _monotonic()
    report = _blank_report(plan)
    run = _Run(client, plan, sleep, (t0 + budget_s) if budget_s > 0 else 0.0, log)
    try:
        await _warm(run, report, int(min_ok))
    except asyncio.CancelledError:
        await run.sweep()
        raise
    except Exception as exc:
        # Unexpected by construction (every verb and every step is already
        # contained); still a report, never a raise.
        report.ok = False
        report.error = f"warm aborted: {type(exc).__name__}"
        _logger.warning("warm aborted: %s", type(exc).__name__)
        await run.sweep()
    finally:
        report.elapsed_s = round(_monotonic() - t0, 3)
    return report


async def graceful_close(client: Any, *, timeout_s: float = 30.0) -> int:
    """Flush the profile to disk and close the BROWSER, not the sidecar.

    ``SidecarClient.close()`` is a process-tree kill, and Chromium killed
    that way loses whatever cookies it had not yet written. The sidecar has
    no close verb; the one verb that ends in a clean context close is
    ``warmup_tabs``. With a zero wait it opens ``about:blank`` in the default
    tab, counts the jar and closes the persistent context at once, which is
    what commits the profile. The caller kills the process afterwards -- and
    must not send another verb first: the next one would relaunch the browser.

    Call it only when no verb is in flight (it does not serialize with tab
    work). Returns the jar size the sidecar counted, 0 on any failure. Never
    raises, cancellation aside.
    """
    try:
        reply = await asyncio.wait_for(
            client.call(
                "warmup_tabs",
                {"urls": ["about:blank"], "timeout_secs": 0, "nav_timeout_ms": 5000},
                timeout=timeout_s,
            ),
            timeout_s + _RPC_GRACE_S,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _logger.debug("graceful close failed: %s", type(exc).__name__)
        return 0
    if not isinstance(reply, dict) or not reply.get("ok"):
        return 0
    count = reply.get("cookies_count")
    return count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 0
