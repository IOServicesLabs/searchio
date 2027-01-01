"""Turning fetched bytes into something a model can read, and items it can compare.

Two jobs that look similar and are not:

* :func:`to_markdown` -- article extraction. Strip chrome, keep prose. This is
  what goes in a worker's context, so the win is measured in tokens: a 3 MB
  Amazon page is ~750k tokens of mostly navigation, and the part worth reading
  is maybe 2k.
* :func:`items_from_html` -- structured listing extraction, via schema.org
  JSON-LD. Prose extraction actively destroys this; a price is not prose.

JSON-LD first because it is the site telling us what the page means, in a
format it maintains for Google's sake and therefore keeps accurate. Guessing
from the DOM is the fallback, and for anything harder than that the SwarmIO
sidecar's ``extract_listings`` does generic DOM-repetition analysis far better
than a regex pass here would.
"""

from __future__ import annotations

import bisect
import functools
import json
import html as html_mod
import re
import urllib.parse
from typing import Any

from . import _fastjson as _fjson
from .models import Doc, Item, Price

_WS = re.compile(r"\n{3,}")
_PARA_SPLIT_RE = re.compile(r"\n{2,}")
_ARTICLE_MAIN_RE = re.compile(r"<(?:article|main)\b", re.I)
_LD_HINT_RE = re.compile(r"ld\+json", re.I)
_TITLE_TAG_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_WS_INLINE_RE = re.compile(r"\s+")
_AMOUNT_TRAIL_RE = re.compile(r"[.,][-\u2013\u2014]\s*$")
_AMOUNT_SPLIT_RE = re.compile(r"[\u00a0\u202f '\u2019]+")
_AMOUNT_LAST_RE = re.compile(r"(\d{3})(?:[.,](\d{1,4}))?")
_NON_DIGITS_RE = re.compile(r"[^0-9]")
_NON_ALNUM_RE = re.compile(r"[^0-9A-Za-z]")
_WORD_ALNUM_RE = re.compile(r"[a-z0-9]+")


#: memo_extract_import: False once the import has failed in this process.
_TRAF: Any = None
#: extract_strip_scripts: blocks trafilatura drops without reading.
#: Linear-time (O(N), zero catastrophic backtracking on unclosed tags) scanner.
_NOISE_OPEN = re.compile(r"<(script|style|noscript|template|svg)\b[^>]*>", re.I)
_TITLE_NOISE_OPEN = re.compile(r"<(script|style|svg)\b[^>]*>", re.I)


def _strip_block_tags(html: str, open_re: re.Pattern[str], repl: str = "") -> str:
    """Remove matched block tags in O(N) without quadratic backtracking when
    an opening tag (e.g. ``<script>``) is unclosed."""
    if "<" not in html:
        return html
    first = open_re.search(html)
    if first is None:
        return html
    out: list[str] = []
    pos = 0
    low = html.lower()
    n = len(html)
    for m in open_re.finditer(html, first.start()):
        start = m.start()
        if start < pos:
            continue
        tag = m.group(1).lower()
        close_at = low.find(f"</{tag}", m.end())
        if close_at < 0:
            # Unclosed tag: leave untouched (or stop scanning) without O(K*N) rescan.
            continue
        gt = html.find(">", close_at + len(tag) + 2)
        if gt < 0:
            continue
        out.append(html[pos:start])
        if repl:
            out.append(repl)
        pos = gt + 1
        if pos >= n:
            break
    if not out:
        return html
    out.append(html[pos:])
    return "".join(out)


def _trafilatura():
    """The trafilatura module, or None. With memo_extract_import a failed
    import is remembered: Python does not cache a failure, and a broken
    install (lxml without lxml_html_clean) re-ran the import on every read."""
    global _TRAF
    if _TRAF is not None:
        return _TRAF or None
    try:
        import trafilatura
    except Exception:
        from .config import get_settings

        if get_settings().memo_extract_import:
            _TRAF = False
        return None
    _TRAF = trafilatura
    return trafilatura


def _fast_article_markdown(html: str) -> str:
    """Fast C-speed selectolax markdown extraction for clean semantic ``<article>``
    or ``<main>`` documents (~1-3 ms vs 30-150 ms for trafilatura).

    Supports headings, paragraphs, lists, fenced code blocks, blockquotes, and
    compact pipe tables. Returns ``""`` whenever the page lacks a clean semantic
    container or has too little prose, letting :func:`to_markdown` fall back to
    trafilatura.
    """
    if not html or _ARTICLE_MAIN_RE.search(html) is None:
        return ""
    try:
        from selectolax.parser import HTMLParser
    except Exception:
        return ""
    try:
        tree = HTMLParser(html)
        root = tree.css_first("article") or tree.css_first("main")
        if root is None:
            return ""
        for bad in root.css("script, style, nav, footer, aside, noscript, svg, form, iframe"):
            bad.decompose()
        blocks: list[str] = []
        total_chars = 0
        for node in root.css("h1, h2, h3, h4, p, li, pre, blockquote, table"):
            tag = (node.tag or "").lower()
            if tag == "table":
                trows: list[str] = []
                for tr in node.css("tr")[:60]:
                    cells = [
                        _WS_INLINE_RE.sub(" ", c.text(separator=" ")).strip().replace("|", "\\|")
                        for c in tr.css("th, td")
                    ]
                    if any(cells):
                        trows.append("| " + " | ".join(cells) + " |")
                if len(trows) >= 2:
                    cols = max(r.count("|") - 1 for r in trows)
                    sep = "| " + " | ".join(["---"] * max(1, cols)) + " |"
                    tbl_md = "\n".join([trows[0], sep, *trows[1:]])
                    blocks.append(tbl_md)
                    total_chars += len(tbl_md)
                continue
            # Avoid double-emitting <p>/<li> already captured inside a <table>
            parent = node.parent
            if parent is not None and (parent.tag or "").lower() in ("td", "th"):
                continue
            txt = _WS_INLINE_RE.sub(" ", node.text(separator=" ")).strip()
            if not txt:
                continue
            if tag == "pre":
                raw_code = node.text().strip()
                if raw_code:
                    blocks.append(f"```\n{raw_code}\n```")
                    total_chars += len(raw_code)
            elif tag in ("h1", "h2", "h3", "h4"):
                level = int(tag[1])
                blocks.append(f"{'#' * level} {txt}")
                total_chars += len(txt)
            elif tag == "li":
                if len(txt) >= 12:
                    blocks.append(f"- {txt}")
                    total_chars += len(txt)
            elif tag == "blockquote":
                blocks.append(f"> {txt}")
                total_chars += len(txt)
            else:
                blocks.append(txt)
                total_chars += len(txt)
        if total_chars < 240 or len(blocks) < 2:
            return ""
        # Require reasonable prose ratio vs raw root text so complex layouts
        # that need trafilatura still fall back cleanly.
        raw_root_len = len(_WS_INLINE_RE.sub(" ", root.text(separator=" ")).strip())
        if raw_root_len > 0 and total_chars / raw_root_len < 0.55:
            return ""
        return _WS.sub("\n\n", "\n\n".join(blocks).strip())
    except Exception:
        return ""


def to_markdown(html: str, url: str = "") -> str:
    """Extract the readable article body as markdown.

    Uses a fast selectolax semantic-article pass when ``fast_markdown`` is on
    and the page has a clean ``<article>``/``<main>`` container, falling back
    to trafilatura (best-in-class boilerplate remover) and a crude tag strip.
    """
    try:
        from .config import get_settings

        s = get_settings()
        if getattr(s, "fast_markdown", False) and len(html) >= 4096:
            fast = _fast_article_markdown(html)
            if fast:
                return fast
        trafilatura = _trafilatura()
        if trafilatura is None:
            raise ImportError("trafilatura unavailable")
        src = html
        if getattr(s, "extract_strip_scripts", False):
            # Inline scripts/styles are often most of a heavy page's bytes;
            # trafilatura parses and then discards them anyway.
            src = _strip_block_tags(html, _NOISE_OPEN)
        out = trafilatura.extract(
            src,
            url=url or None,
            output_format="markdown",
            include_links=False,
            include_images=False,
            include_tables=True,
            favor_recall=True,
            # extract_no_comments: reader comments are not the page, and
            # finding them is a separate pass over the tree.
            include_comments=not getattr(s, "extract_no_comments", False),
        )
        if out and out.strip():
            return _WS.sub("\n\n", out.strip())
    except Exception:
        pass

    import html as _html

    from .net.blocks import visible_text

    # The tag strip leaves character references as written (``AWS&#x27;s``,
    # ``&quot;x509``): decode them, or every fallback read shows raw entities.
    return _html.unescape(visible_text(html))[:20000]


#: <title> elements that are NOT the page title: an inline SVG icon's
#: accessible name, or the string "<title>" inside a script/style body.
_TITLE_NOISE = re.compile(r"<(script|style|svg)\b.*?</\1\s*>", re.I | re.S)


_HEAD_END = re.compile(r"</head\s*>|<body[\s>]", re.I)


def _fast_title() -> bool:
    from .config import get_settings

    return get_settings().fast_title


def title_of(html: str) -> str:
    """The document title, entity-decoded (bug 111).

    The first <title> in the byte stream is not always the page's: pages put
    inline SVG logos (with their own <title>) and scripts (whose strings can
    spell "<title>") ahead of the real one, and the old regex took whichever
    came first -- and shipped "A &amp; B" to the agent undecoded.
    """
    m = None
    if _fast_title():
        # The title lives in <head>: clean and search only that much, not a
        # whole 1 MB body (~3 ms), falling back to the body when it is not there.
        end = _HEAD_END.search(html)
        if end is not None:
            m = _TITLE_TAG_RE.search(_strip_block_tags(html[:end.start()], _TITLE_NOISE_OPEN))
    if m is None:
        m = _TITLE_TAG_RE.search(_strip_block_tags(html, _TITLE_NOISE_OPEN))
    if not m:
        return ""
    text = _WS_INLINE_RE.sub(" ", _TAG_STRIP_RE.sub("", m.group(1))).strip()
    return html_mod.unescape(text)[:300]


# ── structured data ──────────────────────────────────────────────────────────

_LD_RE = re.compile(
    r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.I | re.S
)

#: A number with any mix of thousands/decimal separators (".", ",", space,
#: thin space) -- the LOCALE is decided afterwards by _amount(), not here.
#: Bounded (rider to bug 107): a price is never more than ~20 characters of
#: digits and separators, and the unbounded ``[...]*`` made the search
#: quadratic -- a 20 KB run of "1,1,1," took a minute per parse_price call.
_NUM = r"\d(?:[\d.,\u00a0\u202f '\u2019]{0,22}\d)?(?:[.,][-\u2013\u2014])?"
_CODES = (r"USD|EUR|GBP|CAD|AUD|JPY|CHF|SEK|NOK|DKK|PLN|CZK|INR|CNY|KRW|MXN|BRL"
          r"|HKD|NZD|SGD|TRY|RUB|THB|ZAR|HUF|RON|ILS|AED|TWD|PHP|IDR|MYR|VND")
#: Symbols that go BEFORE the number. Longest first: "US$" must win over
#: "S$" (Singapore), which must win over "$" (bug 109 -- every prefixed
#: dollar, R$ C$ A$ HK$ NZ$ S$ MX$, was read as USD). The lookbehind keeps
#: "ABC$5" from being C$5.
_PRE_SYMS = (r"US\$|CA\$|C\$|AU\$|A\$|HK\$|NZ\$|S\$|MX\$|R\$|SFr\.?|\$|\u20ac|\u00a3|\u00a5"
             r"|\u20b9|Rs\.?|\u20a9|\u20ba|\u20bd|\u0e3f")
#: Symbols that go AFTER the number ("1.299,00 \u20ac", "12 z\u0142", "12800\u5186").
_POST_SYMS = r"\$|\u20ac|\u00a3|\u00a5|z\u0142|K\u010d|\u5186|\u20b9|\u20a9|\u20ba|\u20bd|\u0e3f"
_PRICE_RE = re.compile(
    r"(?:(?P<sym>(?<![A-Za-z])(?:" + _PRE_SYMS + r")|[$€£¥₹₩₺₽฿])\s?(?P<a>" + _NUM + r"))"
    r"|(?:(?P<b>" + _NUM + r")\s?(?P<cur>" + _CODES + r")\b)"
    r"|(?:(?<![A-Za-z])(?P<cur2>" + _CODES + r")\s?(?P<c>" + _NUM + r"))"
    r"|(?:(?P<d>" + _NUM + r")\s?(?P<sym2>" + _POST_SYMS + r"))",  # symbol AFTER
    re.I,
)

_CUR_BY_SYM = {
    "$": "USD", "US$": "USD", "CA$": "CAD", "C$": "CAD", "AU$": "AUD", "A$": "AUD",
    "HK$": "HKD", "NZ$": "NZD", "S$": "SGD", "MX$": "MXN", "R$": "BRL",
    "\u20ac": "EUR", "\u00a3": "GBP", "\u00a5": "JPY", "\u5186": "JPY",
    "\u20b9": "INR", "RS": "INR", "RS.": "INR", "\u20a9": "KRW", "\u20ba": "TRY",
    "\u20bd": "RUB", "\u0e3f": "THB", "Z\u0141": "PLN", "K\u010c": "CZK",
    "SFR": "CHF", "SFR.": "CHF",
}


def _sym_currency(sym: str) -> str:
    return _CUR_BY_SYM.get(sym.upper(), "USD")


@functools.lru_cache(maxsize=2048)
def _amount(num: str) -> float | None:
    """Decide the decimal separator, then parse (bug 55).

    The old regex knew only comma-thousands / dot-decimal, so a European
    price was read WRONG rather than skipped: "1.299,00" matched as 1.29 (the
    trailing ".29" taken for a decimal), "1 299,00" as 29900. Rules: when
    both "." and "," appear the LAST one is the decimal separator (and must
    appear once); a lone "," or "." is a THOUSANDS separator only when it
    groups digits in threes behind a head of at most three digits ("1.299",
    "1,234,567") -- otherwise it is the decimal point ("1.2", "0.5", "12,50",
    "1299.0000"; bug 107: the old rule needed exactly two decimals, so $1.5
    read 15 and Magento's "1299.0000" read 12,990,000). Anything else --
    "12.3.4.5" (a version), "1,,,2" -- is not an amount at all.
    """
    cleaned = _AMOUNT_TRAIL_RE.sub("", num.strip())
    parts = _AMOUNT_SPLIT_RE.split(cleaned)
    if len(parts) > 1:
        # Space/apostrophe grouping is a THOUSANDS separator or nothing: the
        # groups must be threes behind a short head ("1 299,00", "12 345",
        # "1'234.50"); "1 1 1 1" is not an amount (it read 1111).
        head, *mid, last = parts
        m = _AMOUNT_LAST_RE.fullmatch(last)
        if (not m or not head.isdigit() or not 0 < len(head) <= 3
                or not all(len(g) == 3 and g.isdigit() for g in mid)):
            return None
        return float(head + "".join(mid) + m.group(1) + ("." + m.group(2) if m.group(2) else ""))
    t = parts[0] if parts else ""
    if "." in t and "," in t:
        dec = "," if t.rfind(",") > t.rfind(".") else "."
        thou = "." if dec == "," else ","
        head, _, tail = t.rpartition(dec)
        if dec in head or not all(len(p) == 3 for p in head.split(thou)[1:]):
            return None
        t = head.replace(thou, "") + "." + tail
    elif "," in t or "." in t:
        sep = "," if "," in t else "."
        head, *groups = t.split(sep)
        if len(groups) == 1 and (len(groups[0]) != 3 or len(head) > 3):
            t = head + "." + groups[0]
        elif all(len(g) == 3 for g in groups) and 0 < len(head) <= 3:
            t = head + "".join(groups)
        else:
            return None
    try:
        return float(t)
    except ValueError:
        return None


def parse_price(text: str) -> Price:
    """Pull the first plausible price out of free text.

    Returns an empty Price when there is no price to find. The tempting
    alternative -- keeping the source text in ``raw`` as a hint -- means a
    listing's price field renders as "Experience superb noise cancellati", which
    is worse than admitting the price is unknown.
    """
    if not text:
        return Price()
    m = _PRICE_RE.search(text)
    if not m:
        return Price()
    if m.group("a"):
        amt, cur = m.group("a"), _sym_currency(m.group("sym") or "")
    elif m.group("b"):
        amt, cur = m.group("b"), (m.group("cur") or "USD").upper()
    elif m.group("c"):
        amt, cur = m.group("c"), (m.group("cur2") or "USD").upper()
    else:
        amt, cur = m.group("d"), _sym_currency(m.group("sym2") or "")
    value = _amount(amt)
    if value is None:
        return Price(raw=m.group(0))
    return Price(amount=value, currency=cur, raw=m.group(0))


_SNIPPET_NON_OFFER_RES = (
    # Shipping / delivery thresholds ("Free standard shipping with $35 orders.")
    re.compile(r"\b(?:free\s+(?:[\w-]+\s+){0,2}(?:shipping|delivery)|shipping|delivery)\b[^.!?;]{0,60}", re.I),
    re.compile(r"\b(?:orders?\s+(?:over|of|above|from)|with)\s+[^\s]{0,6}\d[\d.,]*\s*(?:orders?\b|\+)", re.I),
    # Savings / discount / rebate claims ("Save $52", "$50 off")
    re.compile(r"\b(?:save(?:\s+up\s+to)?|discount(?:\s+of)?|rebate)\s+[^\s.!?;]{1,20}", re.I),
    re.compile(r"(?:[$€£¥₹₩₺₽฿]|(?:" + _CODES + r")\s*)\s*" + _NUM + r"\s+off\b", re.I),
    # Installment / financing teasers ("$29/mo", "$15 per month")
    re.compile(r"(?:[$€£¥₹₩₺₽฿]|(?:" + _CODES + r")\s*)\s*" + _NUM + r"\s*(?:/|\s+per\s+|\s+a\s+)(?:mo|month|wk|week)\b", re.I),
)


def snippet_offer_price(text: str) -> Price:
    """Pull a plausible product offer price from a search snippet.

    Strips shipping thresholds, discount/savings claims, and monthly financing
    teasers before calling :func:`parse_price` so phrases like "Free standard
    shipping with $35 orders" never price a $399 product at $35.
    """
    if not text:
        return Price()
    cleaned = text
    for rx in _SNIPPET_NON_OFFER_RES:
        cleaned = rx.sub(" ", cleaned)
    return parse_price(cleaned)


def _iter_ld(html: str):
    """Yield every JSON-LD object on the page, flattening @graph and arrays."""
    if not html or ("ld+json" not in html and _LD_HINT_RE.search(html) is None):
        return
    for blob in _LD_RE.findall(html):
        try:
            data = _fjson.loads(blob.strip())
        except Exception:
            continue
        stack = [data]
        while stack:
            node = stack.pop()
            if isinstance(node, list):
                # LIFO stack: push reversed so nodes come out in DOCUMENT
                # order (an ItemList's products were yielded last-first).
                stack.extend(reversed(node))
            elif isinstance(node, dict):
                if "@graph" in node:
                    stack.append(node["@graph"])
                yield node


def _types(node: dict) -> set[str]:
    t = node.get("@type") or node.get("type") or ""
    if isinstance(t, list):
        return {str(x).lower() for x in t}
    return {str(t).lower()}


def _first(v: Any) -> Any:
    return v[0] if isinstance(v, list) and v else v


# Only patterns anchored to a real meta tag. A bare `"price": 23` regex over the
# whole document was tempting and wrong: on a marketplace page the first such
# field is usually a related-items carousel, not the product, which produced a
# confident $23.00 for a pair of $400 headphones. A listing with no price is
# honest; a listing with someone else's price is not.
_META_PRICE = (
    re.compile(
        r'<meta[^>]+(?:itemprop|property|name)="(?:product:)?price:?a?m?o?u?n?t?"'
        r'[^>]+content="([^"]+)"',
        re.I,
    ),
    re.compile(
        r'<meta[^>]+content="([^"]+)"[^>]+(?:itemprop|property|name)="(?:product:)?price"', re.I
    ),
    re.compile(r'<meta[^>]+property="og:price:amount"[^>]+content="([^"]+)"', re.I),
    # itemprop on a visible element, still anchored to a declared price field.
    re.compile(r'itemprop="price"[^>]*content="([^"]+)"', re.I),
)
_META_CURRENCY = re.compile(
    r'<meta[^>]+(?:property|itemprop)="(?:og:|product:)?price:?c?u?r?r?e?n?c?y?"[^>]+content="([A-Z]{3})"', re.I
)


def price_from_offer(offer: dict, *, default_currency: str = "USD") -> Price:
    """Read a price out of a schema.org offer, however it chose to nest it.

    Retailers disagree about where the number goes: directly on the offer, in a
    ``priceSpecification``, or as ``lowPrice`` on an AggregateOffer. Checking
    one path finds a price on maybe half of real product pages.
    """
    if not isinstance(offer, dict):
        return Price()
    spec = offer.get("priceSpecification")
    if isinstance(spec, list):
        spec = spec[0] if spec else {}
    if not isinstance(spec, dict):
        spec = {}
    # First PRESENT field, not first truthy (bug 186): a numeric 0 -- a
    # genuinely free item -- is falsy, so the old `or` chain skipped
    # ``price: 0`` and fell through to highPrice, quoting a free product at
    # its list price (extract's own rule: someone else's price is not
    # honest). A string "0"/"0.00" was already kept, so the chain even
    # disagreed with itself by JSON type. A field counts as present when it
    # is not None and not an empty string; 0 counts.
    raw = ""
    for field in (offer.get("price"), spec.get("price"), offer.get("lowPrice"),
                  spec.get("minPrice"), offer.get("highPrice")):
        v = _first(field)
        if v is not None and v != "":
            raw = v
            break
    # A currency is a 3-letter ISO code or it is nothing (bug 110: a list
    # became "['U", "US DOLLARS" became "US ").
    cur = str(_first(offer.get("priceCurrency")) or _first(spec.get("priceCurrency")) or "").strip().upper()
    fallback_cur = str(default_currency or "USD").strip().upper()
    if not re.fullmatch(r"[A-Z]{3}", fallback_cur):
        fallback_cur = "USD"
    currency = cur if re.fullmatch(r"[A-Z]{3}", cur) else fallback_cur
    if raw in ("", None):
        return Price(currency=currency)
    if isinstance(raw, (int, float)):
        return Price(amount=float(raw), currency=currency, raw=str(raw))
    txt = str(raw).replace("$", "").strip()
    value = _amount(txt) if re.fullmatch(r"[\d.,\u00a0\u202f '\u2019]+", txt) else None
    if value is not None:
        return Price(amount=value, currency=currency, raw=str(raw))
    return parse_price(str(raw))


def price_from_meta(html: str, *, default_currency: str = "USD") -> Price:
    """Last-resort price scrape from meta tags and inline JSON.

    Plenty of product pages ship a Product JSON-LD block with no price in it --
    the price arrives later from an API call -- but still expose it in
    ``og:price:amount`` or a nearby JSON blob for their own analytics.
    """
    # <meta> tags live in <head>; avoid scanning multi-MB bodies unless needed.
    end = _HEAD_END.search(html)
    head = html[:end.start()] if end is not None else html
    cur_m = _META_CURRENCY.search(head)
    if cur_m is None and end is not None and ("priceCurrency" in html or "price:currency" in html):
        cur_m = _META_CURRENCY.search(html)
    fallback_cur = str(default_currency or "USD").strip().upper()
    if not re.fullmatch(r"[A-Z]{3}", fallback_cur):
        fallback_cur = "USD"
    currency = cur_m.group(1).upper() if cur_m else fallback_cur
    for i, rx in enumerate(_META_PRICE):
        if i < 3:
            m = rx.search(head)
        else:
            if "itemprop" not in html and "ITEMPROP" not in html:
                continue
            m = rx.search(html)
        if not m:
            continue
        # Through the locale-aware parser (bug 108): float(s.replace(",", ""))
        # read "1.299,00" as 1.299 and "1299,00" as 129900.
        digits = re.sub(r"[^\d.,\u00a0\u202f '\u2019]", "", m.group(1))
        amount = _amount(digits) if digits else None
        if amount is None:
            continue
        if 0 < amount < 1_000_000:
            return Price(amount=amount, currency=currency, raw=m.group(1))
    return Price(currency=currency)


_STALE_AVAILABILITY = {
    "outofstock": "OutOfStock",
    "soldout": "OutOfStock",
    "discontinued": "Discontinued",
}


def _availability_name(raw: Any) -> str:
    """Canonical unavailable state from schema.org or storefront state values."""
    raw = _first(raw)
    if isinstance(raw, dict):
        raw = raw.get("name") or raw.get("value") or raw.get("status")
    if not isinstance(raw, str):
        return ""
    key = re.sub(r"[^a-z]", "", raw.rsplit("/", 1)[-1].lower())
    return _STALE_AVAILABILITY.get(key, "")


def _declared_unavailability(node: dict) -> str:
    """Read explicit stock flags without guessing from a missing offer."""
    if not isinstance(node, dict):
        return ""
    km = _key_map(node)
    for key in ("availability", "availabilitystatus", "stockstatus", "stockstate"):
        stale = _availability_name(km.get(key))
        if stale:
            return stale
    for key in ("canaddtocart", "available", "instock", "orderable", "purchasable", "buyable"):
        value = _first(km.get(key))
        if value is False or (
            isinstance(value, str) and value.strip().lower() in {"0", "false", "no"}
        ):
            return "OutOfStock"
    return ""


def _is_stale_availability(value: str) -> bool:
    return bool(_availability_name(value))


def items_from_html(
    html: str, url: str, source: str = "", *, default_currency: str = "USD"
) -> list[Item]:
    """Extract product/offer records from schema.org JSON-LD.

    Covers the shapes that actually appear in the wild: Product with an offer,
    ItemList of products, and the AggregateOffer variant that marketplaces use
    when several sellers list the same thing.
    """
    items: list[Item] = []
    nodes = [n for n in _iter_ld(html)
             if _types(n) & {"product", "productgroup", "vehicle", "individualproduct"}]
    # The page-global og:price fallback is the SINGLE-PRODUCT-PAGE case: a
    # Product block with no price whose page states one in a meta tag. On a
    # category/ItemList page it stamped that one meta price on EVERY
    # priceless product (bug 59) -- and merge_items would then rank them by
    # a price none of them has.
    page_currency = _page_currency(html) or default_currency
    meta_price = price_from_meta(html, default_currency=page_currency) if len(nodes) == 1 else None
    for node in nodes:
        offer = _first(node.get("offers")) or {}
        if not isinstance(offer, dict):
            offer = {}
        price = price_from_offer(offer, default_currency=page_currency)
        if price.amount is None and meta_price is not None:
            price = meta_price

        brand = node.get("brand")
        if isinstance(brand, dict):
            brand = brand.get("name", "")
        # schema.org allows arrays anywhere; a LIST here crashed the whole
        # page's extraction on one malformed listing (bug 58).
        rating_node = _first(node.get("aggregateRating")) or {}
        if not isinstance(rating_node, dict):
            rating_node = {}
        seller = offer.get("seller")
        if isinstance(seller, dict):
            seller = seller.get("name", "")

        image = _first(node.get("image")) or ""
        if isinstance(image, dict):
            image = image.get("url", "")

        # The item's OWN url, absolute (bug 114: a relative offers.url shipped
        # as "/p/123" and a list as "['https://...']"); the page url only when
        # the node has none. Identity sees the page url only on a single-
        # product page (bug 115: every node on a /dp/ page inherited the
        # page's ASIN and all GTIN-less products merged into one).
        own = _item_url(_first(offer.get("url")) or _first(node.get("url")) or "", url)
        it = Item(
            title=str(node.get("name") or "")[:400],
            url=own or url,
            price=price,
            brand=str(brand or "")[:120],
            seller=str(seller or "")[:120],
            availability=(
                _declared_unavailability(node)
                or _declared_unavailability(offer)
                or str(offer.get("availability") or "").rsplit("/", 1)[-1]
            ),
            condition=str(offer.get("itemCondition") or "").rsplit("/", 1)[-1],
            image=str(image)[:500],
            source=source,
            identity=identity_for(
                gtin=str(node.get("gtin13") or node.get("gtin14") or node.get("gtin")
                         or node.get("gtin12") or node.get("gtin8") or ""),
                # mpn is manufacturer-scoped (a weaker key); a retailer sku is
                # NOT a cross-site key at all and no longer feeds identity
                # (bug 56 -- two sellers' unrelated "ITEM-0001" rows merged).
                mpn=str(node.get("mpn") or ""),
                brand=str(brand or ""),
                title=str(node.get("name") or ""),
                url=own or (url if len(nodes) == 1 else ""),
            ),
        )
        try:
            if rating_node.get("ratingValue"):
                it.rating = float(rating_node["ratingValue"])
            if rating_node.get("reviewCount") or rating_node.get("ratingCount"):
                it.reviews = int(rating_node.get("reviewCount") or rating_node["ratingCount"])
        except (TypeError, ValueError):
            pass
        if it.title:
            items.append(it)
    return items


def _item_url(raw: Any, page: str) -> str:
    """``raw`` resolved against the page, or "" when it is not an http(s) url."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    u = urllib.parse.urljoin(page, raw.strip())
    return u if u.lower().startswith(("http://", "https://")) else ""


# ── identity resolution ──────────────────────────────────────────────────────

_ASIN_RE = re.compile(r"/(?:dp|gp/product)/([A-Z0-9]{10})", re.I)
_STOP = {
    "the", "and", "for", "with", "new", "best", "buy", "official", "genuine",
    "free", "shipping", "sale", "deal", "in", "of", "a", "to",
}


#: A model code: letters and digits mixed. "wh-1000xm5" tokenises to "wh" +
#: "1000xm5"; the second half is the part that is the same on every site that
#: sells it. Two characters is the floor because plenty of real model codes are
#: that short -- the Logitech MX Master *3S*, the Sony WH-1000X*M4*.
_MODEL_RE = re.compile(r"^(?=.*[a-z])(?=.*\d)[a-z0-9]{2,}$")

#: Retailer and boilerplate words that leak in from page titles and would
#: otherwise make the same product hash differently per site.
_SITE_WORDS = {
    "amazon", "walmart", "target", "ebay", "bestbuy", "newegg", "costco",
    "com", "www", "shop", "store", "online", "usa", "us",
}


#: Unit/spec tokens that look like model codes (letters+digits) but name a
#: capacity, size, frequency or count -- "128gb", "8k", "1080p", "5ghz". They
#: are exactly what differs between variants of ONE product and what is
#: shared between DIFFERENT products, so they must never be the join key
#: (bug 57: "iPhone 15 Pro 128GB" and "iPhone 15 Pro Max 128GB" both hashed
#: to model:128gb). "3s"/"1000xm5" carry no unit and stay model codes.
_UNIT_TOKEN_RE = re.compile(
    r"^\d+(?:gb|tb|mb|kb|mah|wh|kwh|hz|khz|mhz|ghz|mm|cm|km|in|inch|ft|oz|lb|lbs"
    r"|kg|mg|ml|pcs|pk|ct|mp|mpx|dpi|fps|k|p|x)$"
)


#: Words that, directly after a model code, name a DIFFERENT product:
#: "S23" vs "S23 Ultra", "A54" vs "A54 Plus".
_VARIANT_WORDS = {"pro", "max", "ultra", "plus", "mini", "lite", "fe", "neo", "air", "xl", "edge"}


def _gtin_check_ok(g: str) -> bool:
    """GS1 mod-10 check digit (bug 112): an all-zero placeholder or a
    truncated SKU number is not a globally unique key."""
    if len(set(g)) == 1:
        return False
    body = [int(c) for c in g[:-1]]
    total = sum(d * (3 if i % 2 == 0 else 1) for i, d in enumerate(reversed(body)))
    return (10 - total % 10) % 10 == int(g[-1])


def identity_for(*, gtin: str = "", mpn: str = "", brand: str = "", title: str = "", url: str = "") -> str:
    """A cross-site join key for one physical product.

    Strongest evidence first: a real GTIN/MPN, then a marketplace's own product
    id, then the model code, then a normalized word slug.

    The model-code rule does the real work. The same headphones are titled six
    different ways across six sites -- "Sony WH-1000XM5 Premium Noise
    Cancelling Wireless...", "Sony WH-1000XM5 The Best Wireless... Black",
    "Sony WH-1000XM5 Bluetooth Wireless Noise-Canceling..." -- and a slug built
    from those words hashes differently every time. The token "1000xm5" is in
    all of them and in nothing else, so keying on it collapses them correctly
    where a word slug cannot.
    """
    # A GTIN is 8-14 DIGITS (GTIN-8/12/13/14); anything else in this slot is
    # not the globally unique key it was being treated as (bug 56).
    g = _NON_DIGITS_RE.sub("", gtin or "")
    if (g.isdigit() and 8 <= len(g) <= 14 and g == _NON_ALNUM_RE.sub("", gtin or "")
            and _gtin_check_ok(g)):
        return f"gtin:{g}"
    m = _ASIN_RE.search(url or "")
    if m:
        return f"asin:{m.group(1).upper()}"
    p = _NON_ALNUM_RE.sub("", mpn or "").lower()
    if len(p) >= 4 and any(ch.isdigit() for ch in p):
        return f"mpn:{p}"

    words = [w for w in _WORD_ALNUM_RE.findall(f"{brand} {title}".lower())
             if w not in _STOP and w not in _SITE_WORDS]

    models = [i for i, w in enumerate(words) if _MODEL_RE.match(w) and not _UNIT_TOKEN_RE.match(w)]
    if models:
        # The FIRST such token, in title order -- not the longest. Titles put
        # the model code right after the brand and push spec tokens to the tail,
        # so "Logitech MX Master 3S, Wireless Mouse, 8K DPI" and "Logitech MX
        # Master 3S - Performance Wireless Mouse" agree on "3s" but disagree on
        # which token is longest ("8k" appears in only one of them).
        i = models[0]
        # A variant word right after the model code is part of the key
        # (bug 113): "Galaxy S23" and "Galaxy S23 Ultra" are two products
        # with two prices, and both were model:s23.
        variants = sorted(w for w in words[i + 1:i + 3] if w in _VARIANT_WORDS)
        return "model:" + "+".join([words[i], *variants])

    # Numeric tokens survive whatever their length: a bare "15" is the
    # generation that separates iPhone 14 Pro from 15 Pro (bug 57b).
    keep = [w[:40] for w in words if len(w) >= 3 or w.isdigit()][:6]
    return "slug:" + "-".join(sorted(keep)) if keep else ""


# ── detail-page offers from embedded state and visible price DOM ─────────────
# Real retail detail pages frequently ship no Product JSON-LD and no og:price:
# the buybox price lives in price-class markup or in a hydration state blob.
# Everything below is site-agnostic and anchored on two gates before any price
# is believed: the URL/meta says one-product detail page, and the candidate's
# own title matches the page title (so a related-items carousel never lends
# its price to the product on the page).

_DETAIL_MAX_HTML = 8 * 1024 * 1024
_DETAIL_MAX_SOURCES = 24
_DETAIL_MAX_DEPTH = 24
_DETAIL_MAX_VISITS = 80_000
_DETAIL_MAX_CANDIDATES = 64
_DETAIL_MAX_ITEMS = 10
_DETAIL_MIN_JSON = 32

_DETAIL_STRONG_MARKERS = (
    "/dp/", "/gp/product/", "/ip/", "/itm/", "/-/a-", "/product/", "/products/",
    "/produkt/", "/produkte/", "/produit/", "/producto/", "/prodotto/",
    "/artikeldetails/", "/item/", "/pdp/", "/offersofproduct/",
)
_DETAIL_WEAK_MARKERS = ("/p/", "/pd/", "/buy/", "/shop/", "/artikel/", "/site/", "/a/")
_DETAIL_NON_PRODUCT = (
    "/s?", "/search", "/b/", "/category", "/categories", "/collections", "/browse",
    "/suche", "/produktsuche", "/recherche", "/buscar", "/liste/", "/cat/",
    "/kategorie/", "/productcategory", "/cart", "/checkout", "/wishlist",
)
_DETAIL_ID_PATH = re.compile(r"(?:\d{5,}|\bA-\d{4,}|\d{6,}\.html?$)", re.I)
_DETAIL_MIXED_ID = re.compile(
    r"(?<![a-z0-9])(?=[a-z0-9-]{6,}(?:/|$))(?=[a-z0-9-]*[a-z])"
    r"(?=[a-z0-9-]*\d[a-z0-9-]*\d[a-z0-9-]*\d[a-z0-9-]*\d)[a-z0-9-]+(?=/|$)",
    re.I,
)
_OG_PRODUCT = re.compile(r'<meta[^>]+(?:property|name)=["\']og:type["\'][^>]*>', re.I)
_OG_CONTENT = re.compile(r'content=["\']([^"\']+)["\']', re.I)

_DETAIL_STOP = frozenset(_STOP | _SITE_WORDS | {
    "www", "amazon", "walmart", "target", "mediamarkt", "bestbuy", "ebay",
    "de", "en", "uk", "eu", "eur", "usd", "gbp", "preis", "price", "prices",
    "angebot", "offer", "offers", "gmbh", "ltd", "inc", "llc", "shop",
})
_H1_RE = re.compile(r"<h1\b[^>]*>(.*?)</h1\s*>", re.I | re.S)

_PRICE_KEY_ORDER = (
    "price", "pricestring", "currentprice", "saleprice", "finalprice", "offerprice",
    "sellingprice", "buynowprice", "lowprice", "minprice", "formattedprice",
    "formattedcurrentprice", "displayprice", "priceformatted", "highprice",
)
_PRICE_CONTAINER_KEYS = ("priceinfo", "pricing", "pricedetails", "prices", "pricespecification")
_OFFER_KEYS = ("offers", "offer", "aggregateoffer")
_PRICE_VALUE_KEYS = (
    "price", "pricestring", "value", "amount", "amountinclusive", "currentprice", "current",
    "finalprice", "saleprice", "lowprice", "minprice", "formatted",
    "formattedcurrentprice", "formattedprice", "priceformatted",
)
_CUR_FIELD_KEYS = ("pricecurrency", "currency", "currencycode")
_OFFER_TYPES = frozenset({"offer", "aggregateoffer"})
_PRODUCT_TYPES = frozenset({"product", "productgroup", "individualproduct", "vehicle"})
_TITLE_KEYS = ("name", "title", "productname", "producttitle", "displayname")
# Parent keys whose subtree describes other products, never the detail page's
# own offer. Applies to key shapes across storefronts, not merchant identities.
_UNRELATED_STATE_KEYS = frozenset({
    "related", "relateditems", "relatedproducts", "recommendations", "recommended",
    "recommendeditems", "recommendedproducts", "carousel", "carousels", "similar",
    "similaritems", "similarproducts", "sponsored", "crosssell", "upsell", "alsobought",
    "bundle", "bundles", "comparison", "searchresults", "productgrid", "listinggrid",
})
_UNRELATED_STATE_MARKERS = (
    "related", "recommend", "carousel", "similar", "sponsored", "crosssell", "upsell", "alsobought",
)


def _valid_iso_cur(raw: Any) -> str:
    s = str(raw or "").strip().upper()
    return s if re.fullmatch(r"[A-Z]{3}", s) else ""


def _key_map(d: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        nk = _norm(k)
        if nk not in out:
            out[nk] = v
    return out


def _cur_hint(d: dict, km: dict | None = None) -> str:
    km = km if km is not None else _key_map(d)
    for ck in _CUR_FIELD_KEYS:
        cur = _valid_iso_cur(_first(km.get(ck)))
        if cur:
            return cur
    sym = km.get("currencysymbol")
    if isinstance(sym, str) and sym.strip():
        s = sym.strip()
        if s != "$":
            return _sym_currency(s)
    return ""


def _clean_text(raw: Any, limit: int = 400) -> str:
    if not isinstance(raw, str):
        return ""
    s = re.sub(r"\s+", " ", html_mod.unescape(re.sub(r"<[^>]+>", " ", raw))).strip()
    return s[:limit]


def _detail_title_text(html: str, title: str) -> str:
    t = _clean_text(title, 300) if title else ""
    if not t:
        t = title_of(html)
    if not t:
        m = _H1_RE.search(html[:2_000_000])
        if m:
            t = _clean_text(m.group(1), 300)
    return t


def _has_detail_id(path: str) -> bool:
    return bool(_DETAIL_ID_PATH.search(path) or _DETAIL_MIXED_ID.search(path))


def _is_detail_context(url: str, html: str) -> bool:
    head_end = _HEAD_END.search(html)
    head = html[:head_end.start()] if head_end is not None else html[:300_000]
    for m in _OG_PRODUCT.finditer(head):
        cm = _OG_CONTENT.search(m.group(0))
        if cm and cm.group(1).lower().startswith("product"):
            return True
    if not url:
        return False
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    path = parts.path.lower()
    query = parts.query.lower()
    if len(path) <= 8 and not _has_detail_id(path):
        return False
    if any(h in path for h in _DETAIL_NON_PRODUCT):
        return False
    if any(mk in path for mk in _DETAIL_STRONG_MARKERS):
        return True
    if any(mk in path for mk in _DETAIL_WEAK_MARKERS) and _has_detail_id(path):
        return True
    if _has_detail_id(path):
        return True
    return bool(re.search(r"(?:productid|sku|itemid)=\w{4,}", query))


def _title_match(cand: str, page_title: str) -> bool:
    """Does ``cand`` name the product named by ``page_title``?

    Matches on a shared distinctive prefix, or substantial overlap of
    non-stopword tokens (so minor retailer suffixes and word order differ
    without letting "Sony WH-1000XM5 Carrying Case" pass for the headphones).
    """
    if not cand or not page_title:
        return False
    c_toks = list(dict.fromkeys(w for w in re.findall(r"[^\W_]+", cand.lower())
                                if w not in _DETAIL_STOP))[:30]
    p_all = re.findall(r"[^\W_]+", page_title.lower())
    if not c_toks or not p_all:
        return False
    c_join = re.sub(r"[^a-z0-9]", "", cand.lower())
    p_join = re.sub(r"[^a-z0-9]", "", page_title.lower())
    if len(c_join) >= 8 and c_join[:32] in p_join:
        return True
    p_toks = set(p_all)
    common = sum(1 for t in c_toks if t in p_toks or (len(t) >= 5 and t in p_join))
    if len(c_toks) <= 3:
        return common == len(c_toks)
    return common >= 2 and common / len(c_toks) >= 0.65


def _coerce_embedded_price(v: Any, cur_hint: str, default_currency: str,
                          depth: int = 0) -> Price:
    """A numeric, display-string or nested ``{value/amount/price}`` price."""
    default_cur = _valid_iso_cur(default_currency) or "USD"
    cur = _valid_iso_cur(cur_hint) or default_cur
    if isinstance(v, bool) or v is None:
        return Price(currency=default_cur)
    if isinstance(v, (int, float)):
        f = float(v)
        if 0 < f < 10_000_000:
            return Price(amount=f, currency=cur, raw=str(v))
        return Price(currency=cur)
    if isinstance(v, str):
        s = v.strip()
        if not s or len(s) > 80 or s.startswith(("http", "{", "[")):
            return Price(currency=cur)
        p = parse_price(s)
        if p.amount is not None and 0 < p.amount < 10_000_000:
            return Price(amount=p.amount, currency=p.currency or cur, raw=s)
        digits = re.sub(r"[^\d.,\u00a0\u202f ']", "", s)
        amt = _amount(digits) if digits else None
        if amt is not None and 0 < amt < 10_000_000:
            return Price(amount=amt, currency=cur, raw=s)
        return Price(currency=cur)
    if isinstance(v, dict) and depth < 5:
        km = _key_map(v)
        sub_cur = _cur_hint(v, km) or cur
        for pk in _PRICE_VALUE_KEYS:
            if pk in km and km[pk] is not None:
                got = _coerce_embedded_price(km[pk], sub_cur, default_cur, depth + 1)
                if got.amount is not None:
                    return got
    return Price(currency=cur)


def _embedded_price(d: dict, default_currency: str, depth: int = 0) -> Price:
    """Price from an Offer, AggregateOffer or product-ish dict, following
    ``offers``/``offer`` and nested ``priceInfo``/``priceSpecification`` shapes."""
    if not isinstance(d, dict) or depth > 5:
        return Price(currency=default_currency)
    km = _key_map(d)
    cur = _cur_hint(d, km) or default_currency
    for ok in _OFFER_KEYS:
        ov = km.get(ok)
        offers = ov if isinstance(ov, list) else [ov]
        for one in offers[:8]:
            if isinstance(one, dict):
                got = _embedded_price(one, cur, depth + 1)
                if got.amount is not None:
                    return got
    for pk in _PRICE_KEY_ORDER:
        if pk in km and km[pk] is not None:
            got = _coerce_embedded_price(km[pk], cur, default_currency, depth)
            if got.amount is not None:
                return got
    for ck in _PRICE_CONTAINER_KEYS:
        cv = km.get(ck)
        items = cv if isinstance(cv, list) else [cv]
        for one in items[:5]:
            if isinstance(one, dict):
                got = _embedded_price(one, cur, depth + 1)
                if got.amount is not None:
                    return got
    return Price(currency=cur)


def _node_title(node: dict, is_offer: bool) -> str:
    km = _key_map(node)
    for nk in _TITLE_KEYS:
        v = _first(km.get(nk))
        if isinstance(v, dict):
            v = v.get("text") or v.get("name") or v.get("value")
        t = _clean_text(v)
        if t and not t.lower().startswith(("http://", "https://")):
            return t
    if is_offer:
        for ik in ("itemOffered", "item_offered", "item"):
            sub = km.get(_norm(ik))
            if isinstance(sub, dict):
                t = _node_title(sub, False)
                if t:
                    return t
    return ""


def _brand_of(node: dict) -> str:
    b = _first(node.get("brand")) or node.get("manufacturer")
    if isinstance(b, dict):
        b = b.get("name")
    return _clean_text(b, 120) if isinstance(b, str) else ""


def _embedded_items(html: str, url: str, page_title: str, default_currency: str,
                    source: str) -> list[Item]:
    from .net.embedded import _SKIP_KEYS, _sources

    found: list[Item] = []
    seen_keys: set[tuple] = set()
    visits = 0
    candidates = 0

    for _label, root in _sources(html[:_DETAIL_MAX_HTML],
                                 min_json_bytes=_DETAIL_MIN_JSON,
                                 max_sources=_DETAIL_MAX_SOURCES):
        stack: list[tuple[Any, int, bool, str]] = [(root, 0, False, "")]
        while stack:
            node, depth, unrelated, inherited_availability = stack.pop()
            visits += 1
            if visits > _DETAIL_MAX_VISITS or len(found) >= _DETAIL_MAX_ITEMS:
                break
            if depth > _DETAIL_MAX_DEPTH or unrelated:
                continue
            if isinstance(node, list):
                for child in reversed(node[:200]):
                    if isinstance(child, (dict, list)):
                        stack.append((child, depth + 1, False, inherited_availability))
                continue
            if not isinstance(node, dict):
                continue

            types = _types(node)
            is_prod = bool(types & _PRODUCT_TYPES)
            is_offer = bool(types & _OFFER_TYPES)
            needs_km = is_prod or is_offer or any(
                k in node for k in ("offers", "offer", "name", "title")
            ) or any(_norm(k) in _TITLE_KEYS or _norm(k) in _PRICE_KEY_ORDER for k in node)
            km = _key_map(node) if needs_km else {}
            name = _node_title(node, is_offer) if km else ""

            offerish = ("offers" in km or "offer" in km or "aggregateoffer" in km)
            priceish = offerish or any(pk in km for pk in _PRICE_KEY_ORDER) \
                or any(ck in km for ck in _PRICE_CONTAINER_KEYS)
            # Stock flags inherit only from product/offer containers. A wrapper's
            # unrelated filter flag must not override a live nested offer.
            node_availability = inherited_availability
            if is_prod or is_offer or offerish:
                node_availability = _declared_unavailability(node) or inherited_availability
            # A named product/offer that is NOT this page's product owns its
            # subtree: its offers and prices belong to that other product.
            if name and (is_prod or offerish or priceish) and not _title_match(name, page_title):
                if is_prod or offerish or (name and priceish):
                    continue

            item_price = None
            matched = bool(name and _title_match(name, page_title))
            bare_offer = (not name and (is_offer or offerish))
            if (is_prod or is_offer or priceish) and (matched or bare_offer):
                candidates += 1
                if candidates <= _DETAIL_MAX_CANDIDATES:
                    p = _embedded_price(node, default_currency)
                    if p.amount is not None and (name or page_title):
                        if matched or bare_offer:
                            item_price = (name or page_title, p)
            if item_price is not None:
                title_out, p = item_price
                own = _item_url(_first(node.get("url")), url)
                offer = _first(node.get("offers"))
                if not isinstance(offer, dict):
                    offer = node if is_offer else {}
                brand = _brand_of(node)
                img = _first(node.get("image"))
                if isinstance(img, dict):
                    img = img.get("url") or img.get("contentUrl") or ""
                gtin = str(_first(node.get("gtin13") or node.get("gtin14") or node.get("gtin")
                                  or node.get("upc")) or "")
                mpn = str(_first(node.get("mpn")) or "")
                ident = identity_for(gtin=gtin, mpn=mpn, brand=brand,
                                     title=title_out, url=own or url)
                key = (ident or title_out.lower(), round(p.amount, 4), p.currency)
                if key not in seen_keys:
                    seen_keys.add(key)
                    seller = offer.get("seller")
                    if isinstance(seller, dict):
                        seller = seller.get("name", "")
                    found.append(Item(
                        title=title_out[:400],
                        url=own or url,
                        price=p,
                        brand=brand,
                        seller=_clean_text(seller, 120) if isinstance(seller, str) else "",
                        availability=(
                            _declared_unavailability(offer)
                            or str(offer.get("availability") or "").rsplit("/", 1)[-1][:80]
                            or node_availability
                        ),
                        condition=str(offer.get("itemCondition") or offer.get("condition") or "").rsplit("/", 1)[-1][:80],
                        image=_clean_text(img, 500) if isinstance(img, str) else "",
                        source=source,
                        identity=ident,
                    ))

            pushed = 0
            for k, v in node.items():
                ks = str(k)
                if ks in _SKIP_KEYS or _TRACKING.search(ks):
                    continue
                if ks in ("offers", "offer"):
                    # Offer subtrees were already read into this node's price.
                    if item_price is None and isinstance(v, (dict, list)):
                        stack.append((v, depth + 1, False, node_availability))
                    continue
                normalized_key = _norm(ks)
                child_unrelated = (
                    normalized_key in _UNRELATED_STATE_KEYS
                    or any(marker in normalized_key for marker in _UNRELATED_STATE_MARKERS)
                )
                if isinstance(v, dict):
                    stack.append((v, depth + 1, child_unrelated, node_availability))
                    pushed += 1
                elif isinstance(v, list):
                    stack.append((v, depth + 1, child_unrelated, node_availability))
                    pushed += 1
                if pushed >= 80:
                    break
        if len(found) >= _DETAIL_MAX_ITEMS or visits > _DETAIL_MAX_VISITS:
            break
    return found[:_DETAIL_MAX_ITEMS]


#: Ancestors/regions that hold other products or chrome rather than the page's offer.
_DOM_BAD_CTX = re.compile(
    r"(?:carousel|related|recommend|similar|sponsored|also[-_ ]?bought|alsobought|"
    r"cross[-_ ]?sell|upsell|bundle|footer|header|search[-_ ]?results|product[-_ ]?grid|"
    r"listing[-_ ]?grid|widget|comparison)", re.I,
)
_DOM_BAD_PRICE = re.compile(
    r"(?:shipping|delivery|list[-_ ]?price|was[-_ ]?price|original[-_ ]?price|compare[-_ ]?at|"
    r"strike|saving|discount|installment|monthly|per[-_ ]?month|rrp|symbol|fraction|whole|pricing)", re.I,
)
_SEMANTIC_PRICE_CLS = re.compile(
    r"(?:^|[\s_\-])(?:[\w\-]*?)?price(?:s)?(?:$|[\s_\-])|price(?:value|block|now|box)", re.I,
)
_CUR_ATTRS = ("data-currency-code", "data-currency", "currency", "itemprop")


def _dom_currency(node: Any, default_currency: str) -> str:
    cur = node
    for _ in range(5):
        if cur is None:
            break
        attrs = getattr(cur, "attributes", None) or {}
        for ak in _CUR_ATTRS:
            if ak == "itemprop":
                if attrs.get("itemprop") == "priceCurrency":
                    v = _valid_iso_cur(attrs.get("content") or attrs.get("value"))
                    if v:
                        return v
                continue
            v = _valid_iso_cur(attrs.get(ak))
            if v:
                return v
        cur = getattr(cur, "parent", None)
    try:
        sib = node.parent.css_first('[itemprop="priceCurrency"]') if node.parent is not None else None
        if sib is not None:
            v = _valid_iso_cur(sib.attributes.get("content") or sib.text())
            if v:
                return v
    except Exception:
        pass
    return default_currency


def _in_non_main_region(node: Any) -> bool:
    cur = node
    for _ in range(10):
        if cur is None:
            break
        tag = (getattr(cur, "tag", "") or "").lower()
        if tag in ("aside", "header", "footer", "nav"):
            return True
        attrs = getattr(cur, "attributes", None) or {}
        blob = f"{attrs.get('id', '')} {attrs.get('class', '')} {attrs.get('data-testid', '')}"
        if blob.strip() and (_DOM_BAD_CTX.search(blob) or re.search(r"(?:^|\s)(?:menu|nav)(?:\s|$)", blob, re.I)):
            return True
        cur = getattr(cur, "parent", None)
    return False


def _price_from_text(raw: str, currency: str, default_currency: str) -> Price:
    txt = re.sub(r"\s+", " ", raw or "").strip()
    if not txt or len(txt) > 120:
        return Price()
    p = parse_price(txt)
    if p.amount is not None and 0 < p.amount < 10_000_000:
        # A bare currency code on the element (data-currency=EUR) overrides USD default
        # only when text itself carried no currency code/symbol of its own.
        has_sym = bool(re.search(r"[$€£¥₹₩₺₽]|\b(?:USD|EUR|GBP|CHF)\b", txt, re.I))
        cur = p.currency if has_sym else (_valid_iso_cur(currency) or default_currency)
        return Price(amount=p.amount, currency=cur or p.currency, raw=txt[:80])
    digits = re.sub(r"[^\d.,\u00a0\u202f ']", "", txt)
    amt = _amount(digits) if digits else None
    if amt is not None and 0 < amt < 10_000_000:
        return Price(amount=amt, currency=_valid_iso_cur(currency) or default_currency, raw=txt[:80])
    return Price()


def _price_from_visible_dom(html: str, default_currency: str) -> Price:
    default_cur = _valid_iso_cur(default_currency) or "USD"
    try:
        from selectolax.parser import HTMLParser
    except Exception:
        return Price()
    try:
        tree = HTMLParser(html[:_DETAIL_MAX_HTML])
    except Exception:
        return Price()

    groups = (
        ("itemprop", "[itemprop='price']"),
        ("aprice", ".a-price"),
        ("dataprice", "[data-price]"),
        ("ids", "#priceblock_ourprice, #priceblock_dealprice"),
        ("cls", "[class*='price'], [id*='price']"),
    )
    for kind, sel in groups:
        try:
            nodes = tree.css(sel)
        except Exception:
            continue
        checked = 0
        for n in nodes:
            checked += 1
            if checked > 160:
                break
            if _in_non_main_region(n):
                continue
            attrs = n.attributes or {}
            own_id_cls = f"{attrs.get('id', '')} {attrs.get('class', '')}"
            raw = ""
            cur = _dom_currency(n, default_cur)
            if kind == "itemprop":
                raw = attrs.get("content") or n.text()
            elif kind == "aprice":
                if _DOM_BAD_PRICE.search(own_id_cls):
                    continue
                off = n.css_first(".a-offscreen")
                if off is not None and off.text().strip():
                    raw = off.text()
                else:
                    whole = n.css_first(".a-price-whole")
                    frac = n.css_first(".a-price-fraction")
                    if whole is not None:
                        w_txt = whole.text().strip().rstrip(".,")
                        f_txt = frac.text().strip() if frac is not None else ""
                        raw = f"{w_txt}.{f_txt}" if f_txt else w_txt
                    else:
                        raw = n.text()
            elif kind == "dataprice":
                if _DOM_BAD_PRICE.search(own_id_cls):
                    continue
                raw = attrs.get("data-price") or n.text()
            else:
                if _DOM_BAD_PRICE.search(own_id_cls) or not _SEMANTIC_PRICE_CLS.search(own_id_cls):
                    continue
                raw = attrs.get("content") or n.text()
            p = _price_from_text(raw, cur, default_cur)
            if p.amount is not None:
                return p
    return Price(currency=default_cur)


def embedded_items_from_html(
    html: str,
    url: str,
    title: str = "",
    default_currency: str = "USD",
    source: str = "",
) -> list[Item]:
    """Product offers from a detail page's embedded JSON state (``__NEXT_DATA__``,
    ``__PRELOADED_STATE__``, JSON islands, ``window.__X__`` assignments).

    Reuses :func:`searchio.net.embedded._sources` for script/assignment decoding,
    then walks a bounded slice of the JSON looking for Product/Offer/AggregateOffer
    and product-shaped records with nested ``price``/``priceString`` shapes.
    Returns items only when ``url`` is a detail page and the record's title
    matches the page title (``title`` when given, else ``<title>``/``<h1>``).
    ``verified`` is left False for the marketplace layer to stamp.
    """
    if not html or not url:
        return []
    scan = html[:_DETAIL_MAX_HTML]
    if not _is_detail_context(url, scan):
        return []
    page_title = _detail_title_text(scan, title)
    if not page_title:
        return []
    default_cur = _valid_iso_cur(default_currency) or "USD"
    return _embedded_items(scan, url, page_title, default_cur, source)


def price_from_detail_html(
    html: str,
    url: str = "",
    title: str = "",
    default_currency: str = "USD",
    *,
    skip_embedded: bool = False,
) -> Price:
    """The detail page's OWN price from embedded state or visible/microdata DOM.

    Prefers title-matched embedded Product/Offer prices, then visible price
    elements (``[itemprop=price]``, ``.a-price``/``.a-offscreen``/``.a-price-whole``,
    ``data-price`` and semantic price class/id outside carousels/nav/footer),
    with currency taken from the element/ancestors or ``default_currency``.
    Pass ``skip_embedded=True`` when the caller already ran
    :func:`embedded_items_from_html` to avoid re-scanning multi-MB HTML twice.
    """
    default_cur = _valid_iso_cur(default_currency) or "USD"
    if not html:
        return Price(currency=default_cur)
    scan = html[:_DETAIL_MAX_HTML]
    if not _is_detail_context(url, scan):
        return Price(currency=default_cur)
    if not skip_embedded:
        page_title = _detail_title_text(scan, title)
        if page_title:
            items = embedded_items_from_html(scan, url, title=page_title,
                                             default_currency=default_cur)
            unavailable = False
            for it in items:
                if it.price.amount is not None:
                    if _is_stale_availability(it.availability):
                        unavailable = True
                    else:
                        return it.price
            if unavailable:
                # A historical/display price on an unavailable product is not a
                # buyable offer; do not rediscover it through a weaker DOM fallback.
                return Price(currency=default_cur)
    dom_price = _price_from_visible_dom(scan, default_cur)
    if dom_price.amount is not None:
        return dom_price
    return Price(currency=default_cur)


def extract_detail_page(
    html: str,
    url: str,
    *,
    title: str = "",
    default_currency: str = "USD",
    source: str = "",
) -> dict[str, Any]:
    """Single-pass detail-page extraction: JSON-LD, embedded state, meta, and DOM
    price without re-scanning multi-MB HTML or double-running embedded extraction."""
    default_cur = _valid_iso_cur(default_currency) or "USD"
    jsonld_items = items_from_html(html, url, source=source, default_currency=default_cur)
    if any(it.price.amount is not None for it in jsonld_items):
        return {"stage": "jsonld", "items": jsonld_items, "price": Price(currency=default_cur)}
    embedded_items = embedded_items_from_html(
        html, url, title=title, default_currency=default_cur, source=source
    )
    if any(it.price.amount is not None for it in embedded_items):
        return {"stage": "embedded", "items": embedded_items, "price": Price(currency=default_cur)}
    meta_price = price_from_meta(html, default_currency=default_cur)
    if meta_price.amount is not None:
        return {"stage": "meta", "items": [], "price": meta_price}
    dom_price = price_from_detail_html(
        html, url, title=title, default_currency=default_cur, skip_embedded=True
    )
    if dom_price.amount is not None:
        return {"stage": "detail_page", "items": [], "price": dom_price}
    return {"stage": "none", "items": [], "price": Price(currency=default_cur)}


def extract_passages(
    text: str,
    query: str,
    *,
    max_chars: int = 1500,
    max_passages: int = 4,
) -> str:
    """BM25-weighted query-focused passage extraction for one-shot agent reads.

    Splits ``text`` into natural paragraph chunks, scores each against the
    distinctive terms in ``query`` (with exact phrase and compact model-code
    bonuses), and returns the top-scoring passages in document order within
    ``max_chars``.
    """
    if not text or not text.strip():
        return ""
    if len(text) <= max_chars:
        return text.strip()
    import math
    from .fuse import _CODE_COMPACT, _bm25_tokens, _fold_ascii

    q_terms = list(dict.fromkeys(_bm25_tokens(query)))
    if not q_terms:
        return text.strip()[:max_chars]
    q_fold = " ".join(_fold_ascii(query).split())
    q_codes = [
        _CODE_COMPACT.sub("", t)
        for t in q_terms
        if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)
    ]

    # Split into paragraph chunks (grouping very short headings with the next para)
    raw_paras = [p.strip() for p in _PARA_SPLIT_RE.split(text) if p.strip()]
    chunks: list[str] = []
    pending_head = ""
    for p in raw_paras:
        if len(p) < 80 and (p.startswith("#") or not pending_head):
            pending_head = f"{pending_head}\n{p}".strip() if pending_head else p
            continue
        if pending_head:
            chunks.append(f"{pending_head}\n\n{p}")
            pending_head = ""
        else:
            chunks.append(p)
    if pending_head:
        chunks.append(pending_head)
    if not chunks:
        return text.strip()[:max_chars]

    q_terms_set = frozenset(q_terms)
    n = len(chunks)
    df: dict[str, int] = {}
    tok_lists: list[list[str]] = []
    for ch in chunks:
        toks = _bm25_tokens(ch)
        tok_lists.append(toks)
        for t in set(toks):
            if t in q_terms_set:
                df[t] = df.get(t, 0) + 1
    avg_len = max(sum(len(tl) for tl in tok_lists) / n, 1.0)

    scored: list[tuple[float, int, str]] = []
    for idx, (ch, toks) in enumerate(zip(chunks, tok_lists)):
        tf_map: dict[str, int] = {}
        for w in toks:
            tf_map[w] = tf_map.get(w, 0) + 1
        sc = 0.0
        for term in q_terms:
            tf = tf_map.get(term, 0)
            if tf <= 0:
                continue
            idf = math.log(1.0 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
            sc += idf * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * len(toks) / avg_len))
        ch_fold = _fold_ascii(ch)
        if len(q_terms) >= 2 and q_fold in ch_fold:
            sc *= 1.35
        if q_codes and any(c in _CODE_COMPACT.sub("", ch_fold) for c in q_codes):
            sc += 1.2
        # Mild lead-paragraph prior
        if idx == 0:
            sc += 0.15
        scored.append((sc, idx, ch))

    scored.sort(key=lambda r: (-r[0], r[1]))
    chosen: list[tuple[int, str]] = []
    used = 0
    for sc, idx, ch in scored:
        if len(chosen) >= max_passages:
            break
        if sc <= 0 and chosen:
            break
        piece = ch if len(ch) <= max_chars - used else ch[: max(0, max_chars - used - 1)].rstrip() + "…"
        if not piece or len(piece) < 20:
            continue
        chosen.append((idx, piece))
        used += len(piece) + 5
        if used >= max_chars:
            break
    if not chosen:
        return text.strip()[:max_chars]
    chosen.sort(key=lambda r: r[0])
    return "\n\n...\n\n".join(ch for _, ch in chosen)[:max_chars]


#: structured_listings: cheap pre-check before any JSON is parsed -- two thirds
#: of pages carry JSON-LD, almost none of it a product.
_LISTING_HINT = re.compile(r'"(?:Product|Car|Vehicle|IndividualProduct|Motorcycle)"')
_LISTING_TYPES = {"product", "car", "vehicle", "individualproduct", "motorcycle"}
_UNITS = {"SMI": "mi", "KMT": "km"}
_MAX_ROWS = 60


def _walk_ld(html: str):
    """Every JSON-LD dict at any depth: listing pages nest their products
    under ``Offer.itemOffered`` or ``ItemList.itemListElement[].item``.
    Walks each blob once (JSON has no cycles); deduping by ``id()`` across
    blobs dropped nodes whose ids a freed earlier blob had used."""
    for blob in _LD_RE.findall(html):
        try:
            stack = [json.loads(blob.strip())]
        except Exception:
            continue
        while stack:
            node = stack.pop()
            if isinstance(node, list):
                stack.extend(reversed(node))
            elif isinstance(node, dict):
                yield node
                stack.extend(reversed([v for v in node.values() if isinstance(v, (dict, list))]))


def _money(p: Price) -> str:
    if p.amount is None:
        return ""
    amt = f"{p.amount:,.0f}" if p.amount == int(p.amount) else f"{p.amount:,.2f}"
    return f"${amt}" if p.currency == "USD" else f"{amt} {p.currency}"


def _ld_row(node: dict, page: str = "") -> tuple[str, str]:
    """(row, key) for one product/vehicle node; key is what proves the
    extracted prose already carries it (its VIN, else its name)."""
    offer = _first(node.get("offers")) or {}
    if not isinstance(offer, dict):
        offer = {}
    miles = node.get("mileageFromOdometer")
    if isinstance(miles, dict):
        v = miles.get("value")
        if str(v).replace(",", "").isdigit():
            v = f"{int(str(v).replace(',', '')):,}"
        miles = f"{v} {_UNITS.get(str(miles.get('unitCode', '')).upper(), '')}".strip() if v else ""
    seller = offer.get("seller") or node.get("seller") or {}
    where = ""
    if isinstance(seller, dict):
        addr = seller.get("address") or {}
        if isinstance(addr, dict):
            where = ", ".join(str(addr.get(k)) for k in ("addressLocality", "addressRegion") if addr.get(k))
        seller = seller.get("name", "")
    miles = str(miles or "")
    if miles.replace(",", "").isdigit():
        miles = f"{int(miles.replace(',', '')):,} mi"
    vin = str(node.get("vehicleIdentificationNumber") or "")
    name = str(node.get("name") or "").strip()
    engine = _pick(node, "vehicleEngine")
    parts = [name, _money(price_from_offer(offer)), miles,
             str(node.get("vehicleTransmission") or ""),
             engine if _ENGINE.fullmatch(engine) and engine.lower() not in name.lower() else "",
             f"VIN {vin}" if vin else "",
             " ".join(x for x in (str(seller or ""), f"({where})" if where else "") if x),
             _item_url(_first(offer.get("url")) or _first(node.get("url")) or "", page)]
    return " | ".join(p for p in parts if p), vin or name


_VIN_KEY = re.compile(r'"vin"\s*:\s*"([A-HJ-NPR-Z0-9]{17})"', re.I)
_DECODER = json.JSONDecoder()


def _pick(d: dict, *keys: str) -> str:
    """The first present value among ``keys``, flattened to text (sites wrap
    a make as ``[{"code": "FORD", "name": "Ford"}]`` as often as ``"Ford"``)."""
    for k in keys:
        v = d.get(k)
        if isinstance(v, list):
            v = v[0] if v else None
        if isinstance(v, dict):
            v = v.get("name") or v.get("value")
        if v not in (None, "", []):
            return str(v)
    return ""


#: listing_generic: a listing record is recognised by its shape -- a JSON
#: object with a name and a price (or a VIN) -- wherever it sits: a ``data-*``
#: attribute or inline script state. No site's markup or key names are known.
# Anchor keys are found by literal search on their tails (``salePrice"``,
# ``VIN"``): any case-insensitive regex over a 2 MB page costs 4-15x more.
_ANCHOR_TAILS = ('rice"', 'RICE"', 'vin"', 'Vin"', 'VIN"', 'ionNumber"')
# A price OBJECT under a GraphQL-style key (``"pricing({\"storeId\":1})":``)
# has no fixed tail; its head is enough to find the item around it.
_ANCHOR_HEADS = ('"pricing', '"Pricing')
_COLON = re.compile(r'"\s*:')
_DATA_ATTR = re.compile(r'data-[\w-]+=(?:"(\{[^"]{20,}\})"|\'(\{[^\']{20,}\})\')')
_MAX_ANCHORS = 600


@functools.lru_cache(maxsize=4096)
def _norm(k: str) -> str:
    return k.lower().replace("_", "").replace("-", "")


#: Stems _field matches as key suffixes (``salePrice`` -> price); exact
#: matches need no list.
_SUFFIX_STEMS = frozenset(("price", "year", "make", "model", "trim", "mileage", "odometer", "miles",
                           "city", "locality", "state", "region", "dealername", "storename",
                           "sellername", "seller", "dealer", "transmission", "exteriorcolor", "color",
                           "engine", "providername"))
_SUFFIX_LENS = sorted({len(x) for x in _SUFFIX_STEMS})


def _key_index(d: dict) -> dict[str, list[tuple[str, bool]]]:
    """stem -> [(key, exact)] for every key of ``d``, built in one pass so
    each _field lookup is a dict hit rather than a scan of the keys."""
    idx: dict[str, list[tuple[str, bool]]] = {}
    for k in d:
        n = _norm(k)
        idx.setdefault(n, []).append((k, True))
        if n.endswith("name") and len(n) > 4:
            idx.setdefault(n[:-4], []).append((k, True))
        for ln in _SUFFIX_LENS:
            if len(n) > ln and n[-ln:] in _SUFFIX_STEMS:
                idx.setdefault(n[-ln:], []).append((k, False))
    return idx


def _field(d: dict, *stems: str, exact: bool = False, idx: dict | None = None,
           valid: re.Pattern | None = None, skip: re.Pattern | None = None) -> str:
    """The scalar field whose normalised key is a stem, ``<stem>name`` or
    (unless ``exact``) ends in the stem: ``makeName``, ``car_year`` and
    ``salePrice`` all match without knowing whose markup they come from.
    Among matches for the first stem that has any, the longest wins, so a
    record with both a code (``"MUST"``) and a label (``"Mustang"``) reads
    as the label."""
    idx = idx if idx is not None else _key_index(d)
    for stem in stems:
        best = ""
        for k, is_exact in idx.get(stem, ()):
            if is_exact or not exact:
                if isinstance(d[k], bool) or (skip is not None and skip.search(_norm(k))):
                    continue
                v = _pick(d, k)
                if valid is not None and not valid.fullmatch(v.strip()):
                    continue
                # Ties go to the mixed-case label ("Ford" over "FORD").
                if (len(v), not v.isupper()) > (len(best), not best.isupper()) \
                        and not v.startswith(("{", "[")):
                    best = v
        if best:
            return best
    return ""


#: Item names live under these keys; a looser match reads ``countryName``.
_NAME_KEYS = ("name", "title", "productname", "producttitle", "itemname", "itemtitle",
              "displayname", "listingtitle", "headline", "productlabel", "itemlabel")
#: Keys that identify one sellable item.
_ID_KEYS = ("sku", "productid", "itemid", "listingid", "offerid", "gtin", "gtin13", "gtin12",
            "upc", "mpn", "asin", "stocknumber", "stockid", "id")
_ASSET = re.compile(r"(?:image|img|photo|thumb|hero|logo|icon|video|asset"
                    r"|\.(?:jpe?g|png|webp|gif|svg|avif)\b)", re.I)


def _lift(obj: dict) -> dict:
    """``obj`` with its child objects' scalars lifted onto it where it lacks
    them. Normalised stores (GraphQL caches) split one item into children --
    ``identifiers: {productLabel, itemId}``, ``pricing(...): {value: 299}`` --
    and a price object's amount becomes the item's ``price``."""
    out = dict(obj)
    has_price: bool | None = None
    for k, v in obj.items():
        if isinstance(v, list) and v and isinstance(v[0], dict) and _norm(k).startswith("offer"):
            v = v[0]
        if not isinstance(v, dict) or _ASSET.search(k):
            continue
        # schema.org ``offers`` and GraphQL ``pricing(...)`` hold the amount.
        if _norm(k).startswith(("pric", "offer")):
            if has_price is None:
                has_price = "price" in _key_index(out)
            if not has_price:
                amt = _price_of(v)
                if amt:
                    out["price"] = amt
                    has_price = True
            continue
        # Only a child that describes the item itself: a ``make``, ``dealer``
        # or ``tracking`` child's name/url is its own, not the item's
        # ("Ford", "ALM CDJR Perry", a click beacon all named items once).
        if not _ITEM_PART.search(k):
            continue
        for ck, cv in v.items():
            if ck not in out and not isinstance(cv, (dict, list)) and not ck.startswith("__"):
                out[ck] = cv
                if _norm(ck) == "price":
                    has_price = True
    return out


_ITEM_PART = re.compile(r"(?:identif|product|item|detail|info|summary|listing|descri)", re.I)
_NUMBER = re.compile(r"\$?\s*\d[\d,]*(?:\.\d+)?")
#: Price-suffixed keys that are not the asking price: a market estimate
#: (``imvPrice``, ``expectedPrice``), a struck-through original, a payment.
_PRICE_NOT = re.compile(r"(?:imv|expected|estimat|market|average|avg|typical|fair|original|previous|"
                        r"monthly|payment|downpay|saving|discount|differ|lowest|highest|minimum|maximum)")
#: Price values, locale-aware: "$1,299.00", "1.299,00 €", "1299,00", "CHF 1'299.-".
#: Kept apart from _NUMBER, which distance fields still validate against.
_REC_PRICE = re.compile(
    r"\s*(?:(?:" + _PRE_SYMS + r"|" + _CODES + r")\s*)?" + _NUM
    + r"(?:\s*(?:" + _POST_SYMS + r"|" + _CODES + r"))?\s*",
    re.I,
)
#: Distance keys that are a search setting, not how far the item is.
_DIST_NOT = re.compile(r"(?:search|radius|max|min|nationwide|filter|default|km)")
def _distance(d: dict, depth: int = 3) -> str:
    """A ``*distance*`` number in ``d`` or its descriptive children
    (``vehicle.details.dealerDistanceMiles``), never a search setting."""
    for k, v in d.items():
        n = _norm(k)
        if "distance" in n and not _DIST_NOT.search(n) and isinstance(v, (int, float, str)) \
                and not isinstance(v, bool) and _NUMBER.fullmatch(str(v)):
            return str(v)
    if depth > 1:
        for k, v in d.items():
            # A transfer/delivery child's distance is to the buyer's store.
            if isinstance(v, dict) and not _ASSET.search(k) and not _TRACKING.search(k) \
                    and not re.search(r"transfer|deliver|ship|destination", k, re.I) \
                    and (got := _distance(v, depth - 1)):
                return got
    return ""


#: Row parts a second copy of the same item may add to the kept one.
_MERGE_PART = re.compile(r"distance [\d,]+|(?:\d+-Speed )?(?:Manual|Automatic|CVT)|history: .*|pkgs: .*", re.I)
#: A wrapper child's own suffix (``sellerDto``, ``dealerInfo``) hides what it is.
_WRAP_SUFFIX = re.compile(r"(?:dto|info|data|details?|obj(?:ect)?)$")


def _price_of(v: dict) -> str:
    """The amount in a price/offer object: its plain amount before any
    ``*Price`` sibling, which may be a fee-inclusive total or a base price."""
    return (_field(v, "price", "current", "amount", "value", "sale", "final", exact=True, valid=_REC_PRICE)
            or _field(v, "price", valid=_REC_PRICE, skip=_PRICE_NOT))
#: An engine description ("5L V-8 Gas", "315 hp 2.3L I4", "8-Cylinder"), not
#: a fuel word alone ("Gas") or an id: a shopper filtering on V8 vs I4 needs it.
_ENGINE = re.compile(r"(?=.{2,60}$).*(?:\d(?:\.\d)?\s*L\b|cyl|\b[VIW]-?\d{1,2}\b|inline|flat-?\d|boxer"
                     r"|electric|hybrid|rotary|turbo|diesel|\bhp\b).*", re.I)


def _engine(obj: dict, ix: dict) -> str:
    """The record's engine, or one assembled from a size and a cylinder
    count when the record splits them (``engineSize: "5.0L", cylinders: 8``)."""
    eng = _field(obj, "engine", idx=ix, valid=_ENGINE)
    if eng:
        return eng
    size = _field(obj, "enginesize", "displacement", "enginedisplacement", exact=True, idx=ix)
    cyl = _field(obj, "cylinders", "enginecylinders", "cylindercount", exact=True, idx=ix)
    return " ".join(x for x in (size if re.fullmatch(r"\d+(?:\.\d+)?\s*L", size, re.I) else "",
                                f"{cyl}-cyl" if cyl.isdigit() else "") if x)
_TRACKING = re.compile(r"(?:beacon|track|event|analytic|pixel|click|impression|adserv)", re.I)


#: listing_history: vehicle-history fields, by normalised key. Counts must be
#: integers and flags booleans, so a dealer's ``ownerName``, a product's
#: ``cleanTitle`` string or a facet's ``accidentFreeCount`` never read as one.
_HIST_COUNTS = {"accidentcount": "accidents", "accidents": "accidents", "numberofaccidents": "accidents",
                "numaccidents": "accidents", "ownercount": "owners", "owners": "owners",
                "numberofowners": "owners", "numowners": "owners", "previousowners": "owners"}
_HIST_FLAGS = {"iscleantitle": "clean title", "cleantitle": "clean title", "hascleantitle": "clean title",
               "isoneowner": "one owner", "oneowner": "one owner", "singleowner": "one owner",
               "isaccidentfree": "no accidents", "accidentfree": "no accidents", "noaccidents": "no accidents",
               "personaluse": "personal use", "ispersonaluse": "personal use"}
#: Problem flags: true prints the problem, false prints its absence.
_HIST_PROBLEMS = {"hasaccidents": "accidents", "hasaccident": "accidents", "accidentreported": "accidents",
                  "salvage": "salvage title", "issalvage": "salvage title", "salvagetitle": "salvage title",
                  "lemon": "lemon record", "islemon": "lemon record", "framedamaged": "frame damage",
                  "framedamage": "frame damage", "hasframedamage": "frame damage", "damaged": "damage",
                  "isdamaged": "damage", "theft": "theft record", "thefttitle": "theft title",
                  "totalloss": "total loss", "istotalloss": "total loss", "flooddamage": "flood damage",
                  "isfleet": "fleet use", "fleet": "fleet use", "fleetuse": "fleet use",
                  "rentalfleet": "rental use", "isrental": "rental use", "rentaluse": "rental use",
                  "taxifleet": "taxi use", "odometerrollback": "odometer rollback"}
#: A history summary as a list of codes (``["NO_SALVAGE_TITLE", "ACCIDENTS_REPORTED"]``).
_HIST_CODE = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")
_HIST_WORDS = re.compile(r"ACCIDENT|OWNER|TITLE|DAMAGE|SALVAGE|FLOOD|FRAME|LEMON|FLEET|RENTAL|ODOMETER")


def _history(obj: dict) -> str:
    """The record's vehicle-history summary ("0 accidents, 2 owners, clean
    title"), read from it and its direct child objects, or ""."""
    out: list[str] = []
    seen: set[str] = set()
    clear: list[str] = []  # problems the record says are absent

    def add(part: str, label: str) -> None:
        if label not in seen:
            seen.add(label)
            out.append(part)

    for src in [obj] + [v for k, v in obj.items() if isinstance(v, dict) and not _ASSET.search(k)]:
        for k, v in src.items():
            n = _norm(k)
            if n in _HIST_COUNTS and isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 100:
                what = _HIST_COUNTS[n]
                add(f"{v} {what[:-1] if v == 1 else what}", what)
            elif n in _HIST_FLAGS and isinstance(v, bool):
                what = _HIST_FLAGS[n]
                add(what if v else f"{what}: no", what)
            elif n in _HIST_PROBLEMS and isinstance(v, bool):
                what = _HIST_PROBLEMS[n]
                if v:
                    add(what, what)
                elif what not in seen and what not in clear:
                    clear.append(what)
            elif isinstance(v, list) and v and len(v) <= 20 and all(
                    isinstance(c, str) and _HIST_CODE.fullmatch(c) for c in v):
                codes = [c for c in v if _HIST_WORDS.search(c)]
                if codes:
                    for c in codes:
                        add(c.replace("_", " ").lower(), c)
    clear = [c for c in clear if c not in seen]
    if clear:
        out.append("no " + "/".join(clear))
    return ", ".join(out)


#: Literal pieces that start a history field's search (C-speed finds); each
#: hit is then judged by its whole key and value.
_HIST_HINTS = ("ccident", "wner", "itle", "ALVAGE", "AMAGE", "leet", "ental", "ersonalUse")
_HIST_KEY = re.compile(r'"([A-Za-z_]{3,40})"\s*:\s*')
_MAX_HIST_HITS = 400
#: Objects decoded walking out from one history field (a vehicle record can
#: hold hundreds of nested objects before its field).
_HIST_BUDGET = 400
_VIN_ONLY = re.compile(r"[A-HJ-NPR-Z0-9]{17}")
#: A VIN under any of its keys, bare or wrapped (``{"value": "1FA..."}``).
_VIN_ANY = re.compile(r'"(?:vin|vehicleIdentifier|vehicleIdentificationNumber)"\s*:\s*'
                      r'(?:\{\s*"value"\s*:\s*)?"([A-HJ-NPR-Z0-9]{17})"', re.I)


def _raw_decode_bounded(src: str, pos: int, max_span: int = 65536) -> tuple[Any, int]:
    """Decode one JSON object starting at ``pos`` without paying O(pos)
    newline counting inside ``json.JSONDecodeError`` on multi-MB HTML."""
    chunk = src[pos : pos + max_span]
    try:
        obj, rel_end = _DECODER.raw_decode(chunk, 0)
        return obj, pos + rel_end
    except json.JSONDecodeError as exc:
        # Only fall back to full string if the failure hit the slice boundary
        # (genuinely valid JSON object larger than max_span).
        if exc.pos >= len(chunk) - 2 and pos + max_span < len(src):
            obj, rel_end = _DECODER.raw_decode(src[pos : pos + 512_000], 0)
            return obj, pos + rel_end
        raise


def _histories(src: str) -> dict[str, str]:
    """VIN -> history summary. From each history field, objects are decoded
    outward: the innermost one holding the field is summarised, and the
    first enclosing one whose text names a VIN gives it its owner -- only
    when it names exactly one (a results page's wrapper names them all)."""
    out: dict[str, str] = {}
    memo: dict[int, tuple] = {}
    hits: list[int] = []
    # Cap hits per hint so noisy substrings like "itle" (matching title=) never
    # starve later hints (ALVAGE, AMAGE, leet, ental, ersonalUse).
    per_hint = max(40, _MAX_HIST_HITS // max(1, len(_HIST_HINTS)))
    for hint in _HIST_HINTS:
        at = src.find(hint)
        taken = 0
        while at >= 0 and taken < per_hint and len(hits) < _MAX_HIST_HITS:
            hits.append(at)
            taken += 1
            at = src.find(hint, at + 1)
    covered = -1
    for at in sorted(hits):
        if at < covered:
            continue
        # The hit is in a key ("accidentCount") or a code ("NO_SALVAGE_TITLE").
        q = src.rfind('"', max(0, at - 40), at)
        m = _HIST_KEY.match(src, q) if q >= 0 else None
        if m is not None:
            # Only a key of the tables is worth decoding around ("listingTitle"
            # matches a hint but is no history field).
            n = _norm(m.group(1))
            if n not in _HIST_COUNTS and n not in _HIST_FLAGS and n not in _HIST_PROBLEMS:
                continue
        else:
            # A code inside a list: find the list's key.
            lb = src.rfind("[", max(0, at - 400), at)
            q = src.rfind('"', max(0, lb - 50), lb - 1) if lb > 0 else -1
            q = src.rfind('"', max(0, q - 50), q) if q > 0 else -1
            m = _HIST_KEY.match(src, q) if q >= 0 else None
            if m is None or m.end() != lb:
                continue
        pos, summary, budget = m.start(), "", _HIST_BUDGET
        while budget > 0:
            budget -= 1
            pos = src.rfind("{", 0, pos)
            if pos < 0 or at - pos > 400000:
                break
            if pos not in memo:
                if src[pos + 1:pos + 3].lstrip()[:1] not in ('"', "}"):
                    memo[pos] = (None, -1)
                    continue
                try:
                    memo[pos] = _raw_decode_bounded(src, pos)
                except ValueError:
                    memo[pos] = (None, -1)
            obj, end = memo[pos]
            if not isinstance(obj, dict) or end <= at:
                continue
            if not summary:
                summary = _history(obj)
                if not summary:
                    break
            vins = set(v.upper() for v in _VIN_ANY.findall(src, pos, end))
            if vins:
                if len(vins) == 1:
                    vin = vins.pop()
                    if vin not in out:
                        out[vin] = summary
                    covered = end
                break
    return out


#: Set by with_listings for the rows it builds (a record is judged thousands
#: of times a page; a settings lookup each time is not free).
_LISTING_PACKAGES = [False]
#: listing_packages: keys that hold a record's packages outright, and keys
#: that hold a longer equipment list of which only the packages are kept.
_PKG_KEYS = frozenset(("packages", "package", "packagesandoptions", "listingpackage", "packagenames",
                       "optionpackages", "installedpackages"))
_PKG_IN_KEYS = frozenset(("options", "features", "keyfeatures", "highlightedfeatures", "highlights",
                          "installedoptions", "equipment"))
_PKG_WORD = re.compile(r"\b(?:package|pkg|equipment group|edition)\b", re.I)
#: A child object that holds the packages (``factoryUpgrades.packagesAndOptions``).
_PKG_CHILD = re.compile(r"(?:upgrade|equip|option|feature|package)", re.I)
_MAX_PKGS = 6


def _pkg_names(v) -> list[str]:
    """Names in a packages value: a string (comma-separated or one name), a
    list of strings, or a list of ``{name | displayName | label}`` objects."""
    if isinstance(v, str):
        return [x.strip() for x in (v.split(",") if "," in v else [v]) if x.strip()]
    out: list[str] = []
    if isinstance(v, list):
        for x in v[:60]:
            if isinstance(x, str):
                out.append(x.strip())
            elif isinstance(x, dict):
                name = x.get("displayName") or x.get("name") or x.get("label") or x.get("title")
                if isinstance(name, str):
                    out.append(name.strip())
    return [x for x in out if x]


def _packages(obj: dict, name: str = "", depth: int = 2) -> str:
    """``pkgs: A; B`` for the packages a listing record names, "" when it
    names none. A search for a package ("FX4") can only be answered from
    here: results pages put it in the record, not in the card's title."""
    got: list[str] = []
    for k, v in obj.items():
        n = _norm(k)
        if n in _PKG_KEYS:
            got += [x for x in _pkg_names(v) if 2 < len(x) <= 60]
        elif n in _PKG_IN_KEYS:
            got += [x for x in _pkg_names(v) if 2 < len(x) <= 60 and _PKG_WORD.search(x)]
        elif depth > 1 and isinstance(v, dict) and (_ITEM_PART.search(k) or _PKG_CHILD.search(k)) \
                and not _ASSET.search(k):
            sub = _packages(v, name, depth - 1)
            if sub:
                got += sub[6:].split("; ")
    seen: set[str] = set()
    low = name.lower()
    # ``$c:props:...`` is a streamed payload's reference to a value elsewhere.
    out = [x for x in got if not x.startswith("$") and x.lower() not in low
           and x.lower() not in seen and not seen.add(x.lower())]
    # Named packages first: a mixed "packages and options" list may open
    # with an engine and a paint colour.
    out.sort(key=lambda x: not _PKG_WORD.search(x))
    return "pkgs: " + "; ".join(out[:_MAX_PKGS]) if out else ""


def _rec_row(obj: dict, page: str, *, packages: bool | None = None, page_currency: str = "") -> tuple[str, str, bool, tuple]:
    """(row, key, named, ids) when ``obj`` looks like one listing, else ("",
    "", False, ()); ``named`` is False when the name was only assembled from
    parts, and ``ids`` are the item's identifiers when it carries no link."""
    ix = _key_index(obj)
    if any(isinstance(v, (dict, list)) for v in obj.values()) and not (
            any(nk in ix for nk in _NAME_KEYS) and ("price" in ix or "vin" in ix)):
        obj = _lift(obj)
        ix = _key_index(obj)
    if not ("price" in ix or "vin" in ix or "vehicleidentificationnumber" in ix or "vehicleidentifier" in ix):
        return "", "", False, ()
    vin = _field(obj, "vin", "vehicleidentificationnumber", "vehicleidentifier", exact=True, idx=ix).upper()
    if not vin:
        # A VIN wrapped with its checks: ``"vin": {"value": "1FA...", "invalidVin": false}``.
        box = next((v for k, v in obj.items() if _norm(k) == "vin" and isinstance(v, dict)), None)
        if box:
            vin = str(box.get("value") or box.get("vin") or "").upper()
    if vin and not _VIN_KEY.fullmatch(f'"vin":"{vin}"'):
        vin = ""
    # A price is a number: "control" under ``variantPrice`` is an
    # experiment, and a ``"Price": "None"`` beside ``FinalPrice`` is not it.
    # A market estimate beside it is not the price; the asking price may sit
    # in a price child the record also has (``imvPrice`` + ``priceDto``).
    price = _field(obj, "price", idx=ix, valid=_REC_PRICE, skip=_PRICE_NOT) or next(
        (amt for k, v in obj.items() if isinstance(v, dict) and _norm(k).startswith(("pric", "offer"))
         and (amt := _price_of(v))), "")
    # ... and zero is a placeholder, not an offer.
    if price:
        digits_only = re.sub(r"[^\d.,\u00a0\u202f ']", "", price)
        if not digits_only or _amount(digits_only) == 0:
            price = ""
    # The longest is the descriptive title, not a model number.
    name = max((v for nk in _NAME_KEYS for k, ex in ix.get(nk, ()) if ex and not isinstance(obj[k], bool)
                and not (v := _pick(obj, k)).startswith(("{", "["))), key=len, default="")
    named = bool(name)
    if not name:
        parts = [x for x in (_field(obj, stem, idx=ix) for stem in ("year", "make", "model", "trim")) if x]
        # A combined field matches a stem too (``yearMakeModel`` as the model,
        # ``yearMakeModelTrim`` as the trim): a part inside another is dropped.
        parts = [x for i, x in enumerate(parts)
                 if not any(i != j and x.lower() in y.lower() and (len(y) > len(x) or j < i)
                            for j, y in enumerate(parts))]
        # A lone word ("ford") is a tracking stub's category; a lone model
        # code ("CT1000P310SSD5-01") still names one item.
        name = " ".join(parts) if len(parts) >= 2 or (parts and re.search(r"\d", parts[0])) else ""
    brand = _field(obj, "brand", exact=True, idx=ix)
    if name and brand and len(brand) < 40 and brand.lower() not in name.lower():
        name = f"{brand} {name}"
    cond = _field(obj, "itemcondition", "condition", "stocktype", exact=True, idx=ix)
    cond = cond.rsplit("/", 1)[-1]
    if cond.endswith("Condition") and len(cond) > 9:
        cond = cond[:-9]
    if cond and len(cond) < 20 and cond.lower() not in name.lower():
        name = f"{cond} {name}"
    if not name or len(name) > 200 or not (price or vin):
        return "", "", False, ()
    # A bare "2024 Ford Mustang" hides the trim (GT vs EcoBoost) the record
    # carries beside it.
    trim = (_field(obj, "trim", idx=ix) or next(
        (t for k, v in obj.items() if isinstance(v, dict) and not _ASSET.search(k) and (t := _field(v, "trim"))),
        "")) if named else ""
    if trim and len(trim) < 40 and not trim.isdigit() \
            and trim.split()[0].lower() not in name.lower().split():
        name = f"{name} {trim}"
    link = next((str(v) for k, v in obj.items() if _norm(k).endswith(("url", "href", "link"))
                 and isinstance(v, str) and v.startswith(("http", "/"))
                 and not _ASSET.search(k) and not _ASSET.search(v)
                 and not _TRACKING.search(k) and not _TRACKING.search(v)), "")
    # A priced name alone is often a shipping option or a currency table;
    # an item also carries an identifier, a link or a picture.
    if not vin and not (link or _field(obj, *_ID_KEYS, exact=True, idx=ix)
                        or any(_ASSET.search(k) for k in obj)):
        return "", "", False, ()
    # Seller/dealer details are commonly one nested object down.
    sub = next((v for k, v in obj.items() if isinstance(v, dict)
                and _WRAP_SUFFIX.sub("", _norm(k)).endswith(("seller", "dealer", "store", "location"))), {})
    cur = _field(obj, "pricecurrency", "currency", "currencycode", exact=True, idx=ix)
    if not cur:
        cur = next(
            (str(v.get("priceCurrency") or v.get("currency") or v.get("currencyCode") or "")
             for k, v in obj.items() if isinstance(v, dict) and _norm(k).startswith(("pric", "offer"))
             and (v.get("priceCurrency") or v.get("currency") or v.get("currencyCode"))),
            "",
        )
    cur = (cur or page_currency or "").strip().upper()
    if not (len(cur) == 3 and cur.isalpha()):
        cur = ""
    if price:
        parsed = price_from_offer({"price": price, "priceCurrency": cur or "USD"})
        val = parsed.amount
        if val is None:
            val = _amount(re.sub(r"[^\d.,\u00a0\u202f ']", "", price) or "")
        if val is not None:
            use_cur = parsed.currency or cur or "USD"
            if use_cur and use_cur != "USD":
                price = _money(Price(amount=val, currency=use_cur))
            else:
                price = f"${val:,.0f}"
        else:
            price = ""
    miles = _field(obj, "mileage", "odometer", "miles", idx=ix)
    if miles.replace(",", "").isdigit():
        miles = f"{int(miles.replace(',', '')):,} mi"
    where = ", ".join(x for x in (_field(obj, "city", "locality", idx=ix) or _field(sub, "city", "locality"),
                                   _field(obj, "state", "region", idx=ix) or _field(sub, "state", "region"),
                                   _field(sub, "zip", "zipcode", "postalcode", exact=True)) if x)
    seller = (_field(obj, "dealername", "storename", "sellername", "seller", "dealer", idx=ix)
              or _field(sub, "dealername", "storename", "sellername", "providername", "name"))
    # How far away it is, when the record says: a "within 100 miles" search
    # still ships far stores' cars (a store transfer from 1,863 away).
    dist = _field(obj, "distance", exact=True, idx=ix, valid=_NUMBER) or _distance(obj)
    try:
        dist = f"distance {float(dist.replace(',', '')):,.0f}" if dist else ""
    except ValueError:
        dist = ""
    engine = _engine(obj, ix)
    use_pkgs = _LISTING_PACKAGES[0] if packages is None else packages
    pkgs = _packages(obj, name) if use_pkgs else ""
    parts = [name, price, miles, _field(obj, "transmission", idx=ix),
             engine if engine.lower() not in name.lower() else "",
             _field(obj, "exteriorcolor", "color", idx=ix), pkgs, f"VIN {vin}" if vin else "",
             " ".join(x for x in (seller, f"({where})" if where else "") if x), dist,
             _item_url(link, page) if link else ""]
    rid = () if link else tuple(v for k in _ID_KEYS if (v := _field(obj, k, exact=True, idx=ix)))
    return " | ".join(p for p in parts if p), vin or name, named, rid


def _anchors(src: str) -> list[tuple[int, int]]:
    """(start, end) of each price/VIN-like key, in page order."""
    out = []
    for tail in _ANCHOR_TAILS:
        i = src.find(tail)
        while i >= 0:
            m = _COLON.match(src, i + len(tail) - 1)
            if m:
                out.append((i, m.end()))
            i = src.find(tail, i + 1)
    for head in _ANCHOR_HEADS:
        i = src.find(head)
        while i >= 0:
            out.append((i, i + len(head)))
            i = src.find(head, i + 1)
    out.sort()
    return out


def _records_in(src: str, page: str, rows: list, done: set, ids: dict | None = None,
                *, packages: bool | None = None, page_currency: str = "") -> None:
    """Rows for the innermost listing-shaped object around each anchor key,
    found by decoding outward from the key a bounded number of times. A
    record whose name was only assembled from parts ("CT1000P310SSD5-01")
    may be a child of the real item, so a few more levels are tried for an
    enclosing record that carries a name of its own."""
    covered, worked = -1, 0
    # Part-named rows (start, end, row index): a named record found inside
    # one is the real item and takes its row.
    wrappers: list[tuple[int, int, int]] = []
    # Neighbouring anchors share enclosing objects: decode (and judge) each
    # start position once. A miss is (None, end) or (None, -1) when invalid.
    memo: dict[int, tuple] = {}
    for a0, a1 in _anchors(src):
        if worked >= _MAX_ANCHORS or len(rows) >= _MAX_ROWS:
            return
        if a0 < covered:
            continue
        worked += 1
        pos, take, fallback, budget = a0, None, None, 12
        while budget > 0:
            budget -= 1
            pos = src.rfind("{", 0, pos)
            if pos < 0 or a0 - pos > 20000:
                break
            if pos not in memo:
                # Only a real JSON object start is worth a decode: a failed
                # one costs O(pos) (the error counts lines up to it), and
                # escaped JSON inside strings (``{\"``) fails every time.
                nxt = src[pos + 1:pos + 3].lstrip()[:1]
                if nxt not in ('"', "}"):
                    memo[pos] = (None, -1)
                    continue
                try:
                    cand, end = _raw_decode_bounded(src, pos)
                except ValueError:
                    cand, end = None, -1
                memo[pos] = (_rec_row(cand, page, packages=packages, page_currency=page_currency) if isinstance(cand, dict) else None, end)
            hit, end = memo[pos]
            if end <= a1 or hit is None or not hit[0]:
                continue
            if hit[2]:
                take = (hit[0], hit[1], pos, end, hit[3])
                break
            if fallback is None:
                fallback = (hit[0], hit[1], pos, end, hit[3])
                budget = min(budget, 4)
        if take:
            row, key, start, end, rid = take
            if fallback and fallback[1] == key:
                # The inner, part-named object around the anchor may carry
                # what the enclosing record does not (``details.dealerDistanceMiles``).
                row = _merge_row(row, fallback[0])
            covered = end
            if key in done:
                # Another copy of the item (an app-state twin of a JSON-LD
                # node) may know what the first lacks: its distance.
                at = next((n for n, (_r, k) in enumerate(rows) if k == key), None)
                if at is not None:
                    rows[at] = (_merge_row(rows[at][0], row), key)
                continue
            done.add(key)
            if ids is not None and rid:
                ids[key] = rid
            # A part-named record does not cover its span: it may be a
            # wrapper whose child is the real item, found by a later anchor.
            w = next((n for n, (ws, we, _) in enumerate(wrappers) if ws <= start and end <= we), None)
            if w is not None:
                rows[wrappers.pop(w)[2]] = (row, key)
            else:
                rows.append((row, key))
        elif fallback:
            row, key, start, end, rid = fallback
            if key in done:
                at = next((n for n, (_r, k) in enumerate(rows) if k == key), None)
                if at is not None:
                    rows[at] = (_merge_row(rows[at][0], row), key)
            else:
                done.add(key)
                if ids is not None and rid:
                    ids[key] = rid
                wrappers.append((start, end, len(rows)))
                rows.append((row, key))


#: listing_card_href: the first link-valued attribute in a card's markup.
_CARD_HREF = re.compile(r'\s(?:href|data-[\w-]*(?:href|url))="(/[^"#\s]*|https?://[^"\s]+)"', re.I)
#: How far past an item's data attribute its card's link is looked for.
_CARD_SPAN = 3000
#: A distance a card prints as text: "(97 mi)", "97 miles away" -- not a
#: mileage ("19,612 mi."), which has neither the brackets nor "away".
_CARD_DIST_SPAN = 20000
_CARD_DIST = re.compile(r">[^<]{0,80}?\((\d{1,4}) mi\.?\)\s*<|>[^<]{0,80}?\b(\d{1,4}) mi(?:les?|\.)? away\b", re.I)


def _card_link(html: str, start: int, stop: int, page: str) -> str:
    """The card link right after a data attribute: same site, not an asset
    or a beacon, before the next card's data begins."""
    host = urllib.parse.urlsplit(page).netloc.lower() if page else ""
    for m in _CARD_HREF.finditer(html, start, min(stop, start + _CARD_SPAN)):
        u = html_mod.unescape(m.group(1))
        if _ASSET.search(u) or _TRACKING.search(u) or len(u) < 3:
            continue
        if u.startswith("http") and host and urllib.parse.urlsplit(u).netloc.lower() != host:
            continue
        return _item_url(u, page)
    return ""


#: listing_id_href: what an identifier is split from in a link's path.
_ATTR_NAME = re.compile(r'\s(?:href|data-[\w-]*(?:href|url))\Z', re.I)
_ID_SPLIT = re.compile(r"[/\-_.~,;]+")


def _id_links(html: str, page: str, ids: dict[str, tuple]) -> dict[str, str]:
    """key -> link for each item one of whose identifiers is a whole path segment
    (or a ``-``/``_``-separated part of one) of exactly one same-site page.
    Pages that keep item data in a script often render each card's link
    apart from it, keyed by the same id (``/details/458801235``)."""
    want: dict[str, str] = {}
    for key, rids in ids.items():
        for rid in rids:
            if len(rid) >= 5 and any(c.isdigit() for c in rid):
                # An id two items carry (a dealer's, a page's) names neither.
                want[rid] = "" if want.get(rid, key) != key else key
    want = {rid: key for rid, key in want.items() if key}
    if not want:
        return {}
    host = urllib.parse.urlsplit(page).netloc.lower() if page else ""
    found: dict[str, dict[str, str]] = {}  # id -> path -> first url
    # Every link-valued attribute, found by its value's start (two C-speed
    # scans; a regex over a 2 MB page costs tens of ms).
    for opener in ('="/', '="http'):
        at = html.find(opener)
        while at >= 0:
            if _ATTR_NAME.search(html[max(0, at - 60):at]):
                u = html_mod.unescape(html[at + 2:html.find('"', at + 2)])
                parts = urllib.parse.urlsplit(u)
                off_site = parts.netloc and host and parts.netloc.lower() != host
                if not (off_site or _ASSET.search(u) or _TRACKING.search(u)):
                    for tok in _ID_SPLIT.split(parts.path):
                        if tok in want:
                            found.setdefault(tok, {}).setdefault(parts.path, u)
            at = html.find(opener, at + 3)
    out: dict[str, str] = {}
    for rid, paths in found.items():
        key = want[rid]
        if len(paths) == 1 and key not in out:  # an id in two pages' paths names neither
            link = _item_url(next(iter(paths.values())), page)
            if link:
                out[key] = link
    # A link two items claim is the page's, not either item's.
    seen: dict[str, int] = {}
    for link in out.values():
        seen[link] = seen.get(link, 0) + 1
    return {k: v for k, v in out.items() if seen[v] == 1}


_SCRIPT_BODY = re.compile(r"<script\b[^>]*>(.*?)</script>", re.S | re.I)
# Unrolled string literal pattern: ~15x faster than r'"(?:[^"\\]|\\.)*"' on multi-MB RSC payloads.
_JS_STR = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"', re.S)
_ESC_VIN = re.compile(r'\\"(?:vin|VIN|Vin)\\"')
_ESC_BUDGET = 3_000_000


_COND_WORD = re.compile(r"^(?:used|new|certified|cpo)\s+", re.I)


def _fuller_name(name: str, other: str) -> str:
    """``name``, or ``other`` when it is the same item named more fully
    (a trim added); a leading condition word is kept."""
    cond = _COND_WORD.match(name)
    bare = name[cond.end():] if cond else name
    obare = _COND_WORD.sub("", other)
    if len(obare) > len(bare) and bare.lower() in obare.lower():
        return (cond.group(0) if cond else "") + obare
    return name


def _escaped_records(html: str, page: str, rows: list, *, packages: bool = True, page_currency: str = "") -> None:
    """listing_packages: listing records inside JSON that a script carries as
    an escaped string (a streamed app payload: ``push([1,"{\\"vin\\":...}"])``).
    The plain scan cannot decode those, so a page built that way gave rows
    from its JSON-LD only: no packages, often no trim. A record found here
    adds what it knows to the row with its VIN, or becomes a row when the
    page had none for that car."""
    if not _ESC_VIN.search(html):
        return
    at = {key: n for n, (_r, key) in enumerate(rows)}
    spent = 0
    for sm in _SCRIPT_BODY.finditer(html):
        body = sm.group(1)
        if not _ESC_VIN.search(body):
            continue
        for lit in _JS_STR.finditer(body):
            raw = lit.group(0)
            if len(raw) < 400 or not _ESC_VIN.search(raw):
                continue
            spent += len(raw)
            if spent > _ESC_BUDGET:
                return
            try:
                plain = json.loads(raw)
            except ValueError:
                continue
            found: list[tuple[str, str]] = []
            _records_in(plain, page, found, set(), packages=packages, page_currency=page_currency)
            for row, key in found:
                if not _VIN_ONLY.fullmatch(key):
                    continue
                if key in at:
                    kept = _merge_row(rows[at[key]][0], row)
                    name, sep, rest = kept.partition(" | ")
                    # The payload's name may carry the trim the JSON-LD one lacks.
                    name = _fuller_name(name, row.split(" | ", 1)[0])
                    # A package the name already states is not repeated.
                    parts = []
                    for p in rest.split(" | ") if sep else []:
                        if p.startswith("pkgs: "):
                            left = [x for x in p[6:].split("; ") if x.lower() not in name.lower()]
                            p = "pkgs: " + "; ".join(left) if left else ""
                        if p:
                            parts.append(p)
                    rows[at[key]] = (" | ".join([name, *parts]), key)
                elif len(rows) < _MAX_ROWS:
                    at[key] = len(rows)
                    rows.append((row, key))


def _page_currency(html: str) -> str:
    """Detect a page's declared currency from meta tags or JSON-LD."""
    end = _HEAD_END.search(html)
    head = html[:end.start()] if end is not None else html
    cur_m = _META_CURRENCY.search(head)
    if cur_m is None and end is not None and ("priceCurrency" in html or "price:currency" in html):
        cur_m = _META_CURRENCY.search(html)
    if cur_m:
        return cur_m.group(1).upper()
    m = re.search(r'"priceCurrency"\s*:\s*"([A-Za-z]{3})"', html)
    return m.group(1).upper() if m else ""


def _generic_rows(html: str, page: str = "", *, packages: bool | None = None) -> list[tuple[str, str]]:
    from .config import get_settings

    rows: list[tuple[str, str]] = []
    done: set[str] = set()
    page_currency = _page_currency(html)
    s = get_settings()
    use_pkgs = bool(getattr(s, "listing_packages", False)) if packages is None else packages
    card = getattr(s, "listing_card_href", False)
    ids: dict[str, tuple] | None = {} if getattr(s, "listing_id_href", False) else None
    attrs = list(_DATA_ATTR.finditer(html))
    linked: dict[str, list[int]] = {}
    raws = [html_mod.unescape(m.group(1) or m.group(2)) for m in attrs]
    # Where each item's data starts: a card runs to the next one.
    item_at = [m.start() for m, raw in zip(attrs, raws) if any(t in raw for t in _ANCHOR_TAILS)]
    for i, m in enumerate(attrs):
        raw = raws[i]
        if not any(t in raw for t in _ANCHOR_TAILS):
            continue
        n = len(rows)
        _records_in(raw, page, rows, done, ids, packages=use_pkgs, page_currency=page_currency)
        stop = attrs[i + 1].start() if i + 1 < len(attrs) else len(html)
        # One item from this attribute and no distance in its data: its card
        # may print one ("Duluth, GA (97 mi)").
        if card and len(rows) == n + 1 and " | distance " not in rows[n][0]:
            # The card runs to the next item's data, past badge/tooltip attributes.
            nxt = next((item_at[j] for j in range(bisect.bisect_right(item_at, m.start()), len(item_at))),
                       len(html))
            d = _CARD_DIST.search(html, m.end(), min(nxt, m.end() + _CARD_DIST_SPAN))
            if d:
                rows[n] = (_merge_row(rows[n][0], f"x | distance {d.group(1) or d.group(2)}"), rows[n][1])
        # One item from this attribute and no link in its data: its card's
        # own link sits in the markup right after it.
        if card and len(rows) == n + 1 and not rows[n][0].rsplit(" | ", 1)[-1].startswith("http"):
            link = _card_link(html, m.end(), stop, page)
            if link:
                linked.setdefault(link, []).append(n)
    for link, at in linked.items():
        if len(at) == 1:  # a link two cards share is the page's, not either item's
            row, key = rows[at[0]]
            rows[at[0]] = (f"{row} | {link}", key)
    if any(t in html for t in _ANCHOR_TAILS):
        _records_in(html, page, rows, done, ids, packages=use_pkgs, page_currency=page_currency)
    if use_pkgs:
        _escaped_records(html, page, rows, packages=use_pkgs, page_currency=page_currency)
    if ids:
        bare = {key for row, key in rows if not row.rsplit(" | ", 1)[-1].startswith("http")}
        links = _id_links(html, page, {k: v for k, v in ids.items() if k in bare})
        for n, (row, key) in enumerate(rows):
            link = links.get(key)
            if link and not row.rsplit(" | ", 1)[-1].startswith("http"):
                rows[n] = (f"{row} | {link}", key)
    # Only vehicles have a history: a page with no VIN-keyed row skips the scan.
    if getattr(s, "listing_history", False) and any(_VIN_ONLY.fullmatch(k) for _r, k in rows):
        hist = _histories(html)
        for n, (row, key) in enumerate(rows):
            if key in hist and " | history: " not in row:
                head, sep, last = row.rpartition(" | ")
                if sep and last.startswith("http"):
                    rows[n] = (f"{head} | history: {hist[key]} | {last}", key)
                else:
                    rows[n] = (f"{row} | history: {hist[key]}", key)
    return rows


#: listing_result_count: key tails of a search's total (``totalCount``,
#: ``result_count``, ``ResultCount``...); the leading letter is left off so
#: either case of it matches, and the value must follow the key at once.
_COUNT_TAILS = ("otalCount", "otal_count", "otalResults", "otalListings", "otal_listings",
                "esultCount", "esult_count", "esultsCount")
_COUNT_VAL = re.compile(r'["\']?\s*[:=]\s*"?(\d{1,7})(?![\d.])')


def _result_count(html: str) -> int | None:
    """The search's total from the page's own data, or None. Pages carry
    facet and widget totals too, so a value counts only when at least two
    count fields give it and it outnumbers every other value they give."""
    seen: dict[int, int] = {}
    for tail in _COUNT_TAILS:
        at = html.find(tail)
        while at >= 0:
            # A whole key: the character before the tail's first letter is a
            # quote, a space or a dot, never part of a longer word.
            lead = html[at - 2:at - 1] if at >= 2 else ""
            m = _COUNT_VAL.match(html, at + len(tail))
            if m and lead in ('"', "'", " ", ".", "{", ",", "") and html[at - 1:at].lower() in ("t", "r"):
                v = int(m.group(1))
                seen[v] = seen.get(v, 0) + 1
            at = html.find(tail, at + len(tail))
    if not seen:
        return None
    best, n = max(seen.items(), key=lambda kv: kv[1])
    return best if n >= 2 and n > sum(seen.values()) - n else None


def _merge_row(kept: str, other: str) -> str:
    """``kept`` plus what a second copy of the same item knows and it lacks:
    a JSON-LD row has no distance, the page's app state has it."""
    parts = kept.split(" | ")

    def kind(p: str) -> str:
        m = _MERGE_PART.fullmatch(p)
        if m:
            return p.split()[0].lower() if p.lower().startswith(("distance", "history", "pkgs")) else "trans"
        # A digit: "Turbo Motors" (a dealer) is no engine.
        return "engine" if _ENGINE.fullmatch(p) and re.search(r"\d", p) and not p.startswith("http") else ""

    have = {kind(p) for p in parts[1:]}
    add = [p for p in other.split(" | ")[1:] if (k := kind(p)) and k not in have and not have.add(k)]
    if not add:
        return kept
    tail = [parts.pop()] if parts[-1].startswith("http") else []
    return " | ".join(parts + add + tail)


#: listing_embedded_rows: a page worth parsing for embedded result rows
#: carries a JSON island and something priced or rated in it.
_EMBED_HINT = re.compile(r"""<script\b[^>]*(?:json|__NEXT_DATA__|data-deferred-state)[^>]*>|__INITIAL_STATE__"""
                         r"""|__PRELOADED_STATE__|__APOLLO_STATE__|__NUXT__""", re.I)


def with_listings(text: str, html: str, url: str = "", *, packages: bool | None = None) -> str:
    """structured_listings: ``text`` plus the page's listing cards, when the
    prose extraction did not keep them. Rows already present (by VIN, else
    name) are not repeated; a page with no listing data is returned as is."""
    from .config import get_settings

    s = get_settings()
    packages = bool(getattr(s, "listing_packages", False)) if packages is None else packages
    rows: list[tuple[str, str]] = []
    if "ld+json" in html and _LISTING_HINT.search(html):
        rows += [_ld_row(n, url) for n in _walk_ld(html) if _types(n) & _LISTING_TYPES]
    if getattr(s, "listing_generic", False):
        rows += _generic_rows(html, url, packages=packages)
    out, keys, at_key = [], set(), {}
    generic, sigs = getattr(s, "listing_generic", False), {}
    keep_links = getattr(s, "listing_keep_links", False)
    # Items the prose already names: key -> [name, vin, history, link], the
    # parts of each a reader could not rebuild from the prose.
    compact: dict[str, list[str]] = {}
    for row, key in rows:
        if not row or not key:
            continue
        if key in text:
            # listing_keep_links: the prose kept the item but not where it
            # lives; its detail link is the one thing a reader cannot rebuild.
            link = row.rsplit(" | ", 1)[-1] if keep_links else ""
            link = link if link.startswith("http") and link not in text else ""
            # listing_history: nor, usually, its history, which the prose
            # around a results card does not print.
            hist = next((p for p in row.split(" | ") if p.startswith("history: ")), "")
            hist = hist if hist and f"{key} | {hist}" not in text else ""
            if packages:
                # listing_packages: nor its packages, which a card never prints.
                pk = next((p for p in row.split(" | ") if p.startswith("pkgs: ")), "")
                if pk and pk[6:].split("; ")[0] not in text:
                    hist = f"{hist} | {pk}" if hist else pk
            if (link or hist) and (key in compact or len(compact) < _MAX_ROWS):
                e = compact.setdefault(key, [row.split(" | ", 1)[0], "", "", ""])
                e[1] = e[1] or (key if hist and f"VIN {key}" in row else "")
                e[2], e[3] = e[2] or hist, e[3] or link
            continue
        # The same item reached through JSON-LD and an attribute may differ
        # only in entity escaping (``&amp;#174;`` vs ``&#174;``).
        key = html_mod.unescape(html_mod.unescape(key)) if "&" in key else key
        if key in keys:
            if key in at_key:
                merged = _merge_row(out[at_key[key]][2:], row)
                if packages:
                    # The data copy may name the trim the JSON-LD copy lacks
                    # ("2026 Ford F150 SuperCrew Cab" / "... STX Pickup 4D").
                    name, sep, rest = merged.partition(" | ")
                    if sep:
                        merged = f"{_fuller_name(name, row.split(' | ', 1)[0])} | {rest}"
                out[at_key[key]] = "- " + merged
            continue
        if generic:
            # Pages often hold each item twice (a card and a tracking
            # object), one copy without its VIN: at one price, a name
            # containing the other ("Used 2023 Ford ..." / "2023 Ford ...")
            # is one item unless both carry (different) VINs.
            # The fuller copy wins ("CT1000P310SSD5-01" vs its full title).
            row_low = row.lower()
            name, _, rest = row_low.partition(" | ")
            price, has_vin = rest.split(" | ")[0], " | vin " in row_low
            seen = sigs.setdefault(price, [])
            dup = next((j for j, (n, v, _at) in enumerate(seen)
                        if (name in n or n in name) and not (has_vin and v)), None)
            if dup is not None:
                n, v, at = seen[dup]
                # A VIN outranks length: it is the one field a reader keys on.
                if (has_vin, len(row)) > (v, len(out[at]) - 2):
                    out[at] = f"- {row}"
                    seen[dup] = (name, has_vin or v, at)
                keys.add(key)
                continue
            seen.append((name, has_vin, len(out)))
        keys.add(key)
        at_key[key] = len(out)
        out.append(f"- {row}")
        if len(out) >= _MAX_ROWS:
            break
    if compact:
        # One car may arrive twice: a JSON-LD copy keyed by name with its
        # link, a data copy keyed by VIN with its history. The VIN in the
        # link joins them.
        for key, e in list(compact.items()):
            if e[1] and not e[3]:
                other = next((k for k, o in compact.items() if k != key and o[3] and e[1] in o[3]), None)
                if other:
                    e[3] = compact.pop(other)[3]
        full = "\n".join(out)
        for name, vin, hist, link in compact.values():
            if (link and link not in full) or (hist and f"VIN {vin} | {hist}" not in full):
                parts = [name, f"VIN {vin}" if vin else "", hist, link]
                out.append("- " + " | ".join(x for x in parts if x))
    total = None
    if not out and not compact and getattr(s, "listing_embedded_rows", False)             and ("rice" in html or "ating" in html) and _EMBED_HINT.search(html):
        # listing_embedded_rows: no priced record was found, but the page may
        # embed its result list as display objects (a price that is a label,
        # an id instead of a link): rows by shape, from searchio.embedded.
        from .embedded import listings_text

        try:
            lines, total = listings_text(html, url, limit=_MAX_ROWS)
        except Exception:  # noqa: BLE001 -- the read stands without them
            lines = []
        out = [f"- {line}" for line in lines]
    if total is None and getattr(s, "listing_result_count", False) and (out or len(text) < 500):
        total = _result_count(html)
    if total == 0 and not out:
        # A search that matched nothing reads as just that, not as a page
        # whose content went missing.
        return f"{text}\n\n## Listings\n\nNo matches: the page's own data reports 0 results."
    if not out:
        return text
    head = f"The page's own data reports {total:,} results in all.\n\n" if total else ""
    if packages:
        kw = _url_keyword(url)
        if kw:
            # The site applied this filter; its cards do not repeat the word.
            head += f'The page URL filters these results by keyword "{kw}".\n\n'
    return f"{text}\n\n## Listings\n\n{head}" + "\n".join(out)


_KEYWORD_PARAMS = frozenset(("keyword", "keywords", "keywordphrases", "keyword[]", "searchkeyword"))


def _url_keyword(url: str) -> str:
    """The free-text keyword filter in a listing URL's query, if any."""
    try:
        q = urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query)
    except ValueError:
        return ""
    vals = [v.strip() for k, v in q if k.lower() in _KEYWORD_PARAMS and v.strip()]
    return ", ".join(dict.fromkeys(vals))[:80]


def doc_from_fetch(url: str, html: str, *, source: str = "", snippet: str = "") -> Doc:
    from .config import get_settings

    s = get_settings()
    title = title_of(html)

    # Fast path 1: YouTube, X and LinkedIn carry useful content in structured
    # payloads; skip trafilatura + listing scan when the site reader succeeds.
    if (getattr(s, "extract_youtube_lists", False) or getattr(s, "extract_x_posts", False)
            or getattr(s, "extract_linkedin_profiles", False)):
        from .sitedata import is_linkedin_profile, is_x, is_youtube_list, site_text

        linkedin = bool(getattr(s, "extract_linkedin_profiles", False) and is_linkedin_profile(url))
        if ((getattr(s, "extract_youtube_lists", False) and is_youtube_list(url) and "ytInitialData" in html)
                or (getattr(s, "extract_x_posts", False) and is_x(url)) or linkedin):
            record = {}
            if linkedin:
                # People search consumes the same focal-person extraction as the
                # readable page. Parse once and retain only typed public fields;
                # never reconstruct employment by guessing from Markdown.
                from .sitedata import linkedin_profile_data

                got, record = linkedin_profile_data(html, url)
            else:
                got = site_text(url, html, "", s)
            if got:
                return Doc(url=url, title=title, snippet=snippet, text=got, source=source,
                           meta={"linkedin_profile": record} if record else {})

    # Fast path 2: heavy catalog/search listing pages (AutoTrader, Cars.com,
    # Zillow, Airbnb, ...) spend ~500-1500 ms inside trafilatura only to yield
    # nav/filter chrome. Compute listings once on large pages (> 100 KB):
    # - >= 5 rows: skip trafilatura and return clean title + structured rows;
    # - 0 rows: skip the redundant second with_listings() pass after trafilatura;
    # - 1..4 rows: run trafilatura + with_listings(text, ...) to dedupe against prose.
    ran_listings_empty = False
    if s.structured_listings and len(html) >= 100_000:
        listed = with_listings("", html, url)
        if not listed:
            ran_listings_empty = True
        elif listed.count("\n- ") >= 5:
            head = f"# {title}\n\n" if title else ""
            return Doc(
                url=url,
                title=title,
                snippet=snippet,
                text=(head + listed.lstrip()).strip(),
                source=source,
            )

    text = to_markdown(html, url)
    if (getattr(s, "extract_youtube_lists", False) or getattr(s, "extract_x_posts", False)
            or getattr(s, "extract_linkedin_profiles", False)):
        from .sitedata import site_text

        text = site_text(url, html, text, s)
    if s.structured_listings and not ran_listings_empty:
        text = with_listings(text, html, url)
    return Doc(
        url=url,
        title=title,
        snippet=snippet,
        text=text,
        source=source,
    )
