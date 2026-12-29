"""Windows, focused passages and links over an extracted page.

A page read hands a model one slice of the text. Before this module the
slice was always the first N characters and the rest was unreachable: no
offset to continue from, no way to ask for the part that mentions the thing
being researched, and no links to follow. Three pure helpers:

``window``          a slice by offset, cut at a paragraph boundary
``focus_passages``  the paragraphs that match a query, in document order
``page_links``      the page's content links, absolute and de-duplicated

A result list has a second kind of paging: the search's next page.
``next_pages`` finds it from the page itself (a cursor in its embedded data,
``rel=next``, a next link, a page parameter), for :mod:`searchio.deepsearch`.
"""

from __future__ import annotations

import re
from html import unescape as html_unescape
from urllib.parse import urldefrag, urljoin, urlsplit

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']+")
_STOP = frozenset(
    "the a an and or of to in on for with by is are was were be been it this that "
    "as at from how what which who when where why does do did can could should "
    "would about into over than then there their its not no yes".split()
)


def window(text: str, offset: int = 0, max_chars: int = 12_000) -> tuple[str, int, int | None]:
    """``(chunk, total, next_offset)``; ``next_offset`` is None at the end.

    The cut backs up to the last paragraph break in the final fifth of the
    window (else the last line break, else the last space), so a continued
    read never starts mid-sentence. Offsets are plain character offsets
    into the full text: ``window(text, next_offset)`` continues exactly.
    """
    total = len(text)
    offset = max(0, min(int(offset or 0), total))
    max_chars = int(max_chars or 0)
    if max_chars <= 0 or offset + max_chars >= total:
        return text[offset:], total, None
    end = offset + max_chars
    floor = offset + int(max_chars * 0.8)
    for sep in ("\n\n", "\n", " "):
        cut = text.rfind(sep, floor, end)
        if cut > offset:
            end = cut + len(sep)
            break
    return text[offset:end], total, end


def _terms(query: str) -> list[str]:
    seen: dict[str, None] = {}
    for w in _WORD.findall(query.lower()):
        if len(w) >= 2 and w not in _STOP:
            seen.setdefault(w, None)
    return list(seen)


def focus_passages(text: str, query: str, max_chars: int = 12_000) -> tuple[str, int]:
    """The paragraphs of ``text`` that best match ``query``.

    Returns ``(passages, matched)``. Each kept paragraph is prefixed with
    ``[@<offset>]`` -- its character offset in the full text -- so the reader
    can ask for the surrounding window. Paragraphs are scored by how many
    distinct query terms they contain (then by total hits), the best are
    taken until the budget is spent, and the result is in document order.
    ``matched`` is 0 when no paragraph contains any term: the caller should
    fall back to a plain window rather than return nothing.
    """
    import math
    from .fuse import _fold_ascii

    terms = _terms(query)
    if not terms or not text:
        return "", 0
    q_fold = " ".join(_fold_ascii(query).split())
    paras: list[tuple[int, str]] = []
    pos = 0
    for block in text.split("\n\n"):
        if block.strip():
            paras.append((pos, block))
        pos += len(block) + 2
    n_paras = len(paras)
    if not n_paras:
        return "", 0
    lows = [_fold_ascii(b) for _off, b in paras]
    df = {t: sum(1 for lo in lows if t in lo) for t in terms}
    scored: list[tuple[float, int, int]] = []  # (idf_score, distinct, index)
    for i, low in enumerate(lows):
        distinct = 0
        sc = 0.0
        for t in terms:
            c = low.count(t)
            if c:
                distinct += 1
                idf = math.log(1.0 + (n_paras - df[t] + 0.5) / (df[t] + 0.5))
                sc += idf * (1.0 + math.log(c))
        if distinct:
            if len(terms) >= 2 and q_fold in low:
                sc *= 1.35
            scored.append((sc, distinct, i))
    if not scored:
        return "", 0
    scored.sort(key=lambda s: (-s[1], -s[0], s[2]))
    keep: set[int] = set()
    used = 0
    for _d, _h, i in scored:
        size = len(paras[i][1]) + 16
        if used and used + size > max_chars:
            continue
        keep.add(i)
        used += size
        if used >= max_chars:
            break
    out = []
    for i in sorted(keep):
        off, block = paras[i]
        out.append(f"[@{off}] {block[:max_chars]}")
    return "\n\n".join(out), len(scored)


_SKIP_SCHEMES = ("javascript:", "mailto:", "tel:", "data:", "#", "blob:")
_ASSET = re.compile(r"\.(?:png|jpe?g|gif|svg|webp|ico|css|js|woff2?|ttf|mp4|mp3|zip)(?:$|\?)", re.I)


_A_OPEN_RE = re.compile(r"<a\b", re.I)


def page_links(html: str, base_url: str, limit: int = 40) -> list[dict[str, str]]:
    """Up to ``limit`` content links of a page as ``{"text", "url"}``.

    Links inside ``<article>`` / ``<main>`` come first (they are the page's
    own citations and pagination); the rest of the document fills what is
    left. Fragment-only, script and asset links are dropped, URLs are made
    absolute against the page's URL, and each target appears once.
    """
    if not html or limit <= 0 or _A_OPEN_RE.search(html) is None:
        return []
    try:
        from selectolax.parser import HTMLParser

        tree = HTMLParser(html)
    except Exception:  # noqa: BLE001 -- links are an extra, never a failure
        return []
    base = base_url
    try:
        b = tree.css_first("base[href]")
        if b is not None:
            base = urljoin(base_url, b.attributes.get("href") or "")
    except Exception:  # noqa: BLE001
        pass
    page = urldefrag(base_url)[0]
    out: list[dict[str, str]] = []
    seen: set[str] = set()

    def take(nodes) -> None:
        for a in nodes:
            if len(out) >= limit:
                return
            href = (a.attributes.get("href") or "").strip()
            if not href or href.lower().startswith(_SKIP_SCHEMES):
                continue
            url = urldefrag(urljoin(base, href))[0]
            if not url.startswith(("http://", "https://")) or url == page or url in seen:
                continue
            if _ASSET.search(urlsplit(url).path):
                continue
            text = " ".join((a.text(deep=True, separator=" ") or "").split())[:120]
            if not text:
                continue
            seen.add(url)
            out.append({"text": text, "url": url})

    try:
        for sel in ("article a[href]", "main a[href]", "[role=main] a[href]"):
            take(tree.css(sel))
        take(tree.css("a[href]"))
    except Exception:  # noqa: BLE001
        return out
    return out


# ── the next page of a result list ───────────────────────────────────────────

_CURSOR_LIST = re.compile(r"pagecursors?$|^cursors$")
_CURSOR_NEXT = re.compile(r"^(?:nextcursor|endcursor|nextpagecursor|nextpagetoken|aftercursor|nexttoken)$")
_CURSOR_PARAMS = ("cursor", "after", "page_token", "pageToken", "token")
_NEXT_URL = re.compile(r"^(?:nexturl|nextpageurl|nextpagelink|nextlink|nexthref|next)$")
_PAGE_PARAMS = ("page", "p", "pg", "pagenum", "page_number", "pagenumber", "pn", "currentpage", "paged")
_OFFSET_PARAMS = ("offset", "start", "skip", "from", "items_offset", "first")
_PAGE_PATH = re.compile(r"(?<=/)(?:(page[/-])(\d{1,4})|(\d{1,4})(_p))(?=/|$)")
_LINK_NEXT = re.compile(r"""<(?:link|a)\b[^>]*\brel=["']?next["']?[^>]*>""", re.I)
_HREF = re.compile(r"""\bhref=(?:"([^"]+)"|'([^']+)')""", re.I)
_A_TAG = re.compile(r"<a\b([^>]*)>(.*?)</a>", re.I | re.S)
_NEXT_TEXT = re.compile(r"^(?:next(?: page)?|older(?: posts)?|more results|\u203a|\u00bb|>|\u2192)$", re.I)
_NEXT_ARIA = re.compile(r"""(?:aria-label|title)=["'](?:go to )?next(?: page)?["']""", re.I)
_TOTAL_PAGES = re.compile(r"^(?:totalpages|pagecount|numpages|lastpage|numberofpages)$")


def _with_param(url: str, name: str, value: str) -> str:
    from urllib.parse import parse_qsl, urlencode, urlunsplit

    u = urlsplit(url)
    q = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if k != name]
    q.append((name, value))
    return urlunsplit((u.scheme, u.netloc, u.path, urlencode(q), ""))


def _carry_query(url: str, target: str) -> str:
    """``target`` with ``url``'s query. A JSON-valued parameter that holds
    a ``pagination`` object (a query state) gets the page number the
    target's path names, so the two do not disagree."""
    from . import _fastjson as _fjson
    from urllib.parse import parse_qsl, urlencode

    m = _PAGE_PATH.search(urlsplit(target).path)
    page = int(m.group(2) or m.group(3)) if m else None
    q = []
    for k, v in parse_qsl(urlsplit(url).query, keep_blank_values=True):
        if page and v[:1] == "{" and '"pagination"' in v:
            try:
                blob = _fjson.loads(v)
                blob["pagination"] = {"currentPage": page}
                v = _fjson.dumps(blob)
            except (ValueError, TypeError):
                pass
        q.append((k, v))
    return urlsplit(target)._replace(query=urlencode(q)).geturl()


def _scan_paging_keys(data: list, cur_cursor: str | None) -> tuple[list[str] | None, str | None, str | None, int | None]:
    """Single-pass streaming scan of embedded JSON data for pagination fields
    (cursor_list, next_cursor, next_url, total_pages) using cached key
    classification instead of materializing up to 200k uncached regex tuples."""
    from .embedded import _norm

    cursor_list: list[str] | None = None
    next_cursor: str | None = None
    next_url: str | None = None
    total_pages: int | None = None
    stack, seen = [root for _label, root in data], 0
    while stack and seen < 200_000:
        node = stack.pop()
        seen += 1
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    stack.append(v)
                nk = _norm(str(k))
                if cursor_list is None and isinstance(v, list) and v and _CURSOR_LIST.search(nk) \
                        and all(isinstance(c, str) for c in v):
                    cursor_list = v
                elif next_cursor is None and isinstance(v, str) and v and v != cur_cursor \
                        and _CURSOR_NEXT.match(nk):
                    next_cursor = v
                elif next_url is None and isinstance(v, str) and len(v) < 4000 \
                        and v.startswith(("http", "/", "?")) and _NEXT_URL.match(nk):
                    next_url = v
                elif total_pages is None and isinstance(v, int) and not isinstance(v, bool) \
                        and _TOTAL_PAGES.match(nk):
                    total_pages = v
            if cursor_list is not None and next_cursor is not None \
                    and next_url is not None and total_pages is not None:
                break
        elif isinstance(node, list):
            stack.extend(v for v in node[:300] if isinstance(v, (dict, list)))
    return cursor_list, next_cursor, next_url, total_pages


def next_pages(html: str, url: str, *, data: list | None = None, rows_on_page: int = 0,
               more_expected: bool = False) -> list[dict[str, str]]:
    """Where the next page of a result list may be, best evidence first.

    Each candidate is ``{"url", "how"}``. In order: a cursor in the page's
    embedded data (a list of page cursors, or one next cursor), a
    ``rel=next`` link, a next-page URL in the embedded data, a "Next" link,
    a page or offset parameter (or path segment) already in the URL, and
    last -- only when ``more_expected`` -- a guessed ``page=2``. A caller
    follows the first one that adds rows it has not seen: a guess that
    returns the same page costs one fetch and ends the paging.
    """
    from urllib.parse import parse_qsl

    if data is None:
        from .embedded import blobs

        data = blobs(html)
    here = urldefrag(url)[0]
    query = dict(parse_qsl(urlsplit(url).query, keep_blank_values=True))
    out: list[dict[str, str]] = []
    seen: set[str] = {here}

    def add(target: str, how: str) -> None:
        target = urldefrag(urljoin(url, target))[0]
        if query and not urlsplit(target).query and urlsplit(target).path != urlsplit(url).path:
            # A next link that names only the path would leave the search's
            # filters behind: the query goes with it.
            target, how = _carry_query(url, target), how + ", query carried over"
        if target.startswith(("http://", "https://")) and target not in seen:
            seen.add(target)
            out.append({"url": target, "how": how})

    param = next((p for p in _CURSOR_PARAMS if p in query), "cursor")
    cursor_list, next_cursor, next_url, total_pages = (
        _scan_paging_keys(data, query.get(param)) if data else (None, None, None, None)
    )
    if cursor_list is not None:
        cur = query.get(param)
        at = cursor_list.index(cur) if cur in cursor_list else 0
        if at + 1 < len(cursor_list):
            add(_with_param(url, param, cursor_list[at + 1]),
                f"cursor {at + 2} of {len(cursor_list)} in page data")
    if next_cursor is not None:
        add(_with_param(url, param, next_cursor), "next cursor in page data")
    for m in _LINK_NEXT.finditer(html or ""):
        h = _HREF.search(m.group(0))
        if h:
            add(html_unescape(h.group(1) or h.group(2)), "rel=next")
            break
    if next_url is not None:
        add(next_url, "next URL in page data")
    if html and "<a" in html:
        for m in _A_TAG.finditer(html):
            attrs, inner = m.group(1), m.group(2)
            if len(inner) > 400:
                continue
            text = " ".join(html_unescape(re.sub(r"<[^>]+>", " ", inner)).split())
            if _NEXT_TEXT.match(text) or _NEXT_ARIA.search(attrs):
                h = _HREF.search(attrs)
                if h and not (h.group(1) or h.group(2)).lower().startswith(_SKIP_SCHEMES):
                    add(html_unescape(h.group(1) or h.group(2)), "next link")
                    break
    for name in _PAGE_PARAMS:
        if query.get(name, "").isdigit():
            add(_with_param(url, name, str(int(query[name]) + 1)), f"{name} parameter")
            break
    for name in _OFFSET_PARAMS:
        if query.get(name, "").isdigit() and rows_on_page > 0:
            add(_with_param(url, name, str(int(query[name]) + rows_on_page)), f"{name} parameter")
            break
    u = urlsplit(url)
    m = _PAGE_PATH.search(u.path)
    if m:
        n = int(m.group(2) or m.group(3)) + 1
        seg = f"{m.group(1)}{n}" if m.group(1) else f"{n}{m.group(4)}"
        add(u._replace(path=u.path[:m.start()] + seg + u.path[m.end():]).geturl(), "page number in path")
    if not out and (more_expected or (total_pages or 0) > 1) \
            and not any(query.get(p) for p in _PAGE_PARAMS + _OFFSET_PARAMS):
        add(_with_param(url, "page", "2"), "guessed page parameter")
    return out
