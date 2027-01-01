"""Pages that load with their data in them but extract to almost nothing.

Two cases measured on the walled-site baseline (bench/walled.py):

* YouTube results / channel pages: every video is in ``ytInitialData``, the
  visible markup is a footer (164-179 chars from 1.4-3.6 MB).
* X / Twitter profile, status and timeline pages: the posts are in a Relay
  payload streamed as an escaped JSON string inside a script; the prose
  extractor returned inline ``window.__xClientTextFormatters...`` calls and
  one to three posts.

Each reader is pure (html in, text out) and returns "" when the page does
not hold what it expects, so a caller keeps whatever it had.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from . import _fastjson as _fjson
import json
import re
from urllib.parse import parse_qs, urljoin, urlsplit

_MAX_VIDEOS = 60
_MAX_POSTS = 40
_MAX_PROFILE_ITEMS = 40

# ── YouTube ────────────────────────────────────────────────────────────────

_YT_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com")


def is_youtube_list(url: str) -> bool:
    """A YouTube page that lists videos (results, channel tabs, playlists),
    never a watch page: that one has its own reader."""
    u = urlsplit(url)
    if (u.hostname or "").lower() not in _YT_HOSTS:
        return False
    path = u.path or "/"
    return not path.startswith(("/watch", "/embed", "/shorts/", "/live/"))


def _vm_text(node) -> str:
    """``{"content": "..."}`` of a view-model text node."""
    return str(node.get("content") or "").strip() if isinstance(node, dict) else ""


def _collect_yt_renderers(root: Any) -> dict[str, list[dict]]:
    """Single iterative stack walk collecting all target YouTube renderer dicts
    in one pass instead of 6 separate recursive _walk() traversals (~6x faster)."""
    buckets: dict[str, list[dict]] = {
        "videoRenderer": [],
        "reelItemRenderer": [],
        "channelMetadataRenderer": [],
        "lockupViewModel": [],
        "gridVideoRenderer": [],
        "shortsLockupViewModel": [],
    }
    stack: list[Any] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            # Push in reverse order so left-to-right document order is preserved
            items = list(node.items())
            for k, v in items:
                if k in buckets and isinstance(v, dict):
                    buckets[k].append(v)
            for _k, v in reversed(items):
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(node, list):
            for v in reversed(node):
                if isinstance(v, (dict, list)):
                    stack.append(v)
    return buckets


def _lockup_rows(cards: list[dict], seen: set[str], default_channel: str) -> list[str]:
    """Rows for ``lockupViewModel`` cards: the layout channel tabs (and some
    result shelves) use, which carry no ``videoRenderer`` at all. Ad lockups
    have no ``lockupMetadataViewModel`` and are skipped."""
    from .providers.youtube import HOST, _walk

    out: list[str] = []
    for card in cards:
        vid = str(card.get("contentId") or "")
        ctype = str(card.get("contentType") or "")
        meta = (card.get("metadata") or {}).get("lockupMetadataViewModel")
        if not vid or vid in seen or not isinstance(meta, dict) or "VIDEO" not in ctype:
            continue
        title = " ".join(_vm_text(meta.get("title")).split())
        if not title:
            continue
        seen.add(vid)
        parts: list[str] = []
        rows = ((meta.get("metadata") or {}).get("contentMetadataViewModel") or {}).get("metadataRows") or []
        for row in rows if isinstance(rows, list) else []:
            for part in (row.get("metadataParts") or []) if isinstance(row, dict) else []:
                if not isinstance(part, dict):
                    continue
                # The spoken label is the full figure ("55 thousand views").
                txt = str(part.get("accessibilityLabel") or "") or _vm_text(part.get("text"))
                if txt:
                    parts.append(txt)
        length = ""
        for badge in _walk(card.get("contentImage") or {}, "thumbnailBadgeViewModel"):
            length = str(badge.get("text") or "")
            if length:
                break
        if default_channel and not any(default_channel.lower() in p.lower() for p in parts):
            parts.insert(0, default_channel)
        if length:
            parts.append(length)
        out.append(" | ".join([title, *parts, f"https://{HOST}/watch?v={vid}"]))
    return out


def _shorts_rows(cards: list[dict], seen: set[str]) -> list[str]:
    from .providers.youtube import HOST

    out: list[str] = []
    for card in cards:
        ent = str(card.get("entityId") or "")
        vid = ent.rsplit("shorts-shelf-item-", 1)[-1] if "shorts-shelf-item-" in ent else ""
        over = card.get("overlayMetadata") or {}
        title = " ".join(_vm_text(over.get("primaryText")).split())
        if not vid or vid in seen or not title:
            continue
        seen.add(vid)
        views = _vm_text(over.get("secondaryText"))
        out.append(" | ".join(x for x in (title, "Short", views, f"https://{HOST}/shorts/{vid}") if x))
    return out


def youtube_list_text(html: str, url: str = "") -> str:
    """Every video a results / channel / playlist page holds, one row each:
    ``title | channel | views | age | length | watch URL``. "" when the page
    has no ``ytInitialData`` or no video in it."""
    from .providers.youtube import _text, _videos_from_data, extract_initial_data

    data = extract_initial_data(html)
    if not data:
        return ""
    buckets = _collect_yt_renderers(data)
    rows: list[str] = []
    seen: set[str] = set()
    for doc in _videos_from_data(data, video_renderers=buckets["videoRenderer"], reel_renderers=[]):
        m = doc.meta
        if m.get("shorts"):
            continue
        vid = str(m.get("video_id") or "")
        if not vid or vid in seen:
            continue
        seen.add(vid)
        parts = [doc.title, m.get("channel") or "", m.get("views_raw") or "", m.get("age_text") or "",
                 "LIVE" if m.get("live") else (m.get("duration") or ""), doc.url]
        row = " | ".join(p for p in parts if p)
        if m.get("description"):
            row += f"\n  {m['description']}"
        rows.append(row)
    channel, about = "", ""
    for meta in buckets["channelMetadataRenderer"]:
        channel = str(meta.get("title") or "")
        about = " ".join(str(meta.get("description") or "").split())[:500]
        break
    rows += _lockup_rows(buckets["lockupViewModel"], seen, channel)
    # Grid cards of the older channel layout.
    for r in buckets["gridVideoRenderer"]:
        vid = str(r.get("videoId") or "")
        title = " ".join(_text(r.get("title")).split())
        if not vid or vid in seen or not title:
            continue
        seen.add(vid)
        parts = [title, channel, _text(r.get("viewCountText")), _text(r.get("publishedTimeText")),
                 f"https://www.youtube.com/watch?v={vid}"]
        rows.append(" | ".join(p for p in parts if p))
    shorts = _shorts_rows(buckets["shortsLockupViewModel"], seen)
    if not rows and not shorts:
        return ""
    q = (parse_qs(urlsplit(url).query).get("search_query") or [""])[0]
    head = []
    if q:
        head.append(f'YouTube results for "{q}"')
    elif channel:
        head.append(f"YouTube channel: {channel}")
        if about:
            head.append(about)
    out = "\n\n".join(head)
    if rows:
        out += ("\n\n" if out else "") + "## Videos\n\n" + "\n".join(f"- {r}" for r in rows[:_MAX_VIDEOS])
    if shorts:
        out += ("\n\n" if out else "") + "## Shorts\n\n" + "\n".join(f"- {r}" for r in shorts[:20])
    return out


# ── X / Twitter ────────────────────────────────────────────────────────────

_X_HOSTS = ("x.com", "www.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com", "mobile.x.com")
_SCRIPT = re.compile(r"<script\b[^>]*>(.*?)</script>", re.S | re.I)
_JS_STRING = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"', re.S)
#: What the prose extractor leaks from X's streamed markup.
X_SCRIPT_JUNK = re.compile(
    r"window\.__xClientTextFormatters\?\.run\([^;]*\);?"
    r"|\[(?:\"[\w-]+\",?)+\]\.forEach\(function\(name\)\{.*?document\.currentScript\.remove\(\)", re.S)


def is_x(url: str) -> bool:
    return (urlsplit(url).hostname or "").lower() in _X_HOSTS


def _x_payloads(html: str):
    """Each JSON document X streamed as a JS string literal (one per Relay
    query), decoded. A literal that is not JSON, or has no post or user in
    it, is skipped unparsed."""
    if "full_text" not in html and "screen_name" not in html:
        return
    for sm in _SCRIPT.finditer(html):
        body = sm.group(1)
        if 'full_text\\"' not in body and 'screen_name\\"' not in body:
            continue
        for lit in _JS_STRING.finditer(body):
            raw = lit.group(0)
            if len(raw) < 200 or not raw.startswith('"{\\"'):
                continue
            try:
                data = _fjson.loads(_fjson.loads(raw))
            except (ValueError, TypeError):
                continue
            if isinstance(data, dict):
                yield data


def _x_walk(node, depth: int = 0):
    """Every post object (one with ``details.full_text``) under ``node``."""
    if depth > 60:
        return
    if isinstance(node, dict):
        det = node.get("details")
        if isinstance(det, dict) and isinstance(det.get("full_text"), str):
            yield node
        for v in node.values():
            if isinstance(v, (dict, list)):
                yield from _x_walk(v, depth + 1)
    elif isinstance(node, list):
        for v in node:
            if isinstance(v, (dict, list)):
                yield from _x_walk(v, depth + 1)


def _x_users(node, depth: int = 0):
    if depth > 60:
        return
    if isinstance(node, dict):
        if node.get("__typename") == "User" and isinstance(node.get("core"), dict) \
                and node["core"].get("screen_name"):
            yield node
        for v in node.values():
            if isinstance(v, (dict, list)):
                yield from _x_users(v, depth + 1)
    elif isinstance(node, list):
        for v in node:
            if isinstance(v, (dict, list)):
                yield from _x_users(v, depth + 1)


def _n(v) -> str:
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return ""


@dataclass(frozen=True)
class _XPost:
    pid: str
    block: str
    created_ms: int = 0
    handle: str = ""
    parent: str = ""


def _x_urls(node, depth: int = 0):
    """URL entities, including the separate entity_set of a long post."""
    if depth > 10:
        return
    if isinstance(node, dict):
        if node.get("url") and node.get("expanded_url"):
            yield node
        for v in node.values():
            if isinstance(v, (dict, list)):
                yield from _x_urls(v, depth + 1)
    elif isinstance(node, list):
        for v in node:
            yield from _x_urls(v, depth + 1)


def _x_media(tw: dict) -> list[dict]:
    legacy = tw.get("legacy") or {}
    entities = legacy.get("entities") or {}
    extended = legacy.get("extended_entities") or {}
    return [m for m in (
        *(tw.get("media_entities2") or []),
        *(entities.get("media") or []),
        *(extended.get("media") or []),
    ) if isinstance(m, dict)]


def _x_without_media_links(text: str, media: list[dict]) -> str:
    """Drop only wrappers known to be media, not every unresolved t.co link."""
    spans = []
    for m in media:
        wrapper = str(m.get("url") or "")
        if wrapper:
            text = text.replace(wrapper, "")
        idx = m.get("indices") or []
        if len(idx) == 2 and all(isinstance(v, int) for v in idx):
            spans.append(tuple(idx))
    for start, end in sorted(spans, reverse=True):
        if 0 <= start < end <= len(text) and re.fullmatch(r"https://t\.co/\w+", text[start:end]):
            text = text[:start] + text[end:]
    return text.strip()


def _x_post(tw: dict) -> _XPost | None:
    det = tw.get("details") or {}
    text = str(det.get("full_text") or "")
    note = tw.get("note_tweet")
    if isinstance(note, dict):
        # A long post: ``full_text`` is its first 280 chars.
        for cand in _x_strings(note, "text"):
            if len(cand) > len(text):
                text = cand
    legacy = tw.get("legacy") or {}
    media = _x_media(tw)
    # Entity indices address the pre-expansion text.
    text = _x_without_media_links(text, media)
    for root in (tw.get("url_entities"), legacy.get("entities"), note):
        for ent in _x_urls(root):
            text = text.replace(str(ent["url"]), str(ent["expanded_url"]))
    user = (((tw.get("core") or {}).get("user_results") or {}).get("result") or {}).get("core") or {}
    name, handle = str(user.get("name") or ""), str(user.get("screen_name") or "")
    pid = str(tw.get("rest_id") or "")
    parent = next(_x_strings(tw.get("reply_to_results"), "rest_id"), "")
    ms = det.get("created_at_ms")
    when = ""
    if isinstance(ms, (int, float)) and ms > 0:
        when = _dt.datetime.fromtimestamp(ms / 1000, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    c = tw.get("counts") or {}
    counts = ", ".join(f"{_n(c.get(k))} {label}" for k, label in (
        ("reply_count", "replies"), ("retweet_count", "reposts"), ("favorite_count", "likes"),
        ("quote_count", "quotes")) if _n(c.get(k)))
    views = _n((tw.get("views") or {}).get("count"))
    if views:
        counts = f"{counts}, {views} views" if counts else f"{views} views"
    if not text and not media:
        return None
    who = f"{name} (@{handle})" if name and handle else (f"@{handle}" if handle else name)
    head = " | ".join(x for x in (who, when, counts) if x)
    kinds = sorted({str(m.get("type") or "media") for m in media})
    body = text + (f"\n  [{', '.join(kinds)} attached]" if kinds else "")
    link = f"https://x.com/{handle}/status/{pid}" if handle and pid else ""
    block = f"- {head}\n  " + body.replace("\n", "\n  ") + (f"\n  {link}" if link else "")
    return _XPost(pid or text[:80], block, int(ms) if isinstance(ms, (int, float)) else 0,
                  handle=handle, parent=parent)


def _x_dom_post(article) -> _XPost | None:
    """Read a rendered post when X serves DOM instead of streamed Relay JSON.

    Current logged-out pages use ``div[lang][dir=auto]`` for post text; older
    pages expose the same text as ``data-testid=tweetText``. A status permalink
    supplies the author and id, so neither the text nor a reply depends on CSS
    class names or a particular post's wording.
    """
    handle = pid = when = ""
    for a in article.css("a[href]"):
        parts = [p for p in urlsplit(a.attributes.get("href") or "").path.split("/") if p]
        if len(parts) < 3 or parts[1] != "status" or not parts[2].isdigit():
            continue
        if not pid:
            handle, pid = parts[0], parts[2]
        times = a.css("time")
        label = (times[0].text(separator=" ", strip=True) if times
                 else a.text(separator=" ", strip=True))
        if label and label.lower() not in ("view media", "show more"):
            when = label[:80]
            if not pid:
                handle, pid = parts[0], parts[2]
            break
    if not pid:
        return None
    name = ""
    for a in article.css("a[href]"):
        path = urlsplit(a.attributes.get("href") or "").path.rstrip("/")
        if path.lower() != f"/{handle.lower()}":
            continue
        cand = a.text(separator=" ", strip=True)
        if cand and cand != f"@{handle}" and len(cand) <= 100:
            name = cand
            break
    if not name:
        # oEmbed puts ``-- Display Name (@handle)`` in text, not a profile link.
        m = re.search(r"[—–-]\s*([^()\n]+?)\s*\(@" + re.escape(handle) + r"\)",
                      article.text(separator=" ", strip=True))
        if m:
            name = m.group(1).strip()
    nodes = (article.css('[data-testid="tweetText"]')
             or article.css('div[lang][dir="auto"], p[lang]'))
    text = "\n\n".join(t for t in (n.text(separator=" ", strip=True) for n in nodes) if t)
    media = article.css('img[src*="pbs.twimg.com/media/"], video')
    counts = ""
    for group in article.css('[role="group"][aria-label]'):
        label = group.attributes.get("aria-label") or ""
        found = re.findall(r"([\d,]+)\s+(replies|reply|reposts|repost|likes|like|quotes|quote|bookmarks|views|view)\b",
                           label, re.I)
        if found:
            counts = ", ".join(f"{_n(n.replace(',', ''))} {kind.lower()}" for n, kind in found)
            break
    if not text and not media:
        return None
    who = f"{name} (@{handle})" if name else f"@{handle}"
    head = " | ".join(x for x in (who, when, counts) if x)
    body = text + ("\n  [media attached]" if media else "")
    link = f"https://x.com/{handle}/status/{pid}"
    return _XPost(pid, f"- {head}\n  " + body.replace("\n", "\n  ") + f"\n  {link}", handle=handle)


def _x_strings(node, key: str, depth: int = 0):
    if depth > 8:
        return
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key and isinstance(v, str):
                yield v
            elif isinstance(v, (dict, list)):
                yield from _x_strings(v, key, depth + 1)
    elif isinstance(node, list):
        for v in node:
            yield from _x_strings(v, key, depth + 1)


def _x_quoted_ids(tw: dict) -> set[str]:
    out = set()
    for key in ("quoted_status_result", "quoted_status"):
        for quoted in _x_walk(tw.get(key) or {}):
            if quoted.get("rest_id"):
                out.add(str(quoted["rest_id"]))
    return out


def x_posts_text(html: str, url: str = "") -> str:
    """The posts and loaded replies an X page holds, from Relay data or its DOM.

    An empty result means that neither representation contained a post (a login
    wall, an empty search page, or a markup version not yet understood).
    """
    posts: dict[str, _XPost] = {}
    order: list[str] = []
    quoted: set[str] = set()
    users: dict[str, dict] = {}
    user_sizes: dict[str, int] = {}
    for data in _x_payloads(html):
        for tw in _x_walk(data):
            got = _x_post(tw)
            if got is None:
                continue
            quoted.update(_x_quoted_ids(tw))
            # The same post may arrive twice (a hero copy and a thread copy);
            # the fuller copy is kept, in first-seen order.
            if got.pid not in posts:
                order.append(got.pid)
                posts[got.pid] = got
            elif len(got.block) > len(posts[got.pid].block):
                posts[got.pid] = got
        for u in _x_users(data):
            handle = str(u["core"]["screen_name"]).lower()
            sz = len(json.dumps(u))
            if sz > user_sizes.get(handle, 0):
                users[handle] = u
                user_sizes[handle] = sz
    dom = not posts
    if dom:
        from selectolax.parser import HTMLParser

        for article in HTMLParser(html).css("article, blockquote.twitter-tweet"):
            got = _x_dom_post(article)
            if got is not None and got.pid not in posts:
                order.append(got.pid)
                posts[got.pid] = got
    if not posts:
        return ""
    path = [p for p in (urlsplit(url).path or "").split("/") if p]
    out: list[str] = []
    status_id = path[2] if len(path) >= 3 and path[1].lower() == "status" else ""
    owner = users.get(path[0].lower()) if path else None
    if owner and not status_id:
        core = owner["core"]
        line = f"{core.get('name') or ''} (@{core.get('screen_name')})".strip()
        bio = str((owner.get("profile_bio") or {}).get("description") or "")
        rel = owner.get("relationship_counts") or {}
        facts = ", ".join(x for x in (
            f"{_n(rel.get('followers'))} followers" if _n(rel.get("followers")) else "",
            f"{_n(rel.get('following'))} following" if _n(rel.get("following")) else "",
            f"{_n((owner.get('tweet_counts') or {}).get('tweets'))} posts"
            if _n((owner.get("tweet_counts") or {}).get("tweets")) else "",
            str((owner.get("location") or {}).get("location") or "")) if x)
        out.append("\n".join(x for x in (line, bio, facts) if x))
    def block(pid: str) -> str:
        post = posts[pid]
        if not post.parent or post.parent == status_id:
            return post.block
        parent = posts.get(post.parent)
        who = f"@{parent.handle}" if parent is not None and parent.handle else f"post {post.parent}"
        return post.block + f"\n  in reply to {who}"

    if status_id and status_id in posts:
        out.append("## Post\n\n" + posts[status_id].block)
        rest = [p for p in order if p != status_id and p not in quoted]
        if dom:
            # A reply permalink can put ancestors BEFORE the focal post and
            # its loaded replies after it. This markup has no parent ids, but
            # the focal permalink still separates the two conversation sides.
            focal = order.index(status_id)
            earlier = [p for p in rest if order.index(p) < focal]
            replies = [p for p in rest if order.index(p) > focal]
            if earlier:
                out.append("## Earlier in thread\n\n" + "\n".join(block(p) for p in earlier[:_MAX_POSTS]))
            if replies:
                out.append("## Replies\n\n" + "\n".join(block(p) for p in replies[:_MAX_POSTS]))
        else:
            ancestors: set[str] = set()
            parent = posts[status_id].parent
            while parent and parent in posts and parent not in ancestors:
                ancestors.add(parent)
                parent = posts[parent].parent
            earlier = [p for p in rest if p in ancestors]
            if earlier:
                out.append("## Earlier in thread\n\n" + "\n".join(block(p) for p in earlier[:_MAX_POSTS]))
            replies = {p for p in rest if posts[p].parent == status_id}
            changed = True
            while changed:
                changed = False
                for p in rest:
                    if p not in replies and posts[p].parent in replies:
                        replies.add(p)
                        changed = True
            rows = [p for p in rest if p in replies]
            if rows:
                out.append("## Replies\n\n" + "\n".join(block(p) for p in rows[:_MAX_POSTS]))
            other = [p for p in rest if p not in ancestors and p not in replies]
            if other:
                out.append("## Other posts\n\n" + "\n".join(block(p) for p in other[:_MAX_POSTS]))
    else:
        if status_id:
            out.append("## Post\n\nThe requested post is not present in the page data returned by X.")
        rows = [p for p in order if p not in quoted]
        out.append("## Posts\n\n" + "\n".join(posts[p].block for p in rows[:_MAX_POSTS]))
        if owner and re.search(r"Sign in to X|Log in with username or email|Continue with phone", html, re.I):
            out.append("Only the posts X serves to a signed-out visitor are listed; "
                       "the full timeline needs a signed-in session.")
    if "<!-- searchio:x-oembed -->" in html:
        out.append("Public X oEmbed fallback: only the focal post is included; replies are not "
                   "part of this representation.")
    if len(order) > _MAX_POSTS:
        out.append(f"At most {_MAX_POSTS} posts are shown in each section; X returned {len(order)} "
                   "in this response. More replies may require scrolling or a signed-in session.")
    return "\n\n".join(out)


# ── LinkedIn public profiles ────────────────────────────────────────────────


def is_linkedin_profile(url: str) -> bool:
    """A personal public-profile URL, including LinkedIn's localized hosts."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    path = [p for p in parts.path.split("/") if p]
    return ((host == "linkedin.com" or host.endswith(".linkedin.com"))
            and len(path) == 2 and path[0].lower() == "in" and bool(path[1]))


def _li_key(url: str) -> str:
    try:
        path = [p for p in urlsplit(url).path.split("/") if p]
    except ValueError:
        return ""
    return "/".join(path[:2]).lower() if len(path) >= 2 and path[0].lower() == "in" else ""


def linkedin_profile_detail_url(url: str, base_url: str) -> str:
    """Canonical same-person public detail/activity URL, else ``""``.

    The path shape is generic; the caller decides whether the base profile
    actually linked to it. No endpoint is guessed from an account slug.
    """
    if not is_linkedin_profile(base_url):
        return ""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if (parts.scheme not in ("http", "https") or parts.username or parts.password
                or parts.port not in (None, 443)):
            return ""
    except ValueError:
        return ""
    if not (host == "linkedin.com" or host.endswith(".linkedin.com")):
        return ""
    path = [p for p in parts.path.split("/") if p]
    if len(path) != 4 or _li_key(url) != _li_key(base_url):
        return ""
    if path[2].lower() not in ("details", "recent-activity"):
        return ""
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,60}", path[3], re.I) is None:
        return ""
    return f"https://{host}/" + "/".join(path) + "/"


def _li_detail_links(root, base_url: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for anchor in root.css("a[href]"):
        href = anchor.attributes.get("href") or ""
        if not href or href.startswith(("#", "javascript:")):
            continue
        candidate = linkedin_profile_detail_url(urljoin(base_url, href), base_url)
        key = (urlsplit(candidate).path if candidate else "").casefold()
        if candidate and key not in seen:
            seen.add(key)
            out.append(candidate)
    return out


def linkedin_detail_links(html: str, base_url: str) -> list[str]:
    """Public detail/activity links explicitly present in a profile response."""
    if not is_linkedin_profile(base_url):
        return []
    from selectolax.parser import HTMLParser

    return _li_detail_links(HTMLParser(html), base_url)


def _li_clean(value) -> str:
    return " ".join(str(value or "").split()).strip()


def _li_node_text(node) -> str:
    return _li_clean(node.text(separator=" ", strip=True)) if node is not None else ""


def _li_html(value) -> str:
    """Schema.org descriptions carry <br> paragraph breaks and HTML entities."""
    raw = str(value or "")
    if not raw:
        return ""
    raw = re.sub(r"<br\s*/?>", "\n", raw, flags=re.I)
    raw = re.sub(r"</(?:p|div|li)>", "\n", raw, flags=re.I)
    from selectolax.parser import HTMLParser

    text = HTMLParser("<div>" + raw + "</div>").text()
    return "\n".join(_li_clean(line) for line in text.splitlines() if _li_clean(line))


def _li_typed(node: dict, kind: str) -> bool:
    typ = node.get("@type") if isinstance(node, dict) else None
    return typ == kind or isinstance(typ, list) and kind in typ


def _li_graph(root) -> list[dict]:
    """Top-level JSON-LD entities; nested authors are not focal profiles."""
    out: list[dict] = []
    for script in root.css('script[type="application/ld+json"]'):
        try:
            data = _fjson.loads(script.text() or "")
        except (ValueError, TypeError):
            continue
        candidates = data if isinstance(data, list) else [data]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            graph = candidate.get("@graph")
            nodes = graph if isinstance(graph, list) else [candidate]
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                out.append(node)
                main = node.get("mainEntity")
                if _li_typed(node, "ProfilePage") and isinstance(main, dict):
                    out.append(main)
    return out


def _li_person(graph: list[dict], url: str) -> dict:
    people = [node for node in graph if _li_typed(node, "Person")]
    key = _li_key(url)
    for person in people:
        for field in ("sameAs", "url", "mainEntityOfPage"):
            value = person.get(field)
            if isinstance(value, dict):
                value = value.get("@id") or value.get("url")
            if isinstance(value, str) and _li_key(value) == key:
                return person
    # A single person with no profile identifier is still safe. An explicit
    # URL for somebody else is a conflict, not a reason to guess the focal person.
    if len(people) != 1:
        return {}
    person = people[0]
    for field in ("sameAs", "url", "mainEntityOfPage"):
        value = person.get(field)
        if isinstance(value, dict):
            value = value.get("@id") or value.get("url")
        if isinstance(value, str) and _li_key(value):
            return {}
    return person


def _li_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _li_dates(role: dict, *, present: bool = False) -> str:
    start = _li_clean(role.get("startDate"))
    end = _li_clean(role.get("endDate"))
    if start and end:
        return f"{start} – {end}" if start != end else start
    if start:
        return f"{start} – Present" if present else start
    return end


def _li_row(parts, description: str = "", url: str = "") -> str:
    values = [_li_clean(p) for p in parts]
    row = "- " + " | ".join(v for v in values if v and v not in {"-", "–", "—"})
    if description:
        row += "\n  " + description.replace("\n", "\n  ")
    if url and url not in row:
        row += f"\n  {url}"
    return row


def _li_cap(rows: list[str], limit: int = _MAX_PROFILE_ITEMS) -> list[str]:
    limit = max(1, int(limit))
    if len(rows) <= limit:
        return rows
    return rows[:limit] + [
        f"{len(rows) - limit} additional entries were present in this public response."
    ]


def _li_card(card, base_url: str) -> str:
    def first(selectors: str):
        node = card.css_first(selectors)
        return _li_node_text(node)

    title = first(".profile-section-card__title, .base-main-card__title, h3")
    subtitle = first(".profile-section-card__subtitle, .base-main-card__subtitle, h4")
    meta = []
    for node in card.css(".profile-section-card__subtitle-meta, .profile-section-card__meta, "
                         ".base-main-card__metadata, .date-range, time"):
        parent = node.parent
        if node.tag == "time" and parent is not None and "date-range" in (parent.attributes.get("class") or ""):
            continue
        value = _li_node_text(node)
        if value and value not in meta and value not in (title, subtitle):
            meta.append(value)
    description = first(".profile-section-card__description, .base-main-card__description, "
                        ".profile-section-card__content")
    if not description:
        # Current public cards use unclassed headings plus show-more-less text.
        # Prefer the full representation when LinkedIn includes both variants.
        for selector in (".show-more-less-text__text--full", ".show-more-less-text__text--less",
                         ".show-more-less-text"):
            description = first(selector)
            if description:
                break
    description = re.sub(r"\s*(?:Show more|See more)\s*$", "", description, flags=re.I)
    if not title:
        # Some older cards have no heading classes. Keep their public text, but
        # drop action-only rows and nested duplicates.
        title = _li_node_text(card)
    if not title or title.lower() in {"show more", "see more", "view profile"}:
        return ""
    link = card.css_first("h3 a[href], .profile-section-card__title a[href]") or card.css_first("a[href]")
    href = (link.attributes.get("href") or "") if link is not None else ""
    url = urljoin(base_url, href) if href and not href.startswith(("#", "javascript:")) else ""
    try:
        host = (urlsplit(url).hostname or "").lower() if url else ""
        if host == "linkedin.com" or host.endswith(".linkedin.com"):
            url = urlsplit(url)._replace(query="", fragment="").geturl()
    except ValueError:
        url = ""
    return _li_row([title, subtitle, *meta], description, url)


def _li_section(section, base_url: str, max_items: int = _MAX_PROFILE_ITEMS) -> str:
    heading_node = section.css_first(".core-section-container__title, .aside-section-container__title, h2")
    heading = _li_node_text(heading_node)
    rows = []
    cards = section.css("li.profile-section-card, li.base-main-card, li.base-card")
    for card in cards:
        row = _li_card(card, base_url)
        if row and row not in rows:
            rows.append(row)
    if not rows:
        # Skills, languages and older section layouts use bare list items.
        for item in section.css("li"):
            value = _li_node_text(item)
            if value and value.lower() not in {"show more", "see more", "view profile"}:
                row = "- " + value
                if row not in rows:
                    rows.append(row)
    if not rows:
        content = section.css_first(".core-section-container__content") or section
        value = _li_node_text(content)
        if heading and value.startswith(heading):
            value = value[len(heading):].strip()
        if value and not re.search(r"sign in|join now|password", value, re.I):
            rows = [value]
    if not rows:
        return ""
    return (f"## {heading}\n\n" if heading else "") + "\n".join(_li_cap(rows, max_items))


def _li_is_education(org: dict) -> bool:
    if any(_li_typed(org, kind) for kind in ("EducationalOrganization", "CollegeOrUniversity", "School")):
        return True
    url = _li_clean(org.get("url"))
    try:
        return urlsplit(url).path.lower().startswith("/school/")
    except ValueError:
        return False


def _li_experience(person: dict) -> list[str]:
    """JSON-LD fallback: current roles plus former employers, never schools.

    LinkedIn uses ``alumniOf`` for both educational organizations and former
    employers. The complete DOM experience section is preferred by the caller;
    this fallback keeps those two graph populations correctly separated when
    no usable DOM section was returned.
    """
    current = [org for org in _li_list(person.get("worksFor")) if isinstance(org, dict)]
    former = [org for org in _li_list(person.get("alumniOf"))
              if isinstance(org, dict) and not _li_is_education(org)]
    titles = [_li_clean(v) for v in _li_list(person.get("jobTitle"))]
    rows = []
    for i, org in enumerate(current + former):
        role = org.get("member") if isinstance(org.get("member"), dict) else {}
        title = titles[i] if i < len(titles) else _li_clean(role.get("jobTitle") or role.get("roleName"))
        row = _li_row(
            [title, org.get("name"), _li_dates(role, present=i < len(current)), org.get("location")],
            _li_html(role.get("description")), _li_clean(org.get("url")),
        )
        if row not in rows:
            rows.append(row)
    return rows


def _li_education(person: dict) -> list[str]:
    rows = []
    for org in _li_list(person.get("alumniOf")):
        if not isinstance(org, dict) or not _li_is_education(org):
            continue
        role = org.get("member") if isinstance(org.get("member"), dict) else {}
        rows.append(_li_row(
            [org.get("name"), _li_dates(role)], _li_html(role.get("description")), _li_clean(org.get("url"))
        ))
    return rows


def _li_articles(graph: list[dict]) -> list[str]:
    rows = []
    for node in graph:
        if not _li_typed(node, "Article"):
            continue
        title = _li_clean(node.get("headline") or node.get("name"))
        url = _li_clean(node.get("url"))
        if title or url:
            row = _li_row([title, node.get("datePublished")], url=url)
            if row not in rows:
                rows.append(row)
    return rows


def _li_activity(graph: list[dict]) -> list[str]:
    rows = []
    for node in graph:
        if not _li_typed(node, "DiscussionForumPosting"):
            continue
        author = node.get("author")
        if isinstance(author, dict):
            author = author.get("name")
        elif isinstance(author, list):
            author = ", ".join(_li_clean(a.get("name") if isinstance(a, dict) else a) for a in author)
        row = _li_row(
            [author, node.get("datePublished")], _li_html(node.get("text") or node.get("headline")),
            _li_clean(node.get("url")),
        )
        if row != "- " and row not in rows:
            rows.append(row)
    return rows


#: LinkedIn localizes the open-ended date on a current DOM role. worksFor is
#: the fallback when no explicitly current DOM role was returned; former roles
#: in alumniOf are never promoted to current employment.
_LI_PRESENT = re.compile(
    r"(?<![\w])(?:present|presente|aujourd['’]?hui|actualidad|atualmente|heute|"
    r"attualmente|heden|nu|nå|obecnie|prezent|günümüz)(?![\w])", re.I
)


def _li_current_roles(sections: dict, person: dict) -> list[dict]:
    """Structured current roles from the profile itself, never its SERP snippet."""
    roles: list[dict] = []

    def add(title, company, dates="", location=""):
        title, company = _li_clean(title), _li_clean(company)
        dates, location = _li_clean(dates), _li_clean(location)
        if not company:
            return
        row = {"title": title, "company": company, "dates": dates,
               "location": location, "current": True}
        key = (title.casefold(), company.casefold(), dates.casefold())
        if all((r["title"].casefold(), r["company"].casefold(), r["dates"].casefold()) != key
               for r in roles):
            roles.append(row)

    section = sections.get("experience")
    if section is not None:
        for card in section.css("li.profile-section-card, li.base-main-card, li.base-card"):
            title = _li_node_text(card.css_first(
                ".profile-section-card__title, .base-main-card__title, h3"))
            company = _li_node_text(card.css_first(
                ".profile-section-card__subtitle, .base-main-card__subtitle, h4"))
            meta = [_li_node_text(n) for n in card.css(
                ".profile-section-card__subtitle-meta, .profile-section-card__meta, "
                ".base-main-card__metadata, .date-range")]
            date_text = " ".join(v for v in meta if v)
            if _LI_PRESENT.search(date_text):
                dates = _li_node_text(card.css_first(".date-range")) or date_text
                add(title, company, dates)
    if roles:
        return roles

    titles = [_li_clean(v) for v in _li_list(person.get("jobTitle"))]
    for i, org in enumerate(_li_list(person.get("worksFor"))):
        if not isinstance(org, dict):
            continue
        role = org.get("member") if isinstance(org.get("member"), dict) else {}
        # An end date is explicit contrary evidence even if a producer mislabels
        # the organization as worksFor.
        if _li_clean(role.get("endDate")):
            continue
        title = titles[i] if i < len(titles) else _li_clean(role.get("jobTitle") or role.get("roleName"))
        add(title, org.get("name"), _li_dates(role, present=True), org.get("location"))
    return roles


def linkedin_profile_data(
    html: str, url: str = "", *, max_items: int = _MAX_PROFILE_ITEMS,
) -> tuple[str, dict]:
    """Render a public profile and return its typed discovery fields together.

    Only the requested ``/in/`` profile is accepted. Related profiles, sign-in
    dialogs and generic listing rows are deliberately excluded. Missing or
    sign-in-only fields are never inferred from search snippets.
    """
    if not is_linkedin_profile(url):
        return "", {}
    from selectolax.parser import HTMLParser

    root = HTMLParser(html)
    graph = _li_graph(root)
    person = _li_person(graph, url)
    name = _li_clean(person.get("name"))
    if not name:
        name = _li_node_text(root.css_first(".top-card-layout__title, h1[itemprop='name']"))
    if not name:
        return "", {}
    canonical = urlsplit(url)._replace(query="", fragment="").geturl()
    for value in (person.get("sameAs"), person.get("url")):
        if isinstance(value, str) and _li_key(value) == _li_key(url):
            canonical = value
            break
    headline = _li_node_text(root.css_first(".top-card-layout__headline"))
    address = person.get("address") if isinstance(person.get("address"), dict) else {}
    location = _li_clean(address.get("addressLocality") or address.get("addressRegion")
                         or address.get("addressCountry"))
    if not location:
        location = _li_node_text(root.css_first(".top-card__subline-item"))
    facts = []
    if location:
        facts.append(f"Location: {location}")
    if person.get("disambiguatingDescription"):
        facts.append(_li_clean(person["disambiguatingDescription"]))
    stats = person.get("interactionStatistic")
    for stat in _li_list(stats):
        if not isinstance(stat, dict):
            continue
        kind = _li_clean(stat.get("interactionType") or stat.get("name"))
        count = _n(stat.get("userInteractionCount"))
        if count and ("Follow" in kind or "follow" in kind):
            facts.append(f"Followers: {count}")
            break
    top = root.css_first(".top-card-layout")
    match = re.search(r"([\d,]+\+?)\s+connections\b", _li_node_text(top), re.I)
    if match:
        facts.append(f"Connections: {match.group(1)}")
    out = [f"# {name}"]
    if headline:
        out.append(headline)
    if facts:
        out.append("\n".join(facts))
    out.append(f"Profile: {canonical}")

    sections = {}
    for section in root.css("section[data-section]"):
        key = section.attributes.get("data-section") or ""
        if key and key not in sections:
            sections[key] = section
    about = _li_html(person.get("description"))
    if about:
        out.append("## About\n\n" + about)
    elif "summary" in sections:
        got = _li_section(sections["summary"], canonical, max_items)
        if got:
            out.append(got)
    # The public DOM includes current AND former roles; LinkedIn's graph splits
    # them across worksFor and alumniOf and can therefore be incomplete alone.
    experience = _li_section(sections["experience"], canonical, max_items) if "experience" in sections else ""
    if experience:
        out.append(experience)
    else:
        roles = _li_experience(person)
        if roles:
            out.append("## Experience\n\n" + "\n".join(_li_cap(roles, max_items)))
    education_key = "educationsDetails" if "educationsDetails" in sections else "education"
    if education_key in sections:
        got = _li_section(sections[education_key], canonical, max_items)
        if got:
            out.append(got)
    else:
        education = _li_education(person)
        if education:
            out.append("## Education\n\n" + "\n".join(_li_cap(education, max_items)))
    awards = [_li_clean(v) for v in _li_list(person.get("awards")) if _li_clean(v)]
    if awards:
        out.append("## Honors & Awards\n\n" + "\n".join("- " + v for v in _li_cap(awards, max_items)))
    articles = _li_articles(graph) if person else []
    if articles:
        out.append("## Articles\n\n" + "\n".join(_li_cap(articles, max_items)))
    activity = _li_activity(graph) if person else []
    if activity:
        out.append("## Activity\n\n" + "\n".join(_li_cap(activity, max_items)))

    handled = {"summary", "experience", "educationsDetails", "education", "posts"}
    if awards:
        handled.add("honors-and-awards")
    if articles:
        handled.add("articles")
    for key, section in sections.items():
        if key in handled:
            continue
        got = _li_section(section, canonical, max_items)
        if got:
            out.append(got)
    out.append("Public LinkedIn profile: only fields and entries returned in this response are "
               "included. Additional details may require a signed-in session.")
    record = {
        "name": name,
        "headline": headline,
        "location": location,
        "profile_url": canonical,
        "connections": match.group(1) if match else "",
        "current_roles": _li_current_roles(sections, person),
        "detail_links": _li_detail_links(root, url),
    }
    return "\n\n".join(out), record


def linkedin_profile_text(
    html: str, url: str = "", *, max_items: int = _MAX_PROFILE_ITEMS,
) -> str:
    """The readable representation of :func:`linkedin_profile_data`."""
    return linkedin_profile_data(html, url, max_items=max_items)[0]


# ── doc_from_fetch hook ────────────────────────────────────────────────────

def site_text(url: str, html: str, text: str, settings) -> str:
    """``text``, or the page's own data when a site reader has it. A reader
    that finds nothing leaves ``text`` alone."""
    if getattr(settings, "extract_youtube_lists", False) and is_youtube_list(url) \
            and "ytInitialData" in html:
        got = youtube_list_text(html, url)
        if got:
            # The visible markup of these pages is chrome (a footer); keep
            # any real prose there was, after the rows.
            return got if len(text.strip()) < 600 else f"{got}\n\n{text}"
    if getattr(settings, "extract_x_posts", False) and is_x(url):
        got = x_posts_text(html, url)
        if got:
            return got
        if "__xClientTextFormatters" in text:
            return X_SCRIPT_JUNK.sub(" ", text)
    if getattr(settings, "extract_linkedin_profiles", False) and is_linkedin_profile(url):
        got = linkedin_profile_text(html, url)
        if got:
            return got
    return text
