"""X post/conversation extraction across streamed, rendered and HTTP paths."""

from __future__ import annotations

import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx

import searchio.server as server
from searchio.config import Settings
from searchio.extract import doc_from_fetch
from searchio.leanread import x_oembed_fallback
from searchio.models import FetchResult
from searchio.net.ladder import _FETCH_SESSION
from searchio.sitedata import x_posts_text
from searchio.swarm.tools import ToolBridge
from tests.test_ladder_router import FakeLadder


def _post(pid: str, handle: str, text: str, *, parent: str = "", **extra) -> dict:
    return {
        "rest_id": pid,
        "details": {"full_text": text, "created_at_ms": 1_774_137_600_000},
        "core": {"user_results": {"result": {"core": {"name": handle.title(), "screen_name": handle}}}},
        "reply_to_results": {"rest_id": parent} if parent else {},
        "counts": {"reply_count": 2, "favorite_count": 9},
        **extra,
    }


def _stream(posts: list[dict]) -> str:
    return "<html><script>window.payload=" + json.dumps(json.dumps({"data": {"posts": posts}})) + "</script></html>"


DOM_STATUS = """<html><body><main>
<article>
  <a href="/root"><div>Root Author</div></a><a href="/root"><span>@root</span></a>
  <div dir="auto" lang="en"><span>The focal post with <a href="https://example.org/source">example.org</a>.</span></div>
  <a href="/root/status/100"><time datetime="2024-03-21T20:50:00.000Z">Mar 21, 2024</time></a>
  <div role="group" aria-label="7 replies, 2 reposts, 9 likes, 18 views"></div>
</article>
<article>
  <a href="/commenter"><div>Comment Author</div></a><a href="/commenter"><span>@commenter</span></a>
  <div dir="auto" lang="en"><span>A direct reply with its text.</span></div>
  <a href="/commenter/status/101">Mar 22, 2024</a>
  <div role="group" aria-label="1 reply, 3 reposts, 4 likes"></div>
</article>
<article>
  <a href="/imageauthor"><div>Image Author</div></a><a href="/imageauthor"><span>@imageauthor</span></a>
  <a href="/imageauthor/status/102">Mar 23, 2024</a>
  <a href="/imageauthor/status/102/photo/1"><img alt="Image" src="https://pbs.twimg.com/media/example.jpg"></a>
</article>
</main></body></html>"""


def test_current_browser_markup_reads_the_post_and_all_loaded_replies():
    text = x_posts_text(DOM_STATUS, "https://x.com/root/status/100")
    assert text.startswith("## Post")
    assert "Root Author (@root)" in text and "The focal post with example.org ." in text
    assert "Mar 21, 2024" in text and "7 replies, 2 reposts, 9 likes, 18 views" in text
    assert "https://x.com/root/status/100" in text
    assert "## Replies" in text and "A direct reply with its text." in text
    assert "https://x.com/commenter/status/101" in text
    assert "Image Author (@imageauthor)" in text and "[media attached]" in text
    assert len([line for line in text.splitlines() if line.startswith("- ")]) == 3


def test_rendered_reply_page_separates_ancestors_from_replies():
    text = x_posts_text(DOM_STATUS, "https://x.com/commenter/status/101")
    earlier, _, replies = text.partition("## Replies")
    assert "## Earlier in thread" in earlier and "The focal post with" in earlier
    assert "A direct reply with its text." in text.split("## Post", 1)[1].split("## Earlier", 1)[0]
    assert "Image Author (@imageauthor)" in replies


def test_older_rendered_tweet_text_is_also_supported():
    html = """<article><a href="/old">Old Author</a><a href="/old">@old</a>
    <div data-testid="tweetText">Older markup still works.</div>
    <a href="/old/status/7"><time datetime="2024-01-01">Jan 1, 2024</time></a></article>"""
    text = x_posts_text(html, "https://twitter.com/old/status/7")
    assert "Old Author (@old)" in text and "Older markup still works." in text
    assert "https://x.com/old/status/7" in text


def test_relay_replies_keep_parentage_and_quotes_are_not_replies():
    quoted = _post("2", "quoted", "Quoted content, not a reply")
    root = _post("1", "root", "Read https://t.co/story", quoted_status_result={"result": quoted},
                 url_entities=[{"url": "https://t.co/story", "expanded_url": "https://example.org/story"}])
    direct = _post("3", "direct", "A direct reply", parent="1")
    nested = _post("4", "nested", "A nested reply", parent="3")
    unrelated = _post("5", "other", "An injected recommendation")
    text = x_posts_text(_stream([root, quoted, direct, nested, unrelated]), "https://x.com/root/status/1")
    assert "https://example.org/story" in text and "t.co" not in text
    replies = text.split("## Replies\n\n", 1)[1].split("## Other posts", 1)[0]
    assert "A direct reply" in replies and "A nested reply" in replies
    assert "in reply to @direct" in replies
    assert "Quoted content" not in text
    assert "## Other posts" in text and "An injected recommendation" in text


def test_ancestors_are_not_mislabeled_as_replies():
    root = _post("1", "root", "The thread root")
    focal = _post("2", "focal", "A post in the middle", parent="1")
    reply = _post("3", "reply", "A response to the middle", parent="2")
    text = x_posts_text(_stream([root, focal, reply]), "https://x.com/focal/status/2")
    assert "## Earlier in thread" in text and "The thread root" in text
    assert text.index("## Earlier in thread") < text.index("## Replies")
    assert "A response to the middle" in text.split("## Replies", 1)[1]


def test_unresolved_non_media_links_and_long_post_entities_survive():
    link_only = _post("8", "link", "https://t.co/unresolved")
    long_post = _post(
        "9", "long", "Short preview", note_tweet={"note_tweet_results": {"result": {
            "text": "The complete long post https://t.co/complete",
            "entity_set": {"urls": [{"url": "https://t.co/complete",
                                      "expanded_url": "https://example.org/complete"}]},
        }}})
    text = x_posts_text(_stream([link_only, long_post]), "https://x.com/link")
    assert "https://t.co/unresolved" in text
    assert "The complete long post https://example.org/complete" in text


async def test_session_scoped_http_read_uses_structured_x_extraction(monkeypatch):
    async def fetch(url, **kwargs):
        assert kwargs["session"] == "tenant"
        return FetchResult(url=url, final_url="https://www.x.com/root/status/100", status=200,
                           body=DOM_STATUS, content_type="text/html", tier=2, via="browser")

    eng = SimpleNamespace(s=SimpleNamespace(read_via_engine=False, read_offloop_bytes=0),
                          ladder=SimpleNamespace(fetch=fetch))
    monkeypatch.setattr(server, "_engine", eng)
    transport = httpx.ASGITransport(app=server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        response = await client.get("/read", params={"url": "https://x.com/root/status/100", "session": "tenant"})
    assert response.status_code == 200, response.text
    assert "The focal post with" in response.json()["text"]
    assert "A direct reply with its text." in response.json()["text"]


async def test_rendered_swarm_read_uses_structured_x_extraction(tmp_path):
    async def fetch(url, **kwargs):
        assert kwargs["rendered"] is True and kwargs["force_tier"] == 2
        return FetchResult(url=url, final_url=url, status=200, body=DOM_STATUS,
                           content_type="text/html", tier=2, via="browser", rendered=True)

    eng = SimpleNamespace(s=Settings(state_dir=tmp_path, cache_enabled=False, swarm_read_via_engine=False),
                          ladder=SimpleNamespace(fetch=fetch), router=SimpleNamespace())
    text, error = await ToolBridge(eng).dispatch("read_page_rendered", {"url": "https://x.com/root/status/100"})
    assert not error, text
    assert "The focal post with" in text and "A direct reply with its text." in text
    assert "full-browser render" in text


OEMBED_URL = "https://x.com/lexfridman/status/1770825760162353449"


def _oembed() -> dict:
    return {
        "url": OEMBED_URL,
        "author_name": "Lex Fridman",
        "type": "rich",
        "provider_name": "X",
        "html": ('<blockquote class="twitter-tweet"><p lang="en" dir="ltr">Hello from the future</p>'
                 '&mdash; Lex Fridman (@lexfridman) <a href="' + OEMBED_URL
                 + '?ref_src=twsrc%5Etfw">March 21, 2024</a></blockquote>'
                 '<script async src="https://platform.x.com/widgets.js"></script>'),
    }


def test_public_oembed_is_validated_and_marks_partial_coverage():
    api, build = x_oembed_fallback("https://twitter.com/lexfridman/status/1770825760162353449?s=20")
    assert parse_qs(urlsplit(api).query)["url"] == [OEMBED_URL]
    title, markup = build(json.dumps(_oembed()))
    doc = doc_from_fetch(OEMBED_URL, markup)
    assert title == "Lex Fridman on X"
    assert "Lex Fridman (@lexfridman)" in doc.text
    assert "Hello from the future" in doc.text and "March 21, 2024" in doc.text
    assert OEMBED_URL in doc.text
    assert "## Replies" not in doc.text
    assert "only the focal post is included" in doc.text
    wrong = _oembed()
    wrong["url"] = "https://x.com/jack/status/20"
    assert build(json.dumps(wrong)) is None


class RefusedThenOEmbed(FakeLadder):
    def __init__(self, settings):
        super().__init__(settings, {
            2: (403, {"content-type": "text/html", "x-searchio-sidecar": "keyword:robot"}, "keyword:robot"),
        })
        self.api_sessions: list[str] = []

    async def fetch(self, url, **kwargs):
        if url.startswith("https://publish.x.com/oembed?"):
            self.api_sessions.append(_FETCH_SESSION.get())
            return FetchResult(url=url, final_url=url, status=200, body=json.dumps(_oembed()),
                               content_type="application/json", tier=0, via="http")
        return await super().fetch(url, **kwargs)


async def test_refused_status_recovers_public_post_without_tenant_cookies(tmp_path):
    settings = Settings(state_dir=tmp_path, cache_enabled=False, robots_policy="off",
                        sidecar_autostart=False, warm_pool_size=0)
    lad = RefusedThenOEmbed(settings)
    try:
        res = await lad.fetch(OEMBED_URL, force_tier=2, session="tenant", use_cache=False)
        assert res.status == 200 and res.via == "http+x-oembed"
        assert res.escalations[-1] == "x_public_oembed"
        assert lad.api_sessions == [lad.session_id]
        doc = doc_from_fetch(res.final_url, res.body)
        assert doc.title == "Lex Fridman on X"
        assert "Hello from the future" in doc.text
        assert "only the focal post is included" in doc.text
    finally:
        await lad.close()


async def test_healthy_full_page_never_pays_for_oembed(tmp_path):
    settings = Settings(state_dir=tmp_path, cache_enabled=False, robots_policy="off",
                        sidecar_autostart=False, warm_pool_size=0)
    lad = RefusedThenOEmbed(settings)
    healthy = "<html><body>" + "Full public conversation content. " * 40 + "</body></html>"
    lad.responses[2] = (200, {"content-type": "text/html"}, healthy)
    try:
        res = await lad.fetch(OEMBED_URL, force_tier=2, use_cache=False)
        assert res.status == 200 and res.body == healthy
        assert lad.api_sessions == []
    finally:
        await lad.close()
