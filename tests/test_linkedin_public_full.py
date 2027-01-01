"""Deep public LinkedIn reads: linked pages, bounded merging, and caller surfaces."""

from __future__ import annotations

import html as html_mod
import json
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

import searchio.mcp as mcp_mod
import searchio.profiles as profiles
import searchio.server as server
from searchio.config import Settings
from searchio.engine import Engine
from searchio.errors import ConfigError, TransientError
from searchio.models import Doc, FetchResult
from searchio.profiles import read_public_profile
from searchio.sitedata import linkedin_detail_links, linkedin_profile_text
from searchio.swarm.tools import ToolBridge, tool_defs
from tests.test_linkedin_reading import PROFILE_URL

EXPERIENCE_URL = "https://www.linkedin.com/in/ada-example/details/experience/"
ACTIVITY_URL = "https://www.linkedin.com/in/ada-example/recent-activity/comments/"
SKILLS_URL = "https://www.linkedin.com/in/ada-example/details/skills/"


def _page(
    *,
    roles=None,
    skills=None,
    posts=None,
    links=(),
    name="Ada Example",
    description="Public summary.",
) -> str:
    roles = roles if roles is not None else [{
        "title": "Principal Engineer", "company": "Example Systems",
        "dates": "2022 - Present", "description": "Leading platform architecture",
    }]
    skills = skills if skills is not None else ["Python"]
    posts = posts if posts is not None else []
    person = {
        "@type": "Person", "name": name, "url": PROFILE_URL,
        "description": description,
        "address": {"@type": "PostalAddress", "addressLocality": "London"},
    }
    graph = [person] + [{
        "@type": "DiscussionForumPosting",
        "author": {"@type": "Person", "name": p.get("author", name)},
        "text": p["text"], "url": p.get("url", "https://www.linkedin.com/feed/update/urn:li:activity:1"),
    } for p in posts]
    cards = "".join(
        f"<li class='profile-section-card'><h3>{html_mod.escape(r['title'])}</h3>"
        f"<h4>{html_mod.escape(r['company'])}</h4><span class='date-range'>{html_mod.escape(r['dates'])}</span>"
        f"<div class='show-more-less-text'>{html_mod.escape(r.get('description', ''))}</div></li>"
        for r in roles
    )
    anchors = "".join(f"<a href='{html_mod.escape(u)}'>Show details</a>" for u in links)
    return """<html><head><title>Ada Example | LinkedIn</title></head><body>
<script type='application/ld+json'>""" + json.dumps({"@graph": graph}) + """</script>
<main><section class='top-card-layout'><h1 class='top-card-layout__title'>""" + html_mod.escape(name) + """</h1>
<h2 class='top-card-layout__headline'>Principal Engineer</h2></section>
<section data-section='experience'><h2>Experience</h2><ul>""" + cards + """</ul></section>
<section data-section='skills'><h2>Skills</h2><ul>""" + "".join(
        f"<li>{html_mod.escape(s)}</li>" for s in skills) + """</ul></section>
""" + anchors + "</main></body></html>"


class FakeLadder:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    async def fetch(self, url):
        self.calls.append(url)
        value = self.responses[url]
        if isinstance(value, Exception):
            raise value
        if isinstance(value, FetchResult):
            return value
        return FetchResult(url=url, final_url=url, status=200, body=value,
                           content_type="text/html", tier=1, via="impersonate", elapsed_ms=5)


def _engine(responses, tmp_path, **overrides):
    values = dict(state_dir=tmp_path, read_offloop_bytes=0, cache_enabled=False,
                  public_profile_max_pages=10, public_profile_max_entries=100,
                  public_profile_concurrency=2)
    values.update(overrides)
    return SimpleNamespace(s=Settings(**values), ladder=FakeLadder(responses))


def test_only_explicit_same_person_detail_and_activity_links_are_retained():
    html = _page(links=[
        "/in/ada-example/details/experience/?trk=public_profile",
        ACTIVITY_URL + "#comments",
        "https://www.linkedin.com/in/other-person/details/experience/",
        "https://www.linkedin.com/company/example/",
        "https://www.linkedin.com/login/",
        "/in/ada-example/details/experience/extra/",
        "javascript:void(0)",
    ])
    assert linkedin_detail_links(html, PROFILE_URL) == [EXPERIENCE_URL, ACTIVITY_URL]
    # Localized duplicates collapse to one path instead of two fetches.
    localized = _page(links=[EXPERIENCE_URL, "https://uk.linkedin.com/in/ada-example/details/experience/"])
    assert linkedin_detail_links(localized, PROFILE_URL) == [EXPERIENCE_URL]


def test_summary_cap_is_unchanged_but_explicit_deep_parse_can_be_larger():
    skills = [f"Skill {i}" for i in range(45)]
    html = _page(skills=skills)
    assert "- Skill 39" in linkedin_profile_text(html, PROFILE_URL)
    assert "- Skill 40" not in linkedin_profile_text(html, PROFILE_URL)
    deep = linkedin_profile_text(html, PROFILE_URL, max_items=45)
    assert "- Skill 44" in deep and "additional entries" not in deep


async def test_public_full_merges_detail_rows_richer_text_and_activity(tmp_path):
    short = "Leading platform architecture"
    long = "Leading platform architecture across global engineering teams."
    base = _page(links=[EXPERIENCE_URL + "?trk=details", ACTIVITY_URL], skills=["Python"])
    detail = _page(roles=[
        {"title": "Principal Engineer", "company": "Example Systems",
         "dates": "2022 - Present", "description": long},
        {"title": "Former Role", "company": "Former Corp",
         "dates": "2010 - 2022", "description": "Earlier public role."},
    ], skills=["Python", "Rust"])
    activity = _page(posts=[
        {"text": "A public comment with technical detail."},
        {"text": "A second public comment."},
    ])
    eng = _engine({PROFILE_URL: base, EXPERIENCE_URL: detail, ACTIVITY_URL: activity}, tmp_path)
    doc = await read_public_profile(
        eng, PROFILE_URL, depth="public_full", max_pages=3, max_entries=100,
    )
    assert doc.meta["profile_pages_read"] == 3
    assert doc.meta["profile_pages_failed"] == 0 and not doc.meta["profile_partial"]
    assert long in doc.text and short not in doc.text.replace(long, "")
    assert "Former Role | Former Corp | 2010 - 2022" in doc.text
    assert "- Python" in doc.text and "- Rust" in doc.text
    assert "A public comment with technical detail." in doc.text
    assert "3 public pages read" in doc.text
    assert eng.ladder.calls == [PROFILE_URL, EXPERIENCE_URL, ACTIVITY_URL]


async def test_failed_or_authwall_detail_pages_stay_out_of_content(tmp_path):
    base = _page(links=[EXPERIENCE_URL, ACTIVITY_URL])
    activity = _page(posts=[{"text": "Visible public activity."}])
    eng = _engine({
        PROFILE_URL: base,
        EXPERIENCE_URL: "<html><h1>Sign in</h1><form>Password</form></html>",
        ACTIVITY_URL: activity,
    }, tmp_path)
    doc = await read_public_profile(eng, PROFILE_URL, depth="public_full", max_pages=3, max_entries=100)
    assert doc.meta["profile_pages_read"] == 2 and doc.meta["profile_pages_failed"] == 1
    assert doc.meta["profile_partial"] and doc.meta["profile_omissions"]
    assert "Visible public activity." in doc.text
    assert "Password" not in doc.text and "Sign in</h1>" not in doc.text
    assert "1 linked detail/activity pages failed" in doc.text


async def test_page_and_entry_caps_apply_after_merging_with_exact_omissions(tmp_path):
    roles = [
        {"title": "Role A", "company": "Example Systems", "dates": "2022 - Present"},
        {"title": "Role B", "company": "Former Corp", "dates": "2010 - 2022"},
    ]
    base = _page(roles=roles, links=[EXPERIENCE_URL, ACTIVITY_URL, SKILLS_URL])
    detail = _page(roles=roles)
    eng = _engine({PROFILE_URL: base, EXPERIENCE_URL: detail}, tmp_path)
    doc = await read_public_profile(eng, PROFILE_URL, depth="public_full", max_pages=2, max_entries=1)
    experience = doc.text.split("## Experience\n\n", 1)[1].split("## Skills", 1)[0]
    assert "Role A" in experience and "Role B" not in experience
    assert "1 additional public entries were omitted at the per-section cap." in experience
    assert doc.meta["profile_pages_discovered"] == 4
    assert doc.meta["profile_pages_read"] == 2
    assert "2 linked detail/activity pages exceeded the 2-page cap" in doc.text
    assert eng.ladder.calls == [PROFILE_URL, EXPERIENCE_URL]


async def test_detail_redirect_to_base_is_not_counted_as_deeper_coverage(tmp_path):
    base = _page(links=[EXPERIENCE_URL])
    redirect = FetchResult(url=EXPERIENCE_URL, final_url=PROFILE_URL, status=200, body=base,
                           content_type="text/html", tier=1, via="impersonate")
    eng = _engine({PROFILE_URL: base, EXPERIENCE_URL: redirect}, tmp_path)
    doc = await read_public_profile(eng, PROFILE_URL, depth="public_full", max_pages=2, max_entries=100)
    assert doc.meta["profile_pages_read"] == 1
    assert doc.meta["profile_requests_ok"] == 2
    assert doc.meta["profile_pages_redirected_to_base"] == 1
    assert doc.meta["profile_pages_failed"] == 0 and doc.meta["profile_partial"]
    assert "1 public page read" in doc.text
    assert "no distinct page content was returned" in doc.text


async def test_redirect_to_another_person_is_a_failed_page_not_a_profile_swap(tmp_path):
    base = _page(links=[EXPERIENCE_URL])
    wrong = _page(name="Different Person")
    redirect = FetchResult(url=EXPERIENCE_URL, final_url="https://www.linkedin.com/in/different-person/",
                           status=200, body=wrong, content_type="text/html", tier=1, via="impersonate")
    eng = _engine({PROFILE_URL: base, EXPERIENCE_URL: redirect}, tmp_path)
    doc = await read_public_profile(eng, PROFILE_URL, depth="public_full", max_pages=2, max_entries=100)
    assert doc.meta["profile_pages_failed"] == 1
    assert "Different Person" not in doc.text
    assert "different person" in doc.meta["profile_pages"][1]["error"]


async def test_invalid_depth_target_and_config_values_are_rejected(tmp_path):
    eng = _engine({}, tmp_path)
    with pytest.raises(ConfigError, match="summary or public_full"):
        await read_public_profile(eng, PROFILE_URL, depth="authorized", max_pages=2, max_entries=10)
    with pytest.raises(ConfigError, match="LinkedIn"):
        await read_public_profile(eng, "https://example.org/", depth="public_full", max_pages=2, max_entries=10)
    with pytest.raises(ValueError, match="public_profile_max_pages"):
        Settings(state_dir=tmp_path, public_profile_max_pages=0)
    with pytest.raises(ValueError, match="public_profile_max_entries"):
        Settings(state_dir=tmp_path, public_profile_max_entries=0)
    with pytest.raises(ValueError, match="public_profile_concurrency"):
        Settings(state_dir=tmp_path, public_profile_concurrency=0)


async def test_engine_read_delegates_only_non_summary_depth(monkeypatch):
    calls = []

    async def deep(eng, url, **kwargs):
        calls.append((url, kwargs))
        return Doc(url=url, text="deep", meta={"profile_depth": "public_full"})

    monkeypatch.setattr(profiles, "read_public_profile", deep)
    eng = Engine.__new__(Engine)
    eng.s = SimpleNamespace()
    doc = await Engine.read(eng, PROFILE_URL, profile_depth=" PUBLIC_FULL ", max_pages=4, max_entries=50)
    assert doc.text == "deep"
    assert calls == [(PROFILE_URL, {"depth": "public_full", "max_pages": 4, "max_entries": 50})]


async def test_http_deep_read_passes_options_returns_meta_and_rejects_session(monkeypatch):
    calls = []

    async def read(url, **kwargs):
        calls.append((url, kwargs))
        return Doc(url=url, title="Ada Example", text="deep public profile", fetched_via="impersonate",
                   meta={"profile_depth": "public_full", "profile_pages_read": 3})

    eng = SimpleNamespace(s=SimpleNamespace(read_via_engine=False), read=read)
    monkeypatch.setattr(server, "_engine", eng)
    transport = httpx.ASGITransport(app=server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        response = await client.get("/read", params={
            "url": PROFILE_URL, "profile_depth": "public_full", "profile_pages": 3, "profile_entries": 50,
        })
        assert response.status_code == 200, response.text
        assert response.json()["meta"]["profile_pages_read"] == 3
        rejected = await client.get("/read", params={
            "url": PROFILE_URL, "profile_depth": "public_full", "session": "tenant",
        })
        assert rejected.status_code == 400
        invalid = await client.get("/read", params={"url": PROFILE_URL, "profile_pages": 0})
        assert invalid.status_code == 422
    assert calls == [(PROFILE_URL, {"profile_depth": "public_full", "max_pages": 3, "max_entries": 50})]


def test_cli_deep_read_forces_engine_and_forwards_bounds(monkeypatch, tmp_path):
    from searchio import cli

    calls = []

    class FakeEngine:
        def __init__(self, settings):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def read(self, url, **kwargs):
            calls.append((url, kwargs))
            return Doc(url=url, title="Ada Example", text="deep public profile", fetched_via="impersonate")

    monkeypatch.setattr(cli, "Engine", FakeEngine)
    monkeypatch.setattr(cli, "_settings", lambda *args: SimpleNamespace(read_via_engine=False))
    result = CliRunner().invoke(cli.app, [
        "read", PROFILE_URL, "--profile-depth", "public_full", "--profile-pages", "3",
        "--profile-entries", "50", "--chars", "100",
    ])
    assert result.exit_code == 0, result.output
    assert calls == [(PROFILE_URL, {"profile_depth": "public_full", "max_pages": 3, "max_entries": 50})]


async def test_mcp_deep_read_forwards_options(monkeypatch):
    calls = []

    class FakeEngine:
        async def read(self, url, **kwargs):
            calls.append((url, kwargs))
            return Doc(url=url, text="deep", meta={"profile_depth": "public_full"})

    monkeypatch.setattr(mcp_mod, "_ENGINE", FakeEngine())
    mcp = mcp_mod.build_server()
    result = await mcp.call_tool("read_url", {
        "url": PROFILE_URL, "profile_depth": "public_full", "profile_pages": 4, "profile_entries": 60,
    })
    assert json.loads(result[0].text)["meta"]["profile_depth"] == "public_full"
    assert calls == [(PROFILE_URL, {"profile_depth": "public_full", "max_pages": 4, "max_entries": 60})]


async def test_swarm_deep_read_does_not_reuse_summary_shared_read():
    calls = []
    settings = SimpleNamespace(read_paging=False, read_links=False, swarm_read_via_engine=False,
                               read_offloop_bytes=0)

    class FakeEngine:
        s = settings

        async def read(self, url, **kwargs):
            calls.append((url, kwargs))
            return Doc(url=url, title="Ada Example", text="deep public profile " * 20,
                       fetched_via="browser", meta={"profile_depth": "public_full", "profile_pages_read": 2})

    shared = {PROFILE_URL: Doc(url=PROFILE_URL, text="summary cache must not win")}
    bridge = ToolBridge(FakeEngine(), shared_reads=shared)
    text, is_error = await bridge.dispatch("read_page", {
        "url": PROFILE_URL, "profile_depth": "public_full", "profile_pages": 2, "profile_entries": 75,
    })
    assert not is_error and "deep public profile" in text and "summary cache" not in text
    assert calls == [(PROFILE_URL, {"profile_depth": "public_full", "max_pages": 2, "max_entries": 75})]
    assert bridge.seen_docs[PROFILE_URL].meta["profile_pages_read"] == 2
    assert shared[PROFILE_URL].text == "summary cache must not win"
    props = next(t for t in tool_defs() if t["name"] == "read_page")["input_schema"]["properties"]
    assert props["profile_depth"]["enum"] == ["summary", "public_full"]
