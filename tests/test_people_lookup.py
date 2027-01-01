"""Public company/person discovery: verification, bounds, and every caller surface."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

import searchio.mcp as mcp_mod
import searchio.server as server
from searchio.config import Settings
from searchio.errors import ConfigError, TransientError
from searchio.extract import doc_from_fetch
from searchio.models import Doc, PeopleResult, PublicPerson
from searchio.people import canonical_profile_url, find_people
from searchio.sitedata import linkedin_profile_data
from searchio.swarm.tools import ToolBridge, tool_defs
from tests.test_linkedin_reading import PROFILE_URL, _profile_html


def _html(
    url: str,
    *,
    name: str = "Ada Example",
    company: str = "Example Systems",
    title: str = "Principal Engineer",
    location: str = "London, England, United Kingdom",
    end_date: str = "",
    dom_current: bool = False,
) -> str:
    works_for = []
    if company:
        role = {"@type": "OrganizationRole", "startDate": "2022-04"}
        if end_date:
            role["endDate"] = end_date
        works_for.append({"@type": "Organization", "name": company, "member": role})
    person = {
        "@type": "Person", "name": name, "url": url,
        "jobTitle": [title] if title else [], "worksFor": works_for,
        "address": {"@type": "PostalAddress", "addressLocality": location},
    }
    experience = ""
    if dom_current:
        experience = f"""<section data-section="experience"><h2>Experience</h2><ul>
          <li class="profile-section-card"><h3>{title}</h3><h4>{company}</h4>
            <span class="date-range">Apr 2022 - Present</span></li>
          <li class="profile-section-card"><h3>Former Role</h3><h4>Former Corp</h4>
            <span class="date-range">2010 - 2022</span></li>
        </ul></section>"""
    return ("<script type='application/ld+json'>" + json.dumps(person) + "</script>"
            f"<main><section class='top-card-layout'><h1 class='top-card-layout__title'>{name}</h1>"
            f"<h2 class='top-card-layout__headline'>{title} at {company}</h2>"
            f"<span class='top-card__subline-item'>{location}</span></section>{experience}</main>")


def _doc(url: str, **kwargs) -> Doc:
    text, record = linkedin_profile_data(_html(url, **kwargs), url)
    return Doc(url=url, title=record["name"], text=text, fetched_via="browser",
               meta={"linkedin_profile": record})


def _hit(url: str, *, snippet: str = "") -> Doc:
    return Doc(url=url, title="Search candidate", snippet=snippet, source="bing",
               meta={"sources": ["bing"]})


class FakePeopleEngine:
    def __init__(self, docs: list[Doc], reads: dict[str, Doc | Exception] | None = None):
        self.s = SimpleNamespace(extract_linkedin_profiles=True, read_many_concurrency=2)
        self.docs = docs
        self.reads = reads or {}
        self.search_calls: list[dict] = []
        self.read_calls: list[list[str]] = []

    async def search(self, text, **kwargs):
        self.search_calls.append({"text": text, **kwargs})
        return SimpleNamespace(docs=list(self.docs), used=["bing"], failed={}, skipped={})

    async def read_many(self, urls):
        self.read_calls.append(list(urls))
        out = []
        for url in urls:
            value = self.reads.get(url, TransientError(f"no fixture for {url}"))
            out.append(value)
        return out


async def test_company_lookup_reads_profiles_and_never_trusts_search_snippets():
    target = "https://www.linkedin.com/in/ada-example/"
    wrong = "https://www.linkedin.com/in/wrong-company/"
    unknown = "https://www.linkedin.com/in/no-employer/"
    failed = "https://www.linkedin.com/in/read-failure/"
    docs = [
        _hit(target + "?trk=public", snippet="Ada Example at Example Systems"),
        _hit("https://www.linkedin.com/company/example-systems/"),
        _hit("https://uk.linkedin.com/in/ada-example/"),  # same identity, localized duplicate
        _hit(wrong, snippet="Example Systems"),  # snippet deliberately disagrees with profile
        _hit(unknown), _hit(failed),
    ]
    reads = {
        target: _doc(target),
        wrong: _doc(wrong, name="Ada Example", company="Other Systems"),
        unknown: _doc(unknown, name="Ada Example", company="", title=""),
        failed: TransientError("http_999"),
    }
    eng = FakePeopleEngine(docs, reads)
    result = await find_people(eng, company="Example Systems, Inc.", name="Ada Example", limit=10)

    assert result.count == 1
    person = result.people[0]
    assert person.name == "Ada Example" and person.matched_company == "Example Systems"
    assert person.verified_company_match is True and person.verified_name_match is True
    assert person.current_title == "Principal Engineer"
    assert person.profile_url == target and person.source_url == target
    assert result.candidates_discovered == 4 and result.candidates_read == 4
    assert result.candidates_excluded == {
        "not_a_profile_url": 1, "current_company_mismatch": 1,
        "current_company_unverified": 1,
    }
    assert result.partial and len(result.failures) == 1
    assert "snippets were not treated as employment verification" in result.omissions[-2]
    call = eng.search_calls[0]
    assert call["domains"] == ["linkedin.com"] and call["intent"] == "web"
    assert call["text"] == "Ada Example"  # employer verification happens on the profile
    assert all(len(batch) <= 2 for batch in eng.read_calls)


async def test_name_only_lookup_does_not_invent_an_employer_requirement():
    url = "https://www.linkedin.com/in/ada-example/"
    eng = FakePeopleEngine([_hit(url)], {url: _doc(url, company="", title="")})
    result = await find_people(eng, name="Ada Example")
    assert result.count == 1 and result.people[0].current_company == ""
    assert result.people[0].verified_company_match is None
    assert result.people[0].verified_name_match is True

    wrong = FakePeopleEngine([_hit(url)], {url: _doc(url, name="Different Person")})
    rejected = await find_people(wrong, name="Ada Example")
    assert rejected.count == 0 and rejected.candidates_excluded["name_mismatch"] == 1


async def test_location_is_relaxed_in_search_but_still_verified_on_profile():
    url = "https://www.linkedin.com/in/ada-example/"
    eng = FakePeopleEngine([_hit(url)], {url: _doc(url)})
    original_search = eng.search

    async def thin_first(text, **kwargs):
        if len(eng.search_calls) == 0:
            eng.search_calls.append({"text": text, **kwargs})
            return SimpleNamespace(docs=[], used=["bing"], failed={}, skipped={})
        return await original_search(text, **kwargs)

    eng.search = thin_first
    result = await find_people(eng, company="Example Systems", location="London")
    assert len(result.search_queries) == 2 and result.count == 1

    mismatch = FakePeopleEngine([_hit(url)], {url: _doc(url, location="Cambridge, UK")})
    result = await find_people(mismatch, company="Example Systems", location="London")
    assert result.count == 0 and result.candidates_excluded["location_mismatch"] == 1


async def test_result_limit_stops_reads_and_discloses_uncovered_candidates():
    first = "https://www.linkedin.com/in/ada-example/"
    second = "https://www.linkedin.com/in/another-person/"
    eng = FakePeopleEngine([_hit(first), _hit(second)], {
        first: _doc(first), second: _doc(second, name="Another Person"),
    })
    result = await find_people(eng, company="Example Systems", limit=1)
    assert result.count == 1 and result.candidates_read == 1
    assert result.candidates_discovered == 2 and result.partial
    assert eng.read_calls == [[first]]
    assert "1 discovered profiles were not read" in result.omissions[0]


async def test_read_cap_bounds_work_and_reports_actual_unread_count():
    hits = [_hit(f"https://www.linkedin.com/in/person-{i}/") for i in range(13)]
    reads = {
        f"https://www.linkedin.com/in/person-{i}/": _doc(
            f"https://www.linkedin.com/in/person-{i}/", name=f"Person {i}", company="Other Systems",
        )
        for i in range(13)
    }
    eng = FakePeopleEngine(hits, reads)
    result = await find_people(eng, company="Example Systems", limit=10)
    assert result.count == 0 and result.candidates_discovered == 13
    assert result.candidates_read == 12
    assert sum(map(len, eng.read_calls)) == 12
    assert result.omissions == ["1 discovered profiles were not read (result limit 10; read cap 12)."]


async def test_provider_wide_failure_does_not_trigger_a_second_search():
    eng = FakePeopleEngine([])

    async def failed(text, **kwargs):
        eng.search_calls.append({"text": text, **kwargs})
        return SimpleNamespace(docs=[], used=[], failed={"bing": "429"}, skipped={})

    eng.search = failed
    result = await find_people(eng, company="Example Systems")
    assert result.count == 0 and result.search_queries == ["Example Systems"]
    assert len(eng.search_calls) == 1 and result.partial


async def test_all_failed_profile_reads_are_explicit_partial_failures():
    url = "https://www.linkedin.com/in/ada-example/"
    eng = FakePeopleEngine([_hit(url)], {url: TransientError("http_999")})
    result = await find_people(eng, company="Example Systems")
    assert result.count == 0 and result.partial and result.candidates_read == 1
    assert result.failures == [{"url": url, "error": "TransientError: http_999"}]


async def test_lookup_requires_a_query_and_enabled_profile_extraction():
    with pytest.raises(ConfigError, match="company or name"):
        await find_people(FakePeopleEngine([]))
    eng = FakePeopleEngine([])
    eng.s.extract_linkedin_profiles = False
    with pytest.raises(ConfigError, match="extract_linkedin_profiles"):
        await find_people(eng, company="Example Systems")


def test_canonical_profile_url_dedupes_tracking_but_rejects_lookalikes():
    assert canonical_profile_url(PROFILE_URL + "?trk=abc#about") == PROFILE_URL
    assert canonical_profile_url("https://uk.linkedin.com/in/ada-example/") == \
        "https://uk.linkedin.com/in/ada-example/"
    for url in (
        "https://www.linkedin.com/company/example/",
        "https://linkedin.example.com/in/ada-example/",
        "https://user@www.linkedin.com/in/ada-example/",
        "https://www.linkedin.com:444/in/ada-example/",
        "https://www.linkedin.com/in/ada%2Fother/",
    ):
        assert canonical_profile_url(url) == ""


def test_profile_data_separates_current_roles_from_ended_and_former_roles():
    ended = linkedin_profile_data(_html(PROFILE_URL, end_date="2025"), PROFILE_URL)[1]
    assert ended["current_roles"] == []
    dom = linkedin_profile_data(_html(PROFILE_URL, dom_current=True), PROFILE_URL)[1]
    assert dom["current_roles"] == [{
        "title": "Principal Engineer", "company": "Example Systems",
        "dates": "Apr 2022 - Present", "location": "", "current": True,
    }]
    assert all(role["company"] != "Former Corp" for role in dom["current_roles"])


def test_doc_extraction_carries_the_same_typed_profile_as_the_reader():
    doc = doc_from_fetch(PROFILE_URL, _profile_html())
    record = doc.meta["linkedin_profile"]
    assert record["name"] == "Ada Example"
    assert record["current_roles"][0]["company"] == "Example Systems"
    # Open Research ended in 2022 and must not become a current employer.
    assert [r["company"] for r in record["current_roles"]] == ["Example Systems"]


class TestHttpSurface:
    async def _client(self, monkeypatch, result):
        calls = []

        async def find_people(**kwargs):
            calls.append(kwargs)
            if not kwargs["company"] and not kwargs["name"]:
                raise ConfigError("people lookup requires company or name")
            return result

        monkeypatch.setattr(server, "_engine", SimpleNamespace(find_people=find_people))
        transport = httpx.ASGITransport(app=server.app, raise_app_exceptions=False)
        return calls, httpx.AsyncClient(transport=transport, base_url="http://t")

    async def test_people_route_passes_filters_and_returns_typed_rows(self, monkeypatch):
        person = PublicPerson(name="Ada Example", profile_url=PROFILE_URL,
                              current_company="Example Systems", verified_company_match=True)
        found = PeopleResult(company="Example Systems", count=1, people=[person])
        calls, client = await self._client(monkeypatch, found)
        async with client:
            response = await client.get("/people", params={
                "company": " Example Systems ", "name": " Ada ", "location": " London ",
                "limit": 3, "locale": "en-GB", "fresh": "true",
            })
        assert response.status_code == 200, response.text
        assert response.json()["people"][0]["verified_company_match"] is True
        assert calls == [{"company": "Example Systems", "name": "Ada", "location": "London",
                          "limit": 3, "locale": "en-GB", "fresh": True}]

    async def test_people_route_distinguishes_provider_and_read_failures(self, monkeypatch):
        cooling = PeopleResult(company="X", providers_failed={"bing": "429"})
        _calls, client = await self._client(monkeypatch, cooling)
        async with client:
            response = await client.get("/people", params={"company": "X"})
        assert response.status_code == 503

        failed = PeopleResult(company="X", candidates_read=1,
                              failures=[{"url": PROFILE_URL, "error": "http_999"}])
        _calls, client = await self._client(monkeypatch, failed)
        async with client:
            response = await client.get("/people", params={"company": "X"})
            assert response.status_code == 502
            blank = await client.get("/people")
            too_long = await client.get("/people", params={"company": "x" * 201})
        assert blank.status_code == 400 and too_long.status_code == 422


def test_cli_people_json_and_required_query(monkeypatch, tmp_path):
    from searchio import cli

    class FakeEngine:
        def __init__(self, settings):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def find_people(self, **kwargs):
            return PeopleResult(company=kwargs["company"], count=1, people=[
                PublicPerson(name="Ada Example", profile_url=PROFILE_URL,
                             current_company="Example Systems", verified_company_match=True),
            ])

    monkeypatch.setattr(cli, "Engine", FakeEngine)
    monkeypatch.setattr(cli, "_settings", lambda *args: Settings(state_dir=tmp_path))
    result = CliRunner().invoke(cli.app, ["people", "--company", "Example Systems", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["people"][0]["name"] == "Ada Example"
    missing = CliRunner().invoke(cli.app, ["people"])
    assert missing.exit_code == 2 and "--company or --name" in missing.stderr


async def test_mcp_search_people_routes_to_engine(monkeypatch):
    calls = []

    class FakeEngine:
        async def find_people(self, **kwargs):
            calls.append(kwargs)
            return PeopleResult(company=kwargs["company"], count=0)

    monkeypatch.setattr(mcp_mod, "_ENGINE", FakeEngine())
    mcp = mcp_mod.build_server()
    result = await mcp.call_tool("search_people", {
        "company": " Example Systems ", "name": " Ada ", "location": " London ",
        "limit": 2, "locale": "en-GB",
    })
    assert json.loads(result[0].text)["company"] == "Example Systems"
    assert calls == [{"company": "Example Systems", "name": "Ada", "location": "London",
                      "limit": 2, "locale": "en-GB"}]


async def test_swarm_find_people_returns_evidence_and_registers_citations():
    person = PublicPerson(
        name="Ada Example", profile_url=PROFILE_URL, source_url=PROFILE_URL,
        current_title="Principal Engineer", current_company="Example Systems",
        matched_company="Example Systems", verified_company_match=True,
    )

    class FakeEngine:
        async def find_people(self, **kwargs):
            return PeopleResult(company=kwargs["company"], count=1, people=[person], candidates_read=1)

    bridge = ToolBridge(FakeEngine())
    text, is_error = await bridge.dispatch("find_people", {"company": "Example Systems", "limit": 1})
    assert not is_error and "current employer confirmed on profile" in text
    assert PROFILE_URL in bridge.seen_docs
    definition = next(t for t in tool_defs() if t["name"] == "find_people")
    assert definition["input_schema"]["required"] == ["company"]
    assert "private connection" in definition["description"]
