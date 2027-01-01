"""Structured public LinkedIn profile reads across markup and HTTP paths."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx

import searchio.server as server
from searchio.config import Settings
from searchio.extract import doc_from_fetch
from searchio.models import FetchResult
from searchio.sitedata import is_linkedin_profile, linkedin_profile_text
from tests.test_ladder_router import FakeLadder


PROFILE_URL = "https://www.linkedin.com/in/ada-example/"


def _person() -> dict:
    return {
        "@type": "Person",
        "name": "Ada Example",
        "sameAs": PROFILE_URL.rstrip("/"),
        "url": PROFILE_URL.rstrip("/"),
        "description": "Building useful systems.<br><br>Researching reliable &amp; readable software.",
        "disambiguatingDescription": "Creator, Top Voice",
        "address": {"@type": "PostalAddress", "addressLocality": "London", "addressCountry": "GB"},
        "jobTitle": ["Principal Engineer", "Advisory Member"],
        "worksFor": [
            {
                "@type": "Organization",
                "name": "Example Systems",
                "url": "https://www.linkedin.com/company/example-systems",
                "location": "London, England",
                "member": {
                    "@type": "OrganizationRole",
                    "startDate": "2022-04",
                    "description": "Leading platform architecture.<br>Supporting engineering teams.",
                },
            },
            {
                "@type": "Organization",
                "name": "Open Research",
                "member": {"@type": "OrganizationRole", "startDate": 2018, "endDate": 2022},
            },
        ],
        "alumniOf": [{
            "@type": "EducationalOrganization",
            "name": "Example University",
            "member": {"@type": "OrganizationRole", "startDate": 2010, "endDate": 2014},
        }],
        "awards": ["Reliability Award", "Open Source Fellowship"],
        "interactionStatistic": {
            "@type": "InteractionCounter",
            "interactionType": "https://schema.org/FollowAction",
            "userInteractionCount": 12345,
        },
    }


def _profile_html() -> str:
    graph = [
        _person(),
        {
            "@type": "Article",
            "headline": "Designing for partial data",
            "datePublished": "2026-11-03",
            "url": "https://www.linkedin.com/pulse/designing-partial-data-ada-example",
        },
        {
            "@type": "DiscussionForumPosting",
            "author": {"@type": "Person", "name": "Ada Example"},
            "datePublished": "2026-12-01",
            "text": "A public activity post<br>with a second line.",
            "url": "https://www.linkedin.com/feed/update/urn:li:activity:123",
        },
        {
            "@type": "Person",
            "name": "Unrelated Person",
            "url": "https://www.linkedin.com/in/unrelated-person",
            "description": "This related profile must not become the focal person.",
        },
    ]
    return """<html><head><title>Ada Example - Principal Engineer | LinkedIn</title></head><body>
<script type="application/ld+json">""" + json.dumps({"@context": "https://schema.org", "@graph": graph}) + """</script>
<main><section class="top-card-layout">
  <h1 class="top-card-layout__title">Ada Example</h1>
  <h2 class="top-card-layout__headline">Principal Engineer &amp; Researcher</h2>
  <span class="top-card__subline-item">London, England, United Kingdom</span>
  <span>500+ connections</span>
  <div>Sign in to view Ada’s full profile Password</div>
</section>
<section data-section="summary" class="core-section-container summary">
  <h2 class="core-section-container__title">About</h2>
  <div class="core-section-container__content">This duplicate summary is not needed.</div>
</section>
<section data-section="experience"><h2>Experience</h2></section>
<section data-section="educationsDetails"><h2>Education</h2><ul>
  <li class="profile-section-card">
    <a class="profile-section-card__image-link" href="https://www.linkedin.com/school/example-university/?trk=image">Logo</a>
    <h3><a href="https://www.linkedin.com/school/example-university/?trk=title">Example University</a></h3>
    <h4><span>BSc, Computer Science</span></h4>
    <div><span class="date-range"><time>2010</time> - <time>2014</time></span></div>
    <div class="show-more-less-text"><p class="show-more-less-text__text--less">Distributed systems specialisation.</p></div>
  </li>
</ul></section>
<section data-section="skills"><h2>Skills</h2><ul>
  <li>Distributed Systems</li><li>Technical Leadership</li><li>Python</li>
</ul></section>
<section data-section="publications"><h2>Publications</h2><ul>
  <li class="profile-section-card">
    <h3 class="profile-section-card__title">Practical System Design</h3>
    <h4 class="profile-section-card__subtitle">Example Press</h4>
    <time>May 2025</time>
    <a href="https://example.org/book">Publication link</a>
  </li>
</ul></section>
<section data-section="recommendations"><h2>Recommendations received</h2><ul>
  <li class="profile-section-card">
    <h3 class="profile-section-card__title">Sam Reviewer</h3>
    <div class="profile-section-card__description">“A thoughtful engineering leader.”</div>
  </li>
</ul></section>
<section data-section="articles"><h2>Articles by Ada</h2></section>
<section data-section="posts"><h2>Activity</h2></section>
</main><aside><h2>Other similar profiles</h2><div>Unrelated Person</div></aside>
</body></html>"""


def test_current_jsonld_and_dom_become_a_complete_profile_not_listings():
    text = linkedin_profile_text(_profile_html(), PROFILE_URL)
    assert text.startswith("# Ada Example\n\nPrincipal Engineer & Researcher")
    assert "Location: London" in text and "Followers: 12,345" in text
    assert "Connections: 500+" in text and "Creator, Top Voice" in text
    assert "Building useful systems.\nResearching reliable & readable software." in text
    assert "Principal Engineer | Example Systems | 2022-04 – Present | London, England" in text
    assert "Leading platform architecture.\n  Supporting engineering teams." in text
    assert "Advisory Member | Open Research | 2018 – 2022" in text
    assert "Example University | BSc, Computer Science | 2010 - 2014" in text
    assert "Distributed systems specialisation." in text
    assert "https://www.linkedin.com/school/example-university/" in text
    assert "trk=title" not in text and "trk=image" not in text
    assert "- Distributed Systems" in text and "- Technical Leadership" in text
    assert "Practical System Design | Example Press | May 2025" in text
    assert "https://example.org/book" in text
    assert "Designing for partial data | 2026-11-03" in text
    assert "A public activity post\n  with a second line." in text
    assert "- Reliability Award" in text and "- Open Source Fellowship" in text
    assert "Sam Reviewer" in text and "A thoughtful engineering leader." in text
    assert "Unrelated Person" not in text
    assert "Sign in to view" not in text and "Password" not in text
    assert "## Listings" not in text and "This duplicate summary" not in text
    assert "only fields and entries returned in this response" in text


def test_dom_only_profile_and_localized_host_are_supported():
    html = """<main><section class="top-card-layout">
      <h1 class="top-card-layout__title">Grace Example</h1>
      <h2 class="top-card-layout__headline">Compiler Engineer</h2>
      <span class="top-card__subline-item">Cambridge, UK</span></section>
      <section data-section="summary"><h2>About</h2>
        <div class="core-section-container__content">Working on programming languages.</div></section>
      <section data-section="experience"><h2>Experience</h2><ul>
        <li class="profile-section-card"><h3 class="profile-section-card__title">Staff Engineer</h3>
          <h4 class="profile-section-card__subtitle">Compiler Lab</h4>
          <div class="profile-section-card__subtitle-meta">2020 - Present</div></li>
      </ul></section>
      <section data-section="skills"><h2>Skills</h2><ul><li>Rust</li><li>Compilers</li></ul></section>
    </main>"""
    url = "https://uk.linkedin.com/in/grace-example/?trk=public_profile"
    text = linkedin_profile_text(html, url)
    assert is_linkedin_profile(url)
    assert "# Grace Example" in text and "Compiler Engineer" in text
    assert "Working on programming languages." in text
    assert "Staff Engineer | Compiler Lab | 2020 - Present" in text
    assert "- Rust" in text and "- Compilers" in text
    assert "Profile: https://uk.linkedin.com/in/grace-example/" in text


def test_authwall_and_non_profile_urls_do_not_fabricate_a_profile():
    assert linkedin_profile_text("<html><h1>Sign in</h1><form>Password</form></html>", PROFILE_URL) == ""
    assert linkedin_profile_text(_profile_html(), "https://www.linkedin.com/feed/") == ""
    assert not is_linkedin_profile("https://www.linkedin.com/company/example/")
    assert not is_linkedin_profile("https://linkedin.example.com/in/ada-example")
    assert not is_linkedin_profile("https://www.linkedin.com/in/")


def test_one_explicitly_unrelated_person_is_never_used_as_the_focal_profile():
    unrelated = {
        "@type": "Person",
        "name": "Unrelated Person",
        "url": "https://www.linkedin.com/in/unrelated-person",
        "description": "Wrong biography",
        "worksFor": [{"@type": "Organization", "name": "Wrong Employer"}],
    }
    html = ("<script type='application/ld+json'>" + json.dumps(unrelated) + "</script>"
            "<main><section class='top-card-layout'><h1 class='top-card-layout__title'>Ada Example</h1></section>"
            "<section data-section='summary'><h2>About</h2>"
            "<div class='core-section-container__content'>Correct public biography.</div></section></main>")
    text = linkedin_profile_text(html, PROFILE_URL)
    assert text.startswith("# Ada Example")
    assert "Correct public biography." in text
    assert "Wrong biography" not in text and "Wrong Employer" not in text


def _mixed_history_html(*, with_dom_experience: bool) -> str:
    person = {
        "@type": "Person",
        "name": "Ada Example",
        "url": PROFILE_URL,
        "jobTitle": ["JSON Current Title"],
        "worksFor": [{
            "@type": "Organization",
            "name": "Current Corp",
            "member": {"@type": "OrganizationRole", "startDate": "2020-07"},
        }],
        "alumniOf": [
            {
                "@type": "Organization",
                "name": "Former Corp",
                "member": {"@type": "OrganizationRole", "startDate": 2010, "endDate": 2020},
            },
            {
                "@type": "EducationalOrganization",
                "name": "Example University",
                "member": {"@type": "OrganizationRole", "startDate": 2006, "endDate": 2010},
            },
        ],
    }
    experience = ""
    if with_dom_experience:
        experience = """<section data-section="experience"><h2>Experience</h2><ul>
          <li class="profile-section-card"><h3>Current Role</h3><h4>Current Corp</h4>
            <span class="date-range">Jul 2020 - Present</span></li>
          <li class="profile-section-card"><h3>Former Role</h3><h4>Former Corp</h4>
            <span class="date-range">Jan 2010 - Jun 2020</span></li>
        </ul></section>"""
    return ("<script type='application/ld+json'>" + json.dumps(person) + "</script>"
            "<main><section class='top-card-layout'><h1 class='top-card-layout__title'>Ada Example</h1></section>"
            + experience + "</main>")


def test_dom_experience_is_complete_and_former_employers_are_not_education():
    text = linkedin_profile_text(_mixed_history_html(with_dom_experience=True), PROFILE_URL)
    experience = text.split("## Experience\n\n", 1)[1].split("## Education", 1)[0]
    education = text.split("## Education\n\n", 1)[1]
    assert "Current Role | Current Corp | Jul 2020 - Present" in experience
    assert "Former Role | Former Corp | Jan 2010 - Jun 2020" in experience
    assert "JSON Current Title" not in experience
    assert "Example University | 2006 – 2010" in education
    assert "Former Corp" not in education


def test_jsonld_history_fallback_separates_former_employers_from_schools():
    text = linkedin_profile_text(_mixed_history_html(with_dom_experience=False), PROFILE_URL)
    experience = text.split("## Experience\n\n", 1)[1].split("## Education", 1)[0]
    education = text.split("## Education\n\n", 1)[1]
    assert "JSON Current Title | Current Corp | 2020-07 – Present" in experience
    assert "Former Corp | 2010 – 2020" in experience
    assert "Example University | 2006 – 2010" in education
    assert "Former Corp" not in education


def test_empty_card_markers_are_not_returned_as_fields():
    html = """<main><section class="top-card-layout"><h1 class="top-card-layout__title">Ada Example</h1></section>
    <section data-section="educationsDetails"><h2>Education</h2><ul><li class="profile-section-card">
      <h3>Example University</h3><h4>-</h4>
      <span class="date-range"><time>2010</time> - <time>2014</time></span>
    </li></ul></section></main>"""
    text = linkedin_profile_text(html, PROFILE_URL)
    assert "- Example University | 2010 - 2014" in text
    assert "| - |" not in text


def test_profile_item_caps_disclose_omissions():
    skills = "".join(f"<li>Skill {i}</li>" for i in range(45))
    posts = [_person()] + [{
        "@type": "DiscussionForumPosting",
        "author": {"@type": "Person", "name": "Ada Example"},
        "text": f"Public activity {i}",
        "url": f"https://www.linkedin.com/feed/update/urn:li:activity:{i}",
    } for i in range(45)]
    html = ("<script type='application/ld+json'>" + json.dumps({"@graph": posts}) + "</script>"
            "<section class='top-card-layout'><h1 class='top-card-layout__title'>Ada Example</h1></section>"
            f"<section data-section='skills'><h2>Skills</h2><ul>{skills}</ul></section>")
    text = linkedin_profile_text(html, PROFILE_URL)
    assert "- Skill 39" in text and "- Skill 40" not in text
    assert "Public activity 39" in text and "Public activity 40" not in text
    assert text.count("5 additional entries were present in this public response.") == 2


async def test_session_scoped_http_read_uses_structured_profile_extraction(monkeypatch):
    async def fetch(url, **kwargs):
        assert kwargs["session"] == "tenant"
        return FetchResult(url=url, final_url=PROFILE_URL.rstrip("/"), status=200,
                           body=_profile_html(), content_type="text/html", tier=1, via="impersonate")

    eng = SimpleNamespace(s=SimpleNamespace(read_via_engine=False, read_offloop_bytes=0),
                          ladder=SimpleNamespace(fetch=fetch))
    monkeypatch.setattr(server, "_engine", eng)
    transport = httpx.ASGITransport(app=server.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        response = await client.get("/read", params={"url": PROFILE_URL, "session": "tenant"})
    assert response.status_code == 200, response.text
    text = response.json()["text"]
    assert "# Ada Example" in text and "## Experience" in text
    assert "Leading platform architecture." in text
    assert "## Listings" not in text and "Sign in to view" not in text


async def test_http_999_climbs_to_impersonated_public_profile(tmp_path):
    settings = Settings(state_dir=tmp_path, cache_enabled=False, robots_policy="off", max_tier=1,
                        sidecar_autostart=False, warm_pool_size=0, per_domain_rps=1000,
                        per_domain_burst=1000)
    lad = FakeLadder(settings, {
        0: (999, {"content-type": "text/html"}, "Request denied"),
        1: (200, {"content-type": "text/html"}, _profile_html()),
    })
    try:
        res = await lad.fetch(PROFILE_URL, use_cache=False)
        assert res.status == 200 and res.tier == 1
        assert lad.attempts == [0, 1]
        doc = doc_from_fetch(res.final_url, res.body)
        assert "# Ada Example" in doc.text and "Principal Engineer | Example Systems" in doc.text
    finally:
        await lad.close()
