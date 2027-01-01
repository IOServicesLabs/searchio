"""Discover public LinkedIn profiles by company, name, and location.

Search snippets discover candidates; they never verify identity or employment.
Every returned row comes from the focal person's own public profile extraction.
The result is deliberately a bounded discovery set, not company headcount or a
private connection graph.
"""

from __future__ import annotations

import re
import time
from urllib.parse import urlsplit

from .errors import ConfigError
from .fuse import _fold_ascii
from .models import PeopleResult, PersonRole, PublicPerson
from .sitedata import _li_key, is_linkedin_profile

_WORD = re.compile(r"[a-z0-9]+")
_COMPANY_SUFFIXES = frozenset({
    "ab", "ag", "as", "bv", "co", "company", "corp", "corporation", "gmbh",
    "inc", "incorporated", "kg", "limited", "llc", "llp", "ltd", "nv", "oy",
    "plc", "pty", "sa", "sarl", "sas", "se", "spa", "srl",
})


def _clean(value: str, limit: int = 200) -> str:
    return " ".join(str(value or "").split())[:limit].strip()


def _tokens(value: str) -> list[str]:
    return _WORD.findall(_fold_ascii(value).replace("&", " and "))


def _company_key(value: str) -> str:
    words = _tokens(value)
    while len(words) > 1 and words[-1] in _COMPANY_SUFFIXES:
        words.pop()
    if len(words) > 1 and words[0] == "the":
        words.pop(0)
    return " ".join(words)


def _name_matches(requested: str, actual: str) -> bool:
    want, got = _tokens(requested), _tokens(actual)
    return bool(want and got) and (want == got or set(want).issubset(got))


def _location_matches(requested: str, actual: str) -> bool:
    want, got = _tokens(requested), _tokens(actual)
    return bool(want and got) and set(want).issubset(got)


def canonical_profile_url(url: str) -> str:
    """One tracking-free HTTPS URL for a public LinkedIn ``/in/`` identity."""
    if not is_linkedin_profile(url):
        return ""
    try:
        parts = urlsplit(url)
        if parts.username or parts.password or parts.port not in (None, 443):
            return ""
    except ValueError:
        return ""
    path = [p for p in parts.path.split("/") if p]
    slug = path[1]
    if len(slug) > 300 or slug in (".", "..") or "\\" in slug \
            or re.search(r"%(?:2f|5c)", slug, re.I):
        return ""
    return f"https://{(parts.hostname or '').lower()}/in/{slug}/"


def _query(company: str, name: str, location: str) -> str:
    # A person's name is the highest-precision discovery term. Repeating the
    # employer, location, and "LinkedIn" makes scoped engines over-constrained;
    # all of those remain strict post-read filters rather than provider hints.
    return name or company


def _fallback_query(company: str, name: str, location: str) -> str:
    values = [name or company]
    if name and company:
        values.append(company)
    if location:
        values.append(location)
    values.append("profile")
    return " ".join(v for v in values if v)


def _merge_providers(result: PeopleResult, res) -> None:
    for provider in getattr(res, "used", ()) or ():
        if provider not in result.providers_used:
            result.providers_used.append(provider)
    result.providers_failed.update(getattr(res, "failed", {}) or {})
    result.providers_skipped.update(getattr(res, "skipped", {}) or {})


def _exclude(result: PeopleResult, reason: str, count: int = 1) -> None:
    result.candidates_excluded[reason] = result.candidates_excluded.get(reason, 0) + count


def _roles(raw_roles) -> list[PersonRole]:
    roles: list[PersonRole] = []
    for raw in raw_roles if isinstance(raw_roles, list) else []:
        if not isinstance(raw, dict):
            continue
        company = _clean(raw.get("company", ""))
        if not company:
            continue
        role = PersonRole(
            title=_clean(raw.get("title", "")),
            company=company,
            dates=_clean(raw.get("dates", ""), 100),
            location=_clean(raw.get("location", "")),
            current=True,
        )
        key = (role.title.casefold(), role.company.casefold(), role.dates.casefold())
        if all((r.title.casefold(), r.company.casefold(), r.dates.casefold()) != key for r in roles):
            roles.append(role)
    return roles


def _person_from_doc(doc, candidate: dict, *, company: str, name: str,
                     location: str) -> tuple[PublicPerson | None, str]:
    """Return a verified row or the deterministic reason for exclusion."""
    if _li_key(doc.url) != _li_key(candidate["url"]):
        return None, "profile_identity_mismatch"
    record = (getattr(doc, "meta", {}) or {}).get("linkedin_profile") or {}
    if not isinstance(record, dict) or not record.get("name"):
        return None, "profile_not_exposed"
    if _li_key(str(record.get("profile_url") or "")) != _li_key(candidate["url"]):
        return None, "profile_identity_mismatch"
    actual_name = _clean(record.get("name", ""))
    if name and not _name_matches(name, actual_name):
        return None, "name_mismatch"
    actual_location = _clean(record.get("location", ""))
    if location and not _location_matches(location, actual_location):
        return None, "location_mismatch"

    roles = _roles(record.get("current_roles"))
    matched = None
    if company:
        wanted = _company_key(company)
        matched = next((r for r in roles if _company_key(r.company) == wanted), None)
        if matched is None:
            return None, "current_company_unverified" if not roles else "current_company_mismatch"
    primary = matched or (roles[0] if roles else PersonRole())
    sources = candidate.get("sources") or []
    return PublicPerson(
        name=actual_name,
        headline=_clean(record.get("headline", "")),
        location=actual_location,
        current_title=primary.title,
        current_company=primary.company,
        current_roles=roles,
        matched_company=matched.company if matched is not None else "",
        profile_url=canonical_profile_url(str(record.get("profile_url") or doc.url)),
        source_url=doc.url,
        verified_company_match=True if company else None,
        verified_name_match=True if name else None,
        fetched_via=getattr(doc, "fetched_via", "") or "",
        discovery_sources=[str(s) for s in sources],
    ), ""


async def find_people(
    eng,
    *,
    company: str = "",
    name: str = "",
    location: str = "",
    limit: int = 10,
    locale: str = "",
    fresh: bool = False,
) -> PeopleResult:
    """Search, read, and verify a bounded set of public LinkedIn profiles."""
    started = time.monotonic()
    company, name, location = _clean(company), _clean(name), _clean(location)
    locale = _clean(locale, 35)
    if not company and not name:
        raise ConfigError("people lookup requires company or name")
    limit = max(1, min(int(limit), 20))
    if not getattr(getattr(eng, "s", None), "extract_linkedin_profiles", False):
        raise ConfigError("people lookup requires extract_linkedin_profiles=true")

    result = PeopleResult(company=company, name=name, location=location)
    query = _query(company, name, location)
    result.search_queries.append(query)
    search = await eng.search(
        query, intent="web", k=min(50, max(10, limit * 3)),
        domains=["linkedin.com"], locale=locale, fresh=fresh,
    )
    _merge_providers(result, search)
    docs = list(getattr(search, "docs", ()) or ())

    # Only a no-profile discovery pays for a broader second query. Employer and
    # location are never relaxed as post-read checks, even when used as hints here.
    has_profile = any(canonical_profile_url(getattr(d, "url", "")) for d in docs)
    if not has_profile and (result.providers_used or docs):
        relaxed = _fallback_query(company, name, location)
        if relaxed != query:
            result.search_queries.append(relaxed)
            try:
                extra = await eng.search(
                    relaxed, intent="web", k=min(50, max(10, limit * 3)),
                    domains=["linkedin.com"], locale=locale, fresh=fresh,
                )
            except Exception as exc:  # The primary results remain usable.
                result.providers_failed["relaxed_search"] = f"{type(exc).__name__}: {exc}"[:300]
            else:
                _merge_providers(result, extra)
                docs.extend(getattr(extra, "docs", ()) or ())

    candidates: list[dict] = []
    seen: set[str] = set()
    for doc in docs:
        url = canonical_profile_url(getattr(doc, "url", ""))
        key = _li_key(url)
        if not url or not key:
            _exclude(result, "not_a_profile_url")
            continue
        if key in seen:
            continue
        seen.add(key)
        raw_sources = (getattr(doc, "meta", {}) or {}).get("sources") or [getattr(doc, "source", "")]
        candidates.append({"url": url, "sources": [s for s in raw_sources if s]})
    result.candidates_discovered = len(candidates)

    # Bounded work and early exit: company discovery must not turn into an
    # unbounded crawl. Two same-host reads per batch also avoids a browser burst.
    read_cap = max(limit, 12)
    candidates = candidates[:read_cap]
    configured = int(getattr(getattr(eng, "s", None), "read_many_concurrency", 4) or 1)
    batch_size = min(2, max(1, configured))

    offset = 0
    while offset < len(candidates) and len(result.people) < limit:
        # Do not fetch a second row when only one more result is needed. The
        # read count then describes actual network work, not just processed rows.
        size = min(batch_size, limit - len(result.people))
        batch = candidates[offset:offset + size]
        offset += size
        fetched = await eng.read_many([c["url"] for c in batch])
        for candidate, doc in zip(batch, fetched):
            result.candidates_read += 1
            if isinstance(doc, BaseException):
                result.failures.append({
                    "url": candidate["url"],
                    "error": f"{type(doc).__name__}: {doc}"[:300],
                })
                continue
            person, reason = _person_from_doc(
                doc, candidate, company=company, name=name, location=location,
            )
            if person is None:
                _exclude(result, reason)
                continue
            result.people.append(person)

    result.count = len(result.people)
    unread = result.candidates_discovered - result.candidates_read
    if unread > 0:
        result.omissions.append(
            f"{unread} discovered profiles were not read (result limit {limit}; read cap {read_cap})."
        )
    if result.candidates_excluded.get("current_company_unverified"):
        result.omissions.append(
            "Profiles without explicit current-employer evidence were excluded; headlines and "
            "search snippets were not treated as employment verification."
        )
    if result.failures:
        result.omissions.append(f"{len(result.failures)} candidate profile reads failed; see failures.")
    result.partial = bool(
        result.failures or result.providers_failed or result.providers_skipped
        or result.candidates_discovered > result.candidates_read
    )
    result.elapsed_ms = int((time.monotonic() - started) * 1000)
    return result
