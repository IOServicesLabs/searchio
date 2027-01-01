"""Bounded deep reads of public LinkedIn profile detail and activity pages."""

from __future__ import annotations

import asyncio
import re

from .errors import ConfigError, TransientError
from .extract import title_of
from .models import Doc
from .people import canonical_profile_url
from .sitedata import (
    _li_key,
    is_linkedin_profile,
    linkedin_profile_data,
    linkedin_profile_detail_url,
)

_DEFAULT_DISCLOSURE = (
    "Public LinkedIn profile: only fields and entries returned in this response are "
    "included. Additional details may require a signed-in session."
)
_CAP_NOTE = re.compile(r"^\d+ additional entries were present in this public response\.$")


async def _fetch_page(eng, target: str, base_url: str) -> tuple[Doc, dict]:
    """Fetch and parse one page, rejecting redirects away from the focal person."""
    res = await eng.ladder.fetch(target)
    final = res.final_url or target
    final_profile = canonical_profile_url(final)
    if final_profile:
        if _li_key(final_profile) != _li_key(base_url):
            raise TransientError("profile detail redirected to a different person")
    elif not linkedin_profile_detail_url(final, base_url):
        raise TransientError("public profile redirected outside its detail/activity pages")

    body = res.body or ""

    def parse():
        # Merge before applying the caller's display cap. Capping each source
        # first would hide new rows and lose the real omission count.
        return (*linkedin_profile_data(body, base_url, max_items=100_000), title_of(body))

    cut = int(getattr(getattr(eng, "s", None), "read_offloop_bytes", 32768) or 0)
    text, record, title = await asyncio.to_thread(parse) if cut > 0 and len(body) >= cut else parse()
    if not text or not record.get("name"):
        raise TransientError("public profile extraction returned no focal-person content")
    doc = Doc(
        url=base_url,
        title=title or record["name"],
        text=text,
        fetched_via=res.via,
        meta={"linkedin_profile": record},
    )
    redirected_to_base = bool(final_profile and linkedin_profile_detail_url(target, base_url))
    info = {
        "url": target,
        "final_url": final,
        "ok": True,
        "distinct_content": not redirected_to_base,
        "redirected_to_base": redirected_to_base,
        "status": res.status,
        "tier": res.tier,
        "via": res.via,
        "elapsed_ms": res.elapsed_ms,
    }
    return doc, info


def _parts(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a rendered profile into its header and titled sections."""
    raw = re.split(r"(?m)^##\s+", text)
    header = raw[0].replace(_DEFAULT_DISCLOSURE, "").strip()
    sections: list[tuple[str, str]] = []
    for part in raw[1:]:
        heading, _newline, body = part.partition("\n")
        body = body.replace(_DEFAULT_DISCLOSURE, "").strip()
        if heading.strip() and body:
            sections.append((heading.strip(), body))
    return header, sections


def _entries(body: str) -> tuple[list[str], list[str]]:
    """List rows (including continuation lines) plus non-list prose."""
    entries: list[str] = []
    prose: list[str] = []
    current: list[str] = []

    def flush():
        if current:
            entries.append("\n".join(current).strip())
            current.clear()

    for line in body.splitlines():
        if line.startswith("- "):
            flush()
            current.append(line)
        elif current:
            if not _CAP_NOTE.match(line.strip()):
                current.append(line)
        elif line.strip() and not _CAP_NOTE.match(line.strip()):
            prose.append(line)
    flush()
    return entries, prose


def _merge_entry(old: str, new: str) -> str:
    """Keep the richest variant of one row without dropping source URLs."""
    old_lines, new_lines = old.splitlines(), new.splitlines()
    if not old_lines or not new_lines:
        return new if len(new) > len(old) else old
    first = new_lines[0] if len(new_lines[0]) > len(old_lines[0]) else old_lines[0]
    continuation: list[str] = []
    for line in [*old_lines[1:], *new_lines[1:]]:
        value = line.strip()
        if not value or _CAP_NOTE.match(value):
            continue
        norm = " ".join(value.casefold().split())
        replaced = False
        for i, previous in enumerate(continuation):
            prev_norm = " ".join(previous.strip().casefold().split())
            if norm == prev_norm:
                replaced = True
                break
            # Full descriptions often contain the shorter preview verbatim.
            if len(norm) > 20 and len(prev_norm) > 20 and (
                norm.startswith(prev_norm) or prev_norm.startswith(norm)
            ):
                if len(value) > len(previous.strip()):
                    continuation[i] = line
                replaced = True
                break
        if not replaced:
            continuation.append(line)
    return "\n".join([first, *continuation])


def _merge_body(old: str, new: str, max_entries: int) -> str:
    old_entries, old_prose = _entries(old)
    new_entries, new_prose = _entries(new)
    if not old_entries and not new_entries:
        old_norm, new_norm = " ".join(old.casefold().split()), " ".join(new.casefold().split())
        if not old_norm:
            return new
        if not new_norm or new_norm in old_norm:
            return old
        if old_norm in new_norm:
            return new
        return old + "\n\n" + new

    rows: list[str] = []
    keys: dict[str, int] = {}
    for row in [*old_entries, *new_entries]:
        first = row.splitlines()[0] if row else ""
        key = " ".join(first.casefold().split())
        if not key:
            continue
        if key in keys:
            idx = keys[key]
            rows[idx] = _merge_entry(rows[idx], row)
        else:
            keys[key] = len(rows)
            rows.append(row)
    omitted = max(0, len(rows) - max_entries)
    out = rows[:max_entries]
    if omitted:
        out.append(f"{omitted} additional public entries were omitted at the per-section cap.")
    prose = old_prose + [p for p in new_prose if p not in old_prose]
    out.extend(prose)
    return "\n".join(out)


def _merge_documents(docs: list[Doc], max_entries: int, disclosure: str) -> str:
    header, initial_sections = _parts(docs[0].text)
    order: list[str] = []
    headings: dict[str, str] = {}
    bodies: dict[str, str] = {}

    def add(heading: str, body: str):
        key = heading.casefold()
        if key not in bodies:
            order.append(key)
            headings[key] = heading
            bodies[key] = body
        else:
            bodies[key] = _merge_body(bodies[key], body, max_entries)

    for heading, body in initial_sections:
        add(heading, body)
    for doc in docs[1:]:
        _header, sections = _parts(doc.text)
        for heading, body in sections:
            add(heading, body)

    out = [header]
    for key in order:
        body = bodies[key]
        # A final cap also covers duplicates merged from several pages.
        body = _merge_body(body, "", max_entries)
        if body:
            out.append(f"## {headings[key]}\n\n{body}")
    out.append(disclosure)
    return "\n\n".join(p for p in out if p)


def _merge_current_roles(docs: list[Doc]) -> None:
    if not docs:
        return
    record = docs[0].meta.get("linkedin_profile") or {}
    roles = list(record.get("current_roles") or [])
    seen = {
        (str(r.get("title", "")).casefold(), str(r.get("company", "")).casefold(),
         str(r.get("dates", "")).casefold())
        for r in roles if isinstance(r, dict)
    }
    for doc in docs[1:]:
        for role in (doc.meta.get("linkedin_profile") or {}).get("current_roles") or []:
            if not isinstance(role, dict):
                continue
            key = (str(role.get("title", "")).casefold(), str(role.get("company", "")).casefold(),
                   str(role.get("dates", "")).casefold())
            if key not in seen:
                seen.add(key)
                roles.append(role)
    record["current_roles"] = roles
    docs[0].meta["linkedin_profile"] = record


async def read_public_profile(
    eng, url: str, *, depth: str, max_pages: int | None, max_entries: int | None,
) -> Doc:
    """Read the base profile plus explicitly linked public detail/activity pages."""
    if depth != "public_full":
        raise ConfigError("profile_depth must be summary or public_full")
    if not getattr(getattr(eng, "s", None), "extract_linkedin_profiles", False):
        raise ConfigError("public_full requires extract_linkedin_profiles=true")
    base_url = canonical_profile_url(url)
    if not base_url or not is_linkedin_profile(base_url):
        raise ConfigError("public_full requires a public LinkedIn /in/ profile URL")
    settings = getattr(eng, "s", None)
    raw_pages = max_pages if max_pages is not None else getattr(settings, "public_profile_max_pages", 10)
    raw_entries = max_entries if max_entries is not None else getattr(settings, "public_profile_max_entries", 100)
    pages_cap = max(1, min(int(raw_pages), 20))
    entries_cap = max(1, min(int(raw_entries), 200))
    concurrency = min(2, max(1, int(getattr(settings, "public_profile_concurrency", 2) or 1)))

    base_doc, base_info = await _fetch_page(eng, base_url, base_url)
    docs = [base_doc]
    page_info = [base_info]
    links = list((base_doc.meta.get("linkedin_profile") or {}).get("detail_links") or [])
    selected = links[:pages_cap - 1]
    failures: list[dict] = []
    redirected_to_base = 0

    for offset in range(0, len(selected), concurrency):
        batch = selected[offset:offset + concurrency]
        fetched = await asyncio.gather(
            *(_fetch_page(eng, target, base_url) for target in batch),
            return_exceptions=True,
        )
        for target, got in zip(batch, fetched):
            if isinstance(got, asyncio.CancelledError):
                raise got
            if isinstance(got, BaseException):
                failure = {"url": target, "ok": False,
                           "error": f"{type(got).__name__}: {got}"[:300]}
                failures.append(failure)
                page_info.append(failure)
                continue
            doc, info = got
            page_info.append(info)
            if info.get("redirected_to_base"):
                redirected_to_base += 1
                continue
            docs.append(doc)

    omissions: list[str] = []
    capped = len(links) - len(selected)
    if capped:
        omissions.append(f"{capped} linked detail/activity pages exceeded the {pages_cap}-page cap.")
    if failures:
        omissions.append(f"{len(failures)} linked detail/activity pages failed; see profile_pages.")
    if redirected_to_base:
        omissions.append(
            f"{redirected_to_base} detail/activity links redirected to the base profile; "
            "no distinct page content was returned."
        )
    if not links:
        omissions.append("The base response contained no additional public detail/activity links.")
    page_word = "page" if len(docs) == 1 else "pages"
    disclosure = (
        f"Public LinkedIn profile (public_full): {len(docs)} public {page_word} read; "
        f"at most {entries_cap} merged entries per section. Only publicly returned content is included; "
        "private or login-only fields are not inferred."
    )
    if omissions:
        disclosure += " " + " ".join(omissions)
    text = _merge_documents(docs, entries_cap, disclosure)
    _merge_current_roles(docs)
    base_doc.text = text
    base_doc.meta.update({
        "profile_depth": depth,
        "profile_page_cap": pages_cap,
        "profile_entry_cap": entries_cap,
        "profile_pages_discovered": len(links) + 1,
        "profile_pages_read": len(docs),
        "profile_pages_failed": len(failures),
        "profile_pages_redirected_to_base": redirected_to_base,
        "profile_requests_ok": len(docs) + redirected_to_base,
        "profile_pages": page_info,
        "profile_omissions": omissions,
        "profile_partial": bool(omissions),
    })
    return base_doc
