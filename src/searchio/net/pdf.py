"""PDF text extraction with honesty bounds.

The ladder's tier contract hands :func:`searchio.net.blocks.classify` a
decoded ``str``, which is where PDFs die honestly today: ``not_html`` or the
body-magic sniff, an unusable verdict, a correct-but-empty refusal. Most of
the PDFs a search engine actually meets are digital-born documents whose text
extracts cleanly with pypdf -- refusing them wastes the fetch that already
happened.

This module is the whole capability: a byte-shape check, a bounded pypdf
extract, and the errors the ladder turns into honest escalations. It is
deliberately NOT wired into the tiers: extraction triggers once per fetch, on
the classify verdict, via a dedicated byte re-fetch (see ladder._pdf_text for
why the bytes are not threaded through the tier contract).

``build_pdf`` is the fixture source for the unit pins and bench/span.py's
control endpoints -- a programmatic minimal PDF (computed xref, base-14
Helvetica, one text line per page) so the suite never depends on a captured
binary fixture drifting. Production code never calls it.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import io
import os
import threading

#: Re-fetches larger than this are refused, not parsed: a hostile or broken
#: origin must not turn one PDF link into a memory event, and pypdf parse
#: time scales with the byte count.
DEFAULT_MAX_BYTES = 25 * 1024 * 1024

#: Extraction reads at most this many pages. Long documents front-load their
#: abstract/lead; the stamp the ladder emits says "used/total" so the caller
#: can see the truncation.
DEFAULT_MAX_PAGES = 30


class PdfUnreadable(Exception):
    """The bytes claim PDF but pypdf cannot parse them (truncated, encrypted,
    xref-rotten -- the honest answer is a refusal, not a guess)."""


class PdfTooLarge(Exception):
    """The byte fetch exceeded the configured cap."""


def looks_like_pdf(data: bytes) -> bool:
    """Byte-zero magic -- the re-fetch may have drawn a login wall or an HTML
    error page instead of the file, and only real PDF bytes go to pypdf."""
    return data.startswith(b"%PDF-")


#: pdf_fast_extract (set by the Ladder): use pypdfium2 when it is installed.
_FAST = [False]
#: PDFium is not thread-safe; extraction runs on the ladder's worker pool.
_PDFIUM_LOCK = threading.Lock()


_PDFIUM_MOD: object | None = None


def _extract_pdfium(data: bytes, max_pages: int, char_budget: int) -> tuple[str, int, int] | None:
    """The same contract as :func:`extract_text` through PDFium, or None when
    pypdfium2 is not installed (the caller then uses pypdf)."""
    global _PDFIUM_MOD
    pdfium = _PDFIUM_MOD
    if pdfium is None:
        try:
            import pypdfium2 as pdfium  # type: ignore[no-redef]
            _PDFIUM_MOD = pdfium
        except ImportError:
            _PDFIUM_MOD = False
            return None
    elif pdfium is False:
        return None
    with _PDFIUM_LOCK:
        try:
            doc = pdfium.PdfDocument(data)
        except Exception as exc:  # noqa: BLE001 -- PdfiumError and friends
            raise PdfUnreadable(str(exc)[:120]) from exc
        try:
            total = len(doc)
            parts: list[str] = []
            used = got = 0
            for i in range(min(total, max(1, int(max_pages)))):
                page = doc[i]
                try:
                    tp = page.get_textpage()
                    try:
                        parts.append(tp.get_text_bounded() or "")
                    finally:
                        tp.close()
                finally:
                    page.close()
                used += 1
                got += len(parts[-1])
                if char_budget > 0 and got >= char_budget:
                    break
        except PdfUnreadable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise PdfUnreadable(str(exc)[:120]) from exc
        finally:
            doc.close()
    # PDFium separates lines with CRLF (the rest of the system expects LF)
    # and marks a word hyphenated across a line break with U+0002 in place
    # of the hyphen and the break: dropping it rejoins the word.
    return ("\n\n".join(p.replace("\r\n", "\n").replace("\x02", "") for p in parts),
            used, total)


def extract_text(
    data: bytes, max_pages: int = DEFAULT_MAX_PAGES, char_budget: int = 0
) -> tuple[str, int, int]:
    """Extract visible text from PDF bytes.

    Returns ``(text, pages_used, pages_total)``; ``pages_used < pages_total``
    means the page cap bound the extraction. Raises :class:`PdfUnreadable`
    when pypdf cannot parse the bytes at all. A parseable but textless PDF
    (scanned images) returns empty text -- the ladder refuses those honestly,
    no render tier can OCR either.
    """
    if _FAST[0]:
        fast = _extract_pdfium(data, max_pages, char_budget)
        if fast is not None:
            return fast
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover -- dep is declared
        raise PdfUnreadable(f"pypdf not installed: {exc}") from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        total = len(reader.pages)
        parts: list[str] = []
        used = 0
        # A cap below 1 is a cap of 1, not a negative slice that silently
        # drops the LAST pages (iteration 49 rider).
        got = 0
        for page in reader.pages[: max(1, int(max_pages))]:
            parts.append(page.extract_text() or "")
            used += 1
            got += len(parts[-1])
            if char_budget > 0 and got >= char_budget:
                break  # pdf_read_budget: the reader keeps no more than this
    except PdfUnreadable:
        raise
    except Exception as exc:  # pypdf raises a zoo of parse errors
        raise PdfUnreadable(str(exc)[:120]) from exc
    return "\n\n".join(parts), used, total


_ORIG_EXTRACT_TEXT = extract_text

#: Lazy process pool for PDF extraction: removes the single-process _PDFIUM_LOCK
#: bottleneck across CPU cores and isolates native C/PDFium segfaults so a
#: hostile or corrupted PDF cannot take down the server process.
_PDF_POOL: ProcessPoolExecutor | None = None
_PDF_POOL_LOCK = threading.Lock()
_PDF_ATEXIT_REGISTERED = False
_PDF_MAX_WORKERS = min(4, max(2, (os.cpu_count() or 2) // 2))


def _extract_in_worker(
    data: bytes, max_pages: int, char_budget: int, fast: bool
) -> tuple[str, int, int]:
    """Top-level picklable worker entry for ProcessPoolExecutor."""
    _FAST[0] = bool(fast)
    return extract_text(data, max_pages=max_pages, char_budget=char_budget)


def _get_pdf_pool() -> ProcessPoolExecutor:
    global _PDF_POOL, _PDF_ATEXIT_REGISTERED
    with _PDF_POOL_LOCK:
        if _PDF_POOL is None:
            _PDF_POOL = ProcessPoolExecutor(max_workers=_PDF_MAX_WORKERS)
            if not _PDF_ATEXIT_REGISTERED:
                atexit.register(shutdown_pdf_pool)
                _PDF_ATEXIT_REGISTERED = True
        return _PDF_POOL


def _reset_pdf_pool(failed_pool: ProcessPoolExecutor) -> None:
    global _PDF_POOL
    with _PDF_POOL_LOCK:
        if _PDF_POOL is failed_pool:
            _PDF_POOL = None
    try:
        failed_pool.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass


def shutdown_pdf_pool(*, wait: bool = True) -> None:
    """Tear down the shared PDF worker pool cleanly (called on process exit)."""
    global _PDF_POOL
    with _PDF_POOL_LOCK:
        pool = _PDF_POOL
        _PDF_POOL = None
    if pool is not None:
        try:
            pool.shutdown(wait=wait, cancel_futures=True)
        except Exception:
            pass


def extract_text_isolated(
    data: bytes,
    max_pages: int = DEFAULT_MAX_PAGES,
    char_budget: int = 0,
    *,
    fast: bool | None = None,
    timeout_s: float = 30.0,
) -> tuple[str, int, int]:
    """Extract PDF text inside an isolated worker process.

    Crashes (BrokenProcessPool) and timeouts are converted into PdfUnreadable
    and the broken pool is transparently replaced for subsequent calls.
    """
    if not looks_like_pdf(data):
        raise PdfUnreadable("not a PDF header")
    use_fast = _FAST[0] if fast is None else bool(fast)
    pool = _get_pdf_pool()
    fut = pool.submit(_extract_in_worker, data, max_pages, char_budget, use_fast)
    try:
        return fut.result(timeout=timeout_s)
    except BrokenProcessPool as exc:
        _reset_pdf_pool(pool)
        raise PdfUnreadable(f"pdf worker crashed: {exc}") from exc
    except concurrent.futures.TimeoutError as exc:
        fut.cancel()
        raise PdfUnreadable("pdf extraction timed out") from exc


async def extract_text_isolated_async(
    data: bytes,
    max_pages: int = DEFAULT_MAX_PAGES,
    char_budget: int = 0,
    *,
    fast: bool | None = None,
    timeout_s: float = 30.0,
) -> tuple[str, int, int]:
    """Async wrapper around the isolated PDF process pool (zero worker-thread hold)."""
    if not looks_like_pdf(data):
        raise PdfUnreadable("not a PDF header")
    use_fast = _FAST[0] if fast is None else bool(fast)
    pool = _get_pdf_pool()
    fut = pool.submit(_extract_in_worker, data, max_pages, char_budget, use_fast)
    try:
        return await asyncio.wait_for(asyncio.wrap_future(fut), timeout=timeout_s)
    except BrokenProcessPool as exc:
        _reset_pdf_pool(pool)
        raise PdfUnreadable(f"pdf worker crashed: {exc}") from exc
    except asyncio.TimeoutError as exc:
        fut.cancel()
        raise PdfUnreadable("pdf extraction timed out") from exc


def _esc_pdf_text(s: str) -> str:
    """Escape a string for a PDF literal (the Tj operand)."""
    return s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def build_pdf(pages: list[str]) -> bytes:
    """Build a minimal, valid, multi-page PDF with one text line per page.

    Offsets for the xref table are computed from the bytes actually emitted,
    so the document stays valid no matter what the text is. One base-14 font,
    no compression -- the point is a deterministic fixture, not efficiency.
    """
    objects: list[bytes] = []
    # 1: catalog, 2: page tree, 3: font; then per page: page obj + content.
    n_pages = len(pages)
    page_obj_ids = [4 + 2 * i for i in range(n_pages)]
    kids = " ".join(f"{oid} 0 R" for oid in page_obj_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        content = (
            f"BT /F1 18 Tf 72 720 Td ({_esc_pdf_text(text)}) Tj ET".encode()
        )
        page = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {4 + 2 * i + 1} 0 R >>"
        ).encode()
        stream = (
            b"<< /Length " + str(len(content)).encode()
            + b" >>\nstream\n" + content + b"\nendstream"
        )
        objects.append(page)
        objects.append(stream)

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for oid, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{oid} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    size = len(objects) + 1
    out += f"xref\n0 {size}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {size} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)
