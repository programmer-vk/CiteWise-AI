import contextlib
import io
from functools import lru_cache

import pymupdf
import pymupdf4llm

from config.settings import get_settings
from src.ingestion.cleaning import clean_markdown, first_heading
from src.ingestion.models import LoadedFile, Part, SourceFile
from src.ingestion.ocr import is_blank, needs_ocr, ocr_available, ocr_page


@lru_cache
def _configure_parser() -> None:
    pymupdf4llm.use_layout(get_settings().pdf_layout_model)


def load(source: SourceFile) -> LoadedFile:
    _configure_parser()
    warnings: list[str] = []
    with contextlib.redirect_stderr(io.StringIO()):  # pymupdf4llm prints a progress bar regardless of show_progress
        pages = pymupdf4llm.to_markdown(source.path, page_chunks=True, show_progress=False)

    parts: list[Part] = []
    pdf_title = ""
    doc = None
    try:
        for index, page in enumerate(pages, start=1):
            meta = page.get("metadata") or {}
            number = meta.get("page_number") or index
            pdf_title = pdf_title or (meta.get("title") or "").strip()
            text = page.get("text") or ""

            if needs_ocr(text):
                doc = doc or pymupdf.open(source.path)
                if is_blank(doc[number - 1]):
                    continue
                if not ocr_available():
                    warnings.append(f"page {number}: no text layer and OCR is unavailable; page skipped")
                    continue
                text = ocr_page(doc[number - 1])

            text = clean_markdown(text, drop_page_numbers=True)
            if text:
                parts.append(Part(text=text, metadata={"page_number": number}))
    finally:
        if doc is not None:
            doc.close()

    title = pdf_title or (first_heading(parts[0].text) if parts else None) or source.stem
    return LoadedFile(source=source, doc_title=title, parts=parts, warnings=warnings)
