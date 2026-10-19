"""OCR fallback for PDF pages without a text layer (Tesseract via pytesseract)."""

import shutil
from functools import lru_cache

import pymupdf

from config.settings import get_settings


@lru_cache
def ocr_available() -> bool:
    settings = get_settings()
    if not settings.ocr_enabled:
        return False
    import pytesseract

    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = str(settings.tesseract_cmd)
    elif not shutil.which("tesseract"):
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:  # noqa: BLE001 - any failure means OCR is unusable
        return False


def needs_ocr(text: str) -> bool:
    return len(text.strip()) < get_settings().ocr_min_chars_per_page


def is_blank(page: pymupdf.Page) -> bool:
    """No images and no vector drawings: nothing OCR could recover."""
    return not page.get_images() and not page.get_drawings()


def ocr_page(page: pymupdf.Page, dpi: int = 300) -> str:
    """Render a page and OCR it. Call only when ocr_available() is True."""
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=dpi)
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return pytesseract.image_to_string(image, lang=get_settings().ocr_language)
