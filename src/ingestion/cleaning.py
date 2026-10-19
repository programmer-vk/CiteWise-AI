import re
import unicodedata

# Zero-width characters, plus U+FFFE/U+FFFF: PDFs emit these for glyphs their font can't map (e.g. ₹).
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­￾￿"), None)
_BOLD_HEADING = re.compile(r"^(#{1,6})\s+(?:\*\*|__)(.+?)(?:\*\*|__)\s*$", re.MULTILINE)
_ANCHOR = re.compile(r"<a\s+id=\"[^\"]*\"\s*>\s*</a>", re.IGNORECASE)
_PAGE_NUMBER_LINE = re.compile(r"^\s*(?:page\s+)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?\s*$", re.IGNORECASE | re.MULTILINE)
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)
_MANY_BLANKS = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_INVISIBLE)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = _TRAILING_SPACE.sub("", text)
    return _MANY_BLANKS.sub("\n\n", text).strip()


def clean_markdown(text: str, drop_page_numbers: bool = False) -> str:
    """Normalise markdown produced by any loader."""
    text = _ANCHOR.sub("", text)
    text = _BOLD_HEADING.sub(r"\1 \2", text)
    if drop_page_numbers:
        text = _PAGE_NUMBER_LINE.sub("", text)
    return normalize_text(text)


def first_heading(markdown: str) -> str | None:
    match = re.search(r"^#{1,3}\s+(.+?)\s*$", markdown, re.MULTILINE)
    return match.group(1).strip("*_ ").strip() if match else None
