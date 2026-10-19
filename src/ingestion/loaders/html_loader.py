import re
from pathlib import Path

from bs4 import BeautifulSoup
from markdownify import markdownify

from src.ingestion.cleaning import clean_markdown, first_heading
from src.ingestion.models import LoadedFile, Part, SourceFile

_WRAPPED = re.compile(r"\s*\n\s*")
_DROP_TAGS = ["script", "style", "noscript", "nav", "form", "iframe", "svg", "button", "input", "select"]


def html_to_markdown(html: str) -> tuple[str, str | None]:
    """Clean HTML and convert it to markdown. Returns (markdown, <title> text)."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(_DROP_TAGS):
        tag.decompose()
    for tag in soup.select('[role="navigation"], [aria-hidden="true"]'):
        tag.decompose()
    # Source line wraps are just whitespace in HTML; keep them out of the markdown (except in code).
    for node in soup.find_all(string=True):
        if "\n" in node and not node.find_parent(["pre", "code"]):
            node.replace_with(_WRAPPED.sub(" ", node))
    page_title = soup.title.get_text(" ", strip=True) if soup.title else None
    if soup.head:
        soup.head.decompose()

    markdown = markdownify(
        str(soup.body or soup),
        heading_style="ATX",
        bullets="-",
        strip=["a", "img"],
        escape_asterisks=False,
        escape_underscores=False,
    )
    return clean_markdown(markdown), page_title


def read_html(path: str) -> str:
    raw = Path(path).read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def load(source: SourceFile) -> LoadedFile:
    markdown, page_title = html_to_markdown(read_html(source.path))
    title = first_heading(markdown) or page_title or source.stem
    parts = [Part(text=markdown)] if markdown else []
    warnings = [] if parts else ["no text extracted"]
    return LoadedFile(source=source, doc_title=title, parts=parts, warnings=warnings)
