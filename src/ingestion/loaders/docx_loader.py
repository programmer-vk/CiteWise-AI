import mammoth

from src.ingestion.cleaning import first_heading
from src.ingestion.loaders.html_loader import html_to_markdown
from src.ingestion.models import LoadedFile, Part, SourceFile


def load(source: SourceFile) -> LoadedFile:
    # Via HTML rather than mammoth's markdown output, which flattens tables into one cell per line.
    with open(source.path, "rb") as fh:
        html = mammoth.convert_to_html(fh).value
    markdown, _ = html_to_markdown(f"<html><body>{html}</body></html>")
    title = first_heading(markdown) or source.stem.replace("_", " ").title()
    parts = [Part(text=markdown)] if markdown else []
    warnings = [] if parts else ["no text extracted"]
    return LoadedFile(source=source, doc_title=title, parts=parts, warnings=warnings)
