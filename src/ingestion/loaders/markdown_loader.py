import yaml

from src.ingestion.cleaning import clean_markdown, first_heading
from src.ingestion.models import LoadedFile, Part, SourceFile


def _split_front_matter(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 4)
    if end == -1:
        return {}, text
    try:
        meta = yaml.safe_load(text[4:end])
    except yaml.YAMLError:
        return {}, text
    if not isinstance(meta, dict):
        return {}, text
    return meta, text[end + 4:]


def load(source: SourceFile) -> LoadedFile:
    with open(source.path, encoding="utf-8", errors="replace") as fh:
        raw = fh.read().replace("\r\n", "\n")
    front, body = _split_front_matter(raw)
    markdown = clean_markdown(body)

    extra = {}
    tags = front.get("tags")
    if isinstance(tags, list):
        extra["tags"] = [str(t) for t in tags]
    title = str(front.get("title") or "") or first_heading(markdown) or source.stem

    parts = [Part(text=markdown)] if markdown else []
    warnings = [] if parts else ["no text extracted"]
    return LoadedFile(source=source, doc_title=title, parts=parts, extra_metadata=extra, warnings=warnings)
