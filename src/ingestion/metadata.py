"""Builds the Pinecone metadata for a chunk (schema: PLAN.md section 6)."""

from src.ingestion.chunking.base import Draft
from src.ingestion.models import LoadedFile

# Pinecone limit is 40 KB per record; keep text well below so other fields always fit.
MAX_TEXT_BYTES = 30_000


def _range(metas: list[dict], key: str) -> tuple[int, int] | None:
    values = [m[key] for m in metas if isinstance(m.get(key), int)]
    return (min(values), max(values)) if values else None


def sanitize(metadata: dict) -> dict:
    """Pinecone accepts str, number, bool and list[str]; drop empties and coerce the rest."""
    clean = {}
    for key, value in metadata.items():
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, (list, tuple, set)):
            clean[key] = [str(v) for v in value if v not in (None, "")]
        elif isinstance(value, (str, bool, int, float)):
            clean[key] = value
        else:
            clean[key] = str(value)
    return clean


def build_metadata(
    loaded: LoadedFile,
    draft: Draft,
    *,
    chunk_index: int,
    total_chunks: int,
    section: str,
    context: str,
    token_count: int,
    ingested_at: str,
) -> dict:
    source = loaded.source
    text = draft.text
    if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        text = text.encode("utf-8")[:MAX_TEXT_BYTES].decode("utf-8", errors="ignore")

    metadata = {
        "text": text,
        "context": context,
        "category": source.category,
        "source_folder": source.source_folder,
        "source_file": source.file_name,
        "source_path": source.rel_path,
        "file_type": source.file_type,
        "file_id": source.file_id,
        "doc_title": loaded.doc_title,
        "section_path": section,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "chunk_type": draft.chunk_type,
        "has_table": draft.has_table,
        "token_count": token_count,
        "ingested_at": ingested_at,
    }
    if pages := _range(draft.part_metas, "page_number"):
        metadata["page_start"], metadata["page_end"] = pages
    if slides := _range(draft.part_metas, "slide_number"):
        metadata["slide_start"], metadata["slide_end"] = slides
    metadata.update(loaded.extra_metadata)
    return sanitize(metadata)
