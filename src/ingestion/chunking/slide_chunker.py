from src.common.utils import count_tokens
from src.ingestion.chunking.base import ChunkParams, Draft
from src.ingestion.chunking.structure_aware import split_markdown
from src.ingestion.models import Part


def _slide_draft(part: Part) -> Draft:
    title = part.metadata.get("slide_title")
    return Draft(
        text=part.text,
        section_path=(title,) if title else (),
        part_metas=[part.metadata],
        has_table="\n|" in part.text or part.text.startswith("|"),
        chunk_type="slide",
    )


def chunk_slides(parts: list[Part], params: ChunkParams) -> list[Draft]:
    """One chunk per slide. Neighbouring slides are merged when one of them is tiny and the pair fits."""
    drafts: list[Draft] = []
    pending: Draft | None = None

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            drafts.append(pending)
            pending = None

    for part in parts:
        tokens = count_tokens(part.text)
        if tokens > params.size:
            flush()
            for draft in split_markdown([part], params):
                draft.chunk_type = "slide"
                drafts.append(draft)
            continue

        small = tokens < params.slide_merge_min_tokens
        if pending is not None and (small or pending.tokens < params.slide_merge_min_tokens) \
                and pending.tokens + tokens <= params.size:
            merged = _slide_draft(part)
            pending = Draft(
                text=f"{pending.text}\n\n{part.text}",
                section_path=pending.section_path or merged.section_path,
                part_metas=pending.part_metas + merged.part_metas,
                has_table=pending.has_table or merged.has_table,
                chunk_type="slide",
            )
        else:
            flush()
            pending = _slide_draft(part)
    flush()
    return drafts
