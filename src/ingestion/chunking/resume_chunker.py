"""Resumes: one compact profile chunk (title, category, summary, skills) plus section chunks."""

from src.common.utils import count_tokens
from src.ingestion.chunking.base import ChunkParams, Draft, merge_small, truncate_tokens
from src.ingestion.chunking.structure_aware import split_markdown
from src.ingestion.models import LoadedFile

PROFILE_KINDS = {"summary", "skills"}


def chunk_resume(loaded: LoadedFile, params: ChunkParams) -> list[Draft]:
    extra = loaded.extra_metadata
    header_lines = [loaded.doc_title]
    if extra.get("job_category"):
        header_lines.append(f"Job category: {extra['job_category']}")
    if extra.get("job_title") and extra["job_title"] != extra.get("job_category"):
        header_lines.append(f"Title: {extra['job_title']}")
    header = "\n".join(header_lines)

    profile_parts = [p for p in loaded.parts if p.metadata.get("section_kind") in PROFILE_KINDS]
    profile_body = "\n\n".join(p.text for p in profile_parts)
    if not profile_body:
        # No summary/skills section: describe the candidate with the start of the resume instead.
        profile_body = truncate_tokens("\n\n".join(p.text for p in loaded.parts), params.size // 2, params.encoding)

    profile_text = f"{header}\n\n{profile_body}".strip()
    profile_fits = bool(profile_parts) and count_tokens(profile_text, params.encoding) <= params.size
    profile = Draft(
        text=profile_text if profile_fits else truncate_tokens(profile_text, params.size, params.encoding),
        section_path=("Profile",),
        chunk_type="cv_summary",
    )

    # Sections already fully inside the profile chunk are not repeated.
    remaining = [p for p in loaded.parts if not (profile_fits and p in profile_parts)]
    sections: list[Draft] = []
    for part in remaining:
        for draft in split_markdown([part], params):
            draft.chunk_type = "cv_section"
            sections.append(draft)
    return [profile] + merge_small(sections, params)
