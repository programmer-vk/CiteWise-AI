from config.categories import Category
from config.settings import Settings
from src.common.utils import count_tokens, sha256_text, utc_now_iso
from src.ingestion.chunking.base import ChunkParams, Draft
from src.ingestion.chunking.contextual_header import build_context_header, section_label
from src.ingestion.chunking.resume_chunker import chunk_resume
from src.ingestion.chunking.slide_chunker import chunk_slides
from src.ingestion.chunking.structure_aware import split_markdown
from src.ingestion.loaders.registry import loader_name
from src.ingestion.metadata import build_metadata
from src.ingestion.models import Chunk, LoadedFile


def chunk_params(settings: Settings, category: Category | None = None) -> ChunkParams:
    return ChunkParams(
        size=(category and category.chunk_size_tokens) or settings.chunk_size_tokens,
        overlap=(category and category.chunk_overlap_tokens) or settings.chunk_overlap_tokens,
        min_tokens=settings.min_chunk_tokens,
        slide_merge_min_tokens=settings.slide_merge_min_tokens,
        encoding=settings.tokenizer_encoding,
    )


def make_drafts(loaded: LoadedFile, params: ChunkParams) -> list[Draft]:
    strategy = loader_name(loaded.source)
    if strategy == "resume":
        return chunk_resume(loaded, params)
    if strategy == "pptx":
        return chunk_slides(loaded.parts, params)
    return split_markdown(loaded.parts, params)


def chunk_file(loaded: LoadedFile, settings: Settings, category: Category | None = None) -> list[Chunk]:
    params = chunk_params(settings, category)
    drafts = make_drafts(loaded, params)

    seen: set[str] = set()
    unique: list[Draft] = []
    for draft in drafts:
        digest = sha256_text(" ".join(draft.text.split()).casefold())
        if draft.text.strip() and digest not in seen:
            seen.add(digest)
            unique.append(draft)

    source = loaded.source
    ingested_at = utc_now_iso()
    chunks: list[Chunk] = []
    for index, draft in enumerate(unique):
        section = section_label(loaded.doc_title, draft.section_path)
        context = build_context_header(source.category, loaded.doc_title, section)
        embed_text = f"{context}\n\n{draft.text}" if settings.contextual_headers else draft.text
        tokens = count_tokens(embed_text, settings.tokenizer_encoding)
        chunks.append(
            Chunk(
                id=f"{source.category}:{source.file_id}:{index:04d}",
                text=draft.text,
                embed_text=embed_text,
                metadata=build_metadata(
                    loaded,
                    draft,
                    chunk_index=index,
                    total_chunks=len(unique),
                    section=section,
                    context=context,
                    token_count=tokens,
                    ingested_at=ingested_at,
                ),
                token_count=tokens,
            )
        )
    return chunks
