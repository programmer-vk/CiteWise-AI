from dataclasses import dataclass, field
from functools import cached_property, lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.common.utils import count_tokens, get_encoder


@dataclass
class Draft:
    """A chunk before ids, context headers and metadata are attached."""

    text: str
    section_path: tuple[str, ...] = ()
    part_metas: list[dict] = field(default_factory=list)  # metadata of the loader Parts it came from
    has_table: bool = False
    chunk_type: str = "text"

    @cached_property
    def tokens(self) -> int:
        return count_tokens(self.text)


@dataclass(frozen=True)
class ChunkParams:
    size: int
    overlap: int
    min_tokens: int
    slide_merge_min_tokens: int
    encoding: str


@lru_cache(maxsize=32)
def recursive_splitter(size: int, overlap: int, encoding: str) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=encoding,
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )


def truncate_tokens(text: str, max_tokens: int, encoding: str) -> str:
    enc = get_encoder(encoding)
    ids = enc.encode(text, disallowed_special=())
    return text if len(ids) <= max_tokens else enc.decode(ids[:max_tokens]).rstrip()


def merge_small(drafts: list[Draft], params: ChunkParams) -> list[Draft]:
    """Fold drafts smaller than min_tokens into a neighbour when the result stays near the size limit."""
    limit = int(params.size * 1.2)
    out: list[Draft] = []
    for draft in drafts:
        if out and draft.chunk_type == out[-1].chunk_type and (
            draft.tokens < params.min_tokens or out[-1].tokens < params.min_tokens
        ) and out[-1].tokens + draft.tokens <= limit:
            prev = out[-1]
            out[-1] = Draft(
                text=f"{prev.text}\n\n{draft.text}",
                section_path=prev.section_path or draft.section_path,
                part_metas=prev.part_metas + draft.part_metas,
                has_table=prev.has_table or draft.has_table,
                chunk_type=prev.chunk_type,
            )
        else:
            out.append(draft)
    return out
