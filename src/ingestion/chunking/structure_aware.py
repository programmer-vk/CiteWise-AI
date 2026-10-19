"""Heading-aware markdown chunking.

Markdown is parsed into blocks (heading, paragraph/list text, table, code). Blocks are
packed in order into chunks of at most `size` tokens:
  * a new chunk starts at a heading when the heading's whole subsection would not fit
    in the current chunk (so sections stay together whenever they can);
  * tables and code blocks are never cut; oversized tables are split by rows with the
    header row repeated; oversized prose falls back to LangChain's recursive splitter;
  * when a chunk overflows mid-section, the next one starts with up to `overlap`
    tokens of trailing sentences from the previous chunk.
"""

import re
from dataclasses import dataclass, field

from src.common.utils import count_tokens
from src.ingestion.chunking.base import ChunkParams, Draft, merge_small, recursive_splitter
from src.ingestion.models import Part

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_TABLE_LINE = re.compile(r"^\s*\|")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}")
_FENCE = re.compile(r"^\s*(```|~~~)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Block:
    kind: str                     # "heading" | "text" | "table" | "code"
    text: str
    path: tuple[str, ...]         # heading path in effect (a heading's path includes itself)
    meta: dict = field(default_factory=dict)
    level: int = 0
    is_overlap: bool = False
    continues_split: bool = False  # 2nd+ piece of a recursively split block; already overlaps its predecessor
    tokens: int = 0

    def __post_init__(self):
        if not self.tokens:
            self.tokens = count_tokens(self.text)


def _heading_title(raw: str) -> str:
    return raw.strip().strip("*_").strip()


def parse_blocks(parts: list[Part]) -> list[Block]:
    """Turn the parts of one document into blocks. The heading stack carries across parts (pages)."""
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []

    for part in parts:
        buffer: list[str] = []
        buffer_kind = "text"
        in_code = False

        def flush(kind: str | None = None) -> None:
            nonlocal buffer
            text = "\n".join(buffer).strip("\n")
            if text.strip():
                blocks.append(Block(kind or buffer_kind, text, tuple(t for _, t in stack), part.metadata))
            buffer = []

        for line in part.text.split("\n"):
            if in_code:
                buffer.append(line)
                if _FENCE.match(line):
                    flush("code")
                    in_code = False
                continue
            if _FENCE.match(line):
                flush()
                buffer, buffer_kind, in_code = [line], "code", True
                continue

            heading = _HEADING.match(line)
            if heading:
                flush()
                level, title = len(heading.group(1)), _heading_title(heading.group(2))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                blocks.append(Block("heading", line.strip(), tuple(t for _, t in stack), part.metadata, level=level))
                continue

            if not line.strip():
                flush()
                continue
            kind = "table" if _TABLE_LINE.match(line) else "text"
            if buffer and kind != buffer_kind:
                flush()
            buffer_kind = kind
            buffer.append(line)
        flush("code" if in_code else None)
    return blocks


def _split_table(block: Block, size: int) -> list[Block]:
    lines = block.text.split("\n")
    has_header = len(lines) > 1 and _TABLE_SEPARATOR.match(lines[1])
    header, rows = (lines[:2], lines[2:]) if has_header else ([], lines)
    header_tokens = count_tokens("\n".join(header)) if header else 0

    pieces, current, current_tokens = [], [], header_tokens
    for row in rows:
        row_tokens = count_tokens(row) + 1
        if current and current_tokens + row_tokens > size:
            pieces.append(header + current)
            current, current_tokens = [], header_tokens
        current.append(row)
        current_tokens += row_tokens
    if current:
        pieces.append(header + current)
    return [Block("table", "\n".join(p), block.path, block.meta) for p in pieces]


def _expand_oversized(blocks: list[Block], params: ChunkParams) -> list[Block]:
    out: list[Block] = []
    for block in blocks:
        if block.tokens <= params.size or block.kind == "heading":
            out.append(block)
        elif block.kind == "table":
            out.extend(_split_table(block, params.size))
        else:
            splitter = recursive_splitter(params.size, params.overlap, params.encoding)
            out.extend(
                Block(block.kind, piece, block.path, block.meta, continues_split=i > 0)
                for i, piece in enumerate(splitter.split_text(block.text))
            )
    return out


def _subsection_tokens(blocks: list[Block]) -> list[int]:
    """For each heading block: tokens of the heading plus everything until the next heading of the same or higher level."""
    totals = [0] * len(blocks)
    for i, block in enumerate(blocks):
        if block.kind != "heading":
            continue
        total = 0
        for later in blocks[i:]:
            if later is not block and later.kind == "heading" and later.level <= block.level:
                break
            total += later.tokens
        totals[i] = total
    return totals


def _overlap_tail(blocks: list[Block], overlap: int) -> Block | None:
    last = next((b for b in reversed(blocks) if b.kind == "text"), None)
    if last is None or overlap <= 0:
        return None
    tail: list[str] = []
    tokens = 0
    for sentence in reversed(_SENTENCE_END.split(last.text)):
        sentence_tokens = count_tokens(sentence)
        if tokens + sentence_tokens > overlap:
            break
        tail.insert(0, sentence)
        tokens += sentence_tokens
    if not tail or len(tail) == len(_SENTENCE_END.split(last.text)):
        return None  # nothing fits, or the whole block would repeat
    return Block("text", " ".join(tail), last.path, last.meta, is_overlap=True)


def _to_draft(blocks: list[Block]) -> Draft:
    first = next((b for b in blocks if not b.is_overlap), blocks[0])
    return Draft(
        text="\n\n".join(b.text for b in blocks),
        section_path=first.path,
        part_metas=[b.meta for b in blocks if b.meta],
        has_table=any(b.kind == "table" for b in blocks),
    )


def pack_blocks(blocks: list[Block], params: ChunkParams) -> list[Draft]:
    blocks = _expand_oversized(blocks, params)
    subsection = _subsection_tokens(blocks)
    drafts: list[Draft] = []
    current: list[Block] = []
    current_tokens = 0

    def emit(carry_overlap: bool) -> None:
        nonlocal current, current_tokens
        trailing_headings: list[Block] = []
        while current and current[-1].kind == "heading":
            trailing_headings.insert(0, current.pop())
        if any(not b.is_overlap for b in current):
            drafts.append(_to_draft(current))
        # Overlap only continues a section; never put the previous section's text before a new heading.
        tail = _overlap_tail(current, params.overlap) if carry_overlap and not trailing_headings else None
        current = ([tail] if tail else []) + trailing_headings
        current_tokens = sum(b.tokens for b in current)

    for i, block in enumerate(blocks):
        if block.kind == "heading" and current and current_tokens >= params.min_tokens:
            if current_tokens + subsection[i] > params.size:
                emit(carry_overlap=False)
        if current and current_tokens + block.tokens > params.size:
            emit(carry_overlap=not block.continues_split)
            if current and current_tokens + block.tokens > params.size:
                current = [b for b in current if not b.is_overlap]
                current_tokens = sum(b.tokens for b in current)
        current.append(block)
        current_tokens += block.tokens + 1

    if current and any(b.kind != "heading" and not b.is_overlap for b in current):
        drafts.append(_to_draft(current))
    return drafts


def split_markdown(parts: list[Part], params: ChunkParams) -> list[Draft]:
    return merge_small(pack_blocks(parse_blocks(parts), params), params)
