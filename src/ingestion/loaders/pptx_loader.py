from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER

from src.ingestion.cleaning import normalize_text
from src.ingestion.models import LoadedFile, Part, SourceFile

_TITLE_PLACEHOLDERS = {PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE}


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _table_markdown(table) -> str:
    rows = [[_cell(cell.text) for cell in row.cells] for row in table.rows]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _is_title(shape) -> bool:
    return shape.is_placeholder and shape.placeholder_format.type in _TITLE_PLACEHOLDERS


def _shape_blocks(shape) -> list[str]:
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        return [block for child in shape.shapes for block in _shape_blocks(child)]
    if getattr(shape, "has_table", False) and shape.has_table:
        return [_table_markdown(shape.table)]
    if not shape.has_text_frame or _is_title(shape):
        return []

    paragraphs = [(p.level, " ".join(p.text.split())) for p in shape.text_frame.paragraphs]
    paragraphs = [(level, text) for level, text in paragraphs if text]
    if not paragraphs:
        return []
    if len(paragraphs) == 1:
        return [paragraphs[0][1]]
    return ["\n".join(f"{'  ' * level}- {text}" for level, text in paragraphs)]


def _slide_title(slide) -> str | None:
    for shape in slide.shapes:
        if shape.has_text_frame and _is_title(shape):
            title = " ".join(shape.text_frame.text.split())
            if title:
                return title
    return None


def load(source: SourceFile) -> LoadedFile:
    prs = Presentation(source.path)
    parts: list[Part] = []
    for number, slide in enumerate(prs.slides, start=1):
        title = _slide_title(slide)
        shapes = sorted(slide.shapes, key=lambda s: ((s.top or 0), (s.left or 0)))
        blocks = [block for shape in shapes for block in _shape_blocks(shape) if block]
        if slide.has_notes_slide:
            notes = " ".join(slide.notes_slide.notes_text_frame.text.split())
            if notes:
                blocks.append(f"Speaker notes: {notes}")
        if not title and not blocks:
            continue
        text = "\n\n".join(([f"## {title}"] if title else []) + blocks)
        parts.append(Part(text=normalize_text(text), metadata={"slide_number": number, "slide_title": title}))

    core_title = (prs.core_properties.title or "").strip()
    first_title = next((p.metadata["slide_title"] for p in parts if p.metadata.get("slide_title")), None)
    warnings = [] if parts else ["no text extracted"]
    return LoadedFile(
        source=source,
        doc_title=core_title or first_title or source.stem,
        parts=parts,
        warnings=warnings,
    )
