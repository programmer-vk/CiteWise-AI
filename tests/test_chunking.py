from src.common.utils import count_tokens
from src.ingestion.chunking.base import ChunkParams
from src.ingestion.chunking.contextual_header import build_context_header, section_label
from src.ingestion.chunking.resume_chunker import chunk_resume
from src.ingestion.chunking.slide_chunker import chunk_slides
from src.ingestion.chunking.structure_aware import parse_blocks, split_markdown
from src.ingestion.models import LoadedFile, Part, SourceFile

PARAMS = ChunkParams(size=120, overlap=20, min_tokens=15, slide_merge_min_tokens=20, encoding="cl100k_base")


def sentences(n: int, word: str = "alpha") -> str:
    return " ".join(f"Sentence {i} talks about {word} topics in some detail." for i in range(n))


def test_parse_blocks_tracks_headings_across_pages():
    parts = [Part("# Title\n\nIntro text.", {"page_number": 1}), Part("## Sub\n\nMore text.", {"page_number": 2})]
    blocks = parse_blocks(parts)
    assert [b.kind for b in blocks] == ["heading", "text", "heading", "text"]
    assert blocks[-1].path == ("Title", "Sub")
    assert blocks[-1].meta == {"page_number": 2}


def test_small_sections_are_packed_together():
    md = "# Doc\n\n## A\n\nShort a.\n\n## B\n\nShort b.\n\n## C\n\nShort c."
    drafts = split_markdown([Part(md)], PARAMS)
    assert len(drafts) == 1
    assert "## C" in drafts[0].text


def test_sections_break_when_they_do_not_fit():
    md = f"# Doc\n\n## A\n\n{sentences(6)}\n\n## B\n\n{sentences(6, 'beta')}"
    drafts = split_markdown([Part(md)], PARAMS)
    assert len(drafts) >= 2
    assert drafts[-1].text.startswith("## B")
    assert drafts[-1].section_path == ("Doc", "B")


def test_chunks_respect_size_and_long_text_gets_overlap_once():
    drafts = split_markdown([Part(f"## Long\n\n{sentences(40)}")], PARAMS)
    assert len(drafts) > 2
    assert all(d.tokens <= PARAMS.size * 1.25 for d in drafts)
    for draft in drafts:
        lines = [s for s in draft.text.split("Sentence ") if s]
        assert len(lines) == len(set(lines)), "a sentence is repeated inside one chunk"


def test_tables_are_never_split_mid_row():
    rows = "\n".join(f"| row {i} | value {i} | more {i} |" for i in range(60))
    table = "| A | B | C |\n|---|---|---|\n" + rows
    drafts = split_markdown([Part(f"## Data\n\n{table}")], PARAMS)
    assert len(drafts) > 1
    for draft in drafts:
        table_lines = [ln for ln in draft.text.splitlines() if ln.startswith("|")]
        assert table_lines[0] == "| A | B | C |", "header row repeated in each piece"
        assert all(ln.endswith("|") for ln in table_lines)
        assert draft.has_table


def test_page_metadata_is_kept_per_draft():
    parts = [Part(f"## P1\n\n{sentences(6)}", {"page_number": 1}),
             Part(f"## P2\n\n{sentences(6, 'beta')}", {"page_number": 2})]
    drafts = split_markdown(parts, PARAMS)
    pages = {m["page_number"] for d in drafts for m in d.part_metas}
    assert pages == {1, 2}


def test_slides_merge_tiny_neighbours_only():
    parts = [
        Part("## Title slide", {"slide_number": 1, "slide_title": "Title slide"}),
        Part(f"## Big\n\n{sentences(5)}", {"slide_number": 2, "slide_title": "Big"}),
        Part(f"## Big 2\n\n{sentences(5, 'beta')}", {"slide_number": 3, "slide_title": "Big 2"}),
    ]
    drafts = chunk_slides(parts, PARAMS)
    assert len(drafts) == 2
    assert [m["slide_number"] for m in drafts[0].part_metas] == [1, 2]
    assert all(d.chunk_type == "slide" for d in drafts)


def _resume(parts: list[Part]) -> LoadedFile:
    source = SourceFile(path="x.pdf", rel_path="resumes/HR/123.pdf", category="cv", file_hash="ab" * 32, loader="resume")
    return LoadedFile(source=source, doc_title="Resume 123 - Hr Manager", parts=parts,
                      extra_metadata={"job_category": "Hr", "job_title": "Hr Manager"})


def test_resume_profile_chunk_absorbs_summary_and_skills():
    parts = [
        Part("## Summary\nPeople leader.", {"section_kind": "summary"}),
        Part("## Skills\nRecruiting, Payroll", {"section_kind": "skills"}),
        Part(f"## Experience\n{sentences(3)}", {"section_kind": "experience"}),
    ]
    drafts = chunk_resume(_resume(parts), PARAMS)
    assert drafts[0].chunk_type == "cv_summary"
    assert "Recruiting" in drafts[0].text and "Job category: Hr" in drafts[0].text
    assert all("## Skills" not in d.text for d in drafts[1:])
    assert all(d.chunk_type == "cv_section" for d in drafts[1:])


def test_context_header_skips_repeated_title():
    assert section_label("Doc", ("Doc", "A", "B")) == "A > B"
    assert build_context_header("banking", "Doc", "A > B") == "[banking] Doc > A > B"
    assert build_context_header("banking", "Doc", "") == "[banking] Doc"
    assert count_tokens(build_context_header("cv", "Resume 1", "Experience")) < 20
