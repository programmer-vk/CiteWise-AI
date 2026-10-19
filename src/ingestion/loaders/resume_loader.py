"""Resume PDFs -> one Part per detected section (Summary, Skills, Experience, ...)."""

import re

import pymupdf

from src.ingestion.cleaning import normalize_text
from src.ingestion.models import LoadedFile, Part, SourceFile
from src.ingestion.ocr import is_blank, needs_ocr, ocr_available, ocr_page

SECTION_KINDS: dict[str, tuple[str, ...]] = {
    "summary": (
        "summary", "professional summary", "executive summary", "executive profile", "profile",
        "professional profile", "career overview", "career focus", "objective", "career objective",
        "summary of qualifications", "personal statement",
    ),
    "skills": (
        "skills", "highlights", "skill highlights", "core qualifications", "qualifications",
        "technical skills", "core strengths", "summary of skills", "areas of expertise",
        "professional skills", "skills and abilities", "key skills", "core competencies",
        "competencies", "computer skills",
    ),
    "experience": (
        "experience", "professional experience", "work history", "work experience",
        "employment history", "relevant experience", "teaching experience", "military experience",
        "volunteer experience", "internship experience",
    ),
    "education": (
        "education", "education and training", "academic background", "certifications", "licenses",
        "certifications and licenses", "licenses and certifications", "credentials",
    ),
    "accomplishments": (
        "accomplishments", "core accomplishments", "achievements", "awards", "honors",
        "activities and honors", "awards and honors", "publications", "projects",
    ),
    "other": (
        "additional information", "interests", "languages", "affiliations", "professional affiliations",
        "personal information", "references", "activities", "volunteer work", "memberships",
    ),
}
HEADING_TO_KIND = {heading: kind for kind, headings in SECTION_KINDS.items() for heading in headings}

# Placeholders left by the dataset's anonymisation; they carry no information.
_NOISE_LINES = {"company name", "city , state", "city, state", "city", "state", "company name city , state"}

_MAX_SKILLS = 30


def _heading_kind(line: str) -> str | None:
    return HEADING_TO_KIND.get(line.strip().rstrip(":").casefold())


def _extract_text(source: SourceFile, warnings: list[str]) -> str:
    pages = []
    with pymupdf.open(source.path) as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text()
            if needs_ocr(text):
                if is_blank(page):
                    continue
                if not ocr_available():
                    warnings.append(f"page {number}: no text layer and OCR is unavailable; page skipped")
                    continue
                text = ocr_page(page)
            pages.append(text)
    return normalize_text("\n".join(pages))


def _extract_skills(texts: list[str]) -> list[str]:
    skills: dict[str, str] = {}
    for text in texts:
        for item in re.split(r"[,;\n•●▪]", text):
            item = item.strip(" -*\t.:")
            if 2 <= len(item) <= 60 and len(item.split()) <= 6 and not _heading_kind(item):
                skills.setdefault(item.casefold(), item)
            if len(skills) >= _MAX_SKILLS:
                return list(skills.values())
    return list(skills.values())


def load(source: SourceFile) -> LoadedFile:
    warnings: list[str] = []
    text = _extract_text(source, warnings)
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and ln.casefold() not in _NOISE_LINES]

    job_category = (source.subfolder or "").replace("-", " ").title() or None
    job_title = None
    if lines and not _heading_kind(lines[0]):
        job_title = lines.pop(0).title()

    sections: list[tuple[str, str, list[str]]] = []  # (heading, kind, body lines)
    current: tuple[str, str, list[str]] = ("Profile", "summary", [])
    for line in lines:
        kind = _heading_kind(line)
        if kind:
            if current[2]:
                sections.append(current)
            current = (line.rstrip(":").title(), kind, [])
        else:
            current[2].append(line)
    if current[2]:
        sections.append(current)

    parts = [
        Part(text=f"## {heading}\n" + "\n".join(body), metadata={"section": heading, "section_kind": kind})
        for heading, kind, body in sections
    ]
    skills = _extract_skills(["\n".join(body) for _, kind, body in sections if kind == "skills"])

    label = job_title or job_category or "Candidate"
    extra = {
        "resume_id": source.stem,
        "job_category": job_category,
        "job_title": job_title,
        "skills": skills,
    }
    if not parts:
        warnings.append("no text extracted")
    return LoadedFile(
        source=source,
        doc_title=f"Resume {source.stem} - {label}",
        parts=parts,
        extra_metadata=extra,
        warnings=warnings,
    )
