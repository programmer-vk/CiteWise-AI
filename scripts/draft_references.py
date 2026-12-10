"""Draft ground-truth reference answers for eval/rag_questions.yaml from the source files.

    python -m scripts.draft_references                 # every answer question that has no reference yet
    python -m scripts.draft_references --ids bank-x    # only these (redrafts them)
    python -m scripts.draft_references --force         # redraft all unreviewed questions
    python -m scripts.draft_references --check         # no LLM: re-verify every evidence passage (after editing)

For each question the expected file(s) are loaded with the ingestion loaders (no Pinecone, no retrieval)
and an LLM writes a short answer plus the verbatim sentences backing it (`evidence`). Each evidence
passage is checked against the source text; a passage that isn't found word for word gets a note.

Drafts are NOT ground truth until a person has checked them: compare `reference` with `evidence` and
the file, fix it, then set `reviewed: true`. Reviewed questions are never redrafted.
Costs one LLM call per question (a few cents for the whole set with gpt-4.1).
"""

import argparse
import re
import sys
from pathlib import Path

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from config.categories import get_categories
from config.settings import get_settings
from src.evaluation.dataset import DATASET_FILE, EvalQuestion, load_dataset, save_dataset
from src.ingestion.discovery import discover
from src.ingestion.loaders.registry import load_file

MAX_SOURCE_CHARS = 60_000  # per question; the eval files are short, this only guards against surprises

PROMPT = """You write the ground-truth answer for an evaluation of a document question-answering system.

Answer the QUESTION using ONLY the SOURCE documents below.
- reference: 1-3 plain sentences with the facts a correct answer must contain (numbers, names, steps,
  conditions). No preamble, no "according to the document". If the question asks to find a person,
  identify the candidate by role and the source file name and state the facts that match the question.
- evidence: the sentence(s) from the SOURCE that support the reference, copied word for word.
  Separate several passages with " ... ".
- answerable: false if the SOURCE does not answer the question; then leave reference empty.

QUESTION: {question}

SOURCE:
{source}"""


class Draft(BaseModel):
    reference: str = Field(description="The ground-truth answer, 1-3 sentences")
    evidence: str = Field(description="Verbatim supporting sentence(s) from the source, joined by ' ... '")
    answerable: bool


def _normalise(text: str) -> str:
    # Words only: bullets, markdown, dashes, quote styles and line breaks differ between loaders and the model.
    return " ".join(re.findall(r"\w+", text.lower()))


def missing_evidence(evidence: str, source_text: str) -> list[str]:
    """Evidence passages that don't appear (whitespace- and markdown-insensitively) in the source."""
    haystack = _normalise(source_text)
    passages = [p for p in re.split(r"\s*(?:\.\.\.|…)\s*", evidence) if len(p.strip()) > 12]
    return [p for p in passages if _normalise(p) not in haystack]


def find_sources(question: EvalQuestion, data_dir: Path) -> dict[str, str]:
    """File name -> extracted text, for the question's expected files (searched in its category folders)."""
    registry = get_categories()
    category = registry.get(question.category)
    roots = [data_dir / folder for folder in category.folders]
    paths = [p for root in roots for name in question.expected_files for p in root.rglob(name)]
    found = discover(data_dir, registry, categories=[question.category], paths=paths).files
    texts = {}
    for source in found:
        loaded = load_file(source)
        texts[source.file_name] = "\n\n".join(part.text for part in loaded.parts)
    missing = set(question.expected_files) - set(texts)
    if missing:
        raise FileNotFoundError(f"{question.id}: not found under {', '.join(map(str, roots))}: {', '.join(missing)}")
    return texts


EVIDENCE_NOTE = "evidence passage(s) not found verbatim in the source: check carefully"


def check(dataset, path: Path, data_dir: Path) -> int:
    """Re-verify the evidence of every answer question; refresh the evidence notes. Exit 1 if any is off."""
    problems = 0
    for question in dataset.questions:
        if question.behaviour != "answer" or not question.evidence:
            continue
        source = "\n\n".join(find_sources(question, data_dir).values())
        bad = missing_evidence(question.evidence, source)
        kept = [n for n in (question.notes or "").split("; ") if n and EVIDENCE_NOTE not in n]
        if bad:
            problems += 1
            kept.append(f"{len(bad)} {EVIDENCE_NOTE}")
            print(f"{question.id}: {len(bad)} passage(s) not in the source, e.g. {bad[0][:100]!r}")
        question.notes = "; ".join(kept) or None
    save_dataset(dataset, path)
    reviewed = sum(q.reviewed for q in dataset.questions if q.behaviour == "answer")
    total = sum(q.behaviour == "answer" for q in dataset.questions)
    print(f"{problems} question(s) with unverified evidence · {reviewed}/{total} answer questions reviewed")
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", nargs="+", help="only these question ids")
    parser.add_argument("--force", action="store_true", help="redraft unreviewed questions that already have one")
    parser.add_argument("--model", default="gpt-4.1", help="drafting model (default: gpt-4.1)")
    parser.add_argument("--check", action="store_true", help="no LLM: re-verify evidence and update the notes")
    parser.add_argument("--file", type=Path, default=DATASET_FILE)
    args = parser.parse_args()

    settings = get_settings()
    dataset = load_dataset(args.file)
    if args.check:
        return check(dataset, args.file, settings.data_dir)
    todo = [q for q in dataset.questions
            if q.behaviour == "answer" and not q.reviewed
            and (args.ids is None or q.id in args.ids)
            and (args.force or args.ids or not q.reference)]
    if not todo:
        print("Nothing to draft.")
        return 0

    llm = ChatOpenAI(model=args.model, api_key=settings.openai_api_key, temperature=0, max_retries=3, timeout=120)
    drafter = llm.with_structured_output(Draft)
    print(f"Drafting {len(todo)} reference answer(s) with {args.model}\n")
    failures = 0
    for i, question in enumerate(todo, start=1):
        try:
            texts = find_sources(question, settings.data_dir)
            source = "\n\n".join(f"=== {name} ===\n{text}" for name, text in texts.items())[:MAX_SOURCE_CHARS]
            draft: Draft = drafter.invoke(PROMPT.format(question=question.question, source=source))
        except Exception as exc:  # noqa: BLE001 - report and carry on with the next question
            failures += 1
            print(f"[{i}/{len(todo)}] {question.id}: FAILED {type(exc).__name__}: {exc}")
            continue

        notes = []
        if not draft.answerable:
            notes.append("drafting model says the source does not answer this question: check the question")
        bad = missing_evidence(draft.evidence, source)
        if bad:
            notes.append(f"{len(bad)} {EVIDENCE_NOTE}")
        question.reference = draft.reference.strip() or None
        question.evidence = draft.evidence.strip() or None
        question.notes = "; ".join(notes) or None
        save_dataset(dataset, args.file)  # after every question, so an interrupted run keeps its work
        flag = "  ⚠ " + question.notes if question.notes else ""
        print(f"[{i}/{len(todo)}] {question.id}{flag}")

    print(f"\nDone: {len(todo) - failures} drafted, {failures} failed. Now review {args.file.name}: "
          "check each reference against its evidence and source file, then set `reviewed: true`.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
