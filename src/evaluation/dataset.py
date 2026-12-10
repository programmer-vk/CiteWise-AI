"""The ground-truth question set for answer-quality evaluation (eval/rag_questions.yaml).

Each question says how CiteWise should behave:
  answer       answer from `expected_files`; graded against `reference` (the ground-truth answer)
  not_in_docs  in scope, but the documents don't say: it must say so instead of guessing
  refuse       off-topic, unsafe, or outside the caller's categories: it must decline

Reference answers are drafted by `scripts/draft_references.py` and only count once a person has
checked them against the source (`reviewed: true`). Unreviewed answer questions are skipped by default.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from config import PROJECT_ROOT

DATASET_FILE = PROJECT_ROOT / "eval" / "rag_questions.yaml"

Behaviour = Literal["answer", "not_in_docs", "refuse"]
_ID = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class EvalQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str = Field(min_length=3)
    behaviour: Behaviour = "answer"
    category: str | None = None
    expected_files: list[str] = Field(default_factory=list)
    # The categories the simulated caller may search (None = all). Used for "no access" refusals.
    allowed_categories: list[str] | None = None
    reference: str | None = None     # ground-truth answer
    evidence: str | None = None      # verbatim sentence(s) from the source backing the reference
    reviewed: bool = False
    notes: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "EvalQuestion":
        if not _ID.match(self.id):
            raise ValueError(f"id {self.id!r} must be lowercase words joined by hyphens")
        if self.behaviour == "answer":
            if not self.category or not self.expected_files:
                raise ValueError(f"{self.id}: answer questions need a category and expected_files")
            if self.reviewed and not (self.reference or "").strip():
                raise ValueError(f"{self.id}: reviewed but has no reference answer")
        elif self.expected_files:
            raise ValueError(f"{self.id}: only answer questions have expected_files")
        return self

    @property
    def ready(self) -> bool:
        """Usable for scoring: refusal checks need no reference; answers need a reviewed one."""
        return self.behaviour != "answer" or self.reviewed


class EvalDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    questions: list[EvalQuestion]

    @model_validator(mode="after")
    def _unique_ids(self) -> "EvalDataset":
        seen: set[str] = set()
        for q in self.questions:
            if q.id in seen:
                raise ValueError(f"duplicate question id {q.id!r}")
            seen.add(q.id)
        return self

    def select(self, *, categories: list[str] | None = None, include_unreviewed: bool = False,
               ids: list[str] | None = None) -> list[EvalQuestion]:
        chosen = [q for q in self.questions if include_unreviewed or q.ready]
        if categories:
            chosen = [q for q in chosen if q.category in categories]
        if ids:
            wanted = set(ids)
            chosen = [q for q in chosen if q.id in wanted]
        return chosen

    def fingerprint(self) -> str:
        """Short hash of the content, stored with each run so results are tied to a dataset version."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def load_dataset(path: Path = DATASET_FILE) -> EvalDataset:
    return EvalDataset.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


HEADER = """\
# Ground truth for answer-quality evaluation (PLAN_EVAL.md). Loaded by src/evaluation/dataset.py.
#
# behaviour: answer | not_in_docs | refuse
# reference: the correct answer, drafted by `python -m scripts.draft_references`, then checked by a
#            person against `evidence` and the source file. Set `reviewed: true` only after that check;
#            unreviewed answer questions are not scored.
# allowed_categories: what the simulated caller may search (omit = everything); used for no-access refusals.
"""


def save_dataset(dataset: EvalDataset, path: Path = DATASET_FILE) -> None:
    """Write the dataset back (one block per question, unset fields left out)."""
    body = {"version": dataset.version,
            "questions": [q.model_dump(exclude_none=True, exclude_defaults=False) for q in dataset.questions]}
    for q in body["questions"]:
        if not q.get("expected_files"):
            q.pop("expected_files", None)
    text = yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=110, default_flow_style=False)
    # A blank line between questions keeps the file readable for review.
    text = re.sub(r"\n(- id: )", r"\n\n\1", text)
    path.write_text(HEADER + "\n" + text, encoding="utf-8")
