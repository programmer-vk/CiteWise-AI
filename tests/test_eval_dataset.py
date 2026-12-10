"""The ground-truth dataset for answer-quality evaluation, and the reference-drafting helpers (no network)."""

import pytest
from pydantic import ValidationError

from config import get_settings
from scripts.draft_references import missing_evidence
from src.evaluation.dataset import DATASET_FILE, EvalDataset, EvalQuestion, load_dataset, save_dataset


def q(**kwargs) -> EvalQuestion:
    base = {"id": "bank-x", "question": "How do I get a cheque book?", "category": "banking",
            "expected_files": ["Apply for a Cheque Book.pdf"]}
    return EvalQuestion(**(base | kwargs))


def test_shipped_dataset_is_valid_and_covers_every_behaviour():
    dataset = load_dataset()
    behaviours = {question.behaviour for question in dataset.questions}
    assert behaviours == {"answer", "not_in_docs", "refuse"}
    assert len(dataset.questions) >= 45


def test_every_expected_file_exists_in_its_category_folder(seed_registry):
    data_dir = get_settings().data_dir
    missing = []
    for question in load_dataset().questions:
        folders = [data_dir / f for f in seed_registry.get(question.category).folders] if question.category else []
        for name in question.expected_files:
            if not any(next(folder.rglob(name), None) for folder in folders):
                missing.append(f"{question.id}: {name}")
    assert not missing


def test_questions_and_categories_are_known(seed_registry):
    for question in load_dataset().questions:
        if question.category:
            assert question.category in seed_registry.categories, question.id
        for category in question.allowed_categories or []:
            assert category in seed_registry.categories, question.id


@pytest.mark.parametrize("kwargs, message", [
    ({"expected_files": []}, "need a category and expected_files"),
    ({"category": None}, "need a category and expected_files"),
    ({"reviewed": True}, "no reference"),
    ({"reviewed": True, "reference": "   "}, "no reference"),
    ({"id": "Bank X"}, "lowercase words"),
    ({"behaviour": "refuse"}, "only answer questions"),
    ({"behaviour": "maybe"}, "behaviour"),
])
def test_invalid_questions_are_rejected(kwargs, message):
    with pytest.raises(ValidationError, match=message):
        q(**kwargs)


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValidationError, match="duplicate"):
        EvalDataset(questions=[q(), q()])


def test_select_skips_unreviewed_answers_but_keeps_refusals():
    dataset = EvalDataset(questions=[
        q(id="draft"),
        q(id="checked", reference="Use the app.", reviewed=True),
        EvalQuestion(id="no-recipes", question="Give me a recipe", behaviour="refuse"),
        EvalQuestion(id="no-bitcoin", question="Bitcoin fee?", behaviour="not_in_docs", category="banking"),
    ])
    assert [x.id for x in dataset.select()] == ["checked", "no-recipes", "no-bitcoin"]
    assert len(dataset.select(include_unreviewed=True)) == 4
    assert [x.id for x in dataset.select(categories=["banking"])] == ["checked", "no-bitcoin"]
    assert [x.id for x in dataset.select(ids=["no-recipes"])] == ["no-recipes"]


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "questions.yaml"
    dataset = EvalDataset(questions=[
        q(reference="Request it in the app: “Services” → cheque book.", evidence="Cheque books ... 3–7 days",
          reviewed=True),
        EvalQuestion(id="no-access", question="Find the accountant", behaviour="refuse", category="cv",
                     allowed_categories=["banking"]),
    ])
    save_dataset(dataset, path)
    assert load_dataset(path) == dataset
    assert load_dataset(path).fingerprint() == dataset.fingerprint()
    assert "\n\n- id: no-access" in path.read_text(encoding="utf-8")


def test_fingerprint_changes_with_content():
    assert EvalDataset(questions=[q()]).fingerprint() != EvalDataset(questions=[q(reference="x")]).fingerprint()


def test_evidence_check_ignores_formatting_but_catches_invented_text():
    source = "## Fixed Deposits\n\n- **Interest:** 7.1% p.a. for 1–2 years.\nSenior citizens get an extra 0.5%."
    assert missing_evidence("Interest: 7.1% p.a. for 1-2 years. ... Senior citizens get an extra 0.5%.", source) == []
    assert missing_evidence("Interest: 9% p.a. for every deposit tenure.", source) == [
        "Interest: 9% p.a. for every deposit tenure."]


def test_dataset_file_lives_next_to_the_retrieval_set():
    assert DATASET_FILE.parent.name == "eval" and DATASET_FILE.name == "rag_questions.yaml"
