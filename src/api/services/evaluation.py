"""Evaluation for the API: background evaluation jobs, cost estimates, results filtered by access, comparisons.

Runs and results live in PostgreSQL (DbRunStore). The store uses the sync engine, so routers call these
functions through run_in_threadpool.
"""

import asyncio
import threading

from config import Settings
from src.auth.access import AccessContext
from src.common.logger import get_logger
from src.common.usage_log import UsageLog
from src.evaluation.dataset import EvalDataset, load_dataset
from src.evaluation.evaluate import run_evaluation, stratified
from src.evaluation.judge import JudgeChain, load_eval_config
from src.evaluation.report import DbRunStore
from src.evaluation.scoring import RAGAS_METRICS

log = get_logger(__name__)

# Used when no earlier run gives a measured figure (USD).
DEFAULT_ANSWER_COST = 0.0045      # one question through the chat graph (gpt-4.1-mini)
DEFAULT_PAID_JUDGE_COST = 0.011   # RAGAS metrics for one answer question with gpt-4.1-mini as the judge
GATED_BEHAVIOURS = ("answer", "not_in_docs", "refuse")


class EvalJobBackend:
    """Runs evaluation jobs on the API's job worker thread. The runner (retriever, models) is built once."""

    def __init__(self, settings: Settings, store: DbRunStore | None = None, usage_log: UsageLog | None = None,
                 runner=None, dataset_loader=load_dataset):
        self.settings = settings
        self.store = store
        self.usage_log = usage_log
        self._runner = runner
        self._load_dataset = dataset_loader
        self._lock = threading.Lock()

    def runner(self):
        with self._lock:
            if self._runner is None:
                from src.evaluation.runner import EvalRunner

                self._runner = EvalRunner(self.settings)
            return self._runner

    def __call__(self, job_id: int, params: dict, progress) -> dict:
        store = self.store or DbRunStore()
        usage_log = self.usage_log or UsageLog(store.engine)
        dataset = self._load_dataset()
        questions = None
        if not params.get("resume_run_id"):
            questions = select_questions(dataset, params)
            if not questions:
                raise ValueError("No questions match the selection")

        def report_progress(index: int, total: int, question_id: str) -> None:
            progress(f"evaluating {question_id}", index - 1, total)

        run = asyncio.run(run_evaluation(
            self.settings, dataset, store, questions=questions, run_id=params.get("resume_run_id"),
            use_judge=params.get("use_judge", True), chain=params.get("judge_chain"),
            max_usd=params.get("max_usd"), runner=self.runner(), progress=report_progress, usage_log=usage_log,
            started_by=params.get("started_by"), job_id=job_id))
        overall = (run.get("summary") or {}).get("overall") or {}
        progress("done", len(run["question_ids"]), len(run["question_ids"]))
        return {"run_id": run["id"], "status": run["status"], "paused_reason": run.get("paused_reason"),
                "questions": len(run["question_ids"]), "passed": overall.get("passed", 0),
                "cost_usd": (run.get("summary") or {}).get("cost_usd")}


def select_questions(dataset: EvalDataset, params: dict):
    questions = dataset.select(categories=params.get("categories"), ids=params.get("ids"),
                               include_unreviewed=bool(params.get("include_unreviewed")))
    return stratified(questions, params.get("limit"))


def dataset_overview() -> dict:
    dataset = load_dataset()
    by_behaviour: dict[str, int] = {}
    by_category: dict[str, int] = {}
    for q in dataset.questions:
        by_behaviour[q.behaviour] = by_behaviour.get(q.behaviour, 0) + 1
        by_category[q.category or "general"] = by_category.get(q.category or "general", 0) + 1
    answers = [q for q in dataset.questions if q.behaviour == "answer"]
    return {"questions": len(dataset.questions), "fingerprint": dataset.fingerprint(),
            "by_behaviour": by_behaviour, "by_category": by_category,
            "answer_questions": len(answers), "reviewed": sum(q.reviewed for q in answers)}


def judge_overview(settings: Settings, chain: str | None = None) -> dict:
    judges = JudgeChain(settings, load_eval_config(), chain=chain)
    return {"chain": [{"name": p.name, "model": p.model, "paid": p.paid} for p in judges.providers],
            "skipped": judges.skipped, "max_usd": settings.eval_max_usd}


def estimate(settings: Settings, store: DbRunStore, params: dict) -> dict:
    """Expected cost of a run, from the latest completed run's measured costs when there is one."""
    questions = select_questions(load_dataset(), params)
    answer_questions = sum(1 for q in questions if q.behaviour == "answer")
    per_answer, per_judged = DEFAULT_ANSWER_COST, DEFAULT_PAID_JUDGE_COST
    for run in store.list(limit=20):  # newest first: the latest completed run with measured costs
        summary = run.get("summary") or {}
        cost, overall = summary.get("cost_usd") or {}, summary.get("overall") or {}
        if run["status"] != "completed" or (overall.get("questions") or 0) < 5 or not cost.get("per_answer"):
            continue
        per_answer = cost["per_answer"]
        if cost.get("judge") and overall.get("answer_questions"):
            per_judged = cost["judge"] / overall["answer_questions"]
        break
    judges = judge_overview(settings, params.get("judge_chain"))
    use_judge = params.get("use_judge", True)
    first = judges["chain"][0] if judges["chain"] else None
    judge_cost = 0.0
    if use_judge and first and first["paid"]:
        judge_cost = min(answer_questions * per_judged, params.get("max_usd") or settings.eval_max_usd)
    return {"questions": len(questions), "answer_questions": answer_questions,
            "answering_usd": round(len(questions) * per_answer, 4), "judging_usd": round(judge_cost, 4),
            "judging_note": _judging_note(use_judge, first, judges["max_usd"]),
            "judges": judges}


def _judging_note(use_judge: bool, first: dict | None, max_usd: float) -> str:
    if not use_judge:
        return "no judge: rule checks only (refusals, sources found)"
    if first is None:
        return "no judge configured: set GEMINI_API_KEY, GROQ_API_KEY or OPENAI_API_KEY"
    if first["paid"]:
        return f"paid judge ({first['model']}), capped at ${max_usd:.2f}"
    return f"free judge first ({first['model']}); paid only if its quota runs out, capped at ${max_usd:.2f}"


def visible_results(run: dict, access: AccessContext, *, category: str | None = None,
                    failed_only: bool = False) -> list[dict]:
    """Per-question results the caller may see: answers from categories they can't read are left out."""
    rows = []
    for question_id, entry in (run.get("results") or {}).items():
        cat = entry.get("category")
        if cat and not access.can_access_category(cat):
            continue
        if category and (cat or "general") != category:
            continue
        score = entry.get("score") or {}
        if failed_only and score.get("passed") is not False:
            continue
        answer = entry.get("answer") or {}
        usage = answer.get("usage") or {}
        rows.append({
            "question_id": question_id, "category": cat, "behaviour": entry.get("behaviour"),
            "question": entry.get("question"), "reference": entry.get("reference"),
            "expected_files": entry.get("expected_files") or [], "answer": answer.get("answer"),
            "contexts": answer.get("contexts") or [], "context_files": answer.get("context_files") or [],
            "cited_files": answer.get("cited_files") or [], "refused": answer.get("refused"),
            "latency_ms": answer.get("latency_ms"), "usage": usage, "passed": score.get("passed"),
            "scores": score.get("scores") or {}, "judges": score.get("judges") or {},
            "checks": score.get("checks") or {}, "source_rank": score.get("source_rank"),
            "failed_metrics": score.get("failed_metrics") or [], "reason": score.get("reason"),
            "error": score.get("error") or answer.get("error"),
        })
    return rows


def compare(a: dict, b: dict, access: AccessContext) -> dict:
    """Metric changes from run a to run b, and the questions whose pass/fail flipped."""
    ma = ((a.get("summary") or {}).get("overall") or {}).get("metrics") or {}
    mb = ((b.get("summary") or {}).get("overall") or {}).get("metrics") or {}
    metrics = {}
    for key in list(RAGAS_METRICS) + ["source_hit_rate", "mrr", "refusal_accuracy", "abstain_accuracy"]:
        va, vb = ma.get(key), mb.get(key)
        metrics[key] = {"a": va, "b": vb, "change": round(vb - va, 4) if va is not None and vb is not None else None}
    ra = {r["question_id"]: r for r in visible_results(a, access)}
    rb = {r["question_id"]: r for r in visible_results(b, access)}
    fixed = sorted(q for q in ra.keys() & rb.keys() if ra[q]["passed"] is False and rb[q]["passed"] is True)
    broken = sorted(q for q in ra.keys() & rb.keys() if ra[q]["passed"] is True and rb[q]["passed"] is False)
    judges_a = sorted((a.get("summary") or {}).get("judged_by") or {})
    judges_b = sorted((b.get("summary") or {}).get("judged_by") or {})
    config_changes = {k: {"a": (a.get("config") or {}).get(k), "b": (b.get("config") or {}).get(k)}
                      for k in sorted(set(a.get("config") or {}) | set(b.get("config") or {}))
                      if (a.get("config") or {}).get(k) != (b.get("config") or {}).get(k)}
    return {"a": a["id"], "b": b["id"], "metrics": metrics, "fixed": fixed, "broken": broken,
            "config_changes": config_changes, "same_judges": judges_a == judges_b,
            "judges": {"a": judges_a, "b": judges_b}}
