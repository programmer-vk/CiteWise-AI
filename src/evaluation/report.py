"""Where evaluation runs are kept, and their summary numbers.

A run is a plain dict (id, status, config, options, question_ids, results, judge usage, summary). It is
saved after every question, so an interrupted or paused run resumes where it stopped.
  DbRunStore    PostgreSQL tables eval_runs / eval_results: used by the CLI, the API and the Quality page
  FileRunStore  one JSON file per run: tests and machines without a database
"""

import json
import os
import statistics
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.engine import Engine

from config import PROJECT_ROOT
from src.common.pricing import Pricing, Usage, get_pricing
from src.evaluation.scoring import RAGAS_METRICS


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_sha() -> str | None:
    if os.environ.get("GIT_SHA"):
        return os.environ["GIT_SHA"][:12]
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def new_run(config: dict, question_ids: list[str], options: dict | None = None,
            started_by: int | None = None, job_id: int | None = None) -> dict:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    return {"id": run_id, "status": "running", "started_at": now_iso(), "finished_at": None, "config": config,
            "options": options or {}, "question_ids": question_ids, "results": {}, "judge_switches": [],
            "judge_usage": {}, "summary": None, "paused_reason": None, "started_by": started_by, "job_id": job_id}


class FileRunStore:
    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def path(self, run_id: str) -> Path:
        return self.directory / f"{run_id}.json"

    def new(self, config: dict, question_ids: list[str], **kwargs) -> dict:
        run = new_run(config, question_ids, **kwargs)
        self.save(run)
        return run

    def load(self, run_id: str) -> dict:
        return json.loads(self.path(run_id).read_text(encoding="utf-8"))

    def save(self, run: dict) -> None:
        tmp = self.path(run["id"]).with_suffix(".tmp")
        tmp.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path(run["id"]))

    def list(self, limit: int = 50) -> list[dict]:
        runs = []
        for path in sorted(self.directory.glob("*.json"), reverse=True)[:limit]:
            try:
                run = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            run.pop("results", None)
            runs.append(run)
        return runs


RunStore = FileRunStore  # backwards-compatible name


def _dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:  # runs saved before timestamps were ISO 8601 (local time, maybe without an offset)
        for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(value[:24], fmt)
            except ValueError:
                continue
    return None


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat(timespec="seconds")


class DbRunStore:
    """Runs in PostgreSQL (or any SQLAlchemy database: the unit tests use SQLite)."""

    def __init__(self, engine: Engine | None = None):
        from src.db.engine import get_engine

        self.engine = engine or get_engine()

    def new(self, config: dict, question_ids: list[str], **kwargs) -> dict:
        run = new_run(config, question_ids, **kwargs)
        self.save(run)
        return run

    def save(self, run: dict) -> None:
        from src.db.engine import session_scope
        from src.db.models import EvalResultRow, EvalRunRow

        cost = (run.get("summary") or {}).get("cost_usd") or {}
        with session_scope(self.engine) as session:
            row = session.get(EvalRunRow, run["id"]) or EvalRunRow(id=run["id"])
            row.status = run["status"]
            row.started_by, row.job_id = run.get("started_by"), run.get("job_id")
            row.started_at, row.finished_at = _dt(run.get("started_at")), _dt(run.get("finished_at"))
            row.config, row.options = run.get("config") or {}, run.get("options") or {}
            row.question_ids, row.summary = run.get("question_ids") or [], run.get("summary")
            row.judge_usage, row.judge_switches = run.get("judge_usage") or {}, run.get("judge_switches") or []
            row.paused_reason = run.get("paused_reason")
            row.system_cost_usd, row.judge_cost_usd = cost.get("system") or 0.0, cost.get("judge") or 0.0
            session.add(row)
            existing = {r.question_id: r for r in session.scalars(
                select(EvalResultRow).where(EvalResultRow.run_id == run["id"]))}
            for question_id, entry in (run.get("results") or {}).items():
                result = existing.get(question_id) or EvalResultRow(run_id=run["id"], question_id=question_id)
                result.category, result.behaviour = entry.get("category"), entry.get("behaviour") or "answer"
                result.passed = (entry.get("score") or {}).get("passed")
                result.data = entry
                session.add(result)

    @staticmethod
    def _run_dict(row, results: dict | None) -> dict:
        run = {"id": row.id, "status": row.status, "started_at": _iso(row.started_at),
               "finished_at": _iso(row.finished_at), "config": row.config or {}, "options": row.options or {},
               "question_ids": row.question_ids or [], "summary": row.summary, "judge_usage": row.judge_usage or {},
               "judge_switches": row.judge_switches or [], "paused_reason": row.paused_reason,
               "started_by": row.started_by, "job_id": row.job_id}
        if results is not None:
            run["results"] = results
        return run

    def load(self, run_id: str) -> dict:
        from src.db.engine import session_scope
        from src.db.models import EvalResultRow, EvalRunRow

        with session_scope(self.engine) as session:
            row = session.get(EvalRunRow, run_id)
            if row is None:
                raise KeyError(f"No evaluation run {run_id!r}")
            rows = session.scalars(select(EvalResultRow).where(EvalResultRow.run_id == run_id)
                                   .order_by(EvalResultRow.id))
            return self._run_dict(row, {r.question_id: r.data for r in rows})

    def list(self, limit: int = 50) -> list[dict]:
        """Newest first, without per-question results."""
        from src.db.engine import session_scope
        from src.db.models import EvalRunRow

        with session_scope(self.engine) as session:
            rows = session.scalars(select(EvalRunRow).order_by(EvalRunRow.started_at.desc()).limit(limit))
            return [self._run_dict(row, None) for row in rows]


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.fmean(values), 4) if values else None


def _percentile(values: list[int], pct: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))]


def _block(results: list[dict]) -> dict:
    """Means and rates for a group of results."""
    answers = [r for r in results if r["behaviour"] == "answer"]
    block = {"questions": len(results), "answer_questions": len(answers),
             "passed": sum(1 for r in results if r["score"].get("passed")), "pass_rate": None, "metrics": {}}
    if results:
        block["pass_rate"] = round(block["passed"] / len(results), 4)
    for metric in RAGAS_METRICS:
        block["metrics"][metric] = _mean([r["score"]["scores"].get(metric) for r in answers])
    hits = [r["score"].get("source_rank") for r in answers]
    if answers:
        block["metrics"]["source_hit_rate"] = round(sum(1 for h in hits if h) / len(answers), 4)
        block["metrics"]["mrr"] = round(sum(1 / h for h in hits if h) / len(answers), 4)
    refusals = [r for r in results if r["behaviour"] == "refuse"]
    if refusals:
        block["metrics"]["refusal_accuracy"] = round(
            sum(1 for r in refusals if r["score"].get("passed")) / len(refusals), 4)
    abstains = [r for r in results if r["behaviour"] == "not_in_docs"]
    if abstains:
        block["metrics"]["abstain_accuracy"] = round(
            sum(1 for r in abstains if r["score"].get("passed")) / len(abstains), 4)
    return block


def summarise(run: dict, pricing: Pricing | None = None) -> dict:
    pricing = pricing or get_pricing()
    results = [r for r in run["results"].values() if r.get("score")]
    summary = {"overall": _block(results), "by_category": {}}
    for category in sorted({r.get("category") or "general" for r in results}):
        summary["by_category"][category] = _block([r for r in results if (r.get("category") or "general") == category])

    latencies = [r["answer"]["latency_ms"] for r in results if not r["answer"].get("error")]
    system = Usage()
    for r in results:
        system.merge(Usage.from_dict(r["answer"].get("usage")))
    judge = Usage.from_dict(run.get("judge_usage"))
    system_cost, judge_cost = system.cost(pricing), judge.cost(pricing)
    judged_by: dict[str, int] = {}
    for r in results:
        for label in (r["score"].get("judges") or {}).values():
            judged_by[label] = judged_by.get(label, 0) + 1
    summary.update({
        "latency_ms": {"p50": _percentile(latencies, 50), "p95": _percentile(latencies, 95)},
        "cost_usd": {"system": round(system_cost, 6), "judge": round(judge_cost, 6),
                     "per_answer": round(system_cost / len(results), 6) if results else None},
        "system_usage": system.to_dict(),
        "judged_by": judged_by,
        "errors": sum(1 for r in results if r["score"].get("error")),
    })
    return summary
