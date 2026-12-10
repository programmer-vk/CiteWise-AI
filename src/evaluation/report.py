"""Evaluation runs on disk (artifacts/eval_runs/<id>.json) and their summary numbers.

One JSON file per run, rewritten after every question, so an interrupted or paused run resumes where it
stopped. (Phase 3 of PLAN_EVAL.md moves runs into PostgreSQL for the API and the Quality page.)
"""

import json
import os
import statistics
import subprocess
import time
import uuid
from pathlib import Path

from config import PROJECT_ROOT
from src.evaluation.pricing import Pricing, Usage, get_pricing
from src.evaluation.scoring import RAGAS_METRICS


def git_sha() -> str | None:
    if os.environ.get("GIT_SHA"):
        return os.environ["GIT_SHA"][:12]
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class RunStore:
    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def path(self, run_id: str) -> Path:
        return self.directory / f"{run_id}.json"

    def new(self, config: dict, question_ids: list[str]) -> dict:
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        run = {"id": run_id, "status": "running", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "finished_at": None, "config": config, "question_ids": question_ids, "results": {},
               "judge_switches": [], "judge_usage": {}, "summary": None}
        self.save(run)
        return run

    def load(self, run_id: str) -> dict:
        return json.loads(self.path(run_id).read_text(encoding="utf-8"))

    def save(self, run: dict) -> None:
        tmp = self.path(run["id"]).with_suffix(".tmp")
        tmp.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path(run["id"]))

    def list(self) -> list[dict]:
        runs = []
        for path in sorted(self.directory.glob("*.json"), reverse=True):
            try:
                runs.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return runs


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
    block = {"questions": len(results), "passed": sum(1 for r in results if r["score"].get("passed")),
             "pass_rate": None, "metrics": {}}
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
