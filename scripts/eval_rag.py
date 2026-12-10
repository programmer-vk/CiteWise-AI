"""Evaluate answer quality: ask the ground-truth questions through the real chat graph and grade the answers.

    python -m scripts.eval_rag                          # every reviewed question (plus refusal checks)
    python -m scripts.eval_rag --limit 15               # a sample spread across categories (free daily check)
    python -m scripts.eval_rag --category banking cv    # only these categories
    python -m scripts.eval_rag --ids banking-bitcoin-fee
    python -m scripts.eval_rag --no-judge               # rule checks only (refusals, source hits); no judge calls
    python -m scripts.eval_rag --judge-chain openai     # one judge for the whole run (comparable across runs)
    python -m scripts.eval_rag --resume <run-id>        # continue a paused or interrupted run
    python -m scripts.eval_rag --list                   # previous runs
    python -m scripts.eval_rag --show <run-id>          # print a saved run
    python -m scripts.eval_rag --import-json            # copy runs saved as JSON (artifacts/eval_runs) into the database

Judges (config/eval.yaml) are tried in the order of EVAL_JUDGE_CHAIN, free first: set GEMINI_API_KEY and/or
GROQ_API_KEY in .env. When their quota runs out the run moves to the paid OpenAI key, capped by EVAL_MAX_USD.
Runs are saved to PostgreSQL (eval_runs, eval_results) after every question; --file-store keeps them as JSON
in artifacts/eval_runs/ instead (no database needed).
"""

import argparse
import asyncio
import sys

from config import get_settings
from src.evaluation.dataset import load_dataset
from src.evaluation.evaluate import run_evaluation, stratified
from src.evaluation.judge import load_eval_config
from src.common.usage_log import UsageLog
from src.evaluation.report import DbRunStore, FileRunStore
from src.evaluation.scoring import RAGAS_METRICS

LABELS = {"faithfulness": "Faithfulness", "answer_correctness": "Answer correctness",
          "answer_relevancy": "Answer relevancy", "context_precision": "Context precision",
          "context_recall": "Context recall", "source_hit_rate": "Source found (hit@k)", "mrr": "MRR",
          "refusal_accuracy": "Correct refusals", "abstain_accuracy": "Says 'not in docs'"}


def fmt(value, pct=True) -> str:
    if value is None:
        return "   -  "
    return f"{value * 100:5.1f}%" if pct else f"{value:.3f}"


def print_run(run: dict, thresholds: dict) -> None:
    summary = run.get("summary") or {}
    overall = summary.get("overall") or {}
    config = run.get("config") or {}
    print(f"\nRun {run['id']} · {run['status']} · git {config.get('git_sha') or '?'} · dataset {config.get('dataset')}")
    print(f"Answering: {config.get('chat_model')} · rerank {config.get('rerank') or 'off'} · top_k "
          f"{config.get('retrieval_top_k')} · alpha {config.get('hybrid_alpha')}")
    print(f"Judges: {config.get('judge_chain')}")
    if summary.get("judged_by"):
        total = sum(summary["judged_by"].values())
        print("Judged by: " + ", ".join(f"{k} {v / total:.0%}" for k, v in summary["judged_by"].items()))
    for switch in run.get("judge_switches") or []:
        print(f"  switched {switch['from']} -> {switch['to'] or 'nothing'} after {switch['after_calls']} calls: "
              f"{switch['reason']}")
    if run.get("paused_reason"):
        print(f"PAUSED: {run['paused_reason']}\n  resume with: python -m scripts.eval_rag --resume {run['id']}")

    print(f"\n{'Metric':<24}{'Score':>8}  {'Target':>7}")
    for key, value in (overall.get("metrics") or {}).items():
        target = thresholds.get(key)
        mark = "" if value is None or target is None else ("  ok" if value >= target else "  BELOW")
        print(f"{LABELS.get(key, key):<24}{fmt(value, key != 'mrr'):>8}  {fmt(target) if target else '':>7}{mark}")
    if overall.get("questions"):
        print(f"{'Questions passed':<24}{overall['passed']:>5}/{overall['questions']}")

    by_category = summary.get("by_category") or {}
    if by_category:
        cols = ["faithfulness", "answer_correctness", "context_recall"]
        print(f"\n{'Category':<12}{'Pass':>9}" + "".join(f"{LABELS[c][:12]:>14}" for c in cols))
        for category, block in by_category.items():
            print(f"{category:<12}{block['passed']:>4}/{block['questions']:<4}"
                  + "".join(f"{fmt(block['metrics'].get(c)):>14}" for c in cols))

    latency, cost = summary.get("latency_ms") or {}, summary.get("cost_usd") or {}
    if latency.get("p50") is not None:
        print(f"\nLatency p50 {latency['p50'] / 1000:.1f}s · p95 {latency['p95'] / 1000:.1f}s")
    if cost:
        print(f"Cost: answering ${cost['system']:.4f} (${cost.get('per_answer') or 0:.5f} per answer) · "
              f"judging ${cost['judge']:.4f}")

    failed = [(qid, r) for qid, r in run["results"].items() if r.get("score") and not r["score"].get("passed")]
    if failed:
        print(f"\nFailed ({len(failed)}):")
        for qid, r in failed:
            s = r["score"]
            scores = ", ".join(f"{m} {s['scores'][m]:.2f}" for m in s.get("failed_metrics", []) if m in s["scores"]
                               and s["scores"][m] is not None)
            print(f"  {qid}: {s.get('error') or s.get('reason') or ', '.join(s.get('failed_metrics', []))}"
                  + (f"  [{scores}]" if scores else ""))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="sample this many questions across categories")
    parser.add_argument("--category", nargs="+", help="only these categories")
    parser.add_argument("--ids", nargs="+", help="only these question ids")
    parser.add_argument("--include-unreviewed", action="store_true", help="also score unreviewed reference answers")
    parser.add_argument("--no-judge", action="store_true", help="rule checks only; no LLM judge")
    parser.add_argument("--judge-chain", help="override EVAL_JUDGE_CHAIN, e.g. 'openai' or 'gemini,openai'")
    parser.add_argument("--max-usd", type=float, help="override EVAL_MAX_USD (paid judge spending cap)")
    parser.add_argument("--resume", metavar="RUN_ID", help="continue a paused or interrupted run")
    parser.add_argument("--list", action="store_true", help="list saved runs")
    parser.add_argument("--show", metavar="RUN_ID", help="print a saved run")
    parser.add_argument("--file-store", action="store_true", help="keep runs as JSON files, not in the database")
    parser.add_argument("--import-json", action="store_true", help="copy JSON runs from artifacts/eval_runs into the database")
    args = parser.parse_args()

    settings = get_settings()
    files = FileRunStore(settings.artifacts_dir / "eval_runs")
    store = files if args.file_store else DbRunStore()
    usage_log = None if args.file_store else UsageLog()
    thresholds = (load_eval_config().get("thresholds") or {}) | {"refusal_accuracy": 1.0, "abstain_accuracy": 1.0}

    if args.import_json:
        imported = 0
        for path in sorted(files.directory.glob("*.json")):
            store.save(files.load(path.stem))
            imported += 1
        print(f"Imported {imported} run(s) into the database.")
        return 0
    if args.list:
        for run in store.list():
            o = (run.get("summary") or {}).get("overall") or {}
            m = o.get("metrics") or {}
            print(f"{run['id']}  {run['status']:<13} {o.get('passed', 0):>3}/{o.get('questions', 0):<3} "
                  f"faith {fmt(m.get('faithfulness'))}  correct {fmt(m.get('answer_correctness'))}  "
                  f"{(run.get('config') or {}).get('judge_chain', '')[:60]}")
        return 0
    if args.show:
        print_run(store.load(args.show), thresholds)
        return 0

    dataset = load_dataset()
    questions = None
    if not args.resume:
        questions = dataset.select(categories=args.category, include_unreviewed=args.include_unreviewed, ids=args.ids)
        questions = stratified(questions, args.limit)
        unreviewed = sum(1 for q in dataset.questions if not q.ready)
        if unreviewed and not args.include_unreviewed:
            print(f"Note: {unreviewed} answer question(s) skipped because their reference isn't reviewed yet "
                  "(--include-unreviewed to score them anyway).")
        if not questions:
            print("No questions selected.")
            return 1
        print(f"Evaluating {len(questions)} question(s)…")

    def progress(i: int, n: int, qid: str) -> None:
        print(f"  [{i}/{n}] {qid}", flush=True)

    run = asyncio.run(run_evaluation(settings, dataset, store, questions=questions, run_id=args.resume,
                                     use_judge=not args.no_judge, chain=args.judge_chain, max_usd=args.max_usd,
                                     progress=progress, usage_log=usage_log))
    print_run(run, thresholds)
    if run["status"] == "paused_quota":
        return 2
    return 0 if (run.get("summary") or {}).get("overall", {}).get("passed") == len(run["question_ids"]) else 1


if __name__ == "__main__":
    sys.exit(main())
