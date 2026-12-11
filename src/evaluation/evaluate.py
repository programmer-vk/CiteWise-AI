"""Run an evaluation: answer each question, score it, save after every question, resume when paused."""

import asyncio
from collections.abc import Callable
from itertools import zip_longest

from config import Settings
from src.common.logger import get_logger
from src.evaluation.dataset import EvalDataset, EvalQuestion
from src.evaluation.judge import JudgeChain, JudgesExhausted, load_eval_config
from src.common.pricing import Usage, get_pricing
from src.common.usage_log import UsageLog
from src.evaluation.report import FileRunStore, DbRunStore, git_sha, now_iso, summarise
from src.evaluation.runner import AnswerRecord, EvalRunner
from src.evaluation.scoring import JudgeCache, Scorer

log = get_logger(__name__)

ProgressFn = Callable[[int, int, str], None]


def stratified(questions: list[EvalQuestion], limit: int | None) -> list[EvalQuestion]:
    """Up to `limit` questions taken round-robin across categories and behaviours (so a sample covers all)."""
    if not limit or limit >= len(questions):
        return questions
    groups: dict[str, list[EvalQuestion]] = {}
    for q in questions:
        groups.setdefault(f"{q.behaviour}:{q.category}", []).append(q)
    mixed = [q for row in zip_longest(*groups.values()) for q in row if q is not None]
    chosen = {q.id for q in mixed[:limit]}
    return [q for q in questions if q.id in chosen]  # keep the file's order


def run_config(settings: Settings, dataset: EvalDataset, judge: JudgeChain | None) -> dict:
    return {
        "git_sha": git_sha(),
        "dataset": dataset.fingerprint(),
        "chat_model": settings.chat_model,
        "chat_fast_model": settings.chat_fast_model,
        "embedding_model": settings.embedding_model,
        "retrieval_top_k": settings.retrieval_top_k,
        "hybrid_alpha": settings.hybrid_alpha,
        "cv_alpha": settings.cv_alpha,
        "rerank": settings.rerank_model if settings.rerank_enabled else None,
        "rerank_candidates": settings.rerank_candidates,
        "web_search": False,
        "judge_chain": judge.describe() if judge else "none (rule checks only)",
    }


async def run_evaluation(settings: Settings, dataset: EvalDataset, store: FileRunStore | DbRunStore, *,
                         questions: list[EvalQuestion] | None = None, run_id: str | None = None,
                         use_judge: bool = True, chain: str | None = None, max_usd: float | None = None,
                         runner: EvalRunner | None = None, judge: JudgeChain | None = None,
                         progress: ProgressFn | None = None, usage_log: UsageLog | None = None,
                         started_by: int | None = None, job_id: int | None = None) -> dict:
    """Start a new run over `questions`, or resume `run_id`. Returns the saved run.

    With a `usage_log`, each answered question (kind "eval") and this session's judge calls
    (kind "eval_judge") are recorded as usage events, so evaluations show up on the Usage & cost page.
    """
    eval_config = load_eval_config()
    pricing = get_pricing()
    by_id = {q.id: q for q in dataset.questions}

    if run_id:
        run = store.load(run_id)
        todo = [by_id[i] for i in run["question_ids"] if i in by_id]
        chain = chain or (run.get("options") or {}).get("chain")
        use_judge = (run.get("options") or {}).get("use_judge", use_judge)
    else:
        todo = questions if questions is not None else dataset.select()
        run = None

    previous_judge = Usage.from_dict(run.get("judge_usage") if run else None)
    if use_judge and judge is None:
        budget = settings.eval_max_usd if max_usd is None else max_usd
        judge = JudgeChain(settings, eval_config, pricing, chain=chain,
                           max_usd=max(0.0, budget - previous_judge.cost(pricing)))
    if not use_judge:
        judge = None
    if run is None:
        run = store.new(run_config(settings, dataset, judge), [q.id for q in todo],
                        options={"chain": chain, "use_judge": use_judge}, started_by=started_by, job_id=job_id)
    run["status"] = "running"
    store.save(run)

    cache = JudgeCache() if judge else None  # local disk: SQLite fails on the bucket mount
    scorer = Scorer(judge, eval_config.get("thresholds") or {}, cache)
    runner = runner or EvalRunner(settings)
    switches_before = len(run.get("judge_switches") or [])

    def save_progress() -> None:
        if judge:
            total = Usage.from_dict(previous_judge.to_dict())
            total.merge(judge.usage())
            run["judge_usage"] = total.to_dict()
            run["judge_switches"] = (run.get("judge_switches") or [])[:switches_before] + judge.switches
        run["summary"] = summarise(run, pricing)
        store.save(run)

    try:
        for index, question in enumerate(todo, start=1):
            done = run["results"].get(question.id)
            if done and done.get("score"):
                continue
            if progress:
                progress(index, len(todo), question.id)
            if done and done.get("answer"):  # answered before a pause: only the scoring is left
                record = AnswerRecord(**done["answer"])
            else:
                record = await asyncio.to_thread(runner.answer, question)
                if usage_log:
                    await asyncio.to_thread(usage_log.record, "eval", Usage.from_dict(record.usage),
                                            user_id=started_by)
            entry = {"question": question.question, "behaviour": question.behaviour, "category": question.category,
                     "expected_files": question.expected_files, "reference": question.reference,
                     "answer": record.to_dict(), "score": None}
            run["results"][question.id] = entry
            try:
                entry["score"] = (await scorer.score(question, record)).to_dict()
            except JudgesExhausted as exc:
                run["status"], run["paused_reason"] = "paused_quota", str(exc)
                log.warning("Evaluation %s paused: %s", run["id"], exc)
                break
            except Exception as exc:  # noqa: BLE001 - record and continue with the next question
                log.exception("Scoring %s failed", question.id)
                entry["score"] = {"scores": {}, "judges": {}, "checks": {}, "passed": False,
                                  "failed_metrics": [], "reason": None, "error": f"{type(exc).__name__}: {exc}"}
            save_progress()
        else:
            run["status"] = "completed"
            run["paused_reason"] = None
    finally:
        if run["status"] == "running":  # interrupted (Ctrl+C or a crash): resumable like a pause
            run["status"] = "interrupted"
        run["finished_at"] = now_iso()
        save_progress()
        if usage_log and judge:
            usage_log.record("eval_judge", judge.usage(), user_id=started_by)
        if cache:
            cache.close()
        if judge:
            await judge.aclose()
    return run
