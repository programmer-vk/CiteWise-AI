"""Answer-quality evaluation (RAGAS) and usage costs: the data behind the Quality page.

Viewing needs `view_evaluation` (the demo role has it); starting or resuming a run needs `run_evaluation`,
because a run spends API credit. Runs execute as background jobs (type "eval") on the job worker, one at a
time with ingestion; poll GET /ingest/jobs/{id} or GET /eval/runs for progress. Per-question results from
categories the caller can't read are left out.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func, select

from src.api.deps import DB, AppSettings, ClientIP, Worker, require
from src.api.errors import ERROR_RESPONSES, Conflict, NotFound
from src.api.schemas.evaluation import (CompareOut, DatasetOut, EstimateOut, EvalResultOut, EvalRunIn, EvalRunOut,
                                        OverviewOut)
from src.api.schemas.ingest import JobOut
from src.api.services import evaluation as service
from src.api.services.ingest import create_job
from src.auth.access import AccessContext
from src.auth.permissions import Permission
from src.common.usage_log import UsageLog
from src.db.models import Job
from src.evaluation.judge import load_eval_config
from src.evaluation.report import DbRunStore

router = APIRouter(tags=["evaluation"], responses=ERROR_RESPONSES)

Viewer = Annotated[AccessContext, require(Permission.VIEW_EVALUATION)]
Runner = Annotated[AccessContext, require(Permission.RUN_EVALUATION)]


def get_run_store() -> DbRunStore:
    return DbRunStore()


def get_usage_log() -> UsageLog:
    return UsageLog()


Store = Annotated[DbRunStore, Depends(get_run_store)]
UsageLogDep = Annotated[UsageLog, Depends(get_usage_log)]


def _run_out(run: dict) -> EvalRunOut:
    return EvalRunOut(id=run["id"], status=run["status"], started_at=run.get("started_at"),
                      finished_at=run.get("finished_at"), started_by=run.get("started_by"), job_id=run.get("job_id"),
                      config=run.get("config") or {}, options=run.get("options") or {},
                      question_count=len(run.get("question_ids") or []), summary=run.get("summary"),
                      judge_switches=run.get("judge_switches") or [], paused_reason=run.get("paused_reason"))


async def _load(store: DbRunStore, run_id: str) -> dict:
    try:
        return await run_in_threadpool(store.load, run_id)
    except KeyError:
        raise NotFound(f"No evaluation run {run_id!r}", code="eval_run_not_found") from None


async def _no_eval_in_progress(db: DB) -> None:
    busy = await db.scalar(select(func.count()).select_from(Job)
                           .where(Job.type == "eval", Job.status.in_(("queued", "running"))))
    if busy:
        raise Conflict("An evaluation is already queued or running", code="eval_in_progress")


@router.get("/eval/overview", response_model=OverviewOut,
            summary="The question set, the judges available and the pass thresholds")
async def overview(viewer: Viewer, settings: AppSettings) -> OverviewOut:
    dataset = await run_in_threadpool(service.dataset_overview)
    judges = await run_in_threadpool(service.judge_overview, settings)
    thresholds = (load_eval_config().get("thresholds") or {}) | {"refusal_accuracy": 1.0, "abstain_accuracy": 1.0}
    return OverviewOut(dataset=DatasetOut(**dataset), judges=judges, thresholds=thresholds)


@router.get("/eval/runs", response_model=list[EvalRunOut], summary="Evaluation runs, newest first")
async def list_runs(viewer: Viewer, store: Store, limit: Annotated[int, Query(ge=1, le=200)] = 50) -> list[EvalRunOut]:
    return [_run_out(r) for r in await run_in_threadpool(store.list, limit)]


@router.get("/eval/runs/{run_id}", response_model=EvalRunOut, summary="One run: configuration and summary")
async def get_run(run_id: str, viewer: Viewer, store: Store) -> EvalRunOut:
    return _run_out(await _load(store, run_id))


@router.get("/eval/runs/{run_id}/results", response_model=list[EvalResultOut],
            summary="Per-question answers, passages and scores (only categories you can read)")
async def run_results(run_id: str, viewer: Viewer, store: Store,
                      category: Annotated[str | None, Query(max_length=64)] = None,
                      failed_only: bool = False) -> list[EvalResultOut]:
    run = await _load(store, run_id)
    return [EvalResultOut(**r) for r in service.visible_results(run, viewer, category=category,
                                                                failed_only=failed_only)]


@router.get("/eval/compare", response_model=CompareOut, summary="Metric changes and flipped questions, run a → b")
async def compare(viewer: Viewer, store: Store, a: Annotated[str, Query(max_length=40)],
                  b: Annotated[str, Query(max_length=40)]) -> CompareOut:
    return CompareOut(**service.compare(await _load(store, a), await _load(store, b), viewer))


@router.get("/eval/estimate", response_model=EstimateOut, summary="What a run would cost, before starting it")
async def estimate(runner: Runner, settings: AppSettings, store: Store,
                   limit: Annotated[int | None, Query(ge=1, le=500)] = None,
                   categories: Annotated[list[str] | None, Query()] = None,
                   include_unreviewed: bool = False, use_judge: bool = True,
                   judge_chain: Annotated[str | None, Query(pattern=r"^[a-z]+(,[a-z]+)*$")] = None) -> EstimateOut:
    params = {"limit": limit, "categories": categories, "include_unreviewed": include_unreviewed,
              "use_judge": use_judge, "judge_chain": judge_chain}
    return EstimateOut(**await run_in_threadpool(service.estimate, settings, store, params))


@router.post("/eval/runs", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED,
             summary="Start an evaluation run as a background job")
async def start_run(data: EvalRunIn, runner: Runner, db: DB, worker: Worker, ip: ClientIP) -> JobOut:
    await _no_eval_in_progress(db)
    selected = await run_in_threadpool(service.select_questions, await run_in_threadpool(service.load_dataset),
                                       data.model_dump())
    if not selected:
        raise Conflict("No questions match the selection (unreviewed ones need include_unreviewed)",
                       code="no_questions")
    params = data.model_dump(exclude_none=True) | {"started_by": runner.user_id}
    job = await create_job(db, "eval", params, runner, ip, "eval.run",
                           ",".join(data.categories or ["all"]) + (f" (limit {data.limit})" if data.limit else ""))
    worker.submit(job.id)
    return JobOut.model_validate(job)


@router.post("/eval/runs/{run_id}/resume", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED,
             summary="Continue a paused or interrupted run (e.g. after a judge's daily quota resets)")
async def resume_run(run_id: str, runner: Runner, db: DB, worker: Worker, ip: ClientIP, store: Store) -> JobOut:
    run = await _load(store, run_id)
    if run["status"] == "completed":
        raise Conflict("This run is already complete", code="eval_run_complete")
    await _no_eval_in_progress(db)
    job = await create_job(db, "eval", {"resume_run_id": run_id, "started_by": runner.user_id}, runner, ip,
                           "eval.resume", run_id)
    worker.submit(job.id)
    return JobOut.model_validate(job)


@router.get("/usage/summary", summary="Spending: totals, per day and kind, per model (per user for user admins)")
async def usage_summary(viewer: Viewer, usage: UsageLogDep, days: Annotated[int, Query(ge=1, le=365)] = 30) -> dict:
    include_users = viewer.can(Permission.MANAGE_USERS)
    return await run_in_threadpool(usage.summary, days, include_users)
