"""Background ingestion jobs: a `jobs` table plus one worker thread in the API process.

Jobs run one at a time, so two ingestions never race on the manifest or the BM25 file. Progress
is written to the job row (at most about once a second), and clients poll GET /ingest/jobs/{id}.
On startup, jobs left `running` by a crash are marked failed and queued ones are picked up again.

With several API instances, replace this with a shared queue (e.g. SELECT ... FOR UPDATE SKIP
LOCKED on this table, or Redis); the endpoints stay the same.
"""

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone

from sqlalchemy import Engine, select, update

from config.categories import Category
from config.settings import Settings
from src.common.logger import get_logger
from src.db.engine import get_engine, session_scope
from src.db.models import Job
from src.ingestion.models import PreparedFile
from src.ingestion.pipeline import IngestOptions, IngestReport

log = get_logger("api.jobs")

REPORT_LIST_LIMIT = 200  # per list (failed, warnings, ...) kept in a job report; the full counts are kept too
INTERRUPTED = "Interrupted: the API stopped while this job was running. Start it again."


class IngestBackend:
    """The real ingestion operations, behind one object so tests can replace them."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def run(self, options: IngestOptions, progress) -> IngestReport:
        from src.ingestion.pipeline import run_ingestion

        return run_ingestion(options, progress, self.settings)

    def preview(self, category: Category, filename: str, data: bytes) -> PreparedFile:
        from src.ingestion.admin import preview_upload

        return preview_upload(category, filename, data)

    def delete(self, rel_path: str, remove_from_disk: bool) -> int:
        from src.ingestion.admin import delete_ingested_file

        return delete_ingested_file(rel_path, remove_from_disk, self.settings)


def report_dict(report: IngestReport) -> dict:
    data = asdict(report)
    for key in ("failed", "warnings", "unsupported", "unmapped"):
        items = data[key]
        data[f"{key}_count"] = len(items)
        data[key] = [list(i) if isinstance(i, tuple) else i for i in items[:REPORT_LIST_LIMIT]]
    data["est_cost_usd"] = round(report.est_cost_usd, 6)
    data["elapsed_s"] = round(report.elapsed_s, 1)
    return data


def options_from_params(params: dict, settings: Settings) -> IngestOptions:
    paths = params.get("paths")
    return IngestOptions(
        categories=params.get("categories"),
        paths=[settings.data_dir / p for p in paths] if paths else None,
        force=bool(params.get("force")),
        prune=bool(params.get("prune")),
        refit_sparse=bool(params.get("refit_sparse")),
        dry_run=bool(params.get("dry_run")),
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


class JobStore:
    """Job rows, written from the worker thread (sync engine)."""

    def __init__(self, engine: Engine | None = None):
        self.engine = engine or get_engine()

    def claim(self, job_id: int) -> tuple[str, dict] | None:
        """Mark a queued job running; returns (type, params), or None if it isn't queued any more."""
        with session_scope(self.engine) as s:
            job = s.get(Job, job_id, with_for_update=True)
            if job is None or job.status != "queued":
                return None
            job.status, job.started_at, job.stage = "running", _now(), "starting"
            return job.type, dict(job.params or {})

    def progress(self, job_id: int, stage: str, done: int, total: int) -> None:
        with session_scope(self.engine) as s:
            s.execute(update(Job).where(Job.id == job_id).values(stage=stage, done=done, total=total))

    def finish(self, job_id: int, report: dict) -> None:
        with session_scope(self.engine) as s:
            s.execute(update(Job).where(Job.id == job_id)
                      .values(status="succeeded", stage="done", report=report, finished_at=_now()))

    def fail(self, job_id: int, error: str) -> None:
        with session_scope(self.engine) as s:
            s.execute(update(Job).where(Job.id == job_id)
                      .values(status="failed", error=error[:2000], finished_at=_now()))

    def recover(self) -> list[int]:
        """After a restart: fail jobs that were running; return queued ones, oldest first."""
        with session_scope(self.engine) as s:
            s.execute(update(Job).where(Job.status == "running")
                      .values(status="failed", error=INTERRUPTED, finished_at=_now()))
            return list(s.scalars(select(Job.id).where(Job.status == "queued").order_by(Job.id)))


class JobWorker:
    def __init__(self, store: JobStore, backend: IngestBackend, settings: Settings, progress_interval: float = 1.0,
                 eval_backend: Callable[[int, dict, Callable], dict] | None = None):
        self.store, self.backend, self.settings = store, backend, settings
        # Evaluation jobs (type "eval"): (job_id, params, progress) -> report. Built lazily: see _eval_backend.
        self.eval_backend = eval_backend
        self.progress_interval = progress_interval
        self._queue: queue.Queue[int | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            for job_id in self.store.recover():
                self._queue.put(job_id)
            self._thread = threading.Thread(target=self._loop, name="ingest-worker", daemon=True)
            self._thread.start()

    def submit(self, job_id: int) -> None:
        self.start()
        self._queue.put(job_id)

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until every submitted job has finished (tests, shutdown)."""
        with self._queue.all_tasks_done:
            return self._queue.all_tasks_done.wait_for(lambda: self._queue.unfinished_tasks == 0, timeout)

    def stop(self) -> None:
        if self._thread and self._thread.is_alive():
            self._queue.put(None)

    def _eval_backend(self):
        if self.eval_backend is None:
            from src.api.services.evaluation import EvalJobBackend

            self.eval_backend = EvalJobBackend(self.settings)
        return self.eval_backend

    def _loop(self) -> None:
        while True:
            job_id = self._queue.get()
            try:
                if job_id is None:
                    return
                self._run(job_id)
            except Exception:  # noqa: BLE001 - the worker must survive anything
                log.exception("Job %s crashed the worker loop", job_id)
            finally:
                self._queue.task_done()

    def _run(self, job_id: int) -> None:
        claimed = self.store.claim(job_id)
        if claimed is None:
            return
        job_type, params = claimed
        log.info("Job %s (%s) started: %s", job_id, job_type, params)
        last = {"at": 0.0, "stage": ""}

        def progress(stage: str, done: int, total: int) -> None:
            now = time.monotonic()
            if stage != last["stage"] or now - last["at"] >= self.progress_interval or done >= total:
                last.update(at=now, stage=stage)
                try:
                    self.store.progress(job_id, stage, done, total)
                except Exception as exc:  # noqa: BLE001 - progress is informational
                    log.warning("Job %s: progress not saved: %s", job_id, exc)

        if job_type == "eval":
            try:
                report = self._eval_backend()(job_id, params, progress)
            except Exception as exc:  # noqa: BLE001
                log.exception("Evaluation job %s failed", job_id)
                self.store.fail(job_id, f"{type(exc).__name__}: {exc}")
            else:
                self.store.finish(job_id, report)
            return

        try:
            report = self.backend.run(options_from_params(params, self.settings), progress)
        except Exception as exc:  # noqa: BLE001
            log.exception("Job %s failed", job_id)
            self.store.fail(job_id, f"{type(exc).__name__}: {exc}")
        else:
            self.store.finish(job_id, report_dict(report))
            log.info("Job %s finished: %d files, %d vectors", job_id, report.ingested_files, report.upserted)
