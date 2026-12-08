"""Upload, preview, ingestion jobs and file management, limited to the caller's categories.

Ingestion runs as background jobs (one at a time); poll GET /ingest/jobs/{id} for progress.
"""

from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func, select

from src.api.deps import DB, ActiveAccess, AppSettings, Backend, ClientIP, Worker, require
from src.api.errors import ERROR_RESPONSES, AppError, Forbidden, NotFound
from src.api.schemas.admin import Page
from src.api.schemas.ingest import DeletedOut, FileOut, FileRef, JobOut, PreviewChunk, PreviewOut, RunIn
from src.api.services import catalog
from src.api.services.audit import audit
from src.api.services.ingest import (accessible_category, category_of, check_upload, create_job, invalid_file,
                                     read_upload, resolve_rel_path)
from src.auth.access import AccessContext
from src.auth.permissions import Permission
from src.db.models import IngestedFileRow, Job
from src.ingestion.admin import save_upload

router = APIRouter(prefix="/ingest", tags=["ingestion"], responses=ERROR_RESPONSES)

Ingester = Annotated[AccessContext, require(Permission.INGEST)]
FileManager = Annotated[AccessContext, require(Permission.MANAGE_FILES)]
Reindexer = Annotated[AccessContext, require(Permission.RUN_REINDEX)]
Limit = Annotated[int, Query(ge=1, le=500)]
Offset = Annotated[int, Query(ge=0)]

PREVIEW_TEXT_CHARS = 2000


def _int(value) -> int | None:
    return int(value) if value is not None else None


# ---------- upload ----------

@router.post("/preview", response_model=PreviewOut,
             summary="Chunk a file without saving or embedding it (no API calls)")
async def preview(category: Annotated[str, Form(description="Category slug")], file: Annotated[UploadFile, File()],
                  access: Ingester, db: DB, settings: AppSettings, backend: Backend) -> PreviewOut:
    registry = await catalog.load_registry(db)
    target = accessible_category(registry, category, access)
    data = await read_upload(file, settings)
    name = check_upload(file.filename, data, registry)

    prepared = await run_in_threadpool(backend.preview, target, name, data)
    chunks = [
        PreviewChunk(id=c.id, token_count=c.token_count, chunk_type=c.metadata.get("chunk_type"),
                     context=c.metadata.get("context", ""), section=c.metadata.get("section_path", ""),
                     text=c.text[:PREVIEW_TEXT_CHARS], page_start=_int(c.metadata.get("page_start")),
                     page_end=_int(c.metadata.get("page_end")), slide_start=_int(c.metadata.get("slide_start")),
                     slide_end=_int(c.metadata.get("slide_end")))
        for c in prepared.chunks
    ]
    return PreviewOut(filename=name, category=target.slug, rel_path=f"{target.folders[0]}/{name}",
                      chunk_count=len(chunks), token_count=prepared.token_count,
                      est_cost_usd=round(prepared.token_count / 1_000_000 * settings.embedding_price_per_million, 6),
                      warnings=prepared.warnings, error=prepared.error, chunks=chunks)


@router.post("/upload", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED,
             summary="Save files into a category and ingest them as a job",
             description="Every file is checked before any is saved. A file with the same name as an existing "
                         "one replaces it, and its old vectors are removed after the new ones are uploaded.")
async def upload(category: Annotated[str, Form(description="Category slug")],
                 files: Annotated[list[UploadFile], File(description="One or more files")],
                 access: Ingester, db: DB, settings: AppSettings, worker: Worker, ip: ClientIP) -> JobOut:
    registry = await catalog.load_registry(db)
    target = accessible_category(registry, category, access)
    if len(files) > settings.max_upload_files:
        raise invalid_file(f"Upload at most {settings.max_upload_files} files at a time", "too_many_files")

    checked: list[tuple[str, bytes]] = []
    for file in files:
        data = await read_upload(file, settings)
        checked.append((check_upload(file.filename, data, registry), data))
    names = [name for name, _ in checked]
    if len({n.casefold() for n in names}) != len(names):
        raise invalid_file("Two files have the same name")

    paths = []
    for name, data in checked:
        path = await run_in_threadpool(save_upload, target, name, data, settings)
        paths.append(path.resolve().relative_to(settings.data_dir.resolve()).as_posix())
    job = await create_job(db, "upload", {"category": target.slug, "paths": paths}, access, ip,
                           "ingest.uploaded", target.slug)
    worker.submit(job.id)
    return JobOut.model_validate(job)


# ---------- jobs ----------

@router.post("/run", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED,
             summary="Ingest the data folder as a job: all or some categories, force, prune, refit BM25")
async def run(data: RunIn, access: Reindexer, db: DB, worker: Worker, ip: ClientIP) -> JobOut:
    if not access.all_categories:
        # prune and refit_sparse act on the whole index whatever `categories` says
        if data.prune or data.refit_sparse:
            raise Forbidden("prune and refit_sparse affect every category; they need access to all of them",
                            code="category_forbidden")
        if data.categories is None:  # "all" means all of the caller's categories, not every category
            if not access.categories:
                raise Forbidden("Your roles don't grant any categories to ingest", code="no_categories")
            data = data.model_copy(update={"categories": sorted(access.categories)})
    if data.categories is not None:
        registry = await catalog.load_registry(db)
        for slug in data.categories:
            accessible_category(registry, slug, access)
    params = {k: v for k, v in data.model_dump().items() if v not in (None, False)}
    job = await create_job(db, "run", params, access, ip, "ingest.run", ",".join(data.categories or ["all"]))
    worker.submit(job.id)
    return JobOut.model_validate(job)


def _sees_all_jobs(access: AccessContext) -> bool:
    return access.can(Permission.RUN_REINDEX)


@router.get("/jobs", response_model=Page[JobOut],
            summary="Your jobs, newest first (all jobs for users with run_reindex)")
async def list_jobs(access: ActiveAccess, db: DB, limit: Limit = 20, offset: Offset = 0,
                    status_: Annotated[Literal["queued", "running", "succeeded", "failed"] | None,
                                       Query(alias="status")] = None) -> Page[JobOut]:
    query = select(Job)
    if not _sees_all_jobs(access):
        query = query.where(Job.created_by == access.user_id)
    if status_:
        query = query.where(Job.status == status_)
    total = await db.scalar(select(func.count()).select_from(query.subquery()))
    rows = await db.scalars(query.order_by(Job.id.desc()).limit(limit).offset(offset))
    return Page(items=[JobOut.model_validate(j) for j in rows], total=total or 0, limit=limit, offset=offset)


@router.get("/jobs/{job_id}", response_model=JobOut, summary="A job's status, progress and report")
async def get_job(job_id: int, access: ActiveAccess, db: DB) -> JobOut:
    job = await db.scalar(select(Job).where(Job.id == job_id).execution_options(populate_existing=True))
    if job is None or (job.created_by != access.user_id and not _sees_all_jobs(access)):
        raise NotFound("Job not found")
    return JobOut.model_validate(job)


# ---------- files ----------

@router.get("/files", response_model=Page[FileOut], summary="Ingested files in your categories")
async def list_files(access: FileManager, db: DB, limit: Limit = 100, offset: Offset = 0,
                     category: Annotated[str | None, Query()] = None,
                     status_: Annotated[Literal["done", "failed"] | None, Query(alias="status")] = None,
                     q: Annotated[str | None, Query(max_length=200, description="Part of the path")] = None,
                     ) -> Page[FileOut]:
    query = select(IngestedFileRow)
    if category:
        accessible_category(await catalog.load_registry(db), category, access)
        query = query.where(IngestedFileRow.category == category)
    elif not access.all_categories:
        query = query.where(IngestedFileRow.category.in_(sorted(access.categories)))
    if status_:
        query = query.where(IngestedFileRow.status == status_)
    if q:
        query = query.where(func.lower(IngestedFileRow.rel_path).contains(q.lower(), autoescape=True))
    total = await db.scalar(select(func.count()).select_from(query.subquery()))
    rows = await db.scalars(query.order_by(IngestedFileRow.category, IngestedFileRow.rel_path)
                            .limit(limit).offset(offset))
    items = [FileOut(rel_path=r.rel_path, category=r.category, status=r.status, chunk_count=r.chunk_count,
                     token_count=r.token_count, warnings=list(r.warnings or []), error=r.error,
                     updated_at=r.updated_at) for r in rows]
    return Page(items=items, total=total or 0, limit=limit, offset=offset)


async def _file_category(db, rel_path: str, settings, access: AccessContext, *,
                         must_exist_on_disk: bool) -> tuple[str, Path, str]:
    """Normalised path, absolute path and category of a file the caller may manage."""
    rel, path = resolve_rel_path(rel_path, settings)
    record = await db.get(IngestedFileRow, rel)
    on_disk = path.is_file()
    if must_exist_on_disk and not on_disk:
        raise NotFound(f"'{rel}' is not in the data folder" + (" (delete it from the index instead)" if record else ""))
    if record is None and not on_disk:
        raise NotFound(f"'{rel}' is neither in the index nor in the data folder")
    # Re-ingesting files it under its folder's category now; deleting uses what the index recorded.
    recorded = None if must_exist_on_disk or record is None else record.category
    slug = category_of(rel, path, recorded, await catalog.load_registry(db), settings)
    if not access.can_access_category(slug):
        raise Forbidden(f"You can't access the '{slug}' category", code="category_forbidden")
    return rel, path, slug


@router.post("/files/reingest", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED,
             summary="Re-ingest one file (even if unchanged) as a job")
async def reingest(data: FileRef, access: FileManager, db: DB, settings: AppSettings, worker: Worker,
                   ip: ClientIP) -> JobOut:
    rel, _, slug = await _file_category(db, data.rel_path, settings, access, must_exist_on_disk=True)
    job = await create_job(db, "reingest", {"category": slug, "paths": [rel], "force": True}, access, ip,
                           "ingest.reingest", rel)
    worker.submit(job.id)
    return JobOut.model_validate(job)


@router.delete("/files", response_model=DeletedOut, summary="Remove a file's vectors from the index")
async def delete_file(access: FileManager, db: DB, settings: AppSettings, backend: Backend, ip: ClientIP,
                      rel_path: Annotated[str, Query(min_length=1, max_length=1024)],
                      remove_from_disk: Annotated[bool, Query(description="Also delete the file")] = False,
                      ) -> DeletedOut:
    rel, path, slug = await _file_category(db, rel_path, settings, access, must_exist_on_disk=False)
    try:
        deleted = await run_in_threadpool(backend.delete, rel, remove_from_disk)
    except Exception as exc:  # noqa: BLE001 - e.g. Pinecone unreachable; nothing was removed from the manifest
        raise AppError("Could not remove the vectors from Pinecone; try again", code="index_unavailable",
                       status_code=503) from exc
    removed = remove_from_disk and not path.exists()
    audit(db, "ingest.file_deleted", actor_id=access.user_id, target=rel, ip=ip,
          details={"category": slug, "vectors": deleted, "removed_from_disk": removed})
    await db.commit()
    return DeletedOut(rel_path=rel, vectors_deleted=deleted, removed_from_disk=removed)
