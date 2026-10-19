"""Checks for uploads and file paths. Nothing here touches Pinecone."""

import re
from pathlib import Path, PurePosixPath

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from config.categories import Category, CategoryRegistry
from config.settings import Settings
from src.api.errors import AppError, Forbidden, NotFound
from src.api.services.audit import audit
from src.auth.access import AccessContext
from src.db.models import Job
from src.ingestion.admin import safe_filename

# What a file of each type must start with. Text formats must not contain NUL bytes.
SIGNATURES = {".pdf": (b"%PDF-",), ".docx": (b"PK\x03\x04",), ".pptx": (b"PK\x03\x04",)}
TEXT_TYPES = {".html", ".htm", ".md"}
_DRIVE = re.compile(r"^[A-Za-z]:")


def invalid_file(message: str, code: str = "invalid_file", status: int = 422) -> AppError:
    return AppError(message, code=code, status_code=status)


def accessible_category(registry: CategoryRegistry, slug: str, access: AccessContext) -> Category:
    if slug not in registry.categories:
        raise AppError(f"Unknown category '{slug}'", code="invalid_category", status_code=422)
    if not access.can_access_category(slug):
        raise Forbidden(f"You can't access the '{slug}' category", code="category_forbidden")
    return registry.get(slug)


async def read_upload(file: UploadFile, settings: Settings) -> bytes:
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise invalid_file(f"'{file.filename}' is larger than {settings.max_upload_mb} MB", "file_too_large", 413)
    return data


def check_upload(filename: str | None, data: bytes, registry: CategoryRegistry) -> str:
    """A safe file name for an allowed type whose content matches its extension."""
    try:
        name = safe_filename(filename or "")
    except ValueError as exc:
        raise invalid_file(str(exc)) from None
    ext = Path(name).suffix.lower()
    if ext not in registry.supported_extensions:
        allowed = ", ".join(sorted(registry.supported_extensions))
        raise invalid_file(f"'{name}': type not supported (allowed: {allowed})", "unsupported_file_type", 415)
    if registry.is_ignored(Path(name)):
        raise invalid_file(f"'{name}' is a temporary or system file")
    if not data:
        raise invalid_file(f"'{name}' is empty")
    if ext in SIGNATURES and not data.startswith(SIGNATURES[ext]):
        raise invalid_file(f"'{name}' doesn't look like a {ext[1:].upper()} file", "content_mismatch", 415)
    if ext in TEXT_TYPES and b"\x00" in data[:8192]:
        raise invalid_file(f"'{name}' doesn't look like a text file", "content_mismatch", 415)
    return name


def resolve_rel_path(rel_path: str, settings: Settings) -> tuple[str, Path]:
    """Normalise a path under DATA_DIR; refuse anything that could point outside it."""
    raw = rel_path.replace("\\", "/").strip()
    parts = PurePosixPath(raw).parts
    if not raw or raw.startswith("/") or _DRIVE.match(raw) or ".." in parts or "\x00" in raw:
        raise invalid_file("rel_path must be a relative path inside the data folder", "invalid_path")
    root = settings.data_dir.resolve()
    path = (root / raw).resolve()
    if root not in path.parents:
        raise invalid_file("rel_path must be a relative path inside the data folder", "invalid_path")
    return path.relative_to(root).as_posix(), path


def category_of(rel_path: str, path: Path, recorded: str | None, registry: CategoryRegistry,
                settings: Settings) -> str:
    """The file's category: as recorded in the manifest, else from its folder."""
    if recorded:
        return recorded
    category = registry.category_for_path(path, settings.data_dir)
    if category is None:
        raise NotFound(f"'{rel_path}' is not in any category's folder")
    return category.slug


async def create_job(db: AsyncSession, job_type: str, params: dict, access: AccessContext, ip: str,
                     action: str, target: str) -> Job:
    job = Job(type=job_type, params=params, status="queued", stage="queued", done=0, total=0,
              created_by=access.user_id)
    db.add(job)
    await db.flush()
    audit(db, action, actor_id=access.user_id, target=target, ip=ip, details={"job_id": job.id, **params})
    await db.commit()
    await db.refresh(job)
    return job
