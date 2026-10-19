"""Search scope, categories and index statistics."""

from datetime import datetime

from sqlalchemy import case, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from config.categories import CategoryRegistry, get_categories, registry_from_rows, validate_chunking, validate_folders
from config.settings import Settings
from src.api.errors import AppError, Conflict, Forbidden, NotFound
from src.api.schemas.catalog import CategoryIn, CategoryPatch, CategoryStats
from src.api.services.audit import audit
from src.auth.access import AccessContext
from src.db.models import CategoryRow, IngestedFileRow


def _invalid(message: str, code: str = "invalid_category") -> AppError:
    return AppError(message, code=code, status_code=422)


async def category_rows(db: AsyncSession) -> list[CategoryRow]:
    return list(await db.scalars(select(CategoryRow).order_by(CategoryRow.created_at, CategoryRow.slug)))


async def load_registry(db: AsyncSession) -> CategoryRegistry:
    return registry_from_rows(await category_rows(db))


# ---------- search scope ----------

def search_scope(access: AccessContext, requested: list[str] | None, known: set[str]) -> list[str] | None:
    """The categories to search: the requested ones (all must be readable), or everything the caller may read.

    None means every category (callers who see all of them).
    """
    if requested is None:
        if access.all_categories:
            return None
        if not access.categories:
            raise Forbidden("Your roles don't grant any categories to search", code="no_categories")
        return sorted(access.categories)
    requested = sorted(set(requested))
    if not requested:
        raise _invalid("Give at least one category, or omit `categories` to search all of yours")
    unknown = [c for c in requested if c not in known]
    if unknown:
        raise _invalid(f"Unknown categories: {', '.join(unknown)}")
    outside = [c for c in requested if not access.can_access_category(c)]
    if outside:
        raise Forbidden(f"You can't access these categories: {', '.join(outside)}", code="category_forbidden")
    return requested


# ---------- categories ----------

def visible_categories(rows: list[CategoryRow], access: AccessContext) -> list[CategoryRow]:
    return [r for r in rows if access.can_access_category(r.slug)]


def _check_loader(loader: str | None) -> None:
    from src.ingestion.loaders.registry import BY_NAME

    if loader is not None and loader not in BY_NAME:
        raise _invalid(f"Unknown loader '{loader}'. Choose one of: {', '.join(sorted(BY_NAME))}", "invalid_loader")


async def create_category(db: AsyncSession, data: CategoryIn, actor: AccessContext, settings: Settings,
                          ip: str) -> CategoryRow:
    registry = await load_registry(db)
    if data.slug in registry.categories:
        raise Conflict(f"Category '{data.slug}' already exists")
    try:
        folders = validate_folders(data.slug, data.folders, registry)
        validate_chunking(data.chunk_size_tokens, data.chunk_overlap_tokens, settings.chunk_size_tokens)
    except ValueError as exc:
        raise _invalid(str(exc)) from None
    _check_loader(data.loader)

    row = CategoryRow(slug=data.slug, description=data.description.strip(), folders=folders, loader=data.loader,
                      chunk_size_tokens=data.chunk_size_tokens, chunk_overlap_tokens=data.chunk_overlap_tokens)
    db.add(row)
    audit(db, "category.created", actor_id=actor.user_id, target=data.slug, ip=ip,
          details={"folders": folders, "loader": data.loader})
    try:
        await db.commit()
    except IntegrityError:  # created concurrently
        await db.rollback()
        raise Conflict(f"Category '{data.slug}' already exists") from None
    get_categories.cache_clear()  # the chat and ingestion pick it up without a restart
    await db.refresh(row)
    return row


async def update_category(db: AsyncSession, slug: str, data: CategoryPatch, actor: AccessContext,
                          settings: Settings, ip: str) -> CategoryRow:
    row = await db.get(CategoryRow, slug)
    if row is None:
        raise NotFound(f"Category '{slug}' not found")
    changes = data.model_dump(exclude_unset=True)
    try:
        if "folders" in changes and data.folders is not None:
            row.folders = validate_folders(slug, data.folders, await load_registry(db))
        if data.description is not None:
            row.description = data.description.strip()
        if "loader" in changes:
            loader = data.loader or None
            _check_loader(loader)
            row.loader = loader
        if "chunk_size_tokens" in changes:
            row.chunk_size_tokens = data.chunk_size_tokens or None
            if row.chunk_size_tokens is not None and row.chunk_size_tokens < 100:
                raise ValueError("chunk_size_tokens must be at least 100 (or 0 to clear it)")
        if "chunk_overlap_tokens" in changes:
            row.chunk_overlap_tokens = data.chunk_overlap_tokens
        validate_chunking(row.chunk_size_tokens, row.chunk_overlap_tokens, settings.chunk_size_tokens)
    except ValueError as exc:
        await db.rollback()
        raise _invalid(str(exc)) from None
    audit(db, "category.updated", actor_id=actor.user_id, target=slug, ip=ip, details={"changed": sorted(changes)})
    await db.commit()
    get_categories.cache_clear()
    await db.refresh(row)
    return row


# ---------- index statistics ----------

async def file_stats(db: AsyncSession, scope: list[str] | None) -> list[CategoryStats]:
    """Per-category counts from `ingested_files`. Categories without files are listed with zeros."""
    done = IngestedFileRow.status == "done"
    query = (
        select(IngestedFileRow.category,
               func.count().filter(done).label("files"),
               func.count().filter(~done).label("failed_files"),
               func.coalesce(func.sum(case((done, IngestedFileRow.chunk_count), else_=0)), 0).label("chunks"),
               func.coalesce(func.sum(case((done, IngestedFileRow.token_count), else_=0)), 0).label("tokens"),
               func.max(IngestedFileRow.updated_at).label("last_ingested_at"))
        .group_by(IngestedFileRow.category)
    )
    if scope is not None:
        query = query.where(IngestedFileRow.category.in_(scope))
    counted = {r.category: CategoryStats(**r._mapping) for r in await db.execute(query)}

    names = scope if scope is not None else [r.slug for r in await category_rows(db)]
    for name in names:
        counted.setdefault(name, CategoryStats(category=name, files=0, failed_files=0, chunks=0, tokens=0,
                                               last_ingested_at=None))
    return sorted(counted.values(), key=lambda s: s.category)


def totals(stats: list[CategoryStats]) -> CategoryStats:
    latest = [s.last_ingested_at for s in stats if s.last_ingested_at]
    return CategoryStats(category="(total)", files=sum(s.files for s in stats),
                         failed_files=sum(s.failed_files for s in stats), chunks=sum(s.chunks for s in stats),
                         tokens=sum(s.tokens for s in stats), last_ingested_at=max(latest) if latest else None)


def bm25_fitted_at(settings: Settings) -> datetime | None:
    path = settings.bm25_params_path
    return datetime.fromtimestamp(path.stat().st_mtime).astimezone() if path.exists() else None
