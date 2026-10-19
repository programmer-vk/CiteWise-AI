from typing import Annotated

from fastapi import APIRouter, Path, status
from fastapi.concurrency import run_in_threadpool

from src.api.deps import DB, ActiveAccess, AppSettings, ClientIP, PineconeStatsReader, require
from src.api.errors import ERROR_RESPONSES
from src.api.schemas.catalog import SLUG_PATTERN, CategoryIn, CategoryOut, CategoryPatch, IndexStats, PineconeStats
from src.api.services import catalog
from src.auth.access import AccessContext
from src.auth.permissions import Permission
from src.common.logger import get_logger

log = get_logger("api.catalog")
router = APIRouter(tags=["categories"], responses=ERROR_RESPONSES)

CategoryManager = Annotated[AccessContext, require(Permission.MANAGE_CATEGORIES)]
Slug = Annotated[str, Path(pattern=SLUG_PATTERN)]


@router.get("/categories", response_model=list[CategoryOut], summary="The categories you can access")
async def list_categories(access: ActiveAccess, db: DB) -> list[CategoryOut]:
    return [CategoryOut.model_validate(r) for r in catalog.visible_categories(await catalog.category_rows(db), access)]


@router.post("/categories", response_model=CategoryOut, status_code=status.HTTP_201_CREATED,
             summary="Create a category (then give a role access to it)")
async def create_category(data: CategoryIn, access: CategoryManager, db: DB, settings: AppSettings,
                          ip: ClientIP) -> CategoryOut:
    return CategoryOut.model_validate(await catalog.create_category(db, data, access, settings, ip))


@router.patch("/categories/{slug}", response_model=CategoryOut,
              summary="Edit a category (description, folders, loader, chunk sizes)",
              description="New chunk sizes or a new loader apply to files ingested from now on; re-ingest with "
                          "`--force` to rebuild existing chunks.")
async def update_category(slug: Slug, data: CategoryPatch, access: CategoryManager, db: DB, settings: AppSettings,
                          ip: ClientIP) -> CategoryOut:
    return CategoryOut.model_validate(await catalog.update_category(db, slug, data, access, settings, ip))


@router.get("/index/stats", response_model=IndexStats, tags=["index"],
            summary="Ingestion counts for your categories (and Pinecone totals for users who see every category)")
async def index_stats(access: ActiveAccess, db: DB, settings: AppSettings,
                      read_pinecone: PineconeStatsReader) -> IndexStats:
    scope = None if access.all_categories else sorted(access.categories)
    stats = await catalog.file_stats(db, scope)

    pinecone = None
    if access.all_categories:  # index-wide numbers would reveal other categories' sizes
        try:
            raw = await run_in_threadpool(read_pinecone)
            pinecone = PineconeStats(index=settings.pinecone_index_name, available=bool(raw.get("exists")),
                                     total_vectors=raw.get("total_vectors"), dimension=raw.get("dimension"),
                                     namespaces=raw.get("namespaces"))
        except Exception as exc:  # noqa: BLE001 - the database numbers are still useful
            log.warning("Pinecone stats unavailable: %s", exc)
            pinecone = PineconeStats(index=settings.pinecone_index_name, available=False)

    return IndexStats(categories=stats, totals=catalog.totals(stats), bm25_fitted_at=catalog.bm25_fitted_at(settings),
                      embedding_model=settings.embedding_model, embedding_dimensions=settings.embedding_dimensions,
                      pinecone=pinecone)
