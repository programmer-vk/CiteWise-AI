from typing import Annotated

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool

from src.api.deps import DB, AppSettings, Limiter, Searcher, require
from src.api.errors import ERROR_RESPONSES
from src.api.schemas.catalog import SearchIn, SearchOut, SearchResult
from src.api.services import catalog
from src.auth.access import AccessContext
from src.auth.permissions import Permission
from src.chat.nodes import hit_to_document

router = APIRouter(tags=["search"], responses=ERROR_RESPONSES)

SearchUser = Annotated[AccessContext, require(Permission.SEARCH)]


@router.post("/search", response_model=SearchOut, summary="Hybrid search (dense + BM25, re-ranked) in your categories")
async def search(data: SearchIn, access: SearchUser, db: DB, searcher: Searcher, settings: AppSettings,
                 limiter: Limiter) -> SearchOut:
    known = {r.slug for r in await catalog.category_rows(db)}
    scope = catalog.search_scope(access, data.categories, known)
    limiter.hit(f"search:user:{access.user_id}", settings.rate_limit_search)
    alpha = data.alpha if data.alpha is not None else (
        settings.cv_alpha if scope == ["cv"] else settings.hybrid_alpha)

    hits = await run_in_threadpool(searcher.search, data.query, top_k=data.top_k, alpha=alpha, categories=scope,
                                   rerank=data.rerank)
    results = [SearchResult(**hit_to_document(h), retrieval_score=h.retrieval_score) for h in hits]
    return SearchOut(query=data.query, categories=scope, alpha=alpha, reranked=getattr(hits, "reranked", False),
                     candidates=getattr(hits, "candidates", len(hits)), results=results)
