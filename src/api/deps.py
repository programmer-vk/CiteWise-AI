"""Shared FastAPI dependencies (pattern from fastapi_blog: Annotated[..., Depends(...)])."""

from collections.abc import AsyncIterator, Callable
from datetime import timedelta, timezone
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader, OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import Settings, get_settings
from src.api.errors import Forbidden, Unauthorized
from src.api.ratelimit import RateLimiter, client_ip
from src.api.services.chat import TurnSlots
from src.api.services.jobs import IngestBackend, JobStore, JobWorker
from src.auth.access import AccessContext, UserStatus, access_from_user
from src.auth.permissions import Permission
from src.auth.tokens import (InvalidToken, api_key_matches, decode_access_token, parse_api_key, password_version,
                             utcnow)
from src.db.engine import get_async_session_factory
from src.chat.service import ChatService
from src.db.models import ApiKey, User

API_KEY_TOUCH_INTERVAL = timedelta(minutes=5)  # how often last_used_at is written for a busy key


async def get_db() -> AsyncIterator[AsyncSession]:
    """One session per request. Endpoints commit explicitly; anything uncommitted is rolled back."""
    async with get_async_session_factory()() as session:
        yield session


def get_app_settings(request: Request) -> Settings:
    """The settings this app was created with (create_app stores them on app.state)."""
    return getattr(request.app.state, "settings", None) or get_settings()


DB = Annotated[AsyncSession, Depends(get_db)]
AppSettings = Annotated[Settings, Depends(get_app_settings)]


def get_rate_limiter(request: Request) -> RateLimiter:
    return request.app.state.rate_limiter


def get_client_ip(request: Request, settings: AppSettings) -> str:
    return client_ip(request, settings.trust_proxy_headers, settings.proxy_hops)


Limiter = Annotated[RateLimiter, Depends(get_rate_limiter)]
ClientIP = Annotated[str, Depends(get_client_ip)]

# Both appear under "Authorize" in /docs. tokenUrl is relative to the app root.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token", auto_error=False)
api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)

_BEARER = {"WWW-Authenticate": "Bearer"}


async def _user_from_api_key(db: AsyncSession, key: str) -> tuple[User, list[str] | None]:
    prefix = parse_api_key(key)
    row = await db.scalar(select(ApiKey).where(ApiKey.prefix == prefix)) if prefix else None
    now = utcnow()
    expires = row.expires_at.replace(tzinfo=timezone.utc) if row and row.expires_at and row.expires_at.tzinfo is None \
        else (row.expires_at if row else None)
    if row is None or row.revoked_at is not None or (expires and expires <= now) or not api_key_matches(key, row.key_hash):
        raise Unauthorized("Invalid or revoked API key")
    user = await db.get(User, row.user_id)
    last = row.last_used_at.replace(tzinfo=timezone.utc) if row.last_used_at and row.last_used_at.tzinfo is None \
        else row.last_used_at
    if last is None or now - last > API_KEY_TOUCH_INTERVAL:
        row.last_used_at = now
        await db.commit()
    return user, row.categories


async def _user_from_token(db: AsyncSession, token: str, settings: Settings) -> User:
    try:
        claims = decode_access_token(token, settings)
    except InvalidToken as exc:
        raise Unauthorized(str(exc), headers=_BEARER) from None
    user = await db.get(User, claims.user_id)
    if user is None:
        raise Unauthorized("Invalid token", headers=_BEARER)
    changed = user.password_changed_at
    changed = changed.replace(tzinfo=timezone.utc) if changed.tzinfo is None else changed
    if claims.password_version != password_version(changed):
        raise Unauthorized("Your password was changed. Please sign in again.", headers=_BEARER)
    return user


async def get_access(request: Request, db: DB, settings: AppSettings,
                     token: Annotated[str | None, Depends(oauth2_scheme)],
                     api_key: Annotated[str | None, Depends(api_key_scheme)]) -> AccessContext:
    """Who is calling, and what they may do. Roles are read from the database on every request."""
    if api_key:
        user, key_categories = await _user_from_api_key(db, api_key)
    elif token:
        user, key_categories = await _user_from_token(db, token, settings), None
    else:
        raise Unauthorized("Sign in, or send an API key in the X-API-Key header", headers=_BEARER)

    if user.status == UserStatus.DISABLED:
        raise Forbidden("This account is disabled", code="account_disabled")
    if user.status == UserStatus.REJECTED:
        raise Forbidden("Your access request was rejected", code="request_rejected")
    request.state.user = user
    request.state.user_id = user.id
    return access_from_user(user, key_categories)


CurrentAccess = Annotated[AccessContext, Depends(get_access)]


async def get_current_user(request: Request, access: CurrentAccess) -> User:
    return request.state.user


CurrentUser = Annotated[User, Depends(get_current_user)]


async def get_active_access(access: CurrentAccess) -> AccessContext:
    if not access.is_active:
        raise Forbidden("Your access request is waiting for an administrator's approval", code="pending_approval")
    return access


ActiveAccess = Annotated[AccessContext, Depends(get_active_access)]


def get_chat_service(request: Request) -> ChatService:
    """One ChatService per app, built on first use (it opens a connection pool and model clients).

    A plain `def`, so FastAPI builds it in the thread pool rather than on the event loop.
    """
    state = request.app.state
    with state.chat_lock:
        if state.chat_service is None:
            state.chat_service = ChatService(state.settings)
    return state.chat_service


Chat = Annotated[ChatService, Depends(get_chat_service)]


def get_searcher(request: Request):
    """One HybridSearcher per app (BM25 parameters, Pinecone and OpenAI clients), built on first use."""
    state = request.app.state
    with state.chat_lock:
        if state.searcher is None:
            from src.retrieval.hybrid_retriever import HybridSearcher

            state.searcher = HybridSearcher(state.settings)
    return state.searcher


Searcher = Annotated[object, Depends(get_searcher)]


def get_pinecone_stats(settings: AppSettings) -> Callable[[], dict]:
    """A function returning index-wide Pinecone numbers (replaced in tests)."""
    from src.ingestion.vectorstore.index_manager import index_stats

    return lambda: index_stats(settings)


PineconeStatsReader = Annotated[Callable[[], dict], Depends(get_pinecone_stats)]


def get_ingest_backend(request: Request) -> IngestBackend:
    state = request.app.state
    with state.chat_lock:
        if state.ingest_backend is None:
            state.ingest_backend = IngestBackend(state.settings)
    return state.ingest_backend


Backend = Annotated[IngestBackend, Depends(get_ingest_backend)]


def ensure_job_worker(app) -> JobWorker:
    """The app's ingestion worker, started (with crash recovery) on first use or at startup."""
    state = app.state
    with state.chat_lock:
        if state.job_worker is None:
            backend = state.ingest_backend or IngestBackend(state.settings)
            state.job_worker = JobWorker(JobStore(), backend, state.settings)
    state.job_worker.start()
    return state.job_worker


def get_job_worker(request: Request) -> JobWorker:
    return ensure_job_worker(request.app)


Worker = Annotated[JobWorker, Depends(get_job_worker)]


def get_turn_slots(request: Request) -> TurnSlots:
    return request.app.state.turn_slots


Slots = Annotated[TurnSlots, Depends(get_turn_slots)]


def require(permission: Permission):
    """Dependency: an active user holding `permission`."""

    async def check(access: ActiveAccess) -> AccessContext:
        if not access.can(permission):
            raise Forbidden(f"This needs the '{permission}' permission", code="missing_permission")
        return access

    check.__name__ = f"require_{permission}"
    return Depends(check)
