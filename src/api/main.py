"""FastAPI application.

    python -m scripts.run_api            # development server with reload (sets the Windows event loop)
    uvicorn src.api.main:app --loop src.api.loop:selector_loop   # the same, by hand

Docs: http://localhost:8010/docs (port from API_BASE_URL)
"""

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from config.settings import Settings, get_settings
from src.api.deps import ensure_job_worker
from src.api.errors import install_error_handlers
from src.api.middleware import (REQUEST_ID_HEADER, BodySizeLimitMiddleware, RequestContextMiddleware,
                                SecurityHeadersMiddleware)
from src.api.ratelimit import RateLimiter
from src.api.routers import admin, auth, categories, chat, evaluation, health, ingest, me, search
from src.api.services.chat import TurnSlots
from src.common.logger import configure_logging, get_logger

log = get_logger("api")


TAGS = [
    {"name": "auth", "description": "Sign up, sign in (OAuth2 password form), refresh and sign out. "
                                    "Send the access token as `Authorization: Bearer <token>`."},
    {"name": "api keys", "description": "Keys for scripts, sent as `X-API-Key`. A key can only narrow your access."},
    {"name": "chat", "description": "Your conversations. Answers search only your categories; "
                                    "`/messages/stream` sends Server-Sent Events."},
    {"name": "search", "description": "Hybrid (dense + BM25) search with re-ranking, within your categories."},
    {"name": "categories", "description": "Document categories (folders under DATA_DIR)."},
    {"name": "index", "description": "What is ingested, per category."},
    {"name": "ingestion", "description": "Preview, upload and ingest files as background jobs; manage ingested files."},
    {"name": "admin", "description": "Sign-up review, users, roles and the audit log."},
    {"name": "evaluation", "description": "Answer-quality evaluation (RAGAS against ground truth) and usage costs: "
                                          "viewing needs view_evaluation, starting runs needs run_evaluation."},
    {"name": "health", "description": "Liveness and readiness checks."},
]
UPLOAD_PATHS = ("/ingest/preview", "/ingest/upload", "/attachments")  # path endings with the larger body limit
DEFAULT_BODY_BYTES = 1024 * 1024


def check_production(settings: Settings) -> None:
    """Refuse settings that are unsafe once the API is reachable by others."""
    if settings.environment != "production":
        return
    if any(o == "*" for o in settings.cors_origin_list):
        raise RuntimeError("CORS_ORIGINS='*' is not allowed in production; list the UI's origin")
    if settings.api_docs_enabled:
        log.warning("API_DOCS_ENABLED is on in production: /docs and the OpenAPI schema are public")
    if not settings.api_base_url.startswith("https://"):
        log.warning("API_BASE_URL is not https://. Serve the API behind an HTTPS reverse proxy in production.")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.jwt_secret  # fail at startup, not on the first sign-in, if JWT_SECRET_KEY is missing or weak
    check_production(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        log.info("API starting (%s, version %s)", settings.environment, settings.api_version)
        try:
            await run_in_threadpool(ensure_job_worker, app)  # also fails jobs a crash left running
        except Exception as exc:  # noqa: BLE001 - /health/ready reports the database; jobs start on first use
            log.warning("Ingestion worker not started: %s", exc)
        yield
        if app.state.job_worker is not None:
            app.state.job_worker.stop()
        if app.state.chat_service is not None:
            await run_in_threadpool(app.state.chat_service.close)
        from src.db.engine import get_async_engine

        if get_async_engine.cache_info().currsize:  # only dispose an engine that was actually created
            await get_async_engine().dispose()
        log.info("API stopped")

    docs = settings.api_docs_enabled
    app = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description=("CiteWise: chat, search and ingestion with cited answers across multi-sector documents.\n\n"
                     "Every error has the shape `{\"error\": {\"code\", \"message\", \"request_id\", \"details\"}}`; "
                     "every response carries an `X-Request-ID` header."),
        openapi_tags=TAGS,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url=f"{settings.api_prefix}/openapi.json" if docs else None,
    )
    app.state.settings = settings
    app.state.rate_limiter = RateLimiter()
    app.state.chat_service = None          # built on first use (src/api/deps.py: get_chat_service)
    app.state.searcher = None              # built on first use (get_searcher), for /search
    app.state.ingest_backend = None        # get_ingest_backend
    app.state.job_worker = None            # ensure_job_worker: started at startup
    app.state.chat_lock = threading.Lock()
    app.state.turn_slots = TurnSlots()

    # Order matters: the last middleware added runs first. Request ids and security headers wrap
    # everything, including CORS preflights and 413 rejections.
    app.add_middleware(BodySizeLimitMiddleware, default_bytes=DEFAULT_BODY_BYTES,
                       upload_bytes=settings.max_request_mb * 1024 * 1024,
                       upload_paths=UPLOAD_PATHS)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER],
    )
    app.add_middleware(SecurityHeadersMiddleware, api_prefix=settings.api_prefix,
                       hsts=settings.environment == "production")
    app.add_middleware(RequestContextMiddleware)
    install_error_handlers(app)

    for router in (health.router, auth.router, me.router, chat.router, search.router, categories.router,
                   ingest.router, admin.router, evaluation.router):
        app.include_router(router, prefix=settings.api_prefix)

    if docs:
        @app.get("/", include_in_schema=False)
        async def root() -> RedirectResponse:
            return RedirectResponse("/docs")

    return app


app = create_app()
