import time
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from config import PROJECT_ROOT
from config.settings import Settings
from src.api.deps import DB, AppSettings

router = APIRouter(tags=["system"])

PINECONE_CACHE_SECONDS = 30
_pinecone_cache: dict = {"at": 0.0, "result": None}


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    environment: str


class Check(BaseModel):
    name: str
    ok: bool
    detail: str = ""
    latency_ms: int = 0


class Readiness(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: list[Check]


@lru_cache
def _schema_head() -> str:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(Config(str(PROJECT_ROOT / "alembic.ini"))).get_current_head()


async def check_database(db) -> Check:
    started = time.perf_counter()
    try:
        await db.execute(text("SELECT 1"))
        current = (await db.execute(text("SELECT version_num FROM alembic_version"))).scalar()
    except Exception as exc:  # noqa: BLE001
        return Check(name="database", ok=False, detail=type(exc).__name__)
    ms = int((time.perf_counter() - started) * 1000)
    head = _schema_head()
    if current != head:
        return Check(name="database", ok=False, detail=f"schema {current} is not the latest ({head}); run alembic upgrade head",
                     latency_ms=ms)
    return Check(name="database", ok=True, detail=f"schema {current}", latency_ms=ms)


def check_pinecone(settings: Settings) -> Check:
    """Index exists with the right dimension. Cached briefly so frequent polling doesn't hit Pinecone."""
    cached = _pinecone_cache["result"]
    if cached and time.monotonic() - _pinecone_cache["at"] < PINECONE_CACHE_SECONDS:
        return cached
    from src.ingestion.vectorstore.index_manager import get_client

    started = time.perf_counter()
    try:
        desc = get_client(settings).describe_index(settings.pinecone_index_name)
        ok = desc.dimension == settings.embedding_dimensions
        detail = f"index {settings.pinecone_index_name} ({desc.dimension}D)" if ok else \
            f"index dimension {desc.dimension} != {settings.embedding_dimensions}"
    except Exception as exc:  # noqa: BLE001
        ok, detail = False, type(exc).__name__
    result = Check(name="pinecone", ok=ok, detail=detail, latency_ms=int((time.perf_counter() - started) * 1000))
    _pinecone_cache.update(at=time.monotonic(), result=result)
    return result


def check_local(settings: Settings) -> list[Check]:
    from src.common.prompts import load_prompt, prompt_names

    checks = [Check(name="bm25", ok=settings.bm25_params_path.exists(),
                    detail="fitted" if settings.bm25_params_path.exists() else "missing: run python -m scripts.ingest --all")]
    try:
        names = prompt_names()
        for name in names:
            load_prompt(name)
        checks.append(Check(name="prompts", ok=bool(names), detail=f"{len(names)} loaded"))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check(name="prompts", ok=False, detail=str(exc)[:200]))
    checks.append(Check(name="openai_key", ok=bool(settings.openai_api_key), detail="configured" if settings.openai_api_key else "missing"))
    return checks


@router.get("/health", response_model=Health, summary="Liveness: the API process is up")
async def health(settings: AppSettings) -> Health:
    return Health(version=settings.api_version, environment=settings.environment)


@router.get("/health/ready", response_model=Readiness, summary="Readiness: dependencies are reachable",
            responses={503: {"model": Readiness, "description": "A dependency is unavailable"}})
async def ready(db: DB, settings: AppSettings, response: Response) -> Readiness:
    checks = [await check_database(db), await run_in_threadpool(check_pinecone, settings), *check_local(settings)]
    ok = all(c.ok for c in checks)
    if not ok:
        response.status_code = 503
    return Readiness(status="ready" if ok else "not_ready", checks=checks)
