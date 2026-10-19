"""SQLAlchemy engines for the project database (PostgreSQL via psycopg 3).

Sync engine: ingestion pipeline, scripts, the chat service. Async engine: the FastAPI app.
Both use the same `postgresql+psycopg://` URL; LangGraph's checkpointer needs the plain
libpq form, see `libpq_url`.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session, sessionmaker

from config.settings import get_settings


def sqlalchemy_url(url: str) -> str:
    """Accept postgres://, postgresql:// or postgresql+psycopg://; always use the psycopg 3 driver."""
    parsed = make_url(url)
    if parsed.get_backend_name() == "postgresql":
        parsed = parsed.set(drivername="postgresql+psycopg")
    return parsed.render_as_string(hide_password=False)


def libpq_url(url: str) -> str:
    """postgresql://... form for psycopg / LangGraph's PostgresSaver."""
    return make_url(sqlalchemy_url(url)).set(drivername="postgresql").render_as_string(hide_password=False)


def _engine_kwargs(url: str) -> dict:
    if make_url(url).get_backend_name() == "postgresql":
        return {"pool_pre_ping": True, "pool_size": 5, "max_overflow": 10}
    return {}


@lru_cache
def get_engine() -> Engine:
    url = sqlalchemy_url(get_settings().database_url_value)
    return create_engine(url, **_engine_kwargs(url))


@lru_cache
def get_async_engine() -> AsyncEngine:
    url = sqlalchemy_url(get_settings().database_url_value)
    return create_async_engine(url, **_engine_kwargs(url))


@lru_cache
def _session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    """A transaction: commits on success, rolls back on error."""
    session = _session_factory(engine or get_engine())()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@lru_cache
def get_async_session_factory() -> async_sessionmaker:
    return async_sessionmaker(bind=get_async_engine(), expire_on_commit=False)
