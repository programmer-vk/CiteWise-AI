import argparse
import os

import pytest
from dotenv import dotenv_values
from sqlalchemy import create_engine, text

from config import PROJECT_ROOT, get_settings, load_categories
from src.db.engine import sqlalchemy_url
from src.db.models import Base


@pytest.fixture
def sqlite_engine(tmp_path):
    """A throwaway database with the project schema, for fast unit tests."""
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def seed_registry():
    """Categories from config/categories.yaml, without touching the database."""
    return load_categories(get_settings().categories_file)


def _test_database_url() -> str | None:
    return os.environ.get("TEST_DATABASE_URL") or dotenv_values(PROJECT_ROOT / ".env").get("TEST_DATABASE_URL")


def _database_unavailable(reason: str):
    """Skip locally; in CI (REQUIRE_TEST_DATABASE=1) a missing database must fail, not pass silently."""
    if os.environ.get("REQUIRE_TEST_DATABASE") == "1":
        pytest.fail(reason, pytrace=False)
    pytest.skip(reason)


@pytest.fixture(scope="session")
def pg_url():
    url = _test_database_url()
    if not url:
        _database_unavailable("TEST_DATABASE_URL is not set")
    return sqlalchemy_url(url)


@pytest.fixture(scope="session")
def pg_engine(pg_url):
    """The PostgreSQL test database, migrated to the latest schema with Alembic."""
    from alembic import command
    from alembic.config import Config

    engine = create_engine(pg_url)
    try:
        with engine.connect():
            pass
    except Exception as exc:  # noqa: BLE001
        _database_unavailable(f"test database unreachable: {exc}")
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.cmd_opts = argparse.Namespace(x=[f"url={pg_url}"])
    command.upgrade(cfg, "head")
    yield engine
    engine.dispose()


PROJECT_TABLES = ("categories, ingested_files, conversations, users, roles, role_permissions, role_categories, "
                  "user_roles, signup_requests, refresh_tokens, api_keys, audit_log, jobs, chat_attachments")


@pytest.fixture
def pg(pg_engine):
    """Empty project tables before each PostgreSQL test."""
    with pg_engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {PROJECT_TABLES} RESTART IDENTITY CASCADE"))
    return pg_engine
