"""Alembic environment: URL from settings (.env), metadata from src/db/models.py."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from config.settings import get_settings
from src.db.engine import sqlalchemy_url
from src.db.models import Base

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _url() -> str:
    # `alembic -x url=...` overrides .env (used by the test suite for the test database).
    return sqlalchemy_url(context.get_x_argument(as_dictionary=True).get("url") or get_settings().database_url_value)


def include_object(obj, name, type_, reflected, compare_to):
    # LangGraph's PostgresSaver owns its checkpoint tables; never autogenerate changes for them.
    if type_ == "table" and name.startswith("checkpoint"):
        return False
    return True


def run_migrations_offline() -> None:
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True,
                      dialect_opts={"paramstyle": "named"}, include_object=include_object)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata, include_object=include_object,
                          compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
