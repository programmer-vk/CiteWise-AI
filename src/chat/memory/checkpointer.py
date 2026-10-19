from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from config.settings import Settings, get_settings
from src.db.engine import libpq_url


def postgres_checkpointer(settings: Settings | None = None, max_size: int = 10) -> PostgresSaver:
    """Persist LangGraph state per thread_id in PostgreSQL. Creates its tables on first use."""
    settings = settings or get_settings()
    pool = ConnectionPool(
        conninfo=libpq_url(settings.database_url_value),
        min_size=1,
        max_size=max_size,
        # PostgresSaver requires autocommit and dict rows; prepared statements break behind poolers.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    saver = PostgresSaver(pool)
    saver.setup()
    return saver
