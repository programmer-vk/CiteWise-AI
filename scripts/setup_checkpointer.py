"""Create or upgrade LangGraph's checkpoint tables (chat history) in PostgreSQL.

    python -m scripts.setup_checkpointer

Run with the other migrations (docker compose's `migrate` service, Cloud Run's `citewise-migrate` job), not
lazily on the first chat request: the setup uses CREATE INDEX CONCURRENTLY, which waits for every older open
transaction in the database, including the transaction of the very request that triggered it. On a fresh
database that request then waits forever. Once the tables exist, the API's own setup() call is a no-op.
"""

import sys

from src.chat.memory.checkpointer import postgres_checkpointer


def main() -> int:
    saver = postgres_checkpointer(max_size=1)
    saver.conn.close()
    print("Checkpoint tables are up to date.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
