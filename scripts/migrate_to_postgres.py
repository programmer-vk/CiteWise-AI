"""One-time move of the SQLite stores into PostgreSQL. Safe to run more than once.

    alembic upgrade head
    python -m scripts.migrate_to_postgres              # categories + manifest + chats
    python -m scripts.migrate_to_postgres --skip-chats # leave the old test conversations behind

Copies:
  config/categories.yaml   -> categories           (seed; existing slugs are kept)
  artifacts/manifest.db    -> ingested_files       (keeps chunk ids, so nothing is re-embedded)
  artifacts/chat.db        -> conversations + LangGraph checkpoints (latest state of each thread)
The SQLite files are left untouched as a backup.
"""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone

from langgraph.checkpoint.sqlite import SqliteSaver
from sqlalchemy import func, select

from config import get_settings, seed_categories
from src.chat.memory.checkpointer import postgres_checkpointer
from src.db.engine import get_engine, session_scope
from src.db.models import ConversationRow, IngestedFileRow
from src.ingestion.vectorstore.index_manager import index_stats


def _when(value: str | None) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def migrate_manifest(path) -> tuple[int, int]:
    """Copy file records PostgreSQL doesn't have yet. Existing rows are newer (written by ingestion
    after the migration), so they are never overwritten. Returns (copied, already present)."""
    if not path.exists():
        print(f"  no {path.name}; skipped")
        return 0, 0
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM files").fetchall()
    with session_scope() as s:
        present = set(s.scalars(select(IngestedFileRow.rel_path)))
        new_rows = [r for r in rows if r["rel_path"] not in present]
        for r in new_rows:
            s.add(IngestedFileRow(
                rel_path=r["rel_path"], category=r["category"], file_hash=r["file_hash"], status=r["status"],
                chunk_count=r["chunk_count"], token_count=r["token_count"], chunk_ids=json.loads(r["chunk_ids"]),
                warnings=json.loads(r["warnings"]), error=r["error"], updated_at=_when(r["updated_at"]),
            ))
    return len(new_rows), len(rows) - len(new_rows)


def migrate_chats(path) -> tuple[int, int]:
    if not path.exists():
        print(f"  no {path.name}; skipped")
        return 0, 0
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        conversations = conn.execute("SELECT * FROM conversations").fetchall()

    source = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    target = postgres_checkpointer()
    copied = 0
    with session_scope() as s:
        for c in conversations:
            if s.get(ConversationRow, c["thread_id"]) is None:  # never overwrite newer rows
                s.add(ConversationRow(thread_id=c["thread_id"], title=c["title"], user_id=None,
                                      created_at=_when(c["created_at"]), updated_at=_when(c["updated_at"]),
                                      message_count=c["message_count"]))
            config = {"configurable": {"thread_id": c["thread_id"], "checkpoint_ns": ""}}
            latest = source.get_tuple(config)
            if latest and target.get_tuple(config) is None:
                target.put(config, latest.checkpoint, latest.metadata, latest.checkpoint["channel_versions"])
                copied += 1
    return len(conversations), copied


def verify(skip_chats: bool) -> bool:
    settings = get_settings()
    ok = True
    with closing(sqlite3.connect(settings.manifest_path)) as conn:
        old_files, old_chunks = conn.execute("SELECT COUNT(*), COALESCE(SUM(chunk_count), 0) FROM files").fetchone()
    with session_scope() as s:
        new_files = s.scalar(select(func.count()).select_from(IngestedFileRow))
        new_chunks = s.scalar(select(func.coalesce(func.sum(IngestedFileRow.chunk_count), 0)))
        conversations = s.scalar(select(func.count()).select_from(ConversationRow))
        thread_ids = [t for (t,) in s.execute(select(ConversationRow.thread_id))]

    vectors = index_stats(settings).get("total_vectors")
    print(f"  manifest files:  sqlite {old_files:,}  postgres {new_files:,}")
    print(f"  chunks recorded: sqlite {old_chunks:,}  postgres {new_chunks:,}  pinecone vectors {vectors:,}")
    ok &= old_files == new_files and old_chunks == new_chunks == vectors

    if not skip_chats:
        saver = postgres_checkpointer()
        readable = sum(1 for t in thread_ids
                       if (tup := saver.get_tuple({"configurable": {"thread_id": t, "checkpoint_ns": ""}}))
                       and tup.checkpoint["channel_values"].get("messages"))
        print(f"  conversations:   {conversations} in postgres, {readable} with readable message history")
        ok &= readable == conversations
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-chats", action="store_true", help="don't copy conversations from chat.db")
    args = parser.parse_args()
    settings = get_settings()
    print(f"Target: {get_engine().url.render_as_string(hide_password=True)}")

    print("1. Categories")
    added = seed_categories()
    print(f"  added {len(added)}: {', '.join(added) or '(all already present)'}")

    print("2. Ingestion manifest")
    copied, present = migrate_manifest(settings.manifest_path)
    print(f"  copied {copied:,} file records ({present:,} already in PostgreSQL, left unchanged)")

    if not args.skip_chats:
        print("3. Conversations")
        total, copied = migrate_chats(settings.chat_db_path)
        print(f"  {total} conversations; {copied} checkpoint histories copied (already-present ones skipped)")

    print("4. Verification")
    ok = verify(args.skip_chats)
    print("\nMigration verified." if ok else "\nMISMATCH: check the numbers above before relying on PostgreSQL.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
