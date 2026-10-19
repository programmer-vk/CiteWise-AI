"""List of conversations for the history sidebar (table `conversations`).

Messages themselves live in the LangGraph checkpointer.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import Engine, delete, select, update

from src.db.engine import get_engine, session_scope
from src.db.models import ConversationRow

DEFAULT_TITLE = "New chat"  # replaced by a generated title after the first answer


@dataclass
class Conversation:
    thread_id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int
    user_id: int | None = None


def _conversation(row: ConversationRow) -> Conversation:
    return Conversation(
        thread_id=row.thread_id, title=row.title, message_count=row.message_count, user_id=row.user_id,
        created_at=row.created_at.isoformat(timespec="seconds") if row.created_at else "",
        updated_at=row.updated_at.isoformat(timespec="seconds") if row.updated_at else "",
    )


class ConversationStore:
    def __init__(self, engine: Engine | None = None):
        self.engine = engine or get_engine()

    def get(self, thread_id: str) -> Conversation | None:
        with session_scope(self.engine) as s:
            row = s.get(ConversationRow, thread_id)
            return _conversation(row) if row else None

    def list(self, user_id: int | None = None) -> list[Conversation]:
        query = select(ConversationRow).order_by(ConversationRow.updated_at.desc())
        if user_id is not None:
            query = query.where(ConversationRow.user_id == user_id)
        with session_scope(self.engine) as s:
            return [_conversation(r) for r in s.scalars(query)]

    def create(self, thread_id: str, title: str, user_id: int | None = None) -> None:
        now = datetime.now(timezone.utc)
        with session_scope(self.engine) as s:
            if s.get(ConversationRow, thread_id) is None:
                s.add(ConversationRow(thread_id=thread_id, title=title[:120], user_id=user_id,
                                      created_at=now, updated_at=now))

    def touch(self, thread_id: str, message_count: int) -> None:
        with session_scope(self.engine) as s:
            s.execute(update(ConversationRow).where(ConversationRow.thread_id == thread_id)
                      .values(updated_at=datetime.now(timezone.utc), message_count=message_count))

    def rename(self, thread_id: str, title: str) -> None:
        title = " ".join(title.split())[:80]
        if not title:
            raise ValueError("Title cannot be empty")
        with session_scope(self.engine) as s:
            s.execute(update(ConversationRow).where(ConversationRow.thread_id == thread_id).values(title=title))

    def delete(self, thread_id: str) -> None:
        with session_scope(self.engine) as s:
            s.execute(delete(ConversationRow).where(ConversationRow.thread_id == thread_id))
