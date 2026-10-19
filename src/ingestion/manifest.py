"""Record of what is in Pinecone, per source file (table `ingested_files`).

Pinecone serverless cannot delete by metadata, so the chunk ids stored here are what
lets us replace a changed file or remove a deleted one.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import Engine, delete, func, select

from src.db.engine import get_engine, session_scope
from src.db.models import IngestedFileRow
from src.ingestion.models import SourceFile


@dataclass
class FileRecord:
    rel_path: str
    category: str
    file_hash: str
    status: str
    chunk_count: int
    token_count: int
    chunk_ids: list[str]
    warnings: list[str]
    error: str | None
    updated_at: str  # ISO timestamp


def _record(row: IngestedFileRow) -> FileRecord:
    return FileRecord(
        rel_path=row.rel_path, category=row.category, file_hash=row.file_hash, status=row.status,
        chunk_count=row.chunk_count, token_count=row.token_count, chunk_ids=list(row.chunk_ids or []),
        warnings=list(row.warnings or []), error=row.error,
        updated_at=row.updated_at.isoformat(timespec="seconds") if row.updated_at else "",
    )


class Manifest:
    def __init__(self, engine: Engine | None = None):
        self.engine = engine or get_engine()

    def get(self, rel_path: str) -> FileRecord | None:
        with session_scope(self.engine) as s:
            row = s.get(IngestedFileRow, rel_path)
            return _record(row) if row else None

    def all(self) -> list[FileRecord]:
        with session_scope(self.engine) as s:
            rows = s.scalars(select(IngestedFileRow).order_by(IngestedFileRow.category, IngestedFileRow.rel_path))
            return [_record(r) for r in rows]

    def current(self) -> dict[str, tuple[str, str, str]]:
        """rel_path -> (file_hash, category, status) for every file, in one query."""
        with session_scope(self.engine) as s:
            rows = s.execute(select(IngestedFileRow.rel_path, IngestedFileRow.file_hash,
                                    IngestedFileRow.category, IngestedFileRow.status))
            return {path: (h, cat, status) for path, h, cat, status in rows}

    @staticmethod
    def matches(source: SourceFile, state: tuple[str, str, str] | None) -> bool:
        return bool(state and state == (source.file_hash, source.category, "done"))

    def is_current(self, source: SourceFile) -> bool:
        record = self.get(source.rel_path)
        state = (record.file_hash, record.category, record.status) if record else None
        return self.matches(source, state)

    def mark_done(self, source: SourceFile, chunk_ids: list[str], token_count: int, warnings: list[str]) -> None:
        self._upsert(source, "done", chunk_ids, token_count, warnings, None)

    def mark_failed(self, source: SourceFile, error: str, keep_chunk_ids: list[str] | None = None) -> None:
        # Keep the ids of any previous successful version: those vectors are still in Pinecone.
        self._upsert(source, "failed", keep_chunk_ids or [], 0, [], error)

    def _upsert(self, source, status, chunk_ids, token_count, warnings, error) -> None:
        with session_scope(self.engine) as s:
            s.merge(IngestedFileRow(
                rel_path=source.rel_path, category=source.category, file_hash=source.file_hash, status=status,
                chunk_count=len(chunk_ids), token_count=token_count, chunk_ids=list(chunk_ids),
                warnings=list(warnings), error=error, updated_at=datetime.now(timezone.utc),
            ))

    def delete(self, rel_path: str) -> None:
        with session_scope(self.engine) as s:
            s.execute(delete(IngestedFileRow).where(IngestedFileRow.rel_path == rel_path))

    def summary(self) -> list[dict]:
        with session_scope(self.engine) as s:
            rows = s.execute(
                select(IngestedFileRow.category, IngestedFileRow.status, func.count().label("files"),
                       func.sum(IngestedFileRow.chunk_count).label("chunks"),
                       func.sum(IngestedFileRow.token_count).label("tokens"))
                .group_by(IngestedFileRow.category, IngestedFileRow.status)
                .order_by(IngestedFileRow.category, IngestedFileRow.status)
            )
            return [dict(r._mapping) for r in rows]
