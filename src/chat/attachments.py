"""Files attached to a conversation: private context for that conversation only.

An attachment is parsed and chunked like any document, embedded (dense + BM25) into its own
Pinecone namespace (`ATTACHMENT_NAMESPACE`, never searched by normal retrieval) with the
conversation's thread id in the metadata, and recorded in `chat_attachments` with its chunk texts.

When answering:
- small attachments (up to `attachment_full_context_tokens` together) are given to the answer whole,
  so "summarise this file" works;
- larger ones are searched (hybrid + re-rank) within this conversation's attachments only.
"""

from __future__ import annotations  # AttachmentService.list would otherwise shadow list[...] in annotations

import hashlib
import tempfile
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from sqlalchemy import Engine, delete, select

from config.settings import Settings, get_settings
from src.common.logger import get_logger
from src.db.engine import get_engine, session_scope
from src.db.models import ChatAttachmentRow
from src.ingestion.models import Chunk, PreparedFile, SourceFile

log = get_logger(__name__)

CATEGORY = "attachment"  # the category label attachment chunks carry (never a real category)
_LOCATION_KEYS = ("page_start", "page_end", "slide_start", "slide_end")


class AttachmentError(Exception):
    """The file can't be used (no text, unreadable, limit reached). The message is shown to the user."""


@dataclass
class Attachment:
    id: str
    thread_id: str
    filename: str
    size_bytes: int
    chunk_count: int
    token_count: int
    warnings: list[str]
    created_at: datetime | None


def _attachment(row: ChatAttachmentRow) -> Attachment:
    return Attachment(id=row.id, thread_id=row.thread_id, filename=row.filename, size_bytes=row.size_bytes,
                      chunk_count=len(row.chunks or []), token_count=row.token_count,
                      warnings=list(row.warnings or []), created_at=row.created_at)


def prepare_attachment(filename: str, data: bytes) -> PreparedFile:
    """Load and chunk a file with the normal pipeline, outside DATA_DIR."""
    from src.ingestion.prepare import prepare_file

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / filename
        path.write_bytes(data)
        source = SourceFile(path=str(path), rel_path=f"{CATEGORY}/{filename}", category=CATEGORY,
                            file_hash=hashlib.sha256(data).hexdigest())
        return prepare_file(source)


def _document(chunk: dict, filename: str, score: float = 1.0, pinned: bool = False) -> dict:
    """An attachment passage in the shape the chat graph uses for retrieved documents."""
    doc = {"id": chunk["id"], "score": round(float(score), 4), "text": chunk["text"],
           "context": chunk.get("context") or f"[{CATEGORY}] {filename}", "category": CATEGORY,
           "doc_title": chunk.get("doc_title") or filename, "section": chunk.get("section", ""),
           "source_path": f"attached: {filename}", "source_file": filename, "attachment": True, "pinned": pinned}
    doc.update({k: int(chunk[k]) for k in _LOCATION_KEYS if chunk.get(k) is not None})
    return doc


class AttachmentService:
    def __init__(self, settings: Settings | None = None, engine: Engine | None = None, *, preparer=None,
                 dense=None, sparse=None, index=None, searcher=None):
        self.settings = settings or get_settings()
        self.engine = engine or get_engine()
        self._prepare = preparer or prepare_attachment
        self._dense, self._sparse, self._index, self._searcher = dense, sparse, index, searcher

    # Pinecone and OpenAI clients are created on first use, so listing attachments needs neither.
    @property
    def dense(self):
        if self._dense is None:
            from src.ingestion.embeddings.dense import DenseEmbedder

            self._dense = DenseEmbedder(self.settings)
        return self._dense

    @property
    def sparse(self):
        if self._sparse is None:
            from src.ingestion.embeddings.sparse import SparseEncoder

            self._sparse = SparseEncoder.load(self.settings.bm25_params_path)
        return self._sparse

    @property
    def index(self):
        if self._index is None:
            from src.ingestion.vectorstore.index_manager import get_client

            self._index = get_client(self.settings).Index(self.settings.pinecone_index_name)
        return self._index

    @property
    def searcher(self):
        if self._searcher is None:
            from src.retrieval.hybrid_retriever import HybridSearcher

            self._searcher = HybridSearcher(self.settings)
        return self._searcher

    # ---------- records ----------

    def list(self, thread_id: str) -> list[Attachment]:
        with session_scope(self.engine) as s:
            rows = s.scalars(select(ChatAttachmentRow).where(ChatAttachmentRow.thread_id == thread_id)
                             .order_by(ChatAttachmentRow.created_at, ChatAttachmentRow.id))
            return [_attachment(r) for r in rows]

    def _rows(self, thread_id: str) -> list[ChatAttachmentRow]:
        with session_scope(self.engine) as s:
            rows = list(s.scalars(select(ChatAttachmentRow).where(ChatAttachmentRow.thread_id == thread_id)
                                  .order_by(ChatAttachmentRow.created_at, ChatAttachmentRow.id)))
            s.expunge_all()
            return rows

    # ---------- adding and removing ----------

    def add(self, thread_id: str, user_id: int | None, filename: str, data: bytes) -> Attachment:
        if len(self.list(thread_id)) >= self.settings.attachments_per_conversation:
            raise AttachmentError(f"A conversation can have at most {self.settings.attachments_per_conversation} "
                                  "attached files. Remove one first.")
        prepared = self._prepare(filename, data)
        if prepared.error:
            raise AttachmentError(f"'{filename}' could not be read: {prepared.error}")
        if not prepared.chunks:
            raise AttachmentError(f"'{filename}' contains no readable text (a scanned file needs OCR on the server).")

        attachment_id = uuid.uuid4().hex[:16]
        # Ids are per attachment: the same file attached to two conversations must not share vectors.
        chunks = [replace(c, id=f"att-{attachment_id}:{i:04d}",
                          metadata={**c.metadata, "category": CATEGORY, "thread_id": thread_id,
                                    "attachment_id": attachment_id, "source_file": filename,
                                    "source_path": f"attached: {filename}"})
                  for i, c in enumerate(prepared.chunks)]
        self._upsert(chunks)
        stored = [{"id": c.id, "text": c.text, "context": c.metadata.get("context", ""),
                   "doc_title": c.metadata.get("doc_title", ""), "section": c.metadata.get("section_path", ""),
                   **{k: c.metadata[k] for k in _LOCATION_KEYS if k in c.metadata}} for c in chunks]
        try:
            with session_scope(self.engine) as s:
                s.add(ChatAttachmentRow(id=attachment_id, thread_id=thread_id, user_id=user_id, filename=filename,
                                        size_bytes=len(data), token_count=prepared.token_count, chunks=stored,
                                        warnings=list(prepared.warnings)))
        except Exception:
            self._delete_vectors([c.id for c in chunks])  # don't leave orphaned vectors behind
            raise
        log.info("Attached %s to %s: %d chunks, %d tokens", filename, thread_id, len(chunks), prepared.token_count)
        return next(a for a in self.list(thread_id) if a.id == attachment_id)

    def _upsert(self, chunks: list[Chunk]) -> None:
        from src.ingestion.vectorstore.upserter import build_records, upsert_records

        texts = [c.embed_text for c in chunks]
        records = build_records(chunks, self.dense.embed_documents(texts), self.sparse.encode_documents(texts))
        upsert_records(self.index, records, self.settings.attachment_namespace, self.settings.upsert_batch_size)

    def _delete_vectors(self, ids: list[str]) -> None:
        from src.ingestion.vectorstore.upserter import delete_ids

        if ids:
            delete_ids(self.index, ids, self.settings.attachment_namespace)

    def remove(self, thread_id: str, attachment_id: str) -> bool:
        with session_scope(self.engine) as s:
            row = s.get(ChatAttachmentRow, attachment_id)
            if row is None or row.thread_id != thread_id:
                return False
            ids = [c["id"] for c in row.chunks or []]
        self._delete_vectors(ids)
        with session_scope(self.engine) as s:
            s.execute(delete(ChatAttachmentRow).where(ChatAttachmentRow.id == attachment_id))
        return True

    def remove_all(self, thread_id: str) -> None:
        """Delete a conversation's attachments and their vectors (before the conversation is deleted)."""
        ids = [c["id"] for row in self._rows(thread_id) for c in row.chunks or []]
        self._delete_vectors(ids)
        with session_scope(self.engine) as s:
            s.execute(delete(ChatAttachmentRow).where(ChatAttachmentRow.thread_id == thread_id))

    # ---------- answering ----------

    def documents(self, thread_id: str, query: str) -> list[dict]:
        """Passages from this conversation's attachments for a question.

        Small attachments come whole (pinned: they skip relevance grading); larger ones are searched.
        """
        rows = self._rows(thread_id)
        if not rows:
            return []
        budget = self.settings.attachment_full_context_tokens
        docs, searched = [], []
        for row in rows:
            if row.token_count <= budget:
                budget -= row.token_count
                docs += [_document(c, row.filename, pinned=True) for c in row.chunks or []]
            else:
                searched.append(row)
        if searched:
            names = {r.id: r.filename for r in searched}
            hits = self.searcher.search(query, top_k=self.settings.attachment_top_k, alpha=self.settings.hybrid_alpha,
                                        filters={"thread_id": thread_id, "attachment_id": {"$in": list(names)}},
                                        namespace=self.settings.attachment_namespace)
            by_id = {c["id"]: (c, r.filename) for r in searched for c in r.chunks or []}
            for hit in hits:
                if hit.id in by_id:  # trust our own record of the text, not just the index metadata
                    chunk, filename = by_id[hit.id]
                    doc = _document(chunk, filename, score=hit.score)
                    if getattr(hit, "rerank_score", None) is not None:
                        doc["rerank_score"] = round(float(hit.rerank_score), 4)
                    docs.append(doc)
        return docs
