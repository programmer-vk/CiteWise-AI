"""Semantic answer cache: reuse an earlier answer when a new question asks for exactly the same information.

Embedding similarity alone is not safe here. Measured with text-embedding-3-small:
  "How many kilos of checked luggage am I allowed?" vs "...of cabin luggage..."     0.897 (different answers)
  "How much does a year of study cost?" vs "What are the annual tuition fees?"         0.610 (same answer)
so no threshold both catches paraphrases and rejects near-misses. A lookup is therefore two-staged:
  1. candidates: cached questions with cosine similarity >= `answer_cache_similarity` (or the same text,
     ignoring case and punctuation), among entries for the same access scope and the same index version;
  2. verification: the fast model must confirm the two questions ask for exactly the same information.
Only a verified (or identical) question is served from the cache.

Entries are keyed by the caller's category scope (users with different access never share answers) and the
index version (any ingestion invalidates every entry); they expire after `answer_cache_ttl_hours`.
"""

import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.engine import Engine

from config.settings import Settings
from src.common.logger import get_logger
from src.db.engine import session_scope
from src.db.models import AnswerCacheRow, IngestedFileRow

log = get_logger(__name__)

MAX_ROWS_SCANNED = 2000          # newest entries compared per lookup (per scope and index version)
VERSION_TTL_SECONDS = 60         # how long the index version is reused before it is read again


class SameQuestion(BaseModel):
    same: bool = Field(description="true only if both questions ask for exactly the same information")


VERIFY_PROMPT = """Two questions were asked to a document assistant. Would the SAME answer be correct for both?
Answer true only if they ask for exactly the same information. Different products, people, places,
amounts, dates, conditions or groups (e.g. checked vs cabin baggage, savings vs current account, seniors vs
everyone) mean false. A different wording of the same request means true.

Question A: {a}
Question B: {b}"""


@dataclass
class CacheHit:
    answer: str
    sources: list[dict]
    question: str            # the cached question that matched
    similarity: float
    verified_by: str         # "identical" or "model"
    entry_id: int


@dataclass
class CacheLookup:
    hit: CacheHit | None
    embedding: list[float] | None    # reused when the new answer is stored after a miss
    version: str


def normalise(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def scope_key(allowed_categories: list[str] | None) -> str:
    """Users share cached answers only when they may read exactly the same categories."""
    return "*" if allowed_categories is None else ",".join(sorted(set(allowed_categories)))


class AnswerCache:
    def __init__(self, settings: Settings, engine: Engine, embedder=None, verifier=None):
        self.settings = settings
        self.engine = engine
        self._embedder = embedder
        self._verifier = verifier
        self._version: tuple[float, str] | None = None
        self._lock = threading.Lock()

    # ---------- dependencies (built on first use) ----------

    @property
    def embedder(self):
        if self._embedder is None:
            from src.ingestion.embeddings.dense import DenseEmbedder

            self._embedder = DenseEmbedder(self.settings)
        return self._embedder

    @property
    def verifier(self):
        if self._verifier is None:
            from src.chat.llm import chat_model

            self._verifier = chat_model(self.settings, fast=True).with_structured_output(SameQuestion)
        return self._verifier

    def index_version(self) -> str:
        """Changes whenever documents are ingested, re-ingested or deleted."""
        with self._lock:
            if self._version and time.monotonic() - self._version[0] < VERSION_TTL_SECONDS:
                return self._version[1]
        with session_scope(self.engine) as session:
            count, latest = session.execute(
                select(func.count(), func.max(IngestedFileRow.updated_at))
                .where(IngestedFileRow.status == "done")).one()
        version = f"{count}:{latest.isoformat() if latest else '-'}"
        with self._lock:
            self._version = (time.monotonic(), version)
        return version

    # ---------- lookup and store ----------

    def lookup(self, question: str, allowed_categories: list[str] | None) -> CacheLookup:
        version = self.index_version()
        scope = scope_key(allowed_categories)
        since = datetime.now(timezone.utc) - timedelta(hours=self.settings.answer_cache_ttl_hours)
        with session_scope(self.engine) as session:
            rows = session.execute(
                select(AnswerCacheRow.id, AnswerCacheRow.question, AnswerCacheRow.question_norm,
                       AnswerCacheRow.embedding, AnswerCacheRow.answer, AnswerCacheRow.sources)
                .where(AnswerCacheRow.scope == scope, AnswerCacheRow.index_version == version,
                       AnswerCacheRow.created_at >= since)
                .order_by(AnswerCacheRow.id.desc()).limit(MAX_ROWS_SCANNED)).all()

        norm = normalise(question)
        for row in rows:  # identical question (ignoring case and punctuation): no model call needed
            if row.question_norm == norm:
                self._touch(row.id)
                return CacheLookup(CacheHit(row.answer, row.sources or [], row.question, 1.0, "identical", row.id),
                                   None, version)

        embedding = self.embedder.embed_query(question)
        if not rows:
            return CacheLookup(None, embedding, version)
        matrix = np.array([r.embedding for r in rows], dtype=np.float32)
        query = np.array(embedding, dtype=np.float32)
        scores = matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query) + 1e-9)
        order = np.argsort(-scores)[: self.settings.answer_cache_max_verify]
        for i in order:
            if scores[i] < self.settings.answer_cache_similarity:
                break
            row = rows[int(i)]
            try:
                verdict = self.verifier.invoke(VERIFY_PROMPT.format(a=question, b=row.question))
            except Exception as exc:  # noqa: BLE001 - a failed check is a miss, never a hit
                log.warning("Cache verification failed: %s", exc)
                break
            if verdict.same:
                self._touch(row.id)
                return CacheLookup(CacheHit(row.answer, row.sources or [], row.question, float(scores[i]),
                                            "model", row.id), embedding, version)
        return CacheLookup(None, embedding, version)

    def store(self, question: str, allowed_categories: list[str] | None, categories: list[str], answer: str,
              sources: list[dict], embedding: list[float] | None, version: str) -> None:
        if embedding is None:
            embedding = self.embedder.embed_query(question)
        with session_scope(self.engine) as session:
            session.add(AnswerCacheRow(scope=scope_key(allowed_categories), categories=sorted(categories or []),
                                       question=question, question_norm=normalise(question),
                                       embedding=[round(float(x), 6) for x in embedding], answer=answer,
                                       sources=sources, index_version=version))

    def _touch(self, entry_id: int) -> None:
        try:
            with session_scope(self.engine) as session:
                session.execute(update(AnswerCacheRow).where(AnswerCacheRow.id == entry_id)
                                .values(hits=AnswerCacheRow.hits + 1, last_hit_at=func.now()))
        except Exception as exc:  # noqa: BLE001 - statistics only
            log.warning("Cache hit not counted: %s", exc)

    def clear(self) -> int:
        with session_scope(self.engine) as session:
            return session.query(AnswerCacheRow).delete()
