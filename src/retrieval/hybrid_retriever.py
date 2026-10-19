"""Hybrid (dense + BM25) search against the single Pinecone index, with optional re-ranking.

alpha = 1.0 is pure semantic search, 0.0 pure keyword search. Pinecone scores a
sparse-dense record by dot product, so weighting is done by scaling the query vectors.

With re-ranking on, `rerank_candidates` hits are fetched and a cross-encoder re-orders
them before the top `top_k` are returned.
"""

from dataclasses import dataclass, replace

from config.settings import Settings, get_settings
from src.common.logger import get_logger
from src.common.tracing import traceable
from src.ingestion.embeddings.dense import DenseEmbedder
from src.ingestion.embeddings.sparse import SparseEncoder
from src.ingestion.vectorstore.index_manager import get_client

log = get_logger(__name__)


@dataclass(frozen=True)
class SearchHit:
    id: str
    score: float                        # rerank score when re-ranked, otherwise the hybrid score
    text: str
    metadata: dict
    retrieval_score: float | None = None
    rerank_score: float | None = None


class SearchResults(list):
    """A list of SearchHit that also says how it was produced."""

    def __init__(self, hits=(), candidates: int = 0, reranked: bool = False):
        super().__init__(hits)
        self.candidates = candidates
        self.reranked = reranked


def weight_query(dense: list[float], sparse: dict, alpha: float) -> tuple[list[float], dict]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    return (
        [v * alpha for v in dense],
        {"indices": sparse["indices"], "values": [v * (1 - alpha) for v in sparse["values"]]},
    )


def rerank_text(hit: SearchHit) -> str:
    """What the cross-encoder reads: the chunk's context header plus its text."""
    context = hit.metadata.get("context", "")
    return f"{context}\n{hit.text}" if context else hit.text


def _trace_hits(results: SearchResults) -> dict:
    return {
        "reranked": results.reranked,
        "candidates": results.candidates,
        "documents": [
            {"id": h.id, "score": round(h.score, 4), "retrieval_score": h.retrieval_score,
             "source": h.metadata.get("source_path"), "context": h.metadata.get("context")}
            for h in results
        ],
    }


class HybridSearcher:
    def __init__(self, settings: Settings | None = None, dense=None, sparse=None, index=None, reranker=None):
        self.settings = settings or get_settings()
        self.dense = dense or DenseEmbedder(self.settings)
        self.sparse = sparse or SparseEncoder.load(self.settings.bm25_params_path)
        self.index = index or get_client(self.settings).Index(self.settings.pinecone_index_name)
        if reranker is None and self.settings.rerank_enabled:
            from src.retrieval.reranker import PineconeReranker

            reranker = PineconeReranker(self.settings)
        self.reranker = reranker

    def _query(self, query: str, top_k: int, alpha: float, metadata_filter: dict | None,
               namespace: str | None = None) -> list[SearchHit]:
        dense, sparse = weight_query(self.dense.embed_query(query), self.sparse.encode_query(query), alpha)
        kwargs = {
            "vector": dense,
            "top_k": top_k,
            "include_metadata": True,
            "namespace": namespace or self.settings.pinecone_namespace,
            "filter": metadata_filter or None,
        }
        if sparse["indices"]:
            kwargs["sparse_vector"] = sparse
        response = self.index.query(**kwargs)
        return [
            SearchHit(m.id, m.score, (m.metadata or {}).get("text", ""), m.metadata or {}, retrieval_score=m.score)
            for m in response.matches
        ]

    def _rerank(self, query: str, hits: list[SearchHit], top_k: int) -> SearchResults | None:
        try:
            ranking = self.reranker.rerank(query, [rerank_text(h) for h in hits], top_k)
        except Exception as exc:  # noqa: BLE001 - keep searching without re-ranking
            log.warning("Re-ranking failed, using hybrid order: %s", exc)
            return None
        reranked = [replace(hits[i], score=score, rerank_score=score) for i, score in ranking if 0 <= i < len(hits)]
        return SearchResults(reranked, candidates=len(hits), reranked=True)

    @traceable(name="hybrid_search", run_type="retriever",
               process_inputs=lambda i: {k: i.get(k) for k in ("query", "top_k", "alpha", "categories", "rerank")},
               process_outputs=_trace_hits)
    def search(self, query: str, top_k: int = 5, alpha: float | None = None,
               categories: list[str] | None = None, filters: dict | None = None,
               rerank: bool | None = None, namespace: str | None = None) -> SearchResults:
        """`namespace` defaults to the main document namespace (chat attachments use their own)."""
        alpha = self.settings.hybrid_alpha if alpha is None else alpha
        metadata_filter = dict(filters or {})
        if categories:
            metadata_filter["category"] = {"$in": list(categories)}

        use_rerank = self.reranker is not None and rerank is not False
        fetch = max(top_k, self.settings.rerank_candidates) if use_rerank else top_k
        hits = self._query(query, fetch, alpha, metadata_filter, namespace)

        if use_rerank and len(hits) > 1:
            reranked = self._rerank(query, hits, top_k)
            if reranked is not None:
                return reranked
        return SearchResults(hits[:top_k], candidates=len(hits), reranked=False)
