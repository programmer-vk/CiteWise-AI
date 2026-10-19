"""Pinecone hosted re-ranking: a cross-encoder scores each (query, passage) pair together."""

from config.settings import Settings, get_settings
from src.common.tracing import traceable
from src.common.utils import api_retry
from src.ingestion.vectorstore.index_manager import get_client


class PineconeReranker:
    def __init__(self, settings: Settings | None = None, client=None):
        settings = settings or get_settings()
        self.model = settings.rerank_model
        self._pc = client or get_client(settings)

    @traceable(name="rerank", run_type="tool",
               process_inputs=lambda i: {"query": i["query"], "passages": len(i["texts"]), "top_n": i["top_n"]},
               process_outputs=lambda o: {"ranking": o})
    @api_retry(attempts=3)
    def rerank(self, query: str, texts: list[str], top_n: int) -> list[tuple[int, float]]:
        """Return (index into texts, relevance score 0-1), best first, at most top_n items."""
        result = self._pc.inference.rerank(
            model=self.model,
            query=query,
            documents=[{"id": str(i), "text": t} for i, t in enumerate(texts)],
            rank_fields=["text"],
            top_n=min(top_n, len(texts)),
            return_documents=False,
            parameters={"truncate": "END"},
        )
        return [(item.index, float(item.score)) for item in result.data]
