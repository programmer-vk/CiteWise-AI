from types import SimpleNamespace

from config import Settings
from src.chat.nodes import hit_to_document
from src.chat.service import describe_step
from src.retrieval.hybrid_retriever import HybridSearcher, rerank_text

SETTINGS = Settings(_env_file=None, openai_api_key="test", rerank_candidates=5)


class FakeDense:
    def embed_query(self, text):
        return [1.0, 0.0]


class FakeSparse:
    def encode_query(self, text):
        return {"indices": [1], "values": [1.0]}


class FakeIndex:
    def __init__(self, n=5):
        self.n, self.calls = n, []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        matches = [SimpleNamespace(id=f"c:{i}", score=1 - i / 10, metadata={"text": f"text {i}", "context": f"[x] Doc {i}"})
                   for i in range(min(self.n, kwargs["top_k"]))]
        return SimpleNamespace(matches=matches)


class FakeReranker:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def rerank(self, query, texts, top_n):
        self.calls.append((query, texts, top_n))
        if self.fail:
            raise RuntimeError("quota exceeded")
        order = list(reversed(range(len(texts))))[:top_n]          # reverse the hybrid order
        return [(i, 0.9 - rank * 0.1) for rank, i in enumerate(order)]


def searcher(reranker=None, index=None):
    return HybridSearcher(SETTINGS, dense=FakeDense(), sparse=FakeSparse(), index=index or FakeIndex(),
                          reranker=reranker)


def test_rerank_fetches_candidates_and_reorders():
    index, reranker = FakeIndex(), FakeReranker()
    hits = searcher(reranker, index).search("q", top_k=2, categories=["x"])
    assert index.calls[0]["top_k"] == 5, "fetches rerank_candidates, not top_k"
    assert index.calls[0]["filter"] == {"category": {"$in": ["x"]}}
    assert [h.id for h in hits] == ["c:4", "c:3"]
    assert hits.reranked and hits.candidates == 5
    assert hits[0].rerank_score == 0.9 and hits[0].retrieval_score == 1 - 4 / 10
    assert reranker.calls[0][1][0] == "[x] Doc 0\ntext 0", "cross-encoder sees the context header too"


def test_rerank_can_be_skipped_per_call():
    index, reranker = FakeIndex(), FakeReranker()
    hits = searcher(reranker, index).search("q", top_k=2, rerank=False)
    assert index.calls[0]["top_k"] == 2 and reranker.calls == []
    assert [h.id for h in hits] == ["c:0", "c:1"] and not hits.reranked


def test_rerank_failure_falls_back_to_hybrid_order():
    hits = searcher(FakeReranker(fail=True)).search("q", top_k=3)
    assert [h.id for h in hits] == ["c:0", "c:1", "c:2"]
    assert not hits.reranked and hits.candidates == 5


def test_rerank_disabled_in_settings():
    disabled = Settings(_env_file=None, openai_api_key="test", rerank_enabled=False)
    s = HybridSearcher(disabled, dense=FakeDense(), sparse=FakeSparse(), index=FakeIndex())
    assert s.reranker is None
    assert not s.search("q", top_k=2).reranked


def test_rerank_score_reaches_documents_and_status():
    hits = searcher(FakeReranker()).search("q", top_k=1)
    assert hit_to_document(hits[0])["rerank_score"] == 0.9
    assert describe_step("retrieve", {"documents": [{}], "retrieval_info": {"reranked": True, "candidates": 5, "returned": 1}}) \
        == "Re-ranked 5 candidates → top 1 passages"
    assert rerank_text(hits[0]).startswith("[x] Doc 4")
