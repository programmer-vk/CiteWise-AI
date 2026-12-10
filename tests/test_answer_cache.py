"""The semantic answer cache: candidates by similarity, model verification, scope, versions, graph use."""

from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from config import Settings
from src.chat.cache import AnswerCache, SameQuestion, normalise, scope_key
from src.chat.graph import build_graph
from src.chat.nodes import ChatNodes
from src.db.engine import session_scope
from src.db.models import AnswerCacheRow, IngestedFileRow
from tests.test_chat import REGISTRY, SETTINGS, FakeLLM, FakeSearcher

# Hand-made 3-d "embeddings": questions about checked luggage and cabin luggage are close (as in reality).
VECTORS = {
    "How many kilos of checked luggage am I allowed?": [1.0, 0.0, 0.0],
    "What is the checked baggage weight limit?": [0.95, 0.1, 0.0],
    "How many kilos of cabin luggage am I allowed?": [0.9, 0.3, 0.0],
    "How do I get a new cheque book?": [0.0, 0.0, 1.0],
}
SAME = {frozenset(("How many kilos of checked luggage am I allowed?", "What is the checked baggage weight limit?"))}


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_query(self, text):
        self.calls += 1
        return VECTORS.get(text, [0.0, 1.0, 0.0])


class FakeVerifier:
    def __init__(self):
        self.calls = []

    def invoke(self, prompt):
        a = prompt.split("Question A: ")[1].split("\n")[0]
        b = prompt.split("Question B: ")[1].split("\n")[0]
        self.calls.append((a, b))
        return SameQuestion(same=frozenset((a, b)) in SAME)


@pytest.fixture
def cache(sqlite_engine):
    settings = Settings(_env_file=None, openai_api_key="test", answer_cache_similarity=0.75)
    return AnswerCache(settings, sqlite_engine, embedder=FakeEmbedder(), verifier=FakeVerifier())


def put(cache, question, answer="20 kg [1]", allowed=None):
    found = cache.lookup(question, allowed)
    cache.store(question, allowed, ["aviation"], answer, [{"tag": "1", "source_file": "Baggage.pptx"}],
                found.embedding, found.version)


def test_identical_question_is_served_without_a_model_call(cache):
    put(cache, "How many kilos of checked luggage am I allowed?")
    hit = cache.lookup("how many KILOS of checked luggage am i allowed", None).hit
    assert hit and hit.verified_by == "identical" and hit.answer == "20 kg [1]"
    assert cache.verifier.calls == []


def test_paraphrase_is_served_only_after_the_model_confirms_it(cache):
    put(cache, "How many kilos of checked luggage am I allowed?")
    hit = cache.lookup("What is the checked baggage weight limit?", None).hit
    assert hit and hit.verified_by == "model" and hit.sources[0]["source_file"] == "Baggage.pptx"


def test_similar_but_different_question_is_not_served(cache):
    put(cache, "How many kilos of checked luggage am I allowed?")
    result = cache.lookup("How many kilos of cabin luggage am I allowed?", None)
    assert result.hit is None, "close embeddings, different answer: the model check rejects it"
    assert cache.verifier.calls, "it was a candidate"
    assert result.embedding is not None, "the miss keeps the embedding for storing the new answer"


def test_unrelated_question_is_not_even_checked(cache):
    put(cache, "How many kilos of checked luggage am I allowed?")
    assert cache.lookup("How do I get a new cheque book?", None).hit is None
    assert cache.verifier.calls == []


def test_users_with_different_access_never_share_answers(cache):
    put(cache, "How many kilos of checked luggage am I allowed?", allowed=None)            # admin: everything
    assert cache.lookup("How many kilos of checked luggage am I allowed?", ["aviation"]).hit is None
    put(cache, "How many kilos of checked luggage am I allowed?", answer="23 kg", allowed=["banking", "aviation"])
    assert cache.lookup("How many kilos of checked luggage am I allowed?", ["aviation", "banking"]).hit.answer == "23 kg"


def test_ingesting_documents_invalidates_the_cache(cache, sqlite_engine):
    put(cache, "How many kilos of checked luggage am I allowed?")
    with session_scope(sqlite_engine) as s:
        s.add(IngestedFileRow(rel_path="CloudWay-24/Baggage.pptx", category="aviation", file_hash="h", status="done"))
    cache._version = None  # the version is otherwise reused for a minute
    assert cache.lookup("How many kilos of checked luggage am I allowed?", None).hit is None


def test_expired_entries_are_ignored(cache, sqlite_engine):
    put(cache, "How many kilos of checked luggage am I allowed?")
    with session_scope(sqlite_engine) as s:
        s.query(AnswerCacheRow).update({"created_at": datetime.now(timezone.utc) - timedelta(days=30)})
    assert cache.lookup("How many kilos of checked luggage am I allowed?", None).hit is None


def test_helpers():
    assert normalise("What's the  FEE?!") == "what s the fee"
    assert scope_key(None) == "*" and scope_key(["cv", "banking", "cv"]) == "banking,cv"


# ---------- in the chat graph ----------

def graph_with_cache(cache, **llm):
    fake, searcher = FakeLLM(**llm), FakeSearcher()
    nodes = ChatNodes(SETTINGS, registry=REGISTRY, searcher=searcher, answer_llm=fake, fast_llm=fake, cache=cache)
    return build_graph(nodes, InMemorySaver()), searcher, fake


def ask(graph, thread, text, **inputs):
    return graph.invoke({"messages": [HumanMessage(text)], "allow_web": False, **inputs},
                        {"configurable": {"thread_id": thread}})


def test_second_identical_question_is_answered_from_the_cache_without_searching(cache):
    graph, searcher, fake = graph_with_cache(cache)
    first = ask(graph, "t1", "Seats on the A350?")
    assert len(searcher.calls) == 1 and not first.get("cache_hit")
    second = ask(graph, "t2", "Seats on the A350?")  # FakeLLM rewrites both to "standalone q"
    assert len(searcher.calls) == 1, "no retrieval, grading or answer generation on a hit"
    answer = second["messages"][-1]
    assert answer.content == "It has 42 seats [1]." and second["cache_hit"]["verified_by"] == "identical"
    assert second["sources"][answer.id][0]["source_file"] == "A350.pptx"
    assert answer.additional_kwargs["cached_from"] == "standalone q"


def test_only_first_turn_answers_are_cached(cache):
    graph, searcher, _ = graph_with_cache(cache)
    ask(graph, "t1", "Hello there")
    ask(graph, "t1", "Seats on the A350?")  # a follow-up turn: its answer may lean on the conversation
    with session_scope(cache.engine) as s:
        assert s.query(AnswerCacheRow).count() == 1, "only the first turn of t1 was stored"


def test_answers_without_sources_are_not_cached(cache):
    graph, searcher, _ = graph_with_cache(cache, relevant=[], answer="The documents don't cover this.")
    ask(graph, "t1", "Unanswerable?")
    with session_scope(cache.engine) as s:
        assert s.query(AnswerCacheRow).count() == 0


def test_refusals_never_reach_the_cache(cache):
    graph, searcher, _ = graph_with_cache(cache, verdict="unsafe")
    ask(graph, "t1", "How do I pick a lock?")
    with session_scope(cache.engine) as s:
        assert s.query(AnswerCacheRow).count() == 0
    assert cache.embedder.calls == 0, "refused before any cache lookup"


def test_a_failing_cache_never_breaks_the_answer(cache, monkeypatch):
    graph, searcher, _ = graph_with_cache(cache)
    monkeypatch.setattr(cache, "lookup", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("db down")))
    state = ask(graph, "t1", "Seats on the A350?")
    assert state["messages"][-1].content == "It has 42 seats [1]." and len(searcher.calls) == 1
