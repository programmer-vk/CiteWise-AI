"""Integration tests against the PostgreSQL test database (skipped when it isn't available)."""

import uuid

import pytest
from langchain_core.messages import HumanMessage
from sqlalchemy.exc import IntegrityError

from src.db.engine import session_scope
from src.db.models import User

from config import Settings, add_category, load_categories_from_db, seed_categories
from src.chat.graph import build_graph
from src.chat.memory.checkpointer import postgres_checkpointer
from src.chat.memory.conversations import ConversationStore
from src.chat.nodes import ChatNodes
from src.ingestion.manifest import Manifest
from src.ingestion.models import SourceFile
from tests.test_chat import REGISTRY, FakeLLM, FakeSearcher

pytestmark = pytest.mark.postgres


def test_manifest_on_postgres(pg):
    manifest = Manifest(pg)
    source = SourceFile(path="p", rel_path="ZX Bank/a.pdf", category="banking", file_hash="a" * 64)
    ids = [f"banking:{'a' * 16}:{i:04d}" for i in range(3)]
    manifest.mark_done(source, ids, 1200, ["warn"])
    assert manifest.get(source.rel_path).chunk_ids == ids          # JSONB round-trip
    assert manifest.current() == {"ZX Bank/a.pdf": ("a" * 64, "banking", "done")}
    assert manifest.summary() == [{"category": "banking", "status": "done", "files": 1, "chunks": 3, "tokens": 1200}]
    manifest.delete(source.rel_path)
    assert manifest.all() == []


def test_categories_on_postgres(pg):
    assert "cv" in seed_categories(pg)
    add_category("mechanical", "Mechanical Docs", "Mechanical engineering", engine=pg)
    registry = load_categories_from_db(pg)
    assert registry.category_for_folder("resumes").loader == "resume"
    assert registry.get("mechanical").folders == ("Mechanical Docs",)


def test_conversations_on_postgres(pg):
    with session_scope(pg) as s:
        alice, bob = User(username="alice", email="a@x.io", password_hash="x"), User(username="bob", email="b@x.io", password_hash="x")
        s.add_all([alice, bob])
        s.flush()
        alice_id, bob_id = alice.id, bob.id
    store = ConversationStore(pg)
    store.create("t1", "First", user_id=alice_id)
    store.create("t2", "Second", user_id=bob_id)
    store.touch("t1", 2)
    assert [c.thread_id for c in store.list()] == ["t1", "t2"]
    assert [c.thread_id for c in store.list(user_id=bob_id)] == ["t2"]
    with pytest.raises(IntegrityError):
        store.create("t3", "Orphan", user_id=999_999)  # owner must exist
    with session_scope(pg) as s:
        s.delete(s.get(User, bob_id))
    assert store.get("t2").user_id is None, "deleting a user keeps their conversation, unowned"


def test_chat_history_survives_restart(pg, pg_url):
    """Two turns through the real graph with PostgresSaver; a fresh saver reads the same history."""
    settings = Settings(_env_file=None, openai_api_key="test", database_url=pg_url)
    thread = f"test-{uuid.uuid4().hex}"
    config = {"configurable": {"thread_id": thread}}
    llm = FakeLLM()
    nodes = ChatNodes(settings, registry=REGISTRY, searcher=FakeSearcher(), answer_llm=llm, fast_llm=llm)

    saver = postgres_checkpointer(settings, max_size=2)
    graph = build_graph(nodes, saver)
    graph.invoke({"messages": [HumanMessage("How many seats?")], "allow_web": True}, config)
    graph.invoke({"messages": [HumanMessage("And the A380?")], "allow_web": True}, config)

    reopened = build_graph(nodes, postgres_checkpointer(settings, max_size=2))
    values = reopened.get_state(config).values
    assert [m.type for m in values["messages"]] == ["human", "ai", "human", "ai"]
    answer_id = values["messages"][-1].id
    assert values["sources"][answer_id][0]["tag"] == "1"
    saver.delete_thread(thread)
    assert reopened.get_state(config).values == {}
