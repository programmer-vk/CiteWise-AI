"""Evaluation runs in the database, usage events and the spending summary (SQLite, no network)."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from config import Settings
from src.chat.memory.conversations import ConversationStore
from src.chat.nodes import ChatNodes
from src.common.pricing import Pricing, Usage
from src.common.usage_log import UsageLog
from src.db.engine import session_scope
from src.db.models import EvalResultRow, UsageEvent, User
from src.evaluation.dataset import EvalDataset, EvalQuestion
from src.evaluation.evaluate import run_evaluation
from src.evaluation.report import DbRunStore, FileRunStore
from tests.test_chat import REGISTRY, SETTINGS, FakeLLM, FakeSearcher
from tests.test_evaluation import NOT_IN_DOCS_Q, FakeJudge, runner

PRICING = Pricing(models={"gpt-4.1-mini": {"input": 0.4, "output": 1.6},
                          "text-embedding-3-small": {"input": 0.02, "output": 0}},
                  units={"pinecone_rerank": 0.002, "tavily_search": 0.008})


def usage(input_tokens=1_000_000, model="gpt-4.1-mini", free=False) -> Usage:
    u = Usage()
    u.add_tokens(model, input_tokens, 0, free=free)
    return u


# ---------- run store ----------

def sample_run(store) -> dict:
    run = store.new({"chat_model": "gpt-4.1-mini"}, ["q1", "q2"], options={"use_judge": False}, started_by=None)
    run["results"]["q1"] = {"question": "Q1?", "behaviour": "answer", "category": "banking",
                            "answer": {"answer": "A"}, "score": {"passed": True}}
    run["summary"] = {"cost_usd": {"system": 0.01, "judge": 0.02}}
    store.save(run)
    return run


def test_db_run_store_round_trips_and_updates_results_in_place(sqlite_engine):
    store = DbRunStore(sqlite_engine)
    run = sample_run(store)
    run["results"]["q1"]["score"]["passed"] = False
    run["results"]["q2"] = {"question": "Q2?", "behaviour": "refuse", "category": None, "score": None}
    run["status"], run["paused_reason"] = "paused_quota", "gemini: quota"
    store.save(run)

    loaded = store.load(run["id"])
    assert loaded["status"] == "paused_quota" and loaded["paused_reason"] == "gemini: quota"
    assert loaded["results"]["q1"]["score"]["passed"] is False and loaded["results"]["q2"]["behaviour"] == "refuse"
    assert loaded["options"] == {"use_judge": False} and loaded["config"]["chat_model"] == "gpt-4.1-mini"
    with session_scope(sqlite_engine) as session:
        rows = session.scalars(select(EvalResultRow)).all()
        assert len(rows) == 2, "results are updated, not duplicated"
    listed = store.list()
    assert [r["id"] for r in listed] == [run["id"]] and "results" not in listed[0]
    with pytest.raises(KeyError):
        store.load("missing")


def test_json_runs_import_into_the_database(sqlite_engine, tmp_path):
    files = FileRunStore(tmp_path)
    run = sample_run(files)
    run["started_at"] = "2026-12-10T13:45:34+0530"  # format of runs saved before ISO timestamps
    files.save(run)
    db = DbRunStore(sqlite_engine)
    db.save(files.load(run["id"]))
    assert db.load(run["id"])["results"]["q1"]["answer"] == {"answer": "A"}


def test_evaluation_saves_to_the_database_and_records_usage(sqlite_engine, tmp_path):
    settings = Settings(_env_file=None, openai_api_key="test", artifacts_dir=tmp_path)
    store, log = DbRunStore(sqlite_engine), UsageLog(sqlite_engine, PRICING)
    r = runner(relevant=[], answer="The documents don't cover this.")
    run = asyncio.run(run_evaluation(settings, EvalDataset(questions=[NOT_IN_DOCS_Q]), store, runner=r,
                                     judge=FakeJudge(), usage_log=log))
    assert store.load(run["id"])["status"] == "completed"
    with session_scope(sqlite_engine) as session:
        kinds = [e.kind for e in session.scalars(select(UsageEvent))]
    assert kinds == ["eval"], "one event per answered question (the fake judge used no tokens)"


# ---------- usage log ----------

def test_usage_log_records_cost_and_skips_empty_usage(sqlite_engine):
    log = UsageLog(sqlite_engine, PRICING)
    assert log.record("chat", usage(), thread_id="t1") == pytest.approx(0.4)
    assert log.record("chat", Usage()) == 0.0
    unknown = Usage()
    unknown.add_tokens("mystery-model", 10, 10)
    assert log.record("chat", unknown) == 0.0, "an unpriced model is recorded at zero, not dropped"
    with session_scope(sqlite_engine) as session:
        assert session.query(UsageEvent).count() == 2


def test_usage_summary_totals_projection_and_breakdowns(sqlite_engine):
    with session_scope(sqlite_engine) as session:
        session.add(User(username="alice", email="a@example.com", password_hash="x", status="active"))
    with session_scope(sqlite_engine) as session:
        alice = session.scalars(select(User)).one().id
    log = UsageLog(sqlite_engine, PRICING)
    log.record("chat", usage(), user_id=alice)
    log.record("chat", usage(), user_id=alice)
    log.record("eval", usage(500_000))
    log.record("eval_judge", usage(9_000_000, model="gemini-flash-latest", free=True))
    with session_scope(sqlite_engine) as session:  # an old event outside the window
        session.add(UsageEvent(kind="chat", cost_usd=5.0, usage={},
                               created_at=datetime.now(timezone.utc) - timedelta(days=40)))

    summary = log.summary(days=30)
    assert summary["total_usd"] == pytest.approx(1.0)
    assert summary["projected_month_usd"] == pytest.approx(1.0)
    assert summary["chat_turns"] == 2 and summary["cost_per_chat_turn_usd"] == pytest.approx(0.4)
    assert summary["by_kind"]["eval_judge"] == {"events": 1, "cost_usd": 0.0}
    assert summary["by_model"]["gemini-flash-latest"]["cost_usd"] == 0.0
    assert summary["by_model"]["gpt-4.1-mini"]["input_tokens"] == 2_500_000
    assert "by_user" not in summary
    assert log.summary(days=30, include_users=True)["by_user"] == {"alice": pytest.approx(0.8)}


# ---------- chat turns ----------

def test_each_chat_turn_records_one_usage_event(sqlite_engine):
    from src.chat.service import ChatService

    llm = FakeLLM(categories=[])
    nodes = ChatNodes(SETTINGS, registry=REGISTRY, searcher=FakeSearcher(), answer_llm=llm, fast_llm=llm)
    service = ChatService(SETTINGS, nodes=nodes, checkpointer=InMemorySaver(),
                          conversations=ConversationStore(sqlite_engine), usage_log=UsageLog(sqlite_engine, PRICING))
    conv = service.create_conversation()
    list(service.ask(conv.thread_id, "Seats?"))
    list(service.ask(conv.thread_id, "And business class?"))
    with session_scope(sqlite_engine) as session:
        events = session.scalars(select(UsageEvent)).all()
        assert [e.kind for e in events] == ["chat", "chat"]
        assert all(e.thread_id == conv.thread_id for e in events)
        assert events[0].usage["tokens"]["text-embedding-3-small"]["input"] > 0, "query embeddings are counted"
