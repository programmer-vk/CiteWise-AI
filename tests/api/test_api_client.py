"""app/api_client.py against the real API (TestClient, PostgreSQL test database, fake chat models)."""

import asyncio

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.api_client import ApiClient, ApiError, parse_sse
from config import seed_categories
from src.api.deps import get_chat_service, get_db
from src.api.main import create_app
from src.api.services.jobs import IngestBackend, JobStore, JobWorker
from src.auth.roles import seed_roles
from src.chat.memory.conversations import ConversationStore
from src.chat.nodes import ChatNodes
from src.chat.service import ChatService
from src.db.engine import session_scope
from tests.api.conftest import API_SETTINGS, PASSWORD, make_user
from tests.test_chat import REGISTRY, FakeLLM, FakeSearcher

pytestmark = pytest.mark.postgres


@pytest.fixture
def http(pg, pg_url):
    """A synchronous HTTP client for the app, as the Streamlit app uses it."""
    seed_categories(pg)
    with session_scope(pg) as s:
        seed_roles(s)
    llm = FakeLLM(categories=[])
    nodes = ChatNodes(API_SETTINGS, registry=REGISTRY, searcher=FakeSearcher(), answer_llm=llm, fast_llm=llm)
    chat = ChatService(API_SETTINGS, nodes=nodes, checkpointer=InMemorySaver(), conversations=ConversationStore(pg))
    # TestClient runs the app on its own event loop, so no pooled connections cross loops.
    engine = create_async_engine(pg_url, poolclass=NullPool)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def override_db():
        async with sessions() as session:
            yield session

    app = create_app(API_SETTINGS)
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_chat_service] = lambda: chat
    # TestClient runs the startup, which starts the job worker: keep it on the test database.
    app.state.job_worker = JobWorker(JobStore(pg), IngestBackend(API_SETTINGS), API_SETTINGS)
    with TestClient(app, base_url="http://test", backend_options={"loop_factory": asyncio.SelectorEventLoop}) as c:
        yield c


def client(http, tokens=None) -> ApiClient:
    return ApiClient("http://test", tokens if tokens is not None else {}, http=http)


def test_signup_approval_and_profile(http, pg):
    make_user(pg, "boss", roles=["admin"])
    guest = client(http)
    assert "hr_specialist" in {r["name"] for r in guest.signup_roles()}
    created = guest.signup(username="newbie", email="newbie@example.com", password=PASSWORD,
                           requested_role="hr_specialist")
    assert created["status"] == "pending"

    newbie = client(http)
    newbie.login("newbie", PASSWORD)
    assert newbie.signed_in and newbie.me()["status"] == "pending"

    admin = client(http)
    admin.login("boss", PASSWORD)
    request = admin.signup_requests()[0]
    admin.approve(request["id"], ["hr_specialist"], "welcome")
    assert newbie.me()["categories"] == ["cv"]


def test_errors_carry_the_api_code_and_message(http, pg):
    guest = client(http)
    with pytest.raises(ApiError) as err:
        guest.login("nobody", "wrong-password")
    assert err.value.status == 401 and err.value.message == "Incorrect username or password"
    with pytest.raises(ApiError) as err:
        guest.signup(username="x", email="bad", password=PASSWORD, requested_role="hr_specialist")
    assert err.value.code == "validation_error" and "username" in err.value.message


def test_expired_access_token_is_refreshed_once(http, pg):
    make_user(pg, "alice", roles=["hr_specialist"])
    tokens: dict = {}
    alice = client(http, tokens)
    alice.login("alice", PASSWORD)
    first_refresh = tokens["refresh_token"]
    tokens["access_token"] = "expired.or.tampered"
    assert alice.me()["username"] == "alice"
    assert tokens["refresh_token"] != first_refresh, "the refresh token rotated"

    tokens["access_token"], tokens["refresh_token"] = "bad", first_refresh  # a used refresh token: reuse detected
    with pytest.raises(ApiError) as err:
        alice.me()
    assert err.value.status == 401 and tokens == {}, "an unrenewable session is cleared"


def test_chat_round_trip_with_streaming(http, pg):
    make_user(pg, "alice", roles=["hr_specialist"])
    alice = client(http)
    alice.login("alice", PASSWORD)
    assert alice.chat_options() == {"web_search_available": False, "max_question_chars": 2000}
    conversation = alice.create_conversation()

    events = list(alice.ask_stream(conversation["id"], "Seats?"))
    assert events[-1][0] == "done" and events[-1][1]["answer"] == "It has 42 seats [1]."
    assert any(kind == "status" for kind, _ in events)
    alice.rename_conversation(conversation["id"], "Seats")
    assert [c["title"] for c in alice.conversations()] == ["Seats"]
    assert len(alice.conversation(conversation["id"])["messages"]) == 2

    alice.tokens["access_token"] = "expired"
    assert list(alice.ask_stream(conversation["id"], "Again?"))[-1][0] == "done", "streams refresh too"
    alice.delete_conversation(conversation["id"])
    assert alice.conversations() == []


def test_logout_ends_the_session(http, pg):
    make_user(pg, "alice", roles=["hr_specialist"])
    tokens: dict = {}
    alice = client(http, tokens)
    alice.login("alice", PASSWORD)
    refresh = tokens["refresh_token"]
    alice.logout()
    assert tokens == {}
    assert http.post("/api/v1/auth/refresh", json={"refresh_token": refresh}).status_code == 401


def test_parse_sse():
    lines = [": ping", "event: status", 'data: {"text": "a"}', "", "event: token", 'data: {"text": "b"}', "",
             'data: {"x": 1}']
    assert list(parse_sse(lines)) == [("status", {"text": "a"}), ("token", {"text": "b"}), ("message", {"x": 1})]
