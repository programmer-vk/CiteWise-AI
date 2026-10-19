"""Chat endpoints on the PostgreSQL test database, with fake models and a fake searcher (no network)."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.chat.memory.conversations import ConversationStore
from src.chat.nodes import ChatNodes
from src.chat.service import ChatService
from tests.api.conftest import API_SETTINGS, P, bearer, login, make_user
from tests.test_attachments import MEMO
from tests.test_attachments import make_service as make_attachment_service
from tests.test_chat import REGISTRY, FakeLLM, FakeSearcher

pytestmark = [pytest.mark.anyio, pytest.mark.postgres]


class FailingSearcher(FakeSearcher):
    def search(self, *args, **kwargs):
        raise RuntimeError("secret internal detail")


@pytest.fixture
def chat_factory(make_api, pg):
    """chat_factory(llm=..., searcher=..., settings=...) -> (client, searcher)."""

    async def factory(llm=None, searcher=None, settings=API_SETTINGS, **attachment_settings):
        llm, searcher = llm or FakeLLM(categories=[]), searcher or FakeSearcher()
        nodes = ChatNodes(settings, registry=REGISTRY, searcher=searcher, answer_llm=llm, fast_llm=llm)
        attachments, index, _ = make_attachment_service(pg, **attachment_settings)  # fakes: no OpenAI or Pinecone
        service = ChatService(settings, nodes=nodes, checkpointer=InMemorySaver(), conversations=ConversationStore(pg),
                              attachments=attachments)
        factory.index = index
        return await make_api(settings, chat=service), searcher

    return factory


async def signed_in(api, pg, username, roles=(), status="active") -> dict:
    make_user(pg, username, roles=roles, status=status)
    return bearer(await login(api, username))


async def new_conversation(api, headers, **body) -> str:
    r = await api.post(f"{P}/chat/conversations", json=body, headers=headers)
    assert r.status_code == 201, r.json()
    return r.json()["id"]


async def ask(api, headers, thread_id, content="How many seats?"):
    return await api.post(f"{P}/chat/conversations/{thread_id}/messages", json={"content": content}, headers=headers)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if not line.startswith(":"))
        if "event" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


# ---------- access ----------

async def test_pending_user_cannot_chat(chat_factory, pg):
    api, _ = await chat_factory()
    headers = await signed_in(api, pg, "waiting", status="pending")
    r = await api.post(f"{P}/chat/conversations", json={}, headers=headers)
    assert r.status_code == 403 and r.json()["error"]["code"] == "pending_approval"


async def test_hr_specialist_searches_only_resumes(chat_factory, pg):
    api, searcher = await chat_factory()
    headers = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])
    thread_id = await new_conversation(api, headers)

    r = await ask(api, headers, thread_id)
    assert r.status_code == 200, r.json()
    body = r.json()
    assert searcher.calls == [("standalone q", ["cv"])], "the Pinecone filter is exactly the user's categories"
    assert body["answer"] == "It has 42 seats [1]." and [s["tag"] for s in body["sources"]] == ["1"]
    assert body["sources"][0]["source_file"] == "A350.pptx" and body["steps"]
    assert body["conversation"]["message_count"] == 2 and body["conversation"]["title"] != "New chat"


async def test_question_about_unreadable_category_gets_no_access_reply(chat_factory, pg):
    api, searcher = await chat_factory(llm=FakeLLM(categories=["cv"]))
    headers = await signed_in(api, pg, "engineer", roles=["technical_specialist"])
    r = await ask(api, headers, await new_conversation(api, headers), "Find Python developers")
    assert r.status_code == 200
    assert "doesn't have access" in r.json()["answer"] and r.json()["sources"] == []
    assert searcher.calls == []


async def test_admin_searches_every_category(chat_factory, pg):
    api, searcher = await chat_factory()
    headers = await signed_in(api, pg, "boss", roles=["admin"])
    await ask(api, headers, await new_conversation(api, headers))
    assert searcher.calls == [("standalone q", None)]


async def test_api_key_narrows_chat_categories(chat_factory, pg):
    api, searcher = await chat_factory()
    headers = await signed_in(api, pg, "boss", roles=["admin"])
    key = (await api.post(f"{P}/me/api-keys", json={"name": "bank bot", "categories": ["banking"]},
                          headers=headers)).json()["key"]
    key_headers = {"X-API-Key": key}
    await ask(api, key_headers, await new_conversation(api, key_headers))
    assert searcher.calls == [("standalone q", ["banking"])]


# ---------- ownership ----------

async def test_conversations_are_visible_only_to_their_owner(chat_factory, pg):
    api, _ = await chat_factory()
    alice = await signed_in(api, pg, "alice", roles=["hr_specialist"])
    bob = await signed_in(api, pg, "bob", roles=["hr_specialist"])
    thread_id = await new_conversation(api, alice, title="Alice's chat")

    url = f"{P}/chat/conversations/{thread_id}"
    for r in (await api.get(url, headers=bob), await api.patch(url, json={"title": "mine"}, headers=bob),
              await api.delete(url, headers=bob), await ask(api, bob, thread_id),
              await api.post(f"{url}/messages/stream", json={"content": "hi"}, headers=bob)):
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert (await api.get(f"{P}/chat/conversations", headers=bob)).json() == []
    assert [c["title"] for c in (await api.get(f"{P}/chat/conversations", headers=alice)).json()] == ["Alice's chat"]
    assert (await api.get(f"{P}/chat/conversations/unknown", headers=alice)).status_code == 404


async def test_history_rename_and_delete(chat_factory, pg):
    api, _ = await chat_factory()
    headers = await signed_in(api, pg, "alice", roles=["hr_specialist"])
    thread_id = await new_conversation(api, headers, title="Seats")
    await ask(api, headers, thread_id)
    url = f"{P}/chat/conversations/{thread_id}"

    detail = (await api.get(url, headers=headers)).json()
    assert detail["title"] == "Seats", "a title given at creation is kept"
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    assert detail["messages"][1]["sources"][0]["tag"] == "1"

    renamed = await api.patch(url, json={"title": "  A350   seats "}, headers=headers)
    assert renamed.status_code == 200 and renamed.json()["title"] == "A350 seats"
    assert (await api.delete(url, headers=headers)).status_code == 204
    assert (await api.get(url, headers=headers)).status_code == 404


# ---------- streaming and failures ----------

async def test_stream_sends_status_then_done(chat_factory, pg):
    api, _ = await chat_factory()
    headers = await signed_in(api, pg, "alice", roles=["hr_specialist"])
    thread_id = await new_conversation(api, headers)
    r = await api.post(f"{P}/chat/conversations/{thread_id}/messages/stream", json={"content": "Seats?"},
                       headers=headers)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "done" and "status" in kinds and set(kinds) <= {"status", "token", "done"}
    done = events[-1][1]
    assert done["answer"] == "It has 42 seats [1]." and done["sources"][0]["tag"] == "1"
    assert done["conversation"]["id"] == thread_id and done["conversation"]["message_count"] == 2
    assert all("text" in data for kind, data in events if kind == "status")


async def test_failures_are_reported_without_internal_details(chat_factory, pg):
    api, _ = await chat_factory(searcher=FailingSearcher())
    headers = await signed_in(api, pg, "alice", roles=["hr_specialist"])
    thread_id = await new_conversation(api, headers)

    r = await ask(api, headers, thread_id)
    assert r.status_code == 502 and r.json()["error"]["code"] == "chat_failed"
    assert "secret" not in r.text

    r = await api.post(f"{P}/chat/conversations/{thread_id}/messages/stream", json={"content": "Seats?"},
                       headers=headers)
    kind, data = parse_sse(r.text)[-1]
    assert kind == "error" and data["code"] == "chat_failed" and data["request_id"]
    assert "secret" not in r.text


async def test_chat_rate_limit(chat_factory, pg):
    api, _ = await chat_factory(settings=API_SETTINGS.model_copy(update={"rate_limit_chat": "1/minute"}))
    headers = await signed_in(api, pg, "alice", roles=["hr_specialist"])
    thread_id = await new_conversation(api, headers)
    assert (await ask(api, headers, thread_id)).status_code == 200
    limited = await ask(api, headers, thread_id)
    assert limited.status_code == 429 and "Retry-After" in limited.headers


async def test_one_turn_at_a_time_per_conversation(chat_factory, pg):
    api, _ = await chat_factory()
    headers = await signed_in(api, pg, "alice", roles=["hr_specialist"])
    thread_id = await new_conversation(api, headers)
    slots = api._transport.app.state.turn_slots
    slots.claim(thread_id)  # as if an answer were still streaming

    busy = await ask(api, headers, thread_id)
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "turn_in_progress"
    assert (await api.delete(f"{P}/chat/conversations/{thread_id}", headers=headers)).status_code == 409
    slots.release(thread_id)
    assert (await ask(api, headers, thread_id)).status_code == 200
    assert not slots.is_busy(thread_id), "the slot is released when the turn ends"


# ---------- attachments ----------

async def attach(api, headers, thread_id, name="memo.md", data=MEMO.encode()):
    return await api.post(f"{P}/chat/conversations/{thread_id}/attachments", files={"file": (name, data)},
                          headers=headers)


async def test_attached_file_is_used_and_cited(chat_factory, pg):
    api, searcher = await chat_factory(llm=FakeLLM(categories=[], answer="It targets 5,000 farmers [1]."))
    headers = await signed_in(api, pg, "banker", roles=["banking_specialist"])
    thread_id = await new_conversation(api, headers)

    r = await attach(api, headers, thread_id)
    assert r.status_code == 201, r.json()
    assert r.json()["filename"] == "memo.md" and r.json()["chunk_count"] == 3

    answer = (await ask(api, headers, thread_id, "How many farmers does the campaign target?")).json()
    first = answer["sources"][0]
    assert first["kind"] == "attachment" and first["source_file"] == "memo.md"
    assert any("from attached files" in step for step in answer["steps"])
    assert searcher.calls == [("standalone q", ["banking"])], "the user's categories are still searched"
    detail = (await api.get(f"{P}/chat/conversations/{thread_id}", headers=headers)).json()
    assert [a["filename"] for a in detail["attachments"]] == ["memo.md"]


async def test_attachments_are_private_to_the_owner(chat_factory, pg):
    api, _ = await chat_factory()
    alice = await signed_in(api, pg, "alice", roles=["hr_specialist"])
    bob = await signed_in(api, pg, "bob", roles=["hr_specialist"])
    thread_id = await new_conversation(api, alice)
    attachment_id = (await attach(api, alice, thread_id)).json()["id"]

    url = f"{P}/chat/conversations/{thread_id}/attachments"
    for r in (await attach(api, bob, thread_id), await api.get(url, headers=bob),
              await api.delete(f"{url}/{attachment_id}", headers=bob)):
        assert r.status_code == 404
    assert len((await api.get(url, headers=alice)).json()) == 1


@pytest.mark.parametrize("name, data, status, code", [
    ("virus.exe", b"MZ", 415, "unsupported_file_type"),
    ("fake.pdf", b"not a pdf", 415, "content_mismatch"),
    ("scan.empty.md", b"", 422, "invalid_file"),
], ids=["bad-type", "bad-content", "empty"])
async def test_attachment_checks(chat_factory, pg, name, data, status, code):
    api, _ = await chat_factory()
    headers = await signed_in(api, pg, "alice", roles=["hr_specialist"])
    r = await attach(api, headers, await new_conversation(api, headers), name, data)
    assert (r.status_code, r.json()["error"]["code"]) == (status, code)


async def test_attachment_limits(chat_factory, pg):
    settings = API_SETTINGS.model_copy(update={"attachment_max_mb": 1})
    api, _ = await chat_factory(settings=settings, attachments_per_conversation=1)
    headers = await signed_in(api, pg, "alice", roles=["hr_specialist"])
    thread_id = await new_conversation(api, headers)
    too_big = await attach(api, headers, thread_id, "big.md", b"x" * (1024 * 1024 + 1))
    assert too_big.status_code == 413 and too_big.json()["error"]["code"] == "file_too_large"
    assert (await attach(api, headers, thread_id)).status_code == 201
    second = await attach(api, headers, thread_id, "other.md")
    assert second.status_code == 422 and second.json()["error"]["code"] == "attachment_rejected"


async def test_removing_attachments_and_conversations_deletes_vectors(chat_factory, pg):
    api, _ = await chat_factory()
    headers = await signed_in(api, pg, "alice", roles=["hr_specialist"])
    thread_id = await new_conversation(api, headers)
    first = (await attach(api, headers, thread_id, "a.md")).json()["id"]
    second = (await attach(api, headers, thread_id, "b.md")).json()["id"]

    url = f"{P}/chat/conversations/{thread_id}/attachments"
    assert (await api.delete(f"{url}/{first}", headers=headers)).status_code == 204
    assert (await api.delete(f"{url}/{first}", headers=headers)).status_code == 404
    assert (await api.delete(f"{P}/chat/conversations/{thread_id}", headers=headers)).status_code == 204
    deleted = [ids for _, ids in chat_factory.index.deleted]
    assert deleted[0][0].startswith(f"att-{first}:") and deleted[-1][0].startswith(f"att-{second}:")
