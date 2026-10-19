"""Chat attachments: the service (fake parser, embeddings, index) and their use in the chat graph."""

from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from config import Settings
from src.chat.attachments import AttachmentError, AttachmentService
from src.chat.memory.conversations import ConversationStore
from src.chat.service import ChatService
from src.ingestion.models import Chunk, PreparedFile, SourceFile
from src.retrieval.hybrid_retriever import SearchHit, SearchResults
from src.chat.graph import build_graph
from src.chat.nodes import ChatNodes
from tests.test_chat import REGISTRY, SETTINGS, FakeLLM, FakeSearcher, run_turn

MEMO = "Campaign memo\n\nThe Q3 agri-loan campaign targets 5,000 farmers.\n\nBudget: 2 crore."


def fake_prepare(filename: str, data: bytes) -> PreparedFile:
    """One chunk per paragraph, about 10 tokens each; '.empty' files give no chunks, '.bad' an error."""
    source = SourceFile(path="/tmp/x", rel_path=f"attachment/{filename}", category="attachment", file_hash="h")
    if filename.endswith(".bad"):
        return PreparedFile(source=source, error="ValueError: broken file")
    paragraphs = [] if filename.endswith(".empty") else [p for p in data.decode().split("\n\n") if p.strip()]
    chunks = [Chunk(id=f"attachment:h:{i:04d}", text=p, embed_text=f"[attachment] {filename}\n{p}",
                    metadata={"text": p, "context": f"[attachment] {filename}", "doc_title": filename,
                              "section_path": "Memo", "chunk_type": "text", "page_start": 1, "page_end": 1},
                    token_count=10) for i, p in enumerate(paragraphs)]
    return PreparedFile(source=source, chunks=chunks)


class FakeIndex:
    def __init__(self):
        self.upserts, self.deleted = [], []

    def upsert(self, vectors, namespace):
        self.upserts.append((namespace, vectors))
        return SimpleNamespace(upserted_count=len(vectors))

    def delete(self, ids, namespace):
        self.deleted.append((namespace, list(ids)))


class FakeDense:
    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeSparse:
    def encode_documents(self, texts):
        return [{"indices": [1], "values": [0.5]} for _ in texts]


class AttachmentSearcher:
    """Returns the second chunk of whatever attachment is searched."""

    def __init__(self):
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        attachment_id = kwargs["filters"]["attachment_id"]["$in"][0]
        hit = SearchHit(f"att-{attachment_id}:0001", 0.8, "ignored", {}, retrieval_score=0.5, rerank_score=0.8)
        return SearchResults([hit], candidates=3, reranked=True)


def make_service(engine, **settings_changes) -> tuple[AttachmentService, FakeIndex, AttachmentSearcher]:
    index, searcher = FakeIndex(), AttachmentSearcher()
    settings = SETTINGS.model_copy(update=settings_changes)
    service = AttachmentService(settings, engine, preparer=fake_prepare, dense=FakeDense(), sparse=FakeSparse(),
                                index=index, searcher=searcher)
    return service, index, searcher


# ---------- the service ----------

def test_add_embeds_into_the_attachment_namespace_with_private_ids(sqlite_engine):
    service, index, _ = make_service(sqlite_engine)
    first = service.add("t1", 7, "memo.md", MEMO.encode())
    second = service.add("t2", 7, "memo.md", MEMO.encode())  # the same file in another conversation

    assert first.chunk_count == 3 and first.token_count == 30 and first.filename == "memo.md"
    namespace, vectors = index.upserts[0]
    assert namespace == "attachments"
    assert vectors[0]["id"] == f"att-{first.id}:0000", "ids are per attachment, never the shared file hash"
    assert vectors[0]["metadata"]["thread_id"] == "t1" and vectors[0]["metadata"]["category"] == "attachment"
    assert {v["id"] for v in index.upserts[1][1]}.isdisjoint({v["id"] for v in vectors})
    assert [a.id for a in service.list("t1")] == [first.id] and [a.id for a in service.list("t2")] == [second.id]


@pytest.mark.parametrize("filename, message", [("scan.empty", "no readable text"), ("broken.bad", "could not be read")])
def test_unusable_files_are_rejected(sqlite_engine, filename, message):
    service, index, _ = make_service(sqlite_engine)
    with pytest.raises(AttachmentError, match=message):
        service.add("t1", 1, filename, b"x")
    assert index.upserts == [] and service.list("t1") == []


def test_attachment_limit_per_conversation(sqlite_engine):
    service, _, _ = make_service(sqlite_engine, attachments_per_conversation=2)
    service.add("t1", 1, "a.md", MEMO.encode())
    service.add("t1", 1, "b.md", MEMO.encode())
    with pytest.raises(AttachmentError, match="at most 2"):
        service.add("t1", 1, "c.md", MEMO.encode())


def test_small_attachments_are_given_whole_and_large_ones_searched(sqlite_engine):
    service, _, searcher = make_service(sqlite_engine)
    attachment = service.add("t1", 1, "memo.md", MEMO.encode())
    docs = service.documents("t1", "how many farmers?")
    assert [d["text"] for d in docs] == MEMO.split("\n\n"), "the whole file, in order"
    assert all(d["pinned"] and d["attachment"] and d["source_file"] == "memo.md" for d in docs)
    assert docs[0]["page_start"] == 1 and searcher.calls == []

    large, _, searcher = make_service(sqlite_engine, attachment_full_context_tokens=10)
    docs = large.documents("t1", "budget?")
    assert len(docs) == 1 and not docs[0]["pinned"] and docs[0]["text"] == "The Q3 agri-loan campaign targets " \
                                                                           "5,000 farmers."
    query, kwargs = searcher.calls[0]
    assert kwargs["namespace"] == "attachments" and kwargs["filters"]["thread_id"] == "t1"
    assert kwargs["filters"]["attachment_id"] == {"$in": [attachment.id]} and docs[0]["rerank_score"] == 0.8
    assert service.documents("other-thread", "budget?") == []


def test_removing_attachments_deletes_their_vectors(sqlite_engine):
    service, index, _ = make_service(sqlite_engine)
    a = service.add("t1", 1, "a.md", MEMO.encode())
    b = service.add("t1", 1, "b.md", MEMO.encode())
    assert service.remove("t1", a.id) and not service.remove("t2", b.id), "only from its own conversation"
    assert index.deleted[0] == ("attachments", [f"att-{a.id}:{i:04d}" for i in range(3)])
    service.remove_all("t1")
    assert service.list("t1") == [] and index.deleted[-1][1] == [f"att-{b.id}:{i:04d}" for i in range(3)]


# ---------- in the chat graph ----------

def graph_with(llm, searcher, attachments):
    nodes = ChatNodes(SETTINGS, registry=REGISTRY, searcher=searcher, answer_llm=llm, fast_llm=llm,
                      attachments=attachments)
    return build_graph(nodes, InMemorySaver())


class FakeAttachments:
    def __init__(self, docs):
        self.docs, self.calls = docs, []

    def documents(self, thread_id, query):
        self.calls.append((thread_id, query))
        return self.docs


def attachment_doc(pinned=True):
    return {"id": "att-1:0000", "score": 1.0, "text": "The Q3 campaign targets 5,000 farmers.",
            "context": "[attachment] memo.md", "category": "attachment", "doc_title": "memo.md", "section": "",
            "source_path": "attached: memo.md", "source_file": "memo.md", "attachment": True, "pinned": pinned}


def test_graph_puts_attached_files_first_and_cites_them():
    llm, searcher = FakeLLM(relevant=[], answer="5,000 farmers [1]."), FakeSearcher()
    attachments = FakeAttachments([attachment_doc()])
    graph = graph_with(llm, searcher, attachments)
    state = run_turn(graph, "t", "How many farmers does the campaign target?", attachments=["memo.md"])
    sources = state["sources"][state["messages"][-1].id]
    assert [(s["tag"], s["kind"], s["source_file"]) for s in sources] == [("1", "attachment", "memo.md")]
    assert "pinned" not in sources[0] and "attachment" not in sources[0], "internal flags aren't exposed"
    assert attachments.calls == [("t", "standalone q")]
    assert len(searcher.calls) == 1, "a pinned attachment counts as relevant: no rewrite loop"
    system = llm.answer_inputs[-1][0].content
    assert "- attachment: files the user attached to this conversation (memo.md)" in system


def test_graph_without_attachments_never_asks_for_them():
    attachments = FakeAttachments([attachment_doc()])
    run_turn(graph_with(FakeLLM(), FakeSearcher(), attachments), "t", "Seats?", attachments=[])
    assert attachments.calls == []


def test_attachments_keep_a_question_about_unreadable_categories_from_being_refused():
    llm, searcher, attachments = FakeLLM(categories=["cv"]), FakeSearcher(), FakeAttachments([attachment_doc()])
    state = run_turn(graph_with(llm, searcher, attachments), "t", "Compare this CV with our candidates",
                     allowed_categories=["banking"], attachments=["cv.pdf"])
    assert "doesn't have access" not in state["messages"][-1].content
    assert searcher.calls == [("standalone q", ["banking"])], "the denied category is still never searched"


def test_service_sends_attachment_names_and_cleans_up(sqlite_engine):
    attachments, index, _ = make_service(sqlite_engine)
    llm = FakeLLM(categories=[])

    nodes = ChatNodes(Settings(_env_file=None, openai_api_key="test"), registry=REGISTRY, searcher=FakeSearcher(),
                      answer_llm=llm, fast_llm=llm)
    service = ChatService(SETTINGS, nodes=nodes, checkpointer=InMemorySaver(),
                          conversations=ConversationStore(sqlite_engine), attachments=attachments)
    assert nodes.attachments is attachments, "the service wires its attachment service into the graph"
    conv = service.create_conversation()
    added = service.add_attachment(conv.thread_id, "memo.md", MEMO.encode())
    done = list(service.ask(conv.thread_id, "How many farmers?"))[-1]
    assert done.kind == "done"
    state = service.graph.get_state({"configurable": {"thread_id": conv.thread_id}}).values
    assert state["attachments"] == ["memo.md"]
    service.delete(conv.thread_id)
    assert index.deleted[-1][1] == [f"att-{added.id}:{i:04d}" for i in range(3)]
    assert service.list_attachments(conv.thread_id) == []
