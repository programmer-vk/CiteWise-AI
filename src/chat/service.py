"""Entry point for the chat UI: ask questions (streamed), read history, manage conversations."""

import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

import tiktoken
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessageChunk, HumanMessage
from langsmith import tracing_context

from config.settings import Settings, get_settings
from src.chat.attachments import Attachment, AttachmentService
from src.chat.graph import build_graph
from src.chat.memory.checkpointer import postgres_checkpointer
from src.chat.memory.context import message_text
from src.chat.memory.conversations import DEFAULT_TITLE, Conversation, ConversationStore
from src.chat.nodes import ChatNodes
from src.common.logger import get_logger
from src.common.pricing import Usage
from src.common.usage_log import UsageLog
from src.common.tracing import configure_tracing

log = get_logger(__name__)


@dataclass
class ChatEvent:
    kind: Literal["status", "token", "done", "error"]
    text: str = ""
    data: dict = field(default_factory=dict)


def describe_step(node: str, update: dict) -> str | None:
    """One-line progress message for a finished graph step."""
    if node == "guard":
        verdict = update.get("guard_verdict")
        labels = {"off_topic": "off-topic question", "unsafe": "request not allowed", "too_long": "message too long"}
        return f"Declined: {labels[verdict]}" if verdict in labels else None
    if node == "analyze":
        if update.get("route") == "conversation":
            return "About the conversation itself"
        if update.get("denied_categories") and not update.get("categories"):
            return f"No access to: {', '.join(update['denied_categories'])}"
        cats = ", ".join(update.get("categories") or []) or "all categories"
        where = "the web" if update.get("route") == "web" else cats
        return f"Understood as: {update.get('question', '')} ({where})"
    if node == "cache_lookup" and update.get("cache_hit"):
        return f"Answered from the cache: same question as “{update['cache_hit']['question']}”"
    if node == "retrieve":
        info = update.get("retrieval_info") or {}
        attached = f" + {info['attached']} from attached files" if info.get("attached") else ""
        if info.get("reranked"):
            return f"Re-ranked {info['candidates']} candidates → top {info['returned']} passages{attached}"
        return f"Found {info.get('returned', len(update.get('documents', [])))} passages{attached}"
    if node == "grade":
        n = len(update.get("documents", []))
        return f"{n} relevant passage{'s' if n != 1 else ''}"
    if node == "rewrite":
        wider = " across all categories" if update.get("categories") == [] else ""
        return f"Nothing relevant yet; retrying{wider} with: {update.get('search_query', '')}"
    if node == "web_search":
        return f"Found {len(update.get('web_results', []))} web results"
    if node == "summarize" and update:
        return "Updated the conversation summary"
    return None


class ChatService:
    def __init__(self, settings: Settings | None = None, nodes: ChatNodes | None = None,
                 checkpointer=None, conversations: ConversationStore | None = None,
                 attachments: AttachmentService | None = None, usage_log: UsageLog | None = None,
                 cache=None):
        self.settings = settings or get_settings()
        configure_tracing(self.settings)
        self.checkpointer = checkpointer or postgres_checkpointer(self.settings)
        self.conversations = conversations or ConversationStore()
        self.attachments = attachments or AttachmentService(self.settings, self.conversations.engine)
        if nodes is None and cache is None and self.settings.answer_cache_enabled:
            from src.chat.cache import AnswerCache

            cache = AnswerCache(self.settings, self.conversations.engine)
        self.nodes = nodes or ChatNodes(self.settings)
        if cache is not None:
            self.nodes.cache = cache
        if self.nodes.attachments is None:
            self.nodes.attachments = self.attachments
        self.graph = build_graph(self.nodes, self.checkpointer)
        self.usage_log = usage_log or UsageLog(self.conversations.engine)

    def _record_usage(self, tokens: UsageMetadataCallbackHandler, searches: int, reranks: int, web_searches: int,
                      question: str, *, user_id: int | None, thread_id: str) -> None:
        """One usage event per turn: LLM tokens per model, query embeddings, rerank and web search requests."""
        usage = Usage()
        for model, meta in tokens.usage_metadata.items():
            usage.tokens[model] = {"input": meta.get("input_tokens", 0), "output": meta.get("output_tokens", 0),
                                   "calls": 0}
        if searches:
            usage.add_tokens(self.settings.embedding_model,
                             searches * len(tiktoken.get_encoding("cl100k_base").encode(question)), 0)
        if reranks:
            usage.add_unit("pinecone_rerank", reranks)
        if web_searches:
            usage.add_unit("tavily_search", web_searches)
        self.usage_log.record("chat", usage, user_id=user_id, thread_id=thread_id)

    @staticmethod
    def new_thread_id() -> str:
        return uuid.uuid4().hex

    @staticmethod
    def _config(thread_id: str, user_id: int | None = None) -> dict:
        return {"configurable": {"thread_id": thread_id}, "metadata": {"thread_id": thread_id, "user_id": user_id},
                "run_name": "chat_turn"}

    def close(self) -> None:
        """Close the checkpointer's connection pool (API shutdown)."""
        pool = getattr(self.checkpointer, "conn", None)
        if hasattr(pool, "close") and hasattr(pool, "getconn"):
            pool.close()

    # ---------- conversations ----------

    def list_conversations(self, user_id: int | None = None) -> list[Conversation]:
        """All conversations, or only `user_id`'s."""
        return self.conversations.list(user_id)

    def get_conversation(self, thread_id: str) -> Conversation | None:
        return self.conversations.get(thread_id)

    def create_conversation(self, title: str | None = None, user_id: int | None = None) -> Conversation:
        """An empty conversation; with no title, the first question names it."""
        thread_id = self.new_thread_id()
        self.conversations.create(thread_id, " ".join((title or "").split()) or DEFAULT_TITLE, user_id)
        return self.conversations.get(thread_id)

    def rename(self, thread_id: str, title: str) -> None:
        self.conversations.rename(thread_id, title)

    def delete(self, thread_id: str) -> None:
        self.attachments.remove_all(thread_id)  # their vectors too, before the rows cascade away
        self.conversations.delete(thread_id)
        self.checkpointer.delete_thread(thread_id)

    # ---------- attachments ----------

    def list_attachments(self, thread_id: str) -> list[Attachment]:
        return self.attachments.list(thread_id)

    def add_attachment(self, thread_id: str, filename: str, data: bytes, user_id: int | None = None) -> Attachment:
        """Parse, embed and attach a file to a conversation (raises AttachmentError if it can't be used)."""
        return self.attachments.add(thread_id, user_id, filename, data)

    def remove_attachment(self, thread_id: str, attachment_id: str) -> bool:
        return self.attachments.remove(thread_id, attachment_id)

    def history(self, thread_id: str) -> list[dict]:
        values = self.graph.get_state(self._config(thread_id)).values
        sources = values.get("sources") or {}
        turns = []
        for message in values.get("messages", []):
            if message.type == "human":
                turns.append({"role": "user", "content": message_text(message), "sources": []})
            elif message.type == "ai":
                turns.append({"role": "assistant", "content": message_text(message),
                              "sources": sources.get(message.id, []),
                              "cached_from": message.additional_kwargs.get("cached_from")})
        return turns

    def _title(self, question: str) -> str:
        try:
            title = message_text(self.nodes.ask(self.nodes.fast_llm, "memory/title", question=question[:500]))
            title = title.strip().strip('"\'').rstrip(".")
        except Exception:  # noqa: BLE001 - a title is cosmetic
            title = ""
        return (title or question)[:60]

    # ---------- asking ----------

    def ask(self, thread_id: str, text: str, allow_web: bool = True, *, user_id: int | None = None,
            allowed_categories: list[str] | None = None) -> Iterator[ChatEvent]:
        """Run one turn. `allowed_categories` limits what is searched (None = every category)."""
        config = self._config(thread_id, user_id)
        tokens = UsageMetadataCallbackHandler()  # LLM tokens of every node in this turn
        config["callbacks"] = [tokens]
        searches = reranks = web_searches = 0
        existing = self.conversations.get(thread_id)
        needs_title = existing is None or (existing.message_count == 0 and existing.title == DEFAULT_TITLE)
        # Always sent, so one turn's access never carries over to the next in the checkpoint.
        inputs = {"messages": [HumanMessage(text)], "allow_web": allow_web,
                  "allowed_categories": None if allowed_categories is None else list(allowed_categories),
                  "attachments": [a.filename for a in self.attachments.list(thread_id)]}

        with tracing_context(project_name=self.settings.langsmith_chat_project,
                             metadata={"thread_id": thread_id, "user_id": user_id}):
            try:
                for mode, payload in self.graph.stream(inputs, config, stream_mode=["updates", "messages"]):
                    if mode == "messages":
                        chunk, meta = payload
                        if meta.get("langgraph_node") == "generate" and isinstance(chunk, AIMessageChunk):
                            token = message_text(chunk)
                            if token:
                                yield ChatEvent("token", token)
                    else:
                        for node, update in payload.items():
                            if node == "cache_lookup":  # embedded to look it up, unless the text was identical
                                hit = (update or {}).get("cache_hit") or {}
                                searches += hit.get("verified_by") != "identical"
                            if node == "retrieve":
                                searches += 1
                                reranks += bool(((update or {}).get("retrieval_info") or {}).get("reranked"))
                            elif node == "web_search":
                                web_searches += 1
                            status = describe_step(node, update or {})
                            if status:
                                yield ChatEvent("status", status)
            except Exception as exc:  # noqa: BLE001 - surface the error in the chat instead of crashing the UI
                log.exception("Chat turn failed")
                yield ChatEvent("error", f"{type(exc).__name__}: {exc}")
                return

            if existing is None:
                self.conversations.create(thread_id, self._title(text), user_id)
            elif needs_title:
                self.conversations.rename(thread_id, self._title(text))

        state = self.graph.get_state(config).values
        last = state["messages"][-1]
        self._record_usage(tokens, searches, reranks, web_searches, state.get("question") or text,
                           user_id=user_id, thread_id=thread_id)
        self.conversations.touch(thread_id, len(state["messages"]))
        conversation = self.conversations.get(thread_id)
        yield ChatEvent("done", message_text(last), {
            "sources": (state.get("sources") or {}).get(last.id, []),
            "route": state.get("route"),
            "question": state.get("question"),
            "cached": bool(state.get("cache_hit")),
            "title": conversation.title if conversation else "",
        })
