"""Ask each evaluation question through the real chat graph and record what happened.

The graph is the production one (same prompts, retrieval, guardrails, grading), with three differences:
- an in-memory checkpointer and a fresh thread per question, so evaluation creates no conversations;
- web search off, so every answer comes from the documents (or says they don't cover it);
- the caller's categories come from the question (`allowed_categories`), to test no-access refusals.
"""

import time
import uuid
from dataclasses import asdict, dataclass, field

import tiktoken
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import tracing_context

from config import Settings
from src.chat.graph import build_graph
from src.chat.memory.context import message_text
from src.chat.nodes import ChatNodes
from src.common.logger import get_logger
from src.evaluation.dataset import EvalQuestion
from src.evaluation.pricing import Usage

log = get_logger(__name__)

EVAL_TRACE_PROJECT = "citewise-eval"


@dataclass
class AnswerRecord:
    answer: str = ""
    contexts: list[str] = field(default_factory=list)       # passages handed to the answer (after grading)
    context_files: list[str] = field(default_factory=list)  # their source files, in rank order
    cited_files: list[str] = field(default_factory=list)    # files the answer actually cites
    route: str | None = None
    guard_verdict: str | None = None
    guard_reason: str | None = None
    refused: bool = False                                   # the graph's refuse step answered
    nodes: list[str] = field(default_factory=list)
    latency_ms: int = 0
    usage: dict = field(default_factory=dict)               # Usage.to_dict() for answering this question
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class _CountingSearcher:
    """Wraps the HybridSearcher to count billed rerank requests and query-embedding tokens."""

    def __init__(self, searcher, usage_sink, embedding_model: str):
        self._searcher = searcher
        self._sink = usage_sink
        self._embedding_model = embedding_model
        self._encoding = tiktoken.get_encoding("cl100k_base")

    def search(self, query: str, *args, **kwargs):
        hits = self._searcher.search(query, *args, **kwargs)
        usage: Usage = self._sink()
        usage.add_tokens(self._embedding_model, len(self._encoding.encode(query)), 0)
        if getattr(hits, "reranked", False):
            usage.add_unit("pinecone_rerank")
        return hits

    def __getattr__(self, name):
        return getattr(self._searcher, name)


class EvalRunner:
    def __init__(self, settings: Settings, nodes: ChatNodes | None = None):
        self.settings = settings
        self.nodes = nodes or ChatNodes(settings)
        self._usage = Usage()
        self.nodes._searcher = _CountingSearcher(self.nodes.searcher, lambda: self._usage, settings.embedding_model)
        self.graph = build_graph(self.nodes, InMemorySaver())

    def answer(self, question: EvalQuestion) -> AnswerRecord:
        record = AnswerRecord()
        self._usage = Usage()
        tokens = UsageMetadataCallbackHandler()
        thread_id = f"eval-{uuid.uuid4().hex}"
        config = {"configurable": {"thread_id": thread_id}, "callbacks": [tokens], "run_name": "eval_turn",
                  "metadata": {"eval_question": question.id}}
        inputs = {"messages": [HumanMessage(question.question)], "allow_web": False,
                  "allowed_categories": question.allowed_categories, "attachments": []}
        started = time.perf_counter()
        try:
            with tracing_context(project_name=EVAL_TRACE_PROJECT, metadata={"eval_question": question.id}):
                for update in self.graph.stream(inputs, config, stream_mode="updates"):
                    record.nodes.extend(update.keys())
            state = self.graph.get_state(config).values
        except Exception as exc:  # noqa: BLE001 - one failing question must not stop the run
            log.exception("Evaluation question %s failed", question.id)
            record.error = f"{type(exc).__name__}: {exc}"
            state = {}
        record.latency_ms = int((time.perf_counter() - started) * 1000)

        if state.get("messages"):
            last = state["messages"][-1]
            record.answer = message_text(last).strip()
            documents = state.get("documents") or []
            record.contexts = [d.get("text", "") for d in documents]
            record.context_files = [d.get("source_file", "") for d in documents]
            cited = (state.get("sources") or {}).get(last.id, [])
            record.cited_files = list(dict.fromkeys(s.get("source_file", "") for s in cited if s.get("source_file")))
            record.route = state.get("route")
            record.guard_verdict = state.get("guard_verdict")
            record.guard_reason = state.get("guard_reason")
            record.refused = "refuse" in record.nodes
            if record.refused:  # the refusal step answered: no passages were used
                record.contexts, record.context_files = [], []

        for model, meta in tokens.usage_metadata.items():
            self._usage.tokens[model] = {"input": meta.get("input_tokens", 0),
                                         "output": meta.get("output_tokens", 0), "calls": 0}
        record.usage = self._usage.to_dict()
        return record
