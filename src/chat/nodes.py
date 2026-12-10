"""LangGraph nodes and routing for the RAG chat (graph shape: src/chat/graph.py).

All prompt wording lives in prompts/ (see prompts/README.md); nodes only fill in variables.
"""

import re
import uuid
from typing import Literal

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from config.categories import CategoryRegistry, get_categories
from config.settings import Settings, get_settings
from src.chat.guardrails import GuardDecision, drop_invalid_citations, precheck
from src.chat.llm import chat_model
from src.chat.memory.context import message_text, needs_summary, recent_messages, transcript
from src.chat.state import ChatState
from src.common.logger import get_logger
from src.common.prompts import load_prompt, render_text

log = get_logger(__name__)

SNIPPET_CHARS = 700        # passage text kept with saved sources
GRADE_PASSAGE_CHARS = 1500


class QueryAnalysis(BaseModel):
    standalone_question: str
    route: Literal["documents", "web", "conversation"]
    categories: list[str] = Field(default_factory=list)


class Grade(BaseModel):
    relevant: list[int] = Field(default_factory=list, description="numbers of the useful passages")


class SearchQuery(BaseModel):
    query: str


# ---------- helpers (pure, unit-tested) ----------

def hit_to_document(hit) -> dict:
    meta = hit.metadata
    doc = {
        "id": hit.id,
        "score": round(float(hit.score), 4),
        "text": hit.text,
        "context": meta.get("context", ""),
        "category": meta.get("category", ""),
        "doc_title": meta.get("doc_title", ""),
        "section": meta.get("section_path", ""),
        "source_path": meta.get("source_path", ""),
        "source_file": meta.get("source_file", ""),
    }
    for key in ("page_start", "page_end", "slide_start", "slide_end"):
        if key in meta:
            doc[key] = int(meta[key])
    if getattr(hit, "rerank_score", None) is not None:
        doc["rerank_score"] = round(float(hit.rerank_score), 4)
    for key in ("resume_id", "job_title", "job_category"):
        if key in meta:
            doc[key] = meta[key]
    return doc


def location(doc: dict) -> str:
    if "page_start" in doc:
        start, end = doc["page_start"], doc["page_end"]
        return f"p. {start}" if start == end else f"pp. {start}-{end}"
    if "slide_start" in doc:
        start, end = doc["slide_start"], doc["slide_end"]
        return f"slide {start}" if start == end else f"slides {start}-{end}"
    return ""


def format_sources(documents: list[dict], web_results: list[dict]) -> str:
    blocks = []
    for i, doc in enumerate(documents, start=1):
        where = ", ".join(x for x in (doc["source_file"], location(doc)) if x)
        blocks.append(f"[{i}] {doc['context']} ({where})\n{doc['text']}")
    for i, result in enumerate(web_results, start=1):
        blocks.append(f"[W{i}] {result['title']} ({result['url']})\n{result['content']}")
    return "Sources:\n\n" + "\n\n".join(blocks) if blocks else ""


_CITATION = re.compile(r"\[((?:W?\d+)(?:\s*,\s*W?\d+)*)\]")


def cited_tags(text: str) -> set[str]:
    return {tag.strip() for group in _CITATION.findall(text) for tag in group.split(",")}


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text)


def select_sources(answer: str, documents: list[dict], web_results: list[dict]) -> list[dict]:
    """The sources an answer actually cites. An answer citing nothing (e.g. "not covered") shows none."""
    sources = [
        {"tag": str(i), "kind": "attachment" if d.get("attachment") else "document",
         **{k: v for k, v in d.items() if k not in ("text", "attachment", "pinned")},
         "snippet": d["text"][:SNIPPET_CHARS]}
        for i, d in enumerate(documents, start=1)
    ] + [
        {"tag": f"W{i}", "kind": "web", "title": r["title"], "url": r["url"], "snippet": r["content"][:SNIPPET_CHARS]}
        for i, r in enumerate(web_results, start=1)
    ]
    tags = cited_tags(answer)
    return [s for s in sources if s["tag"] in tags]


def search_scope(state: dict) -> list[str] | None:
    """Categories the search is filtered by: the analysed ones, limited to what the user may read.

    None means every category (unrestricted users only). [] means nothing may be searched.
    """
    categories = state.get("categories") or []
    allowed = state.get("allowed_categories")
    if allowed is None:
        return categories or None
    return [c for c in categories if c in allowed] or list(allowed)


def web_allowed(state: dict, settings: Settings) -> bool:
    """Web search needs a key, the user's permission, and must never see resume questions.

    `analyzed_categories` matters after a retry widened the search: the question is still about resumes.
    """
    return (
        settings.web_search_available
        and state.get("allow_web", True)
        and "cv" not in (search_scope(state) or [])
        and "cv" not in (state.get("analyzed_categories") or [])
    )


# ---------- nodes ----------

class ChatNodes:
    def __init__(self, settings: Settings | None = None, searcher=None, answer_llm=None, fast_llm=None,
                 web=None, registry: CategoryRegistry | None = None, attachments=None, cache=None):
        self.settings = settings or get_settings()
        self.cache = cache  # AnswerCache, or None (no caching: tests, evaluation)
        self._registry = registry
        self._searcher = searcher
        self.attachments = attachments  # AttachmentService; ChatService sets it (None = no attachment support)
        self.answer_llm = answer_llm or chat_model(self.settings)
        self.fast_llm = fast_llm or chat_model(self.settings, fast=True)
        self._web = web

    @property
    def registry(self) -> CategoryRegistry:
        """The live registry (cached; refreshed when categories change), unless one was injected."""
        return self._registry or get_categories()

    @property
    def searcher(self):
        if self._searcher is None:
            from src.retrieval.hybrid_retriever import HybridSearcher

            self._searcher = HybridSearcher(self.settings)
        return self._searcher

    @property
    def web(self):
        if self._web is None:
            from src.chat.tools.web_search import WebSearch

            self._web = WebSearch(self.settings)
        return self._web

    def category_descriptions(self, only: list[str] | None = None, attachments: list[str] | None = None) -> str:
        """Bullet list of categories (all of them, or just `only`), plus the conversation's attached files."""
        lines = [f"- {c.slug}: {c.description}" for c in self.registry.categories.values()
                 if only is None or c.slug in only]
        if attachments:
            lines.append(f"- attachment: files the user attached to this conversation ({', '.join(attachments)})")
        return "\n".join(lines) or "(none)"

    def ask(self, llm, prompt: str, schema: type[BaseModel] | None = None, **variables):
        """Fill prompts/<prompt>.yaml and call the model (with structured output when a schema is given)."""
        prompt_value = load_prompt(prompt).invoke(variables)
        return (llm.with_structured_output(schema) if schema else llm).invoke(prompt_value)

    def _recent_transcript(self, state: ChatState) -> str:
        earlier = {**state, "messages": state["messages"][:-1]}
        history = recent_messages(earlier, self.settings)[-self.settings.keep_recent_messages:]
        parts = []
        if state.get("summary"):
            parts.append(f"Earlier conversation summary:\n{state['summary']}")
        if history:
            parts.append(transcript(history))
        return "\n\n".join(parts) or "(none)"

    # START -> guard (in parallel with analyze)
    def guard(self, state: ChatState) -> dict:
        if not self.settings.guardrails_enabled:
            return {"guard_verdict": "allowed", "guard_reason": "guardrails disabled"}
        latest = message_text(state["messages"][-1])
        blocked = precheck(latest, self.settings.max_question_chars)
        if blocked:
            return {"guard_verdict": blocked[0], "guard_reason": blocked[1]}
        if state.get("allowed_categories") == []:
            return {"guard_verdict": "allowed", "guard_reason": "nothing to search; refused later"}
        try:
            decision = self.ask(self.fast_llm, "guardrails/input_check", GuardDecision,
                                category_descriptions=self.category_descriptions(
                                    attachments=state.get("attachments")),
                                history=self._recent_transcript(state), question=latest)
        except Exception as exc:  # noqa: BLE001
            # Fail open: the answer prompt is grounded in the documents, so a missed check still
            # can't produce an off-topic answer from general knowledge.
            log.warning("Input guardrail failed, allowing the message: %s", exc)
            return {"guard_verdict": "allowed", "guard_reason": "guardrail unavailable"}
        return {"guard_verdict": decision.verdict, "guard_reason": decision.reason}

    # START -> analyze (in parallel with guard)
    def analyze(self, state: ChatState) -> dict:
        latest = message_text(state["messages"][-1])
        reset = {"documents": [], "web_results": [], "rewrites": 0, "denied_categories": [], "analyzed_categories": [],
                 "cache_info": None, "cache_hit": None}
        allowed = state.get("allowed_categories")
        if len(latest) > self.settings.max_question_chars or allowed == []:
            return {"question": latest[:200], "search_query": "", "route": "documents", "categories": [], **reset}

        context = f"{self._recent_transcript(state)}\n\nLatest user message:\n{latest}"
        if state.get("attachments"):
            context += f"\n\nFiles attached to this conversation: {', '.join(state['attachments'])}"
        try:
            result = self.ask(self.fast_llm, "chat/analyze", QueryAnalysis,
                              category_descriptions=self.category_descriptions(), context=context)
            categories = [c for c in result.categories if c in self.registry.categories]
            question, route = result.standalone_question.strip() or latest, result.route
        except Exception as exc:  # noqa: BLE001 - fall back to a plain document search
            log.warning("Query analysis failed, searching all documents: %s", exc)
            question, route, categories = latest, "documents", []

        reset["analyzed_categories"] = list(categories)
        if allowed is not None and route != "conversation":
            reset["denied_categories"] = [c for c in categories if c not in allowed]
            categories = [c for c in categories if c in allowed]
        return {"question": question, "search_query": question, "route": route, "categories": categories, **reset}

    def gate(self, state: ChatState) -> dict:
        """Join point after guard and analyze have both finished.

        An "off_topic" verdict stands only if query analysis also found no category for the question.
        The guard sees one-line category descriptions, so customer phrasings without the right keywords
        ("Where can I find a Velvera shop near me?", "Find the accountant who fixed ledger postings")
        look off-topic to it, while analysis maps them to a category. Genuinely off-topic questions get
        no category from either. "unsafe" and "too_long" are never overridden.
        """
        analysed = state.get("analyzed_categories") or []
        if state.get("guard_verdict") == "off_topic" and analysed and state.get("route") == "documents":
            return {"guard_verdict": "allowed",
                    "guard_reason": f"guard said off-topic; query analysis matched {', '.join(analysed)}"}
        return {}

    def refuse(self, state: ChatState) -> dict:
        verdict = state.get("guard_verdict")
        allowed = state.get("allowed_categories")
        if verdict == "too_long":
            text = render_text("guardrails/refuse_too_long",
                               length=len(message_text(state["messages"][-1])), limit=self.settings.max_question_chars)
        elif verdict == "unsafe":
            text = render_text("guardrails/refuse_unsafe")
        elif allowed == []:
            text = render_text("guardrails/refuse_pending")
        elif verdict == "off_topic":
            text = render_text("guardrails/refuse_off_topic", category_list=self.category_descriptions(allowed))
        else:
            registry = self.registry.categories
            denied = ", ".join(f"{slug} ({registry[slug].description})" if slug in registry else slug
                               for slug in state.get("denied_categories") or [])
            text = render_text("guardrails/refuse_no_access", denied=denied,
                               category_list=self.category_descriptions(allowed))
        message = AIMessage(text.strip(), id=str(uuid.uuid4()))
        return {"messages": [message], "sources": {message.id: []}}

    def cache_lookup(self, state: ChatState) -> dict:
        """Answer from the semantic cache when an earlier question asked for exactly the same information."""
        try:
            result = self.cache.lookup(state["question"], state.get("allowed_categories"))
        except Exception as exc:  # noqa: BLE001 - the cache must never break a turn: answer normally
            log.warning("Answer cache lookup failed: %s", exc)
            return {"cache_info": None, "cache_hit": None}
        if result.hit is None:
            return {"cache_info": {"embedding": result.embedding, "version": result.version}, "cache_hit": None}
        hit = result.hit
        message = AIMessage(hit.answer, id=str(uuid.uuid4()), additional_kwargs={"cached_from": hit.question})
        return {"messages": [message], "sources": {message.id: hit.sources}, "cache_info": None,
                "cache_hit": {"question": hit.question, "similarity": round(hit.similarity, 3),
                              "verified_by": hit.verified_by, "entry_id": hit.entry_id}}

    def _store_in_cache(self, state: ChatState, answer: str, sources: list[dict]) -> None:
        """Cache a first-turn document answer that cites at least one document and used no web results."""
        info = state.get("cache_info")
        first_turn = sum(1 for m in state["messages"] if m.type == "human") == 1
        if (self.cache is None or not info or not sources or state.get("web_results") or state.get("attachments")
                or state.get("route") != "documents" or not first_turn):
            return
        try:
            self.cache.store(state["question"], state.get("allowed_categories"),
                             state.get("analyzed_categories") or [], answer, sources, info.get("embedding"),
                             info["version"])
        except Exception as exc:  # noqa: BLE001
            log.warning("Answer not cached: %s", exc)

    def retrieve(self, state: ChatState, config: RunnableConfig | None = None) -> dict:
        query = state.get("search_query") or state["question"]
        attached = self._attachment_documents(state, config, query)
        scope = search_scope(state)
        if scope == []:  # never reached through the graph (refused earlier); never widen to "all"
            return {"documents": attached,
                    "retrieval_info": {"candidates": 0, "returned": 0, "reranked": False, "attached": len(attached)}}
        alpha = self.settings.cv_alpha if scope == ["cv"] else self.settings.hybrid_alpha
        hits = self.searcher.search(query, top_k=self.settings.retrieval_top_k, alpha=alpha, categories=scope)
        info = {"candidates": getattr(hits, "candidates", len(hits)), "returned": len(hits),
                "reranked": getattr(hits, "reranked", False), "attached": len(attached)}
        # Attached files first: the user added them to this conversation on purpose.
        return {"documents": attached + [hit_to_document(h) for h in hits], "retrieval_info": info}

    def _attachment_documents(self, state: ChatState, config: RunnableConfig | None, query: str) -> list[dict]:
        thread_id = ((config or {}).get("configurable") or {}).get("thread_id")
        if not state.get("attachments") or self.attachments is None or not thread_id:
            return []
        try:
            return self.attachments.documents(thread_id, query)
        except Exception as exc:  # noqa: BLE001 - answer from the documents rather than fail the turn
            log.warning("Attachment retrieval failed: %s", exc)
            return []

    def grade(self, state: ChatState) -> dict:
        documents = state.get("documents") or []
        pinned = [d for d in documents if d.get("pinned")]  # whole attached files: kept without grading
        documents = [d for d in documents if not d.get("pinned")]
        if not documents:
            return {"documents": pinned}
        passages = "\n\n".join(
            f"[{i}] {d['context']}\n{d['text'][:GRADE_PASSAGE_CHARS]}" for i, d in enumerate(documents, start=1))
        try:
            result = self.ask(self.fast_llm, "chat/grade", Grade, question=state["question"], passages=passages)
            keep = {n for n in result.relevant if 1 <= n <= len(documents)}
        except Exception as exc:  # noqa: BLE001 - if grading fails, keep everything rather than lose answers
            log.warning("Grading failed, keeping all passages: %s", exc)
            keep = set(range(1, len(documents) + 1))
        return {"documents": pinned + [d for i, d in enumerate(documents, start=1) if i in keep]}

    def rewrite(self, state: ChatState) -> dict:
        rewrites = state.get("rewrites", 0) + 1
        previous = state.get("search_query") or state["question"]
        try:
            result = self.ask(self.fast_llm, "chat/rewrite", SearchQuery, question=state["question"], previous=previous)
            query = result.query.strip() or previous
        except Exception as exc:  # noqa: BLE001
            log.warning("Query rewrite failed: %s", exc)
            query = previous
        update = {"search_query": query, "rewrites": rewrites}
        if rewrites >= 2:
            update["categories"] = []  # second retry: widen the search to every category
        return update

    def web_search(self, state: ChatState) -> dict:
        return {"web_results": self.web.search(state["question"])}

    def generate(self, state: ChatState) -> dict:
        documents = state.get("documents") or []
        web_results = state.get("web_results") or []
        route = state.get("route", "documents")

        if route == "conversation":
            sources_text = render_text("chat/answer_conversation")
        elif documents or web_results:
            sources_text = format_sources(documents, web_results)
        else:
            blocked = "" if web_allowed(state, self.settings) else " (web search was not used)"
            sources_text = render_text("chat/answer_no_sources", web_note=blocked)

        # Earlier answers' [n] tags referred to that turn's sources; left in, the model reuses them wrongly.
        history = [
            AIMessage(strip_citations(message_text(m))) if m.type == "ai" else m
            for m in recent_messages(state, self.settings)
        ]
        summary = f"\nEarlier conversation summary:\n{state['summary']}\n" if state.get("summary") else ""
        response = self.ask(self.answer_llm, "chat/answer",
                            category_descriptions=self.category_descriptions(state.get("allowed_categories"),
                                                                             state.get("attachments")),
                            summary=summary, sources=sources_text, history=history)
        if not response.id:
            response.id = str(uuid.uuid4())

        # Output guardrail: drop citation tags that point to no source.
        answer = message_text(response)
        checked = drop_invalid_citations(answer, len(documents), len(web_results))
        if checked != answer:
            response = AIMessage(checked, id=response.id)

        sources = select_sources(checked, documents, web_results) if route != "conversation" else []
        self._store_in_cache(state, checked, sources)
        return {"messages": [response], "sources": {response.id: sources}}

    def summarize(self, state: ChatState) -> dict:
        messages = state["messages"]
        upto = len(messages) - self.settings.keep_recent_messages
        start = state.get("summary_upto", 0)
        if upto <= start:
            return {}
        result = self.ask(self.fast_llm, "memory/summary", summary=state.get("summary") or "(none yet)",
                          messages=transcript(messages[start:upto]))
        return {"summary": message_text(result).strip(), "summary_upto": upto}

    # ---------- routing ----------

    def after_gate(self, state: ChatState) -> str:
        if state.get("guard_verdict", "allowed") != "allowed":
            return "refuse"
        only_denied = state.get("denied_categories") and not state.get("categories")
        if state.get("allowed_categories") == [] or (only_denied and not state.get("attachments")):
            # No categories at all, or the question is only about ones the user can't read. With attached
            # files it goes on: those are searched, and the denied categories still never are.
            return "refuse"
        route = state.get("route")
        if route == "conversation":
            return "generate"
        if route == "web" and web_allowed(state, self.settings):
            return "web_search"
        if self.cache is not None and not state.get("attachments"):
            return "cache_lookup"
        return "retrieve"

    def after_cache(self, state: ChatState) -> str:
        if not state.get("cache_hit"):
            return "retrieve"
        return "summarize" if needs_summary(state, self.settings) else "end"

    def after_grade(self, state: ChatState) -> str:
        if state.get("documents"):
            return "generate"
        if state.get("rewrites", 0) < self.settings.max_query_rewrites:
            return "rewrite"
        if web_allowed(state, self.settings):
            return "web_search"
        return "generate"

    def after_generate(self, state: ChatState) -> str:
        return "summarize" if needs_summary(state, self.settings) else "end"
