from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


def merge_dicts(left: dict | None, right: dict | None) -> dict:
    return {**(left or {}), **(right or {})}


class ChatState(TypedDict, total=False):
    # Persisted across turns (checkpointed per thread_id)
    messages: Annotated[list[AnyMessage], add_messages]
    summary: str                                # running summary of messages[:summary_upto]
    summary_upto: int
    sources: Annotated[dict, merge_dicts]       # AI message id -> sources cited in that answer

    # Per turn (inputs)
    allow_web: bool
    allowed_categories: list[str] | None        # the user's categories; None = unrestricted (admin, CLI)
    attachments: list[str]                      # names of files attached to this conversation

    # Per turn (set by the guard and analyze nodes)
    guard_verdict: str                          # "allowed" | "off_topic" | "unsafe" | "too_long"
    guard_reason: str
    question: str                               # standalone version of the latest user message
    search_query: str                           # what is sent to Pinecone (rewritten on retries)
    route: str                                  # "documents" | "web" | "conversation"
    categories: list[str]                       # [] = search all categories (the user may read)
    analyzed_categories: list[str]              # what analysis found; kept when a retry widens `categories`
    denied_categories: list[str]                # asked about, but outside allowed_categories
    documents: list[dict]                       # retrieved (then graded) passages
    retrieval_info: dict                        # candidates fetched, passages returned, whether re-ranked
    web_results: list[dict]
    rewrites: int
    cache_info: dict | None                     # a cache miss: the question's embedding and index version
    cache_hit: dict | None                      # answered from the cache: what matched
