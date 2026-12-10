from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

THREAD_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ConversationIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"title": "Python candidates"}]})

    title: str | None = Field(default=None, max_length=80, description="Leave empty to name it after the first question")


class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class ConversationOut(BaseModel):
    id: str = Field(description="Conversation id (thread id)")
    title: str
    created_at: datetime | None
    updated_at: datetime | None
    message_count: int

    @classmethod
    def of(cls, conversation) -> "ConversationOut":
        return cls(id=conversation.thread_id, title=conversation.title, message_count=conversation.message_count,
                   created_at=conversation.created_at or None, updated_at=conversation.updated_at or None)


class Source(BaseModel):
    """A passage or web page an answer cites. Document sources also carry their file metadata."""
    model_config = ConfigDict(extra="allow")

    tag: str = Field(description="The citation tag used in the answer: '1', '2', ... or 'W1' for web results")
    kind: Literal["document", "attachment", "web"] = Field(
        description="'attachment' = a file attached to this conversation")
    snippet: str = ""


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    sources: list[Source] = []
    cached_from: str | None = Field(None, description="Answered from the cache: the earlier question it matched")


class AttachmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    size_bytes: int
    chunk_count: int
    token_count: int
    warnings: list[str]
    created_at: datetime | None


class ConversationDetail(ConversationOut):
    messages: list[Turn]
    attachments: list[AttachmentOut] = Field(default_factory=list, description="Files attached to this conversation")


class MessageIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"content": "Find candidates with Python and machine learning experience", "allow_web": False}]})

    content: str = Field(min_length=1, max_length=20_000, description="The question (longer than "
                         "MAX_QUESTION_CHARS gets a polite refusal)")
    allow_web: bool = Field(default=True, description="Allow the web-search fallback (never used for resumes)")


class ChatOptions(BaseModel):
    web_search_available: bool = Field(description="Whether the web-search fallback is configured")
    max_question_chars: int


class AnswerOut(BaseModel):
    conversation: ConversationOut
    answer: str
    sources: list[Source]
    route: str | None = Field(description="'documents', 'web' or 'conversation'")
    question: str | None = Field(description="The question as understood (standalone form)")
    steps: list[str] = Field(description="Progress messages, as streamed by the SSE endpoint")
    cached: bool = Field(False, description="Answered from the semantic cache (an earlier, identical question)")
