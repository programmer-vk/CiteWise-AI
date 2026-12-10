"""Conversations and questions. Every conversation is visible only to its owner (others get 404).

Answers search only the caller's categories; the graph refuses questions about other categories.
"""

from collections.abc import AsyncIterable, AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, File, Path, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.sse import EventSourceResponse, ServerSentEvent

from src.api.deps import DB, ActiveAccess, AppSettings, Chat, ClientIP, Limiter, Slots, require
from src.api.errors import ERROR_RESPONSES, AppError, Conflict, NotFound
from src.api.schemas.chat import (THREAD_ID_PATTERN, AnswerOut, AttachmentOut, ChatOptions, ConversationDetail,
                                  ConversationIn, ConversationOut, ConversationRename, MessageIn, Source, Turn)
from src.api.services import catalog
from src.api.services.audit import audit
from src.api.services.chat import TurnSlot, run_turn
from src.api.services.ingest import check_upload
from src.auth.access import AccessContext
from src.auth.permissions import Permission
from src.chat.attachments import AttachmentError
from src.chat.memory.conversations import Conversation
from src.chat.service import ChatEvent, ChatService
from src.common.logger import get_logger

log = get_logger("api.chat")
router = APIRouter(prefix="/chat", tags=["chat"], responses=ERROR_RESPONSES)

Chatter = Annotated[AccessContext, require(Permission.CHAT)]
ThreadId = Annotated[str, Path(pattern=THREAD_ID_PATTERN, description="Conversation id")]

FAILED_MESSAGE = "The answer could not be generated. Try again, or quote the request id when reporting it."


class ChatFailed(AppError):
    status_code, code = 502, "chat_failed"


async def _owned(service: ChatService, thread_id: str, access: AccessContext) -> Conversation:
    """The caller's conversation. Someone else's looks exactly like a missing one."""
    conversation = await run_in_threadpool(service.get_conversation, thread_id)
    if conversation is None or conversation.user_id != access.user_id:
        raise NotFound("Conversation not found")
    return conversation


async def claim_turn(thread_id: ThreadId, access: Chatter, service: Chat, slots: Slots, limiter: Limiter,
                     settings: AppSettings) -> AsyncIterator[TurnSlot]:
    """Checks that run before a question is answered: owner (404), rate limit (429), one turn at a time (409)."""
    await _owned(service, thread_id, access)
    limiter.hit(f"chat:user:{access.user_id}", settings.rate_limit_chat)
    slot = slots.claim(thread_id)
    try:
        yield slot
    finally:
        slot.release_unless_started()


ClaimedTurn = Annotated[TurnSlot, Depends(claim_turn)]


def _sources(data: dict) -> list[Source]:
    return [Source.model_validate(s) for s in data.get("sources") or []]


@router.get("/options", response_model=ChatOptions, summary="What the chat supports (for clients)")
async def options(access: ActiveAccess, settings: AppSettings) -> ChatOptions:
    return ChatOptions(web_search_available=settings.web_search_available,
                       max_question_chars=settings.max_question_chars)


# ---------- conversations ----------

@router.get("/conversations", response_model=list[ConversationOut], summary="Your conversations, newest first")
async def list_conversations(access: ActiveAccess, service: Chat) -> list[ConversationOut]:
    return [ConversationOut.of(c) for c in await run_in_threadpool(service.list_conversations, access.user_id)]


@router.post("/conversations", response_model=ConversationOut, status_code=status.HTTP_201_CREATED,
             summary="Start a conversation")
async def create_conversation(data: ConversationIn, access: Chatter, service: Chat) -> ConversationOut:
    return ConversationOut.of(await run_in_threadpool(service.create_conversation, data.title, access.user_id))


@router.get("/conversations/{thread_id}", response_model=ConversationDetail,
            summary="A conversation with its messages and the sources each answer cites")
async def get_conversation(thread_id: ThreadId, access: ActiveAccess, service: Chat) -> ConversationDetail:
    conversation = await _owned(service, thread_id, access)
    turns = await run_in_threadpool(service.history, thread_id)
    attachments = await run_in_threadpool(service.list_attachments, thread_id)
    return ConversationDetail(**ConversationOut.of(conversation).model_dump(),
                              messages=[Turn.model_validate(t) for t in turns],
                              attachments=[AttachmentOut.model_validate(a) for a in attachments])


@router.patch("/conversations/{thread_id}", response_model=ConversationOut, summary="Rename a conversation")
async def rename_conversation(thread_id: ThreadId, data: ConversationRename, access: ActiveAccess,
                              service: Chat) -> ConversationOut:
    await _owned(service, thread_id, access)
    try:
        await run_in_threadpool(service.rename, thread_id, data.title)
    except ValueError as exc:
        raise AppError(str(exc), code="invalid_title", status_code=422) from None
    return ConversationOut.of(await run_in_threadpool(service.get_conversation, thread_id))


@router.delete("/conversations/{thread_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Delete a conversation and its messages")
async def delete_conversation(thread_id: ThreadId, access: ActiveAccess, service: Chat, slots: Slots) -> None:
    await _owned(service, thread_id, access)
    if slots.is_busy(thread_id):
        raise Conflict("Wait for the current answer to finish before deleting", code="turn_in_progress")
    await run_in_threadpool(service.delete, thread_id)


# ---------- attachments ----------

@router.get("/conversations/{thread_id}/attachments", response_model=list[AttachmentOut],
            summary="Files attached to a conversation")
async def list_attachments(thread_id: ThreadId, access: ActiveAccess, service: Chat) -> list[AttachmentOut]:
    await _owned(service, thread_id, access)
    return [AttachmentOut.model_validate(a) for a in await run_in_threadpool(service.list_attachments, thread_id)]


@router.post(
    "/conversations/{thread_id}/attachments", response_model=AttachmentOut, status_code=status.HTTP_201_CREATED,
    summary="Attach a file to a conversation; its answers then also use the file",
    description="The file is parsed, chunked and embedded for this conversation only: it isn't added to any "
                "category, and nobody else's search can find it. Small files are given to the answer whole; "
                "larger ones are searched. Same file types and checks as ingestion uploads.",
)
async def add_attachment(thread_id: ThreadId, file: Annotated[UploadFile, File()], access: Chatter, service: Chat,
                         db: DB, settings: AppSettings, ip: ClientIP) -> AttachmentOut:
    await _owned(service, thread_id, access)
    limit = settings.attachment_max_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise AppError(f"'{file.filename}' is larger than {settings.attachment_max_mb} MB", code="file_too_large",
                       status_code=413)
    name = check_upload(file.filename, data, await catalog.load_registry(db))
    try:
        attachment = await run_in_threadpool(service.add_attachment, thread_id, name, data, access.user_id)
    except AttachmentError as exc:
        raise AppError(str(exc), code="attachment_rejected", status_code=422) from None
    except Exception as exc:  # noqa: BLE001 - OpenAI or Pinecone unavailable; logged with the request id
        log.exception("Attaching %s to %s failed", name, thread_id)
        raise AppError("The file could not be processed right now. Try again later.", code="attachment_failed",
                       status_code=503) from exc
    audit(db, "chat.attachment_added", actor_id=access.user_id, target=name, ip=ip,
          details={"conversation": thread_id, "attachment_id": attachment.id, "chunks": attachment.chunk_count})
    await db.commit()
    return AttachmentOut.model_validate(attachment)


@router.delete("/conversations/{thread_id}/attachments/{attachment_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Remove an attached file (and its vectors)")
async def remove_attachment(thread_id: ThreadId, attachment_id: Annotated[str, Path(pattern=r"^[0-9a-f]{1,32}$")],
                            access: ActiveAccess, service: Chat) -> None:
    await _owned(service, thread_id, access)
    if not await run_in_threadpool(service.remove_attachment, thread_id, attachment_id):
        raise NotFound("Attachment not found")


# ---------- asking ----------

@router.post("/conversations/{thread_id}/messages", response_model=AnswerOut,
             summary="Ask a question and wait for the whole answer")
async def ask(data: MessageIn, turn: ClaimedTurn, access: Chatter, service: Chat) -> AnswerOut:
    steps, done = [], None
    async for event in run_turn(service, turn, data.content, data.allow_web, access):
        if event.kind == "status":
            steps.append(event.text)
        elif event.kind == "error":
            raise ChatFailed(FAILED_MESSAGE)
        elif event.kind == "done":
            done = event
    if done is None:
        raise ChatFailed(FAILED_MESSAGE)
    conversation = await run_in_threadpool(service.get_conversation, turn.thread_id)
    return AnswerOut(conversation=ConversationOut.of(conversation), answer=done.text, sources=_sources(done.data),
                     route=done.data.get("route"), question=done.data.get("question"), steps=steps,
                     cached=bool(done.data.get("cached")))


@router.post(
    "/conversations/{thread_id}/messages/stream", response_class=EventSourceResponse,
    summary="Ask a question; the answer streams as Server-Sent Events",
    description=(
        "Events, each with a JSON `data` payload:\n\n"
        "- `status`: `{\"text\"}`, a progress step (e.g. *Re-ranked 30 candidates → top 8 passages*)\n"
        "- `token`: `{\"text\"}`, the next piece of the answer\n"
        "- `done`: `{\"conversation\", \"answer\", \"sources\", \"route\", \"question\", \"cached\"}`, always last "
        "on success. "
        "Fixed replies (refusals) arrive only here, without `token` events.\n"
        "- `error`: `{\"code\", \"message\", \"request_id\"}`, last on failure\n\n"
        "If the client disconnects, the answer still finishes and is saved in the conversation."
    ),
)
async def ask_stream(data: MessageIn, turn: ClaimedTurn, access: Chatter, service: Chat,
                     request: Request) -> AsyncIterable[ServerSentEvent]:
    async for event in run_turn(service, turn, data.content, data.allow_web, access):
        yield await _sse(event, service, turn.thread_id, request)


async def _sse(event: ChatEvent, service: ChatService, thread_id: str, request: Request) -> ServerSentEvent:
    if event.kind == "done":
        conversation = await run_in_threadpool(service.get_conversation, thread_id)
        payload = {"conversation": ConversationOut.of(conversation).model_dump(mode="json"), "answer": event.text,
                   "sources": [s.model_dump(mode="json") for s in _sources(event.data)],
                   "route": event.data.get("route"), "question": event.data.get("question"),
                   "cached": bool(event.data.get("cached"))}
    elif event.kind == "error":  # the details are in the server log; never sent to the client
        payload = {"code": ChatFailed.code, "message": FAILED_MESSAGE,
                   "request_id": getattr(request.state, "request_id", None)}
    else:
        payload = {"text": event.text}
    return ServerSentEvent(event=event.kind, data=payload)
