"""Running chat turns for the API.

A turn runs in its own worker thread and sends its events to the request through a queue. The
thread isn't tied to the HTTP response: if the client disconnects mid-stream, the turn still
finishes and is saved, and only then is the conversation free for the next question.
"""

import asyncio
import contextvars
import threading
from collections.abc import AsyncIterator

from src.api.errors import Conflict
from src.auth.access import AccessContext
from src.chat.service import ChatEvent, ChatService
from src.common.logger import get_logger

log = get_logger("api.chat")


def allowed_categories(access: AccessContext) -> list[str] | None:
    """What the chat may search for this caller. None = every category, including future ones."""
    return None if access.all_categories else sorted(access.categories)


class TurnSlots:
    """Conversations with a turn in progress (per API process).

    Two turns at once on one conversation would interleave their checkpoints, so the second gets 409.
    """

    def __init__(self):
        self._busy: set[str] = set()
        self._lock = threading.Lock()

    def claim(self, thread_id: str) -> "TurnSlot":
        with self._lock:
            if thread_id in self._busy:
                raise Conflict("This conversation is still answering the previous question", code="turn_in_progress")
            self._busy.add(thread_id)
        return TurnSlot(self, thread_id)

    def is_busy(self, thread_id: str) -> bool:
        with self._lock:
            return thread_id in self._busy

    def release(self, thread_id: str) -> None:
        with self._lock:
            self._busy.discard(thread_id)


class TurnSlot:
    """A claimed conversation. Released by the turn's thread when it ends, or by the request if no turn started."""

    def __init__(self, slots: TurnSlots, thread_id: str):
        self.slots, self.thread_id, self.started = slots, thread_id, False

    def release_unless_started(self) -> None:
        if not self.started:
            self.slots.release(self.thread_id)


async def run_turn(service: ChatService, slot: TurnSlot, text: str, allow_web: bool,
                   access: AccessContext) -> AsyncIterator[ChatEvent]:
    """Run one turn in a worker thread and yield its events (status, token, done or error)."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[ChatEvent | None] = asyncio.Queue()

    def put(item: ChatEvent | None) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:  # the event loop has closed (shutdown); the turn still completes and is saved
            pass

    def produce() -> None:
        try:
            for event in service.ask(slot.thread_id, text, allow_web, user_id=access.user_id,
                                     allowed_categories=allowed_categories(access)):
                put(event)
        except Exception:  # noqa: BLE001 - e.g. the database failed after the answer; logged with the request id
            log.exception("Chat turn failed (conversation %s)", slot.thread_id)
            put(ChatEvent("error", "internal error"))
        finally:
            slot.slots.release(slot.thread_id)
            put(None)

    loop.run_in_executor(None, contextvars.copy_context().run, produce)  # keeps the request id in log lines
    slot.started = True  # from here the thread releases the slot
    while (event := await queue.get()) is not None:
        yield event
