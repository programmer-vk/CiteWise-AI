"""What part of the conversation the LLM sees: a running summary plus the most recent messages."""

from langchain_core.messages import AnyMessage, BaseMessage, trim_messages

from config.settings import Settings
from src.common.utils import count_tokens


def message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if isinstance(block, dict))


def _count_message_tokens(messages: list[BaseMessage]) -> int:
    return sum(count_tokens(message_text(m)) + 4 for m in messages)


def recent_messages(state: dict, settings: Settings) -> list[AnyMessage]:
    """Messages not yet folded into the summary, trimmed from the oldest end to the token budget."""
    messages = state.get("messages", [])[state.get("summary_upto", 0):]
    return trim_messages(
        messages,
        max_tokens=settings.history_max_tokens,
        token_counter=_count_message_tokens,
        strategy="last",
        start_on="human",
        include_system=False,
        allow_partial=False,
    )


def transcript(messages: list[BaseMessage], max_chars: int = 1500) -> str:
    lines = []
    for m in messages:
        role = "User" if m.type == "human" else "Assistant"
        text = message_text(m)
        lines.append(f"{role}: {text[:max_chars]}{' ...' if len(text) > max_chars else ''}")
    return "\n".join(lines)


def needs_summary(state: dict, settings: Settings) -> bool:
    unsummarised = len(state.get("messages", [])) - state.get("summary_upto", 0)
    return unsummarised > settings.summarize_after_messages
