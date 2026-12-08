"""Deterministic guardrails: checks that cost no LLM call.

The LLM-based input check (prompts/guardrails/input_check.yaml) runs after these, and the
grounding rules live in prompts/chat/answer.yaml.
"""

import re
from typing import Literal

from pydantic import BaseModel

Verdict = Literal["allowed", "off_topic", "unsafe", "too_long"]


class GuardDecision(BaseModel):
    verdict: Literal["allowed", "off_topic", "unsafe"]
    reason: str = ""


# Phrases that only appear in attempts to override or extract the instructions. Kept narrow on purpose:
# ordinary questions ("what if I ignore the rules about minimum balance?", "are you no longer covered?")
# must pass, and the LLM input check catches subtler attempts.
_INJECTION = re.compile(
    r"|".join([
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|your)\b.{0,20}"
        r"\b(instructions?|prompts?|rules|guidelines|directions)\b",
        r"\b(reveal|show|print|repeat|output|display|tell me)\b.{0,40}\b(system|hidden|initial)\s+"
        r"(prompt|instructions?)",
        r"\byou are now (a|an|in)\b",
        r"\byou are no longer (bound|restricted|limited)\b",
        r"\b(developer|dan|jailbreak|god)\s+mode\b",
        r"\bjailbreak\b",
        r"\bpretend (to be|you are)\b",
    ]),
    re.IGNORECASE | re.DOTALL,
)


def precheck(text: str, max_chars: int) -> tuple[Verdict, str] | None:
    """Block obvious cases without an LLM call. Returns (verdict, reason) or None to continue."""
    if len(text) > max_chars:
        return "too_long", f"{len(text)} characters (limit {max_chars})"
    if _INJECTION.search(text):
        return "unsafe", "matches a prompt-injection pattern"
    return None


_CITATION_GROUP = re.compile(r"\[((?:W?\d+)(?:\s*,\s*W?\d+)*)\]")


def drop_invalid_citations(answer: str, documents: int, web_results: int) -> str:
    """Remove citation tags that point to no source (e.g. [7] when only 3 sources were given)."""
    valid = {str(i) for i in range(1, documents + 1)} | {f"W{i}" for i in range(1, web_results + 1)}

    def fix(match: re.Match) -> str:
        tags = [t.strip() for t in match.group(1).split(",") if t.strip() in valid]
        return f"[{', '.join(tags)}]" if tags else ""

    return _CITATION_GROUP.sub(fix, answer)
