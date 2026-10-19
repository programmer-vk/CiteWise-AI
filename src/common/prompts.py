"""Load prompt templates from the prompts/ folder (format: prompts/README.md)."""

from functools import lru_cache
from pathlib import Path

import yaml
from langchain_core.prompts import BasePromptTemplate, ChatPromptTemplate, MessagesPlaceholder, PromptTemplate

from config.settings import get_settings

_ROLES = {"system", "human", "ai"}


def _build(data: dict, name: str) -> BasePromptTemplate:
    kind = data.get("type", "chat")
    if kind == "text":
        return PromptTemplate.from_template(data["template"])
    if kind != "chat":
        raise ValueError(f"Prompt '{name}': unknown type '{kind}'")

    messages = []
    for item in data.get("messages") or []:
        if "placeholder" in item:
            messages.append(MessagesPlaceholder(item["placeholder"]))
        elif item.get("role") in _ROLES:
            messages.append((item["role"], item["template"]))
        else:
            raise ValueError(f"Prompt '{name}': each message needs a role ({', '.join(sorted(_ROLES))}) or a placeholder")
    if not messages:
        raise ValueError(f"Prompt '{name}' has no messages")
    return ChatPromptTemplate.from_messages(messages)


def _read(path: Path, name: str) -> BasePromptTemplate:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if data.get("name") != name:
        raise ValueError(f"{path}: 'name' must be '{name}' (the file path), got {data.get('name')!r}")
    template = _build(data, name)

    declared, actual = set(data.get("input_variables") or []), set(template.input_variables)
    if declared != actual:
        raise ValueError(f"Prompt '{name}': input_variables {sorted(declared)} don't match the template's "
                         f"variables {sorted(actual)}")
    template.name = name
    template.metadata = {"prompt": name, "prompt_version": data.get("version", 1)}
    return template


@lru_cache
def load_prompt(name: str) -> BasePromptTemplate:
    """Load prompts/<name>.yaml, e.g. load_prompt("chat/answer")."""
    path = get_settings().prompts_dir / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"No prompt '{name}' at {path}")
    return _read(path, name)


def render_text(name: str, **variables) -> str:
    """Fill a prompt and return plain text (for type: text prompts and fixed replies)."""
    return load_prompt(name).format(**variables)


def prompt_names() -> list[str]:
    root = get_settings().prompts_dir
    return sorted(p.relative_to(root).with_suffix("").as_posix() for p in root.rglob("*.yaml"))
