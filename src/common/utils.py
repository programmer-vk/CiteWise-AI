import hashlib
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import tiktoken
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

from config.settings import get_settings

_HASH_BLOCK = 1 << 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(_HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_id_from_hash(file_hash: str) -> str:
    """Short, stable file id used inside Pinecone vector ids."""
    return file_hash[:16]


@lru_cache
def get_encoder(encoding: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding)


def count_tokens(text: str, encoding: str | None = None) -> int:
    return len(get_encoder(encoding or get_settings().tokenizer_encoding).encode(text, disallowed_special=()))


def slugify(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return value or "uncategorized"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def api_retry(*exception_types: type[BaseException], attempts: int = 5):
    """Retry decorator for network calls (OpenAI, Pinecone) with jittered backoff."""
    return retry(
        retry=retry_if_exception_type(exception_types or (Exception,)),
        wait=wait_random_exponential(multiplier=1, max=30),
        stop=stop_after_attempt(attempts),
        reraise=True,
    )
