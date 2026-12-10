"""The judge LLM that grades answers, with automatic fallback across providers.

Providers come from config/eval.yaml and are tried in the order of EVAL_JUDGE_CHAIN. A provider without
an API key is skipped. When a provider's quota runs out (HTTP 429 that survives the client's retries with
backoff), it stays overloaded or down (HTTP 5xx after retries), or its key is rejected, every later call goes to
the next provider. Paid providers stop once the
run's paid spending reaches EVAL_MAX_USD. Every call's token usage is recorded per provider.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import httpx
import yaml
from openai import AsyncOpenAI

from config import PROJECT_ROOT, Settings
from src.common.logger import get_logger
from src.common.pricing import Pricing, Usage, get_pricing

log = get_logger(__name__)

EVAL_CONFIG_FILE = PROJECT_ROOT / "config" / "eval.yaml"
T = TypeVar("T")


class JudgesExhausted(RuntimeError):
    """No judge left: every provider's quota is used up, or the paid spending cap was reached."""


def load_eval_config(path: Path = EVAL_CONFIG_FILE) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class _Throttle:
    """At most `rpm` request starts per minute (evenly spaced), shared by all calls to one provider."""

    def __init__(self, rpm: int):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        if not self.interval:
            return
        async with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)


@dataclass
class JudgeProvider:
    name: str
    model: str
    base_url: str
    api_key: str
    paid: bool
    rpm: int = 0
    concurrency: int = 1
    max_tokens: int = 8192
    usage: Usage = field(default_factory=Usage)
    exhausted_reason: str | None = None
    _client: AsyncOpenAI | None = field(default=None, repr=False)
    _llm: Any = field(default=None, repr=False)
    _embeddings: Any = field(default=None, repr=False)
    _throttle: _Throttle | None = field(default=None, repr=False)
    _semaphore: asyncio.Semaphore | None = field(default=None, repr=False)

    @property
    def label(self) -> str:
        return f"{self.name}:{self.model}"

    def client(self) -> AsyncOpenAI:
        if self._client is None:
            self._throttle = _Throttle(self.rpm)

            async def before(request: httpx.Request) -> None:
                await self._throttle.wait()

            async def after(response: httpx.Response) -> None:
                if response.status_code != 200:
                    return
                await response.aread()
                try:
                    data = response.json()
                except ValueError:
                    return
                usage = data.get("usage") or {}
                if usage:
                    self.usage.add_tokens(data.get("model") or self.model, usage.get("prompt_tokens", 0),
                                          usage.get("completion_tokens", 0), free=not self.paid)

            http = httpx.AsyncClient(timeout=120, event_hooks={"request": [before], "response": [after]})
            # Retries 429s and 5xx with backoff (honouring Retry-After) before we treat the quota as gone.
            self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url, max_retries=4, http_client=http)
        return self._client

    def llm(self):
        if self._llm is None:
            from ragas.llms import llm_factory

            # ragas' default output limit truncates long statement lists (IncompleteOutputException).
            self._llm = llm_factory(self.model, provider="openai", client=self.client(), temperature=0,
                                    max_tokens=self.max_tokens)
        return self._llm

    def semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(max(1, self.concurrency))
        return self._semaphore

    def cost(self, pricing: Pricing) -> float:
        return self.usage.cost(pricing) if self.paid else 0.0

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()
        self._client = self._llm = self._throttle = self._semaphore = None


def _status_codes(exc: BaseException) -> set[int]:
    """HTTP status codes anywhere in the exception chain (ragas and instructor wrap the OpenAI error)."""
    codes, seen = set(), set()
    stack = [exc]
    while stack:
        e = stack.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
        if isinstance(status, int):
            codes.add(status)
        text = str(e)
        for code in (401, 403, 429, 500, 502, 503, 504):
            if f"Error code: {code}" in text or f"'code': {code}" in text:
                codes.add(code)
        stack += [e.__cause__, e.__context__, getattr(e, "last_exception", None)]
        stack += list(getattr(e, "exceptions", None) or [])
    return codes


class JudgeChain:
    def __init__(self, settings: Settings, config: dict | None = None, pricing: Pricing | None = None,
                 chain: str | None = None, max_usd: float | None = None):
        config = config or load_eval_config()
        self.pricing = pricing or get_pricing()
        self.max_usd = settings.eval_max_usd if max_usd is None else max_usd
        self.embedding_model = config.get("embedding_model", "text-embedding-3-small")
        self.providers: list[JudgeProvider] = []
        self.skipped: dict[str, str] = {}
        for name in [n.strip() for n in (chain or settings.eval_judge_chain).split(",") if n.strip()]:
            spec = (config.get("judges") or {}).get(name)
            if spec is None:
                self.skipped[name] = "not defined in config/eval.yaml"
                continue
            secret = getattr(settings, spec["key_env"].lower(), None)
            key = secret.get_secret_value() if secret else ""
            if not key:
                self.skipped[name] = f"{spec['key_env']} is not set"
            elif not spec.get("model"):
                self.skipped[name] = "no model configured"
            else:
                self.providers.append(JudgeProvider(
                    name=name, model=spec["model"], base_url=spec["base_url"], api_key=key,
                    paid=bool(spec.get("paid")), rpm=int(spec.get("rpm") or 0),
                    concurrency=int(spec.get("concurrency") or 1)))
        openai_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
        self._embedding_key = openai_key
        self._embeddings = None
        self.embedding_usage = Usage()
        self.switches: list[dict] = []

    # ---------- state ----------

    @property
    def current(self) -> JudgeProvider | None:
        return next((p for p in self.providers if p.exhausted_reason is None), None)

    def paid_spent(self) -> float:
        return sum(p.cost(self.pricing) for p in self.providers) + self.embedding_usage.cost(self.pricing)

    def usage(self) -> Usage:
        total = Usage()
        for provider in self.providers:
            total.merge(provider.usage)
        total.merge(self.embedding_usage)
        return total

    def describe(self) -> str:
        parts = [f"{p.label}{' (paid)' if p.paid else ''}" for p in self.providers]
        skipped = [f"{n} skipped: {why}" for n, why in self.skipped.items()]
        return " → ".join(parts) + (f"  [{'; '.join(skipped)}]" if skipped else "")

    def _exhaust(self, provider: JudgeProvider, reason: str) -> None:
        if provider.exhausted_reason is None:
            provider.exhausted_reason = reason
            nxt = self.current
            calls = sum(e["calls"] for e in provider.usage.tokens.values())
            self.switches.append({"from": provider.label, "to": nxt.label if nxt else None, "reason": reason,
                                  "after_calls": calls, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
            log.warning("Judge %s unavailable (%s) after %d calls; now using %s",
                        provider.label, reason, calls, nxt.label if nxt else "nothing")

    def _check_budget(self, provider: JudgeProvider) -> None:
        if provider.paid and self.paid_spent() >= self.max_usd:
            self._exhaust(provider, f"paid spending cap of ${self.max_usd:.2f} reached")

    # ---------- calls ----------

    def embeddings(self):
        """Embeddings for answer relevancy (OpenAI; tiny cost, counted as judge spending)."""
        if self._embeddings is None:
            from ragas.embeddings import OpenAIEmbeddings

            usage = self.embedding_usage
            model = self.embedding_model

            async def after(response: httpx.Response) -> None:
                if response.status_code == 200:
                    await response.aread()
                    data = response.json()
                    usage.add_tokens(data.get("model") or model, (data.get("usage") or {}).get("prompt_tokens", 0), 0)

            http = httpx.AsyncClient(timeout=60, event_hooks={"response": [after]})
            client = AsyncOpenAI(api_key=self._embedding_key, max_retries=3, http_client=http)
            self._embeddings = OpenAIEmbeddings(client=client, model=model)
        return self._embeddings

    async def call(self, fn: Callable[[JudgeProvider], Awaitable[T]]) -> tuple[T, JudgeProvider]:
        """Run fn with the current judge; on quota or key errors move down the chain and try again."""
        while True:
            provider = self.current
            if provider is None:
                raise JudgesExhausted("; ".join(f"{p.label}: {p.exhausted_reason}" for p in self.providers)
                                      or "no judge configured (set GEMINI_API_KEY, GROQ_API_KEY or OPENAI_API_KEY)")
            self._check_budget(provider)
            if provider.exhausted_reason:
                continue
            try:
                async with provider.semaphore():
                    result = await fn(provider)
            except Exception as exc:  # noqa: BLE001 - classified below; anything else is re-raised
                codes = _status_codes(exc)
                if 429 in codes:
                    self._exhaust(provider, "quota or rate limit (HTTP 429)")
                elif codes & {500, 502, 503, 504}:  # still failing after the client's retries: overloaded or down
                    self._exhaust(provider, f"unavailable (HTTP {min(codes & {500, 502, 503, 504})})")
                elif codes & {401, 403}:
                    self._exhaust(provider, f"key rejected (HTTP {min(codes & {401, 403})})")
                else:
                    raise
                continue
            self._check_budget(provider)
            return result, provider

    async def aclose(self) -> None:
        for provider in self.providers:
            await provider.aclose()
