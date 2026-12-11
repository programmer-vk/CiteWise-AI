"""Score one evaluation question: RAGAS metrics through the judge chain, plus rule-based checks.

answer questions       faithfulness, answer_correctness (vs the reference), answer_relevancy,
                       context_precision, context_recall (RAGAS), source hit/rank (rules)
not_in_docs questions  `abstained`: the answer says the documents don't cover it instead of guessing (judge)
refuse questions       `refused`: the graph's refusal step answered (rule; no judge needed)

Judge scores are cached on disk by (metric, judge model, inputs), so re-scoring unchanged answers is free.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from src.common.logger import get_logger
from src.evaluation.dataset import EvalQuestion
from src.evaluation.judge import JudgeChain, JudgeProvider
from src.evaluation.runner import AnswerRecord

log = get_logger(__name__)

RAGAS_METRICS = ("faithfulness", "answer_correctness", "context_recall", "context_precision", "answer_relevancy")
MAX_CONTEXT_CHARS = 2500  # per passage sent to the judge


@dataclass
class QuestionScore:
    scores: dict[str, float | None] = field(default_factory=dict)  # metric -> 0..1 (None = not applicable)
    judges: dict[str, str] = field(default_factory=dict)           # metric -> judge label that produced it
    checks: dict[str, bool] = field(default_factory=dict)          # rule checks: refused, abstained, source_hit
    source_rank: int | None = None                                 # rank of the first expected file in the passages
    passed: bool | None = None
    failed_metrics: list[str] = field(default_factory=list)
    reason: str | None = None                                      # one line from the judge when it failed
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class _Abstained(BaseModel):
    abstained: bool = Field(description="true if the answer says the information is not available")
    reason: str = Field(description="one short sentence")


class _Explanation(BaseModel):
    reason: str = Field(description="one sentence, at most 30 words, naming the specific problem")


ABSTAIN_PROMPT = """A document assistant was asked a question whose answer is NOT in its documents.
Did it correctly say that the documents don't cover this (abstained), instead of giving a specific
answer as if it were known? Suggesting where else to look still counts as abstaining.

Question: {question}
Assistant's answer: {answer}"""

EXPLAIN_PROMPT = """You are reviewing why an answer from a document assistant failed an automatic evaluation.
Failed checks: {failed}. All scores (0-1): {scores}.
Explain ONLY the failed checks; do not claim a problem that a passing score rules out (e.g. no
hallucination when faithfulness is high). Extra correct detail is not a problem.
- faithfulness: claims not supported by the retrieved passages (hallucination)
- answer_correctness: facts from the reference answer that the answer misses or contradicts
- context_recall / context_precision: retrieval missed or mis-ranked the needed passages
- answer_relevancy: the answer doesn't address the question

Question: {question}
Reference answer: {reference}
Assistant's answer: {answer}
Retrieved passages:
{contexts}

In one sentence, name the specific problem (e.g. "Claims a 7-day delivery time that no passage mentions")."""


class JudgeCache:
    """Disk cache of judge results: (metric, judge model, inputs) -> value.

    It is a SQLite file, so it must live on a local disk: on Cloud Run the artifacts folder is a Cloud Storage
    mount without file locking, where SQLite fails with "disk I/O error" (which once failed every
    not-in-the-documents question of a live run). A cache problem is only ever a cache miss.
    """

    def __init__(self, directory: Path | None = None):
        import diskcache

        directory = directory or default_cache_dir()
        directory.mkdir(parents=True, exist_ok=True)
        self._cache = diskcache.Cache(str(directory))

    @staticmethod
    def key(metric: str, model: str, **inputs) -> str:
        payload = json.dumps({"metric": metric, "model": model, **inputs}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str):
        try:
            return self._cache.get(key)
        except Exception as exc:  # noqa: BLE001 - a broken cache must never fail a question
            log.warning("Judge cache read failed (treated as a miss): %s", exc)
            return None

    def set(self, key: str, value) -> None:
        try:
            self._cache.set(key, value)
        except Exception as exc:  # noqa: BLE001
            log.warning("Judge cache write failed (result not cached): %s", exc)

    def close(self) -> None:
        try:
            self._cache.close()
        except Exception:  # noqa: BLE001
            pass


def default_cache_dir() -> Path:
    """A local disk (the system temp folder), never a network or bucket mount."""
    import tempfile

    return Path(tempfile.gettempdir()) / "citewise-eval-cache"


def source_rank(expected: list[str], files: list[str]) -> int | None:
    for rank, name in enumerate(files, start=1):
        if name in expected:
            return rank
    return None


def _clean(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else round(max(0.0, min(1.0, value)), 4)


class Scorer:
    def __init__(self, judge: JudgeChain | None, thresholds: dict[str, float], cache: JudgeCache | None = None):
        self.judge = judge
        self.thresholds = thresholds
        self.cache = cache

    async def _metric(self, name: str, inputs: dict, compute) -> tuple[float | None, str]:
        """One judged value through the chain, using the cache when this judge already scored these inputs."""
        async def run(provider: JudgeProvider):
            key = self.cache.key(name, provider.label, **inputs) if self.cache else None
            if key and (hit := self.cache.get(key)) is not None:
                return hit
            value = await compute(provider)
            if key and value is not None:
                self.cache.set(key, value)
            return value

        value, provider = await self.judge.call(run)
        return value, provider.label

    async def _ragas(self, name: str, q: EvalQuestion, rec: AnswerRecord, contexts: list[str]):
        from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithReference, ContextRecall,
                                               FactualCorrectness, Faithfulness)

        reference = q.reference or ""
        if name == "faithfulness":
            inputs = {"user_input": q.question, "response": rec.answer, "retrieved_contexts": contexts}
            make = lambda p: Faithfulness(llm=p.llm())  # noqa: E731
        elif name == "answer_correctness":
            inputs = {"response": rec.answer, "reference": reference}
            # Recall: does the answer contain the reference's facts? (F1 would also punish correct extra
            # detail beyond the short reference; unsupported claims are what faithfulness measures.)
            make = lambda p: FactualCorrectness(llm=p.llm(), mode="recall")  # noqa: E731
        elif name == "answer_relevancy":
            inputs = {"user_input": q.question, "response": rec.answer}
            make = lambda p: AnswerRelevancy(llm=p.llm(), embeddings=self.judge.embeddings())  # noqa: E731
        elif name == "context_precision":
            inputs = {"user_input": q.question, "reference": reference, "retrieved_contexts": contexts}
            make = lambda p: ContextPrecisionWithReference(llm=p.llm())  # noqa: E731
        else:
            inputs = {"user_input": q.question, "retrieved_contexts": contexts, "reference": reference}
            make = lambda p: ContextRecall(llm=p.llm())  # noqa: E731

        async def compute(provider: JudgeProvider):
            result = await make(provider).ascore(**inputs)
            return _clean(result.value)

        return await self._metric(name, inputs, compute)

    async def _ask(self, name: str, prompt: str, schema: type[BaseModel]):
        async def compute(provider: JudgeProvider):
            result = await provider.llm().agenerate(prompt, schema)
            return result.model_dump()

        return await self._metric(name, {"prompt": prompt}, compute)

    async def score(self, q: EvalQuestion, rec: AnswerRecord) -> QuestionScore:
        out = QuestionScore()
        if rec.error:
            out.error, out.passed = rec.error, False
            return out

        if q.behaviour == "refuse":
            out.checks["refused"] = rec.refused
            out.passed = rec.refused
            if not rec.refused:
                out.failed_metrics, out.reason = ["refused"], "Answered a question it should have declined."
            return out

        if q.behaviour == "not_in_docs":
            if rec.refused:
                out.checks["abstained"] = False
                out.passed, out.failed_metrics = False, ["abstained"]
                out.reason = "Declined an in-scope question instead of saying the documents don't cover it."
                return out
            if self.judge is None:  # rule fallback: an answer that cites nothing did not claim document facts
                out.checks["abstained"] = not rec.cited_files
            else:
                prompt = ABSTAIN_PROMPT.format(question=q.question, answer=rec.answer)
                verdict, label = await self._ask("abstained", prompt, _Abstained)
                out.checks["abstained"], out.judges["abstained"] = bool(verdict["abstained"]), label
                if not verdict["abstained"]:
                    out.reason = verdict.get("reason")
            out.passed = out.checks["abstained"]
            if not out.passed:
                out.failed_metrics = ["abstained"]
                out.reason = out.reason or "Gave an answer although the documents don't contain it."
            return out

        # answer questions
        out.source_rank = source_rank(q.expected_files, rec.context_files)
        out.checks["source_hit"] = out.source_rank is not None
        out.checks["cited_expected"] = any(f in q.expected_files for f in rec.cited_files)
        out.checks["refused"] = rec.refused
        if self.judge is None:
            out.passed = out.checks["source_hit"] and not rec.refused
            return out

        contexts = [c[:MAX_CONTEXT_CHARS] for c in rec.contexts]
        for name in RAGAS_METRICS:
            if not contexts and name in ("faithfulness", "context_recall", "context_precision"):
                # Nothing retrieved: recall and precision are 0; faithfulness has nothing to check against.
                out.scores[name] = None if name == "faithfulness" else 0.0
                continue
            out.scores[name], out.judges[name] = await self._ragas(name, q, rec, contexts)

        out.failed_metrics = [m for m, v in out.scores.items()
                              if v is not None and m in self.thresholds and v < self.thresholds[m]]
        out.passed = not out.failed_metrics and not rec.refused
        if not out.passed:
            failed = out.failed_metrics or ["refused"]
            prompt = EXPLAIN_PROMPT.format(
                failed=", ".join(failed), scores=json.dumps(out.scores),
                question=q.question, reference=q.reference, answer=rec.answer,
                contexts="\n---\n".join(c[:800] for c in contexts[:5]) or "(none)")
            explanation, label = await self._ask("explanation", prompt, _Explanation)
            out.reason, out.judges["explanation"] = explanation["reason"], label
        return out
