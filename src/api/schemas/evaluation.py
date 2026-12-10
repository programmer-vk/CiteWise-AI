from typing import Literal

from pydantic import BaseModel, Field


class EvalRunIn(BaseModel):
    categories: list[str] | None = Field(None, description="Only these categories (default: all)")
    ids: list[str] | None = Field(None, description="Only these question ids")
    limit: int | None = Field(None, ge=1, le=500, description="Sample this many questions across categories")
    include_unreviewed: bool = Field(False, description="Also score reference answers nobody has checked yet")
    use_judge: bool = Field(True, description="False: rule checks only (refusals, sources found); no LLM judge")
    judge_chain: str | None = Field(None, pattern=r"^[a-z]+(,[a-z]+)*$",
                                    description="Override EVAL_JUDGE_CHAIN, e.g. 'openai' for one judge throughout")
    max_usd: float | None = Field(None, ge=0, le=20, description="Paid judge spending cap for this run")


class EvalRunOut(BaseModel):
    id: str
    status: str
    started_at: str | None
    finished_at: str | None
    started_by: int | None
    job_id: int | None
    config: dict
    options: dict
    question_count: int
    summary: dict | None
    judge_switches: list[dict]
    paused_reason: str | None


class EvalResultOut(BaseModel):
    question_id: str
    category: str | None
    behaviour: Literal["answer", "not_in_docs", "refuse"] | None
    question: str | None
    reference: str | None
    expected_files: list[str]
    answer: str | None
    contexts: list[str]
    context_files: list[str]
    cited_files: list[str]
    refused: bool | None
    latency_ms: int | None
    usage: dict
    passed: bool | None
    scores: dict[str, float | None]
    judges: dict[str, str]
    checks: dict[str, bool]
    source_rank: int | None
    failed_metrics: list[str]
    reason: str | None
    error: str | None


class EstimateOut(BaseModel):
    questions: int
    answer_questions: int
    answering_usd: float
    judging_usd: float
    judging_note: str
    judges: dict


class DatasetOut(BaseModel):
    questions: int
    fingerprint: str
    by_behaviour: dict[str, int]
    by_category: dict[str, int]
    answer_questions: int
    reviewed: int


class OverviewOut(BaseModel):
    dataset: DatasetOut
    judges: dict
    thresholds: dict[str, float]


class CompareOut(BaseModel):
    a: str
    b: str
    metrics: dict[str, dict]
    fixed: list[str] = Field(description="Questions that failed in run a and pass in run b")
    broken: list[str] = Field(description="Questions that passed in run a and fail in run b")
    config_changes: dict[str, dict]
    same_judges: bool
    judges: dict[str, list[str]]
