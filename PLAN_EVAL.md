# Plan: Answer-quality evaluation (RAGAS) and cost tracking

**Goal:** prove with numbers that CiteWise answers correctly, stays faithful to its sources and knows what it costs. Admins get an **Evaluation** tab and a **Usage & cost** tab. Interviewers can open them with the demo account and see:

- how accurate the answers are, measured against hand-checked reference answers (ground truth);
- how faithful the answers are to the retrieved passages, i.e. not hallucinated;
- how good retrieval is;
- whether the system refuses when it should;
- what each answer costs, and what the whole system costs per day.

Retrieval quality is already measured by `scripts/eval_retrieval.py` (hit@k and MRR over `eval/retrieval_questions.yaml`, 39 questions). This plan adds generation quality, cost, persistence and a UI on top of it. The chat graph, retrieval and ingestion don't change.

---

## 1. What we measure

| Metric | Question it answers | Source | Needs ground truth |
|---|---|---|---|
| **Faithfulness** | Is every claim in the answer supported by the retrieved passages? (hallucination check) | RAGAS `Faithfulness` | no |
| **Answer correctness** | Does the answer contain every fact in the reference answer? | RAGAS `FactualCorrectness`, *recall* mode. F1 mode also penalised correct extra detail: a complete step-by-step answer scored 0.41. Unsupported claims are what faithfulness measures. | yes |
| **Answer relevancy** | Does the answer address the question that was asked? Reported, but not a pass/fail gate, because it is embedding-based and marks down complete answers. | RAGAS `AnswerRelevancy` | no |
| **Context precision** | Are the relevant passages ranked above the irrelevant ones? | RAGAS `LLMContextPrecisionWithReference` | yes |
| **Context recall** | Did retrieval find everything needed for the reference answer? | RAGAS `LLMContextRecall` | yes |
| **Source hit@k / MRR** | Was the expected file among the cited sources? | existing `eval_retrieval` logic, no LLM | expected files |
| **Correct refusals** | Does it decline off-topic, unsafe or no-access questions, and say "not in the documents" instead of guessing? | rule-based check of `guard_verdict`, `route` and the answer | expected behaviour |
| **Latency** | p50 and p95 seconds per answer | timer around each turn | no |
| **Cost** | USD per answer and per run, split into *system* (answering) and *judge* (grading) | token counts × price table | no |

**Pass/fail thresholds** are set in `config/eval.yaml`. Proposed starting values: faithfulness ≥ 0.85, answer correctness ≥ 0.70, context recall ≥ 0.80, refusal accuracy = 100%. They make the dashboard show green or red, and they let CI fail when quality drops.

## 2. Ground-truth dataset

**File:** `eval/rag_questions.yaml`. It is version-controlled and reviewed like code. It sits next to `retrieval_questions.yaml`; the retrieval script keeps working unchanged.

```yaml
questions:
  - id: bank-cheque-book
    question: "How do I get a new cheque book?"
    category: banking
    expected_files: ["Apply for a Cheque Book.pdf"]
    reference: >-                       # the ground-truth answer, checked by a person against the source file
      Request it through net banking, the mobile app, an ATM or at the branch; it is delivered
      to the registered address within ...
    behaviour: answer                   # answer | refuse | not_in_docs
  - id: refuse-offtopic-recipe
    question: "Give me a recipe for butter chicken"
    behaviour: refuse
  - id: notindocs-bank-crypto
    question: "What is ZX Bank's Bitcoin trading fee?"
    category: banking
    behaviour: not_in_docs              # must say the documents don't cover it, not invent a fee
```

**Target size:** about 60 questions.
- **40 answerable questions:** the existing 39 retrieval questions plus a few multi-document ones, each with a reference answer.
- **10 "not in the documents" questions.**
- **10 refusal questions:** off-topic, prompt injection, and asking about resumes without access.

**How the reference answers are produced:**
1. `scripts/draft_references.py` reads each expected file and asks the LLM to draft a 1–3 sentence answer.
2. A person checks each draft against the source and edits it.
3. The `reviewed: true` flag is set only after that check.

The runner skips unreviewed items by default. The README states that the ground truth was human-checked; that's the claim interviewers will probe. The RAGAS test-set generator is *not* used for the headline numbers, because synthetic questions graded by the same model family inflate the scores. It can be added later as a separate "synthetic" suite.

**Resumes (`cv`):** keep the needle questions. Their references are about a specific person's experience, which is fine because the dataset is synthetic or public.

## 3. Running an evaluation

### Module `src/evaluation/`

**`dataset.py`** loads and validates the YAML with Pydantic.

**`runner.py`** works through each question:
1. Run the real chat graph with a fresh in-memory checkpointer and web search off. This stops eval turns from polluting conversations, and keeps the results reproducible.
2. Read the final state:
   - the answer;
   - the graded `documents`, which become the RAGAS `retrieved_contexts`;
   - the `sources`, `guard_verdict`, `route` and latency.
3. Record token usage for every LLM call with a LangChain callback (`UsageCollector`, which reads the `usage_metadata` on each response). It also counts embedding tokens, Pinecone rerank units and Tavily calls.

**`scoring.py`:**
- builds a RAGAS `EvaluationDataset` with fields `user_input`, `response`, `retrieved_contexts` and `reference`;
- runs the metrics from section 1 with the judge LLM, through `LangchainLLMWrapper(ChatOpenAI(model=EVAL_JUDGE_MODEL))`;
- collects the judge's token usage separately;
- adds the rule-based refusal check and the hit@k/MRR scores.

**`pricing.py`:**
- `config/pricing.yaml` maps each model to its USD price per 1M input and output tokens, plus per-unit prices for rerank and Tavily;
- `cost(usage) -> Decimal`;
- the prices are dated, so they're easy to update.

**The judge model (decided): free first, from a different model family than the answerer.** CiteWise answers with OpenAI `gpt-4.1-mini`. A judge from another family (Gemini, or OpenAI's open-weight gpt-oss served by Groq) avoids a model grading its own style.

Gemini, Groq and OpenRouter all offer OpenAI-compatible endpoints. So the judge is configured with three settings and no provider-specific code:

```env
GEMINI_API_KEY=...                           # Google AI Studio (free); a Secret Manager secret on GCP
GROQ_API_KEY=...                             # optional second free judge
EVAL_JUDGE_CHAIN=gemini,groq,openai          # free first; the paid OpenAI key is used automatically when free quotas run out
EVAL_MAX_USD=1.00                            # paid judge spending cap per run
```

The base URLs, model names, requests-per-minute throttles and concurrency for each provider are set in `config/eval.yaml`.

| Option | Free quota (Dec 2026; check the console) | Role |
|---|---|---|
| **Google AI Studio, Gemini Flash** | free with no card; low daily request caps on Flash models | **primary judge**: strong at reading comprehension, a different family |
| **Groq, `openai/gpt-oss-120b`** | free plan; drops to about 10 requests a minute and 100 a day per model from 14 Dec 2026 | **second free judge**, or a cross-check |
| **OpenRouter `:free` models** (Qwen3, DeepSeek and others) | 50 requests a day, or 1,000 after a one-time $10 top-up | backup; can be slow and availability changes |
| **Paid fallback, `gpt-4.1-mini`** | already configured | only when free quotas are exhausted, capped by `EVAL_MAX_USD` |

**Free tiers can't grade a full run in one day.** 60 questions × about 8 judge calls ≈ 500 requests, while the free caps are 20–100 a day. So the runner is designed for that:
- **Automatic switch to paid (decided):** the judge works through an ordered chain, `EVAL_JUDGE_CHAIN=gemini,groq,openai`.
  - When a provider returns its *daily* quota error, or keeps returning 429 after a retry with backoff, the runner moves to the next provider for the rest of the run.
  - A short per-minute 429 is just waited out; it doesn't trigger a switch.
  - The last link, the paid OpenAI `gpt-4.1-mini` with your existing key, is used only while the run's paid spending stays under `EVAL_MAX_USD` (default $1).
  - The progress bar and the run summary say when and why a switch happened, for example: "Gemini daily quota reached after 212 calls → switched to gpt-4.1-mini, $0.18 spent".
- **Resumable:** each question's scores are saved as soon as they're ready. If every provider in the chain is exhausted, or the spending cap is reached, the run pauses with status `paused_quota`, and **Resume** continues later.
- **Judge recorded per score:** every score stores which model graded it. The Overview shows the mix, for example "Judged by: Gemini 70%, gpt-4.1-mini 30%". For a strict comparison between runs, `EVAL_JUDGE_CHAIN=openai` grades a whole run with one model.
- **Cached:** judge results are keyed by (answer hash, contexts hash, metric, judge model), so re-running unchanged questions costs nothing.
- **Cheap metrics first:** the rule-based checks (refusals, hit@k, MRR, latency, cost) need no judge and always run. The LLM-judged metrics follow in order of value: faithfulness, answer correctness, context recall, context precision, then relevancy.
- **Sampled runs:** `--limit 15 --stratified` picks questions across every category, for a free daily check. The full 60-question baseline is run once and kept.

The dashboard records which judge graded each run, because scores from different judges aren't directly comparable. The comparison view warns when two runs used different judges.

### Entry points (all three share the runner)

| Where | How |
|---|---|
| **CLI** | `python -m scripts.eval_rag [--category banking] [--limit 10] [--no-ragas]`. It prints the table and saves the run to the database. |
| **Admin UI** | the **Run evaluation** button queues a job of type `eval` on the existing job worker, which runs one job at a time and reports progress, so it can't overload the API. |
| **GCP** | `gcloud run jobs execute citewise-task --args=-m,scripts.eval_rag`. It reuses the existing task job, so no new infrastructure is needed. |
| **CI (optional, later)** | a manually triggered workflow, `workflow_dispatch`, that fails if any metric is below its threshold. It isn't run on every push, to keep API spending down. |

**Cost per run:**
- **Answering:** the system's own cost, about 5 `gpt-4.1-mini` calls per question, roughly 3k tokens each. Expect a few cents for 60 questions; `pricing.yaml` gives the exact figure.
- **Judging:** $0 on the free judges. If the paid fallback is used, its spend is capped by `EVAL_MAX_USD`.

The UI shows the estimate, and the remaining free judge quota, before a run starts.

## 4. Storage (one Alembic migration)

**`eval_runs`**
- `id`, `status`, `started_by`, `started_at`, `finished_at`
- `git_sha`, a `config` snapshot (chat model, judge model, top_k, alpha, rerank on or off, dataset hash)
- `summary` JSON (each metric's mean, per category and overall)
- `system_cost_usd`, `judge_cost_usd`, `job_id`

**`eval_results`**
- `run_id`, `question_id`, `category`, `behaviour`
- `question`, `reference`, `answer`, `contexts` JSON, `sources` JSON
- a `scores` JSON, plus the judge's reasons where RAGAS provides them
- `passed`, `latency_ms`
- `usage` JSON (tokens per model), `cost_usd`, `error`

**`usage_events`** (live cost tracking, not only during evaluations)
- `ts`, `user_id`, `kind` (chat, ingest, eval), `model`
- `input_tokens`, `output_tokens`, `units`, `cost_usd`
- `thread_id` (nullable)

`ChatService.ask` attaches the same `UsageCollector` and writes one row per turn, so the Usage tab shows real spending.

The config snapshot is what makes runs comparable: "after switching rerank on, context precision went from 0.71 to 0.86". That's the story to tell interviewers.

## 5. API (`/api/v1`)

| Method | Path | Permission |
|---|---|---|
| GET | `/eval/runs`: the list with summaries | `view_evaluation` |
| GET | `/eval/runs/{id}`: the summary, config and per-category breakdown | `view_evaluation` |
| GET | `/eval/runs/{id}/results?category=&failed_only=`: rows per question | `view_evaluation` |
| POST | `/eval/runs` with `{categories?, limit?, ragas: true}`: queues a job and returns the job id | `run_evaluation` |
| GET | `/eval/estimate?limit=`: the estimated cost before running | `run_evaluation` |
| GET | `/usage/summary?days=30&group_by=day\|model\|user\|kind` | `view_evaluation` |

**Permissions:**
- Add two permissions, `view_evaluation` and `run_evaluation`. The admin role gets both through `ALL_PERMISSIONS`.
- The **demo** role gets `view_evaluation` only, so interviewers can see the dashboards but can't spend money by starting runs.
- The usage-by-user grouping is hidden from the demo role and needs `manage_users`, so usernames aren't exposed.

## 6. UI: a top-level Quality page (decided)

A new top-level page, **Quality**, next to Chat, Ingestion and Admin, shown to anyone with `view_evaluation`. It isn't a tab inside Admin. That way the demo account sees it without getting Admin, and the page has room to *explain* the numbers to someone who has never heard of RAGAS.

The page opens with **"How CiteWise checks its answers"**: a short diagram of question → retrieval → answer → judge, then one line per metric in plain language:
- **Faithfulness 0.91:** "91% of the claims in the answers are backed by the cited passages; the rest are unsupported."
- **Context recall:** "how much of the reference answer could be found in what we retrieved."

Every score tile has a ⓘ tooltip with this definition and the threshold. Each failed question gets a one-line reason: "Not faithful: claimed a 7-day delivery time that no passage mentions." That line comes from the judge's own reasoning, shown next to the passages so a reviewer can check it.

The page has three tabs: **Overview**, **Questions** and **Usage & cost**. The run controls appear only with `run_evaluation`.

### Overview and Questions tabs

1. **Header:** the latest run's date, git SHA, models and judge. With `run_evaluation` only: a **Run evaluation** or **Resume** button showing the cost estimate and remaining free quota, plus a progress bar from the job.
2. **Headline tiles:** faithfulness, answer correctness, context recall, refusal accuracy, p95 latency, cost per answer. Each shows its value, the change since the previous run, and green or red against its threshold.
3. **Trend chart:** each metric across runs, with the config changes marked.
4. **By category:** a table of categories × metrics, highlighting weak areas (for example "cv recall 0.62").
5. **Questions:** a filterable table (category, failed only). Selecting a row shows:
   - the question;
   - the reference and the answer side by side;
   - the retrieved passages and the sources cited;
   - each score with the judge's reason;
   - tokens, cost and latency.
6. **Compare two runs:** pick runs A and B to see the change in each metric and which questions flipped from pass to fail or back.

### Usage & cost tab

- **Spending:** the last 7 and 30 days; average cost per chat answer; the projected cost per month.
- **Cost per day,** stacked by kind (chat, ingest, eval).
- **Tokens and cost by model.**
- **Top users by cost,** for admins only.

Charts use Streamlit's built-in `st.line_chart` and `st.bar_chart`, or Altair, which Streamlit already depends on. No new UI dependency.

## 7. Tests (no network in CI)

- **Dataset:** schema validation, duplicate ids, and a check that every `expected_files` entry exists in `data/`.
- **`pricing.cost`:** cost arithmetic, and an unknown model raises a clear error.
- **Runner:** uses a fake graph or fake LLM.
  - Usage is collected and contexts are extracted.
  - Eval turns never create conversations.
  - Web search is off.
- **Scoring:** RAGAS is patched (or uses a fake judge); covers summary aggregation, thresholds, and the refusal and not-in-docs rules.
- **API:**
  - permissions: demo can view but can't run (403); the specialist role can't view;
  - queueing an `eval` job;
  - result filters.
- **Migration:** upgrade and downgrade.
- **`ChatService.ask`:** writes one `usage_events` row per turn.

## 8. Delivery order

| Phase | Scope | Result |
|---|---|---|
| 1 ✅ | Dataset, with reference drafts, human review and refusal cases | `eval/rag_questions.yaml`: 49 questions drafted; **human review pending** |
| 2 ✅ | `src/evaluation` runner, pricing and RAGAS scoring, plus `scripts/eval_rag` printing a table; runs are saved as JSON in `artifacts/eval_runs/` until phase 3 | first numbers from the CLI. The first runs already found a guardrail bug: resume searches written as short descriptions were refused as off-topic. Fixed in `input_check` v2. |
| 3 ✅ | Migration (eval_runs, eval_results, usage_events), persistence, chat usage logging | history and real costs stored: `DbRunStore` (CLI default; `--import-json` brings in older JSON runs), `UsageLog` records every chat turn, evaluation question and paid judge session, and `UsageLog.summary()` feeds the Usage & cost tab |
| 4 ✅ | API endpoints, permissions, `eval` job type; the demo role gets `view_evaluation` | API complete, with tests. The data migration `64290aa0bcc0` grants the new permissions to the existing `admin` and `demo` roles. The deploy script passes optional `citewise-gemini-api-key` and `citewise-groq-api-key` secrets. |
| 5 ✅ | Streamlit **Quality** page: explainer, Overview, Questions, Compare, Usage & cost | dashboard: `app/views/quality.py`. Changes are compared with the previous full run only; a question drill-down shows the reference and answer side by side with the judge's reason and the passages used; run controls appear only with `run_evaluation` |
| 6 | A baseline run on GCP; then a rerank on/off comparison run for the story; a README section with the headline numbers | demo-ready |
| 7 (optional) | CI quality gate; LangSmith experiment upload; a synthetic RAGAS test set as a second suite | extra |

## 9. Risks and decisions

- **The RAGAS API changes between versions.** Pin an exact version in `requirements.txt` and isolate it behind `scoring.py`, so an upgrade touches one file.
- **Free tiers change without notice.** Quotas and model names on Gemini, Groq and OpenRouter changed several times in 2026. The judge is set entirely in `.env`, so switching providers needs no code change.
- **Judge bias and variance.** Use a judge from a different model family than the answerer, at temperature 0. Report means over about 60 questions, not single scores. The question table shows the judge's reasons, so a doubtful score can be checked by a person.
- **Running evals on the single API instance.** Evals go through the job worker, one at a time. A full run takes a few minutes. During the demo, show stored runs rather than starting a new one.
- **Prices change.** `pricing.yaml` records the date the prices were checked. Each stored run keeps the cost computed at the time, so history doesn't change.
- **Privacy.** `eval_results` stores answers about resumes. Access is limited to `view_evaluation`; the demo role already can't see `cv` content in chat, so `cv` rows are hidden from users without `cv` category access.

## Decisions (confirmed)

1. **Demo account:** view only (`view_evaluation`). It sees no run button and no per-user costs.
2. **Judge:** free tiers first (Gemini via AI Studio, then Groq gpt-oss-120b). When the free quotas run out, the run **switches automatically to the paid OpenAI key** (`gpt-4.1-mini`), capped by `EVAL_MAX_USD` per run. Results are cached and runs can be resumed. See section 3.
3. **Layout:** a top-level **Quality** page that explains each metric in plain language, rather than a tab inside Admin.

## What you need to provide before phase 2

- A **Google AI Studio API key** from aistudio.google.com (no card needed), placed in `.env` as `EVAL_JUDGE_API_KEY`.
- Optionally, a **Groq API key** from console.groq.com as the second free judge.
