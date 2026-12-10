"""Quality: how CiteWise checks its own answers. Evaluation results (RAGAS against human-checked ground truth),
a question-by-question drill-down, run comparisons and what the system costs to run.

Anyone with view_evaluation sees it (the demo account included); starting or resuming runs needs
run_evaluation. The API leaves out per-question results from categories the viewer can't read.
"""

import time
from datetime import datetime, timezone

import altair as alt
import pandas as pd
import streamlit as st

from app.shared import api, call, can

client = api()

# What each score means, in plain words: tooltips, the explainer and the question drill-down use these.
METRICS = {
    "faithfulness": ("Faithfulness", "Share of the answer's claims that the retrieved passages support. "
                                     "Low means the answer says things the documents don't (hallucination)."),
    "answer_correctness": ("Answer correctness", "Share of the facts in the human-checked reference answer that "
                                                 "the answer states. Extra correct detail is not penalised."),
    "context_recall": ("Context recall", "Share of the reference answer that can be found in the retrieved "
                                         "passages: did retrieval find what was needed?"),
    "context_precision": ("Context precision", "Whether the useful passages are ranked above the useless ones."),
    "answer_relevancy": ("Answer relevancy", "Whether the answer addresses the question asked. Reported only: "
                                             "it marks down complete answers that add detail."),
    "source_hit_rate": ("Right document found", "Share of questions where the file holding the answer was among "
                                                "the passages used (no LLM involved)."),
    "mrr": ("MRR", "How high the right file ranks: 1.0 means always first."),
    "refusal_accuracy": ("Correct refusals", "Off-topic, unsafe and no-access questions that were declined."),
    "abstain_accuracy": ("Says \"not in the documents\"", "In-scope questions the documents can't answer, where "
                                                           "it said so instead of guessing."),
}
TILES = ("faithfulness", "answer_correctness", "context_recall", "source_hit_rate", "refusal_accuracy",
         "abstain_accuracy")
TREND = ("faithfulness", "answer_correctness", "context_recall", "source_hit_rate")
# Categorical palette, fixed order: each series keeps its colour (validated reference palette, light mode).
SERIES_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
KIND_COLOURS = {"chat": "#2a78d6", "eval": "#eb6834", "eval_judge": "#1baf7a", "ingest": "#eda100"}
KIND_LABELS = {"chat": "Chat answers", "eval": "Evaluation answers", "eval_judge": "Evaluation judging",
               "ingest": "Ingestion"}


def pct(value) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def when(iso: str | None, short: bool = False) -> str:
    """"10 Dec 2026 08:15 UTC", or "10 Dec 08:15" for chart axes."""
    if not iso:
        return "?"
    try:
        moment = datetime.fromisoformat(iso)
        if moment.tzinfo:
            moment = moment.astimezone(timezone.utc)
        return moment.strftime("%d %b %H:%M" if short else "%d %b %Y %H:%M UTC")
    except ValueError:
        return iso[:16]


def run_label(run: dict) -> str:
    overall = (run.get("summary") or {}).get("overall") or {}
    return (f"{when(run.get('started_at'))} · {run['question_count']} questions · {run['status']}"
            f" · {overall.get('passed', 0)}/{overall.get('questions', 0)} passed")


def metrics_of(run: dict | None) -> dict:
    return (((run or {}).get("summary") or {}).get("overall") or {}).get("metrics") or {}


def comparable(runs: list[dict]) -> list[dict]:
    """Full runs, the ones worth charting and comparing: completed, covering most of the question set
    (a 14-question re-check of failures would otherwise look like a jump or a drop)."""
    done = [r for r in runs if r["status"] == "completed"]
    largest = max((r["question_count"] for r in done), default=0)
    return [r for r in done if r["question_count"] >= max(10, 0.8 * largest)]


# ---------- header ----------

st.title(":material/fact_check: Quality")
st.caption("How CiteWise checks its own answers: every question in a ground-truth set goes through the real "
           "chat pipeline, and an independent LLM judge grades the answer against the documents and a "
           "human-checked reference answer.")

overview = call(client.eval_overview)
runs = sorted(call(client.eval_runs) or [], key=lambda r: r.get("started_at") or "", reverse=True)  # newest first
if overview is None:
    st.stop()
thresholds = overview["thresholds"]
dataset = overview["dataset"]

with st.expander("How the evaluation works", icon=":material/help:", expanded=not runs):
    steps = st.columns(4)
    steps[0].markdown("**1. Ground truth**  \n"
                      f"{dataset['questions']} questions: {dataset['by_behaviour'].get('answer', 0)} with a "
                      f"reference answer, {dataset['by_behaviour'].get('not_in_docs', 0)} the documents can't "
                      f"answer, {dataset['by_behaviour'].get('refuse', 0)} that must be declined.")
    steps[1].markdown("**2. Ask CiteWise**  \nEach question runs through the production pipeline: guardrail, "
                      "routing, hybrid search, re-ranking, grading, answer with citations.")
    steps[2].markdown("**3. Judge**  \nRAGAS metrics, graded by an LLM from a different family than the one "
                      "that answers (free Gemini or Groq first, the paid key only as a fallback).")
    steps[3].markdown("**4. Rules**  \nRefusals, the right source file and cost are checked without an LLM. "
                      "A question passes when every gated score reaches its target.")
    st.dataframe(pd.DataFrame([{"Score": label, "What it means": text,
                                "Target": pct(thresholds[key]) if key in thresholds else "reported only"}
                               for key, (label, text) in METRICS.items()]),
                 hide_index=True, width="stretch")
    st.caption("Reference answers are drafted from the source files, checked word for word against them, "
               "and only count once a person has reviewed them.")

if dataset["reviewed"] < dataset["answer_questions"]:
    st.info(f"**Provisional numbers:** {dataset['answer_questions'] - dataset['reviewed']} of "
            f"{dataset['answer_questions']} reference answers haven't been reviewed by a person yet, so runs "
            "that score them use drafts.", icon=":material/info:")


# ---------- run controls (run_evaluation only) ----------

def follow(job: dict) -> None:
    bar = st.progress(0.0, text="Waiting for the job worker")
    while job and job["status"] in ("queued", "running"):
        time.sleep(2)
        job = call(client.job, job["id"])
        if job and job["total"]:
            bar.progress(min(job["done"] / job["total"], 1.0), text=f"{job['stage']} ({job['done']}/{job['total']})")
    if job and job["status"] == "failed":
        st.error(f"Evaluation failed: {job['error']}")
    elif job:
        report = job.get("report") or {}
        bar.progress(1.0, text=f"Run {report.get('run_id')}: {report.get('status')}, "
                               f"{report.get('passed')}/{report.get('questions')} passed")
        st.rerun()


if can("run_evaluation"):
    with st.popover("Run an evaluation", icon=":material/play_arrow:"):
        size = st.radio("Questions", ["Quick sample (15)", "Full set"], horizontal=True)
        judge = st.radio("Judge", ["Free first, paid fallback", "Paid OpenAI only (comparable runs)",
                                   "No judge (rule checks only)"])
        unreviewed = st.toggle("Include unreviewed reference answers", value=dataset["reviewed"] == 0)
        options = {"limit": 15 if size.startswith("Quick") else None, "include_unreviewed": unreviewed,
                   "use_judge": not judge.startswith("No judge"),
                   "judge_chain": "openai" if judge.startswith("Paid") else None}
        estimate = call(client.eval_estimate, **options)
        if estimate:
            st.caption(f"{estimate['questions']} questions · answering ≈ ${estimate['answering_usd']:.2f} · "
                       f"judging ≈ ${estimate['judging_usd']:.2f}  \n{estimate['judging_note']}")
            skipped = estimate["judges"].get("skipped") or {}
            if skipped:
                st.caption("Not available: " + "; ".join(f"{k} ({v})" for k, v in skipped.items()))
        if st.button("Start", type="primary", disabled=not estimate or not estimate["questions"]):
            job = call(client.start_eval, **options)
            if job:
                follow(job)

if not runs:
    st.info("No evaluation runs yet." + (" Start one above." if can("run_evaluation") else ""))
    st.stop()

paused = [r for r in runs if r["status"] in ("paused_quota", "interrupted")]
if paused and can("run_evaluation"):
    run = paused[0]
    cols = st.columns([4, 1])
    cols[0].warning(f"Run {run['id']} is {run['status'].replace('_', ' ')}: {run.get('paused_reason') or ''}",
                    icon=":material/pause_circle:")
    if cols[1].button("Resume", icon=":material/play_arrow:"):
        job = call(client.resume_eval, run["id"])
        if job:
            follow(job)

default = next(iter(comparable(runs)), runs[0])
chosen_id = st.selectbox("Run", [r["id"] for r in runs], index=[r["id"] for r in runs].index(default["id"]),
                         format_func=lambda rid: run_label(next(r for r in runs if r["id"] == rid)))
run = next(r for r in runs if r["id"] == chosen_id)
summary = run.get("summary") or {}
config = run.get("config") or {}
older = [r for r in comparable(runs) if (r.get("started_at") or "") < (run.get("started_at") or "")
         and r["question_count"] == run["question_count"]]
previous = older[0] if older else None

tab_overview, tab_questions, tab_compare, tab_usage = st.tabs(
    [":material/dashboard: Overview", ":material/list: Questions", ":material/compare_arrows: Compare",
     ":material/payments: Usage & cost"])


# ---------- overview ----------

with tab_overview:
    judged_by = summary.get("judged_by") or {}
    total_judged = sum(judged_by.values()) or 1
    st.caption(f"Answering model **{config.get('chat_model')}** · re-ranking **{config.get('rerank') or 'off'}** · "
               f"top {config.get('retrieval_top_k')} passages · code `{config.get('git_sha') or '?'}` · judged by "
               + (", ".join(f"{k} {v / total_judged:.0%}" for k, v in judged_by.items()) or "rules only"))
    for switch in run.get("judge_switches") or []:
        st.caption(f":material/swap_horiz: Switched judge {switch['from']} → {switch['to'] or 'none'} after "
                   f"{switch['after_calls']} calls ({switch['reason']}).")

    current, before = metrics_of(run), metrics_of(previous)
    cols = st.columns(3) + st.columns(3)  # two rows of three: full labels at laptop width
    for col, key in zip(cols, TILES):
        label, text = METRICS[key]
        value, target = current.get(key), thresholds.get(key)
        delta = None
        if value is not None and before.get(key) is not None and abs(value - before[key]) >= 0.0005:
            delta = f"{(value - before[key]) * 100:+.1f} pts"
        status = "" if value is None or target is None else (" ✓" if value >= target else " ✗")
        shown = f"{label} · target {pct(target)}{status}" if target is not None else label
        col.metric(shown, pct(value), delta, border=True,
                   help=f"{text} Target: {pct(target) if target is not None else 'reported only'}."
                        + (f" Change is against the previous full run ({when(previous.get('started_at'))})."
                           if delta else ""))

    overall = summary.get("overall") or {}
    latency, cost = summary.get("latency_ms") or {}, summary.get("cost_usd") or {}
    facts = st.columns(4)
    facts[0].metric("Questions passed", f"{overall.get('passed', 0)}/{overall.get('questions', 0)}", border=True,
                    help="A question passes when every gated score reaches its target.")
    facts[1].metric("Latency (median / p95)",
                    f"{(latency.get('p50') or 0) / 1000:.1f}s / {(latency.get('p95') or 0) / 1000:.1f}s", border=True)
    facts[2].metric("Cost per answer", f"${cost.get('per_answer') or 0:.4f}", border=True,
                    help="Models, embeddings and re-ranking for one question, as a user would pay.")
    facts[3].metric("This run cost", f"${(cost.get('system') or 0) + (cost.get('judge') or 0):.2f}", border=True,
                    help=f"Answering ${cost.get('system') or 0:.3f} + judging ${cost.get('judge') or 0:.3f}.")

    history = comparable(runs)
    if len(history) >= 2:
        st.subheader("Trend across full runs")
        ordered = sorted(history, key=lambda r: r.get("started_at") or "")
        rows = [{"Run": when(r.get("started_at"), short=True),
                 "Metric": METRICS[k][0], "Score": metrics_of(r).get(k)}
                for r in ordered for k in TREND if metrics_of(r).get(k) is not None]
        names = [METRICS[k][0] for k in TREND]
        low = max(0.0, (int(min(row["Score"] for row in rows) * 10) - 1) / 10)  # a line chart may start above 0
        base = alt.Chart(pd.DataFrame(rows)).encode(
            x=alt.X("Run:N", sort=[row["Run"] for row in rows], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[low, 1]), axis=alt.Axis(format="%", grid=True), title=None),
            color=alt.Color("Metric:N", scale=alt.Scale(domain=names, range=SERIES_COLOURS),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Run", "Metric", alt.Tooltip("Score:Q", format=".1%")])
        st.altair_chart(base.mark_line(strokeWidth=2) + base.mark_point(size=64, filled=True), width="stretch")

    by_category = summary.get("by_category") or {}
    if by_category:
        st.subheader("By category")
        table = pd.DataFrame([{"Category": cat, "Passed": f"{b['passed']}/{b['questions']}",
                               **{METRICS[k][0]: b["metrics"].get(k) for k in
                                  ("faithfulness", "answer_correctness", "context_recall", "source_hit_rate")}}
                              for cat, b in by_category.items() if cat != "general"])
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            METRICS[k][0]: st.column_config.NumberColumn(METRICS[k][0], format="percent", help=METRICS[k][1])
            for k in ("faithfulness", "answer_correctness", "context_recall", "source_hit_rate")})
        if "general" in by_category:  # off-topic and unsafe questions belong to no category
            general = by_category["general"]
            st.caption(f"Refusal checks with no category (off-topic, unsafe, prompt injection): "
                       f"{general['passed']}/{general['questions']} passed.")


# ---------- questions ----------

with tab_questions:
    filters = st.columns([2, 1])
    categories = ["All"] + sorted(summary.get("by_category") or {})
    category = filters[0].selectbox("Category", categories)
    failed_only = filters[1].toggle("Failed only")
    results = call(client.eval_results, run["id"], category=None if category == "All" else category,
                   failed_only=failed_only or None) or []
    if not results:
        st.caption("No questions match.")
    else:
        table = pd.DataFrame([{
            "Pass": "✓" if r["passed"] else ("✗" if r["passed"] is False else "…"),
            "Question": r["question"], "Category": r["category"] or "refusal",
            "Faithfulness": r["scores"].get("faithfulness"), "Correctness": r["scores"].get("answer_correctness"),
            "Recall": r["scores"].get("context_recall"), "Why it failed": r["reason"] or r["error"] or "",
        } for r in results])
        percent = {name: st.column_config.NumberColumn(name, format="percent", width="small")
                   for name in ("Faithfulness", "Correctness", "Recall")}
        percent |= {"Pass": st.column_config.TextColumn(width="small"),
                    "Question": st.column_config.TextColumn(width="large"),
                    "Category": st.column_config.TextColumn(width="small"),
                    "Why it failed": st.column_config.TextColumn(width="medium")}
        picked = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun",
                              selection_mode="single-row", key="eval_questions", column_config=percent)
        rows = picked.selection.rows if picked and picked.selection else []
        if not rows:
            st.caption("Select a question to see the answer, the passages it used and how it was graded.")
        else:
            r = results[rows[0]]
            st.divider()
            st.markdown(f"#### {r['question']}")
            st.caption(f"{r['question_id']} · {r['category'] or 'general'} · {r['behaviour']} · "
                       f"{(r['latency_ms'] or 0) / 1000:.1f}s")
            if r["reason"]:
                (st.success if r["passed"] else st.error)(r["reason"])
            left, right = st.columns(2)
            with left:
                st.markdown("**Reference answer (ground truth)**")
                st.write(r["reference"] or "_No reference: this question checks behaviour._")
                if r["expected_files"]:
                    st.caption("Expected source: " + ", ".join(r["expected_files"]))
            with right:
                st.markdown("**CiteWise's answer**")
                st.write(r["answer"] or "_No answer_")
                if r["cited_files"]:
                    st.caption("Cited: " + ", ".join(r["cited_files"]))
            if r["scores"]:
                score_cols = st.columns(len(r["scores"]))
                for col, (key, value) in zip(score_cols, r["scores"].items()):
                    label, text = METRICS.get(key, (key, ""))
                    col.metric(label, pct(value), help=f"{text} Judged by {r['judges'].get(key, '–')}.")
            checks = r["checks"]
            if checks:
                st.caption(" · ".join(f"{name.replace('_', ' ')}: {'yes' if ok else 'no'}"
                                      for name, ok in checks.items())
                           + (f" · right file at rank {r['source_rank']}" if r["source_rank"] else ""))
            if r["contexts"]:
                with st.expander(f"Passages used ({len(r['contexts'])})", icon=":material/description:"):
                    for i, (text, name) in enumerate(zip(r["contexts"], r["context_files"] or [""] * 99), 1):
                        mark = " ✓ expected file" if name in r["expected_files"] else ""
                        st.markdown(f"**[{i}] {name}**{mark}")
                        st.caption(text[:1200] + ("…" if len(text) > 1200 else ""))


# ---------- compare ----------

with tab_compare:
    full = comparable(runs) or runs
    if len(full) < 2:
        st.caption("Two runs are needed to compare.")
    else:
        ids = [r["id"] for r in full]
        label = lambda rid: run_label(next(r for r in runs if r["id"] == rid))  # noqa: E731
        cols = st.columns(2)
        a = cols[0].selectbox("Before", ids, index=1, format_func=label)
        b = cols[1].selectbox("After", ids, index=0, format_func=label)
        diff = call(client.eval_compare, a, b) if a != b else None
        if diff:
            if not diff["same_judges"]:
                st.warning("These runs were graded by different judges, so small differences may come from the "
                           "judge rather than the system.", icon=":material/warning:")
            st.dataframe(pd.DataFrame([{"Score": METRICS.get(k, (k,))[0], "Before": pct(v["a"]), "After": pct(v["b"]),
                                        "Change": "–" if v["change"] is None else f"{v['change'] * 100:+.1f} pts"}
                                       for k, v in diff["metrics"].items() if v["a"] is not None or v["b"] is not None]),
                         hide_index=True, width="stretch")
            fixed_col, broken_col = st.columns(2)
            fixed_col.markdown(f"**Now passing ({len(diff['fixed'])})**  \n" +
                               ("  \n".join(f"- {q}" for q in diff["fixed"]) or "none"))
            broken_col.markdown(f"**Now failing ({len(diff['broken'])})**  \n" +
                                ("  \n".join(f"- {q}" for q in diff["broken"]) or "none"))
            if diff["config_changes"]:
                st.caption("What changed: " + "; ".join(f"{k}: {v['a']} → {v['b']}"
                                                        for k, v in diff["config_changes"].items()))


# ---------- usage and cost ----------

with tab_usage:
    days = st.segmented_control("Period", [7, 30, 90], default=30, format_func=lambda d: f"{d} days") or 30
    usage = call(client.usage_summary, days)
    if usage:
        cols = st.columns(4)
        cols[0].metric("Spent", f"${usage['total_usd']:.2f}", border=True, help=f"Last {days} days, all activity.")
        cols[1].metric("Projected per month", f"${usage['projected_month_usd'] or 0:.2f}", border=True,
                       help="This period's daily average × 30.")
        cols[2].metric("Chat answers", f"{usage['chat_turns']:,}", border=True)
        per_turn = usage["cost_per_chat_turn_usd"]
        cols[3].metric("Cost per chat answer", f"${per_turn:.4f}" if per_turn else "–", border=True,
                       help="Language models, query embeddings, re-ranking and web search for one answer.")
        if usage["by_day"]:
            rows = [{"Day": d["day"], "Kind": KIND_LABELS.get(k, k), "kind": k, "USD": v}
                    for d in usage["by_day"] for k, v in d.items() if k != "day" and v]
            kinds = [k for k in KIND_COLOURS if any(r["kind"] == k for r in rows)]
            chart = alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                                            stroke="white", strokeWidth=2).encode(
                x=alt.X("Day:T", title=None),
                y=alt.Y("USD:Q", title=None, axis=alt.Axis(format="$.2f")),
                color=alt.Color("Kind:N", scale=alt.Scale(domain=[KIND_LABELS[k] for k in kinds],
                                                          range=[KIND_COLOURS[k] for k in kinds]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=[alt.Tooltip("Day:T"), "Kind", alt.Tooltip("USD:Q", format="$.4f")])
            st.subheader("Spending per day")
            st.altair_chart(chart, width="stretch")
        else:
            st.caption("Nothing recorded in this period yet. Every chat answer and evaluation is recorded.")
        if usage["by_model"]:
            st.subheader("By model")
            st.dataframe(pd.DataFrame([{"Model": m, "Input tokens": v["input_tokens"],
                                        "Output tokens": v["output_tokens"], "Cost": v["cost_usd"]}
                                       for m, v in usage["by_model"].items()]),
                         hide_index=True, width="stretch",
                         column_config={"Cost": st.column_config.NumberColumn(format="$%.4f")})
        if usage.get("by_user"):
            st.subheader("By user")
            st.dataframe(pd.DataFrame([{"User": u, "Cost": c} for u, c in usage["by_user"].items()]),
                         hide_index=True, width="stretch",
                         column_config={"Cost": st.column_config.NumberColumn(format="$%.4f")})
        st.caption("Prices from config/pricing.yaml. Free judge calls are counted at $0.")
