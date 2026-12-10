"""Evaluation and usage endpoints, on the PostgreSQL test database with a fake evaluation backend."""

import pytest
from sqlalchemy import select

from src.api.deps import get_job_worker
from src.api.routers.evaluation import get_run_store, get_usage_log
from src.api.services.jobs import JobStore, JobWorker
from src.auth.permissions import Permission
from src.common.pricing import Pricing, Usage
from src.common.usage_log import UsageLog
from src.db.engine import session_scope
from src.db.models import Job, Role, RoleCategory, RolePermission
from src.evaluation.report import DbRunStore
from tests.api.conftest import API_SETTINGS, P, bearer, login, make_user

pytestmark = [pytest.mark.anyio, pytest.mark.postgres]

PRICING = Pricing(models={"gpt-4.1-mini": {"input": 0.4, "output": 1.6}}, units={})


class FakeEvalBackend:
    def __init__(self):
        self.calls = []

    def __call__(self, job_id, params, progress):
        self.calls.append(params)
        progress("evaluating x", 0, 1)
        return {"run_id": "fake-run", "status": "completed", "questions": 1, "passed": 1}


def add_demo_role(pg, categories=("banking",)) -> None:
    """The read-only demo role: chat, search and viewing evaluations, in some categories."""
    with session_scope(pg) as s:
        s.add(Role(name="demo", description="demo", requestable=False,
                   permissions=[RolePermission(permission=str(p)) for p in
                                (Permission.CHAT, Permission.SEARCH, Permission.VIEW_EVALUATION)],
                   categories=[RoleCategory(category_slug=c) for c in categories]))


def save_run(store: DbRunStore, run_id_hint: str = "", status="completed", passed=(True, False)) -> dict:
    run = store.new({"chat_model": "gpt-4.1-mini", "rerank": "bge" if run_id_hint else None},
                    ["bank-q", "cv-q"], options={"use_judge": True})
    run["status"] = status
    run["results"] = {
        "bank-q": {"question": "Cheque book?", "behaviour": "answer", "category": "banking", "reference": "Use the app",
                   "expected_files": ["Cheque.pdf"], "answer": {"answer": "Use the app [1]", "contexts": ["..."],
                                                                 "latency_ms": 900, "usage": {}},
                   "score": {"passed": passed[0], "scores": {"faithfulness": 1.0}, "judges": {}, "checks": {},
                             "failed_metrics": [], "reason": None}},
        "cv-q": {"question": "Find the accountant", "behaviour": "answer", "category": "cv", "reference": "Jane Doe",
                 "expected_files": ["1.pdf"], "answer": {"answer": "Resume 1 [1]", "latency_ms": 1200, "usage": {}},
                 "score": {"passed": passed[1], "scores": {"faithfulness": 0.5}, "judges": {}, "checks": {},
                           "failed_metrics": ["faithfulness"], "reason": "Wrong dates."}},
    }
    run["summary"] = {"overall": {"questions": 2, "passed": sum(passed),
                                  "metrics": {"faithfulness": 0.75 if run_id_hint else 0.6}}, "judged_by": {}}
    store.save(run)
    return run


@pytest.fixture
def eval_api(make_api, pg):
    """(client factory, store, backend, worker): a real worker thread with a fake evaluation backend."""
    store, backend = DbRunStore(pg), FakeEvalBackend()
    worker = JobWorker(JobStore(pg), backend=None, settings=API_SETTINGS, progress_interval=0, eval_backend=backend)
    log = UsageLog(pg, PRICING)

    async def factory():
        return await make_api(overrides={get_run_store: lambda: store, get_usage_log: lambda: log,
                                         get_job_worker: lambda: worker})

    yield factory, store, backend, worker, log
    worker.stop()


async def as_user(api, pg, username, roles) -> dict:
    make_user(pg, username, roles=roles)
    return bearer(await login(api, username))


async def test_viewing_needs_view_evaluation_and_running_needs_run_evaluation(eval_api, pg):
    factory, store, *_ = eval_api
    api = await factory()
    add_demo_role(pg)
    run = save_run(store)
    demo = await as_user(api, pg, "visitor", ["demo"])
    specialist = await as_user(api, pg, "banker", ["banking_specialist"])

    assert (await api.get(f"{P}/eval/runs", headers=specialist)).status_code == 403
    listed = await api.get(f"{P}/eval/runs", headers=demo)
    assert listed.status_code == 200 and [r["id"] for r in listed.json()] == [run["id"]]
    assert listed.json()[0]["question_count"] == 2
    for method, path in (("post", "/eval/runs"), ("get", "/eval/estimate"), ("post", f"/eval/runs/{run['id']}/resume")):
        r = await api.request(method, f"{P}{path}", headers=demo, json={} if method == "post" else None)
        assert r.status_code == 403 and r.json()["error"]["code"] == "missing_permission", path


async def test_results_leave_out_categories_the_caller_cannot_read(eval_api, pg):
    factory, store, *_ = eval_api
    api = await factory()
    add_demo_role(pg, categories=("banking",))
    run = save_run(store)
    demo = await as_user(api, pg, "visitor", ["demo"])
    admin = await as_user(api, pg, "boss", ["admin"])

    demo_rows = (await api.get(f"{P}/eval/runs/{run['id']}/results", headers=demo)).json()
    assert [r["question_id"] for r in demo_rows] == ["bank-q"], "no resume answers for a user without cv"
    admin_rows = (await api.get(f"{P}/eval/runs/{run['id']}/results", headers=admin)).json()
    assert {r["question_id"] for r in admin_rows} == {"bank-q", "cv-q"}
    failed = (await api.get(f"{P}/eval/runs/{run['id']}/results?failed_only=true", headers=admin)).json()
    assert [(r["question_id"], r["reason"]) for r in failed] == [("cv-q", "Wrong dates.")]
    only_cv = (await api.get(f"{P}/eval/runs/{run['id']}/results?category=cv", headers=admin)).json()
    assert [r["question_id"] for r in only_cv] == ["cv-q"]
    missing = await api.get(f"{P}/eval/runs/nope/results", headers=admin)
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "eval_run_not_found"


async def test_compare_reports_metric_changes_and_flipped_questions(eval_api, pg):
    factory, store, *_ = eval_api
    api = await factory()
    admin = await as_user(api, pg, "boss", ["admin"])
    before = save_run(store, passed=(True, False))
    after = save_run(store, "with-rerank", passed=(False, True))
    r = (await api.get(f"{P}/eval/compare?a={before['id']}&b={after['id']}", headers=admin)).json()
    assert r["metrics"]["faithfulness"] == {"a": 0.6, "b": 0.75, "change": 0.15}
    assert r["fixed"] == ["cv-q"] and r["broken"] == ["bank-q"]
    assert r["config_changes"]["rerank"] == {"a": None, "b": "bge"}


async def test_admin_starts_an_evaluation_job_and_only_one_at_a_time(eval_api, pg):
    factory, store, backend, worker, _ = eval_api
    api = await factory()
    admin = await as_user(api, pg, "boss", ["admin"])

    r = await api.post(f"{P}/eval/runs", headers=admin, json={"ids": ["refuse-recipe"], "judge_chain": "openai"})
    assert r.status_code == 202, r.json()
    job = r.json()
    assert job["type"] == "eval" and job["params"]["ids"] == ["refuse-recipe"]
    assert worker.wait_idle(timeout=10)
    with session_scope(pg) as s:
        done = s.get(Job, job["id"])
        assert done.status == "succeeded" and done.report["run_id"] == "fake-run"
    assert backend.calls[0]["started_by"] is not None and backend.calls[0]["judge_chain"] == "openai"

    with session_scope(pg) as s:  # an evaluation still queued blocks another one
        s.add(Job(type="eval", params={}, status="queued", stage="queued", done=0, total=0))
    busy = await api.post(f"{P}/eval/runs", headers=admin, json={"limit": 3})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "eval_in_progress"


async def test_start_rejects_an_empty_selection(eval_api, pg):
    factory, *_ = eval_api
    api = await factory()
    admin = await as_user(api, pg, "boss", ["admin"])
    r = await api.post(f"{P}/eval/runs", headers=admin, json={"ids": ["no-such-question"]})
    assert r.status_code == 409 and r.json()["error"]["code"] == "no_questions"
    bad = await api.post(f"{P}/eval/runs", headers=admin, json={"judge_chain": "gemini; rm -rf"})
    assert bad.status_code == 422


async def test_resume_only_for_unfinished_runs(eval_api, pg):
    factory, store, backend, worker, _ = eval_api
    api = await factory()
    admin = await as_user(api, pg, "boss", ["admin"])
    done = save_run(store, status="completed")
    paused = save_run(store, status="paused_quota")
    r = await api.post(f"{P}/eval/runs/{done['id']}/resume", headers=admin)
    assert r.status_code == 409 and r.json()["error"]["code"] == "eval_run_complete"
    r = await api.post(f"{P}/eval/runs/{paused['id']}/resume", headers=admin)
    assert r.status_code == 202 and r.json()["params"]["resume_run_id"] == paused["id"]
    assert worker.wait_idle(timeout=10) and backend.calls[-1]["resume_run_id"] == paused["id"]


async def test_estimate_and_overview(eval_api, pg):
    factory, *_ = eval_api
    api = await factory()
    admin = await as_user(api, pg, "boss", ["admin"])
    est = (await api.get(f"{P}/eval/estimate?use_judge=false&include_unreviewed=true", headers=admin)).json()
    assert est["questions"] >= 45 and est["judging_usd"] == 0 and "rule checks only" in est["judging_note"]
    paid = (await api.get(f"{P}/eval/estimate?judge_chain=openai&limit=10", headers=admin)).json()
    assert paid["questions"] == 10 and paid["answering_usd"] > 0
    overview = (await api.get(f"{P}/eval/overview", headers=admin)).json()
    assert overview["dataset"]["by_behaviour"]["refuse"] >= 5
    assert overview["thresholds"]["refusal_accuracy"] == 1.0


async def test_usage_summary_shows_per_user_costs_only_to_user_admins(eval_api, pg):
    factory, _, _, _, log = eval_api
    api = await factory()
    add_demo_role(pg)
    demo = await as_user(api, pg, "visitor", ["demo"])
    admin = await as_user(api, pg, "boss", ["admin"])
    usage = Usage()
    usage.add_tokens("gpt-4.1-mini", 1_000_000, 0)
    log.record("chat", usage, user_id=None)

    seen_by_demo = (await api.get(f"{P}/usage/summary?days=7", headers=demo)).json()
    assert seen_by_demo["total_usd"] == pytest.approx(0.4) and "by_user" not in seen_by_demo
    assert "by_user" in (await api.get(f"{P}/usage/summary", headers=admin)).json()


async def test_seeded_admin_role_has_the_evaluation_permissions(pg, make_api):
    await make_api()  # seeds roles
    with session_scope(pg) as s:
        admin = s.scalar(select(Role).where(Role.name == "admin"))
        assert {"view_evaluation", "run_evaluation"} <= {p.permission for p in admin.permissions}
