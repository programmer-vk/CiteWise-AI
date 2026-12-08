"""Ingestion endpoints and the job worker, on the PostgreSQL test database with a fake pipeline."""

import pytest
from sqlalchemy import select

from src.api.deps import get_ingest_backend, get_job_worker
from src.api.services.jobs import INTERRUPTED, JobStore, JobWorker
from src.db.engine import session_scope
from src.db.models import AuditLog, IngestedFileRow, Job
from src.ingestion.models import Chunk, PreparedFile, SourceFile
from src.ingestion.pipeline import IngestReport
from tests.api.conftest import API_SETTINGS, P, bearer, login, make_user

pytestmark = [pytest.mark.anyio, pytest.mark.postgres]

MD = b"# Loans\n\nZX Bank offers farm loans."


class FakeBackend:
    def __init__(self, settings, fail=False):
        self.settings, self.fail = settings, fail
        self.runs, self.deleted = [], []

    def run(self, options, progress):
        self.runs.append(options)
        progress("prepare", 1, 2)
        progress("embed_upsert", 2, 2)
        if self.fail:
            raise RuntimeError("pinecone exploded")
        files = len(options.paths or [])
        return IngestReport(discovered=files, ingested_files=files, chunks=4, upserted=4, tokens=1000,
                            price_per_million=0.02, failed=[("Resumes/bad.pdf", "no text")])

    def preview(self, category, filename, data):
        source = SourceFile(path="/tmp/x", rel_path=f"{category.folders[0]}/{filename}", category=category.slug,
                            file_hash="h")
        chunk = Chunk(id=f"{category.slug}:x:0000", text="ZX Bank offers farm loans.", embed_text="[ctx] text",
                      metadata={"chunk_type": "text", "context": "[banking] Loans", "section_path": "Loans",
                                "page_start": 1.0, "page_end": 2.0}, token_count=12)
        return PreparedFile(source=source, chunks=[chunk], warnings=["one warning"])

    def delete(self, rel_path, remove_from_disk):
        if self.fail:
            raise RuntimeError("pinecone down")
        self.deleted.append(rel_path)
        if remove_from_disk:
            (self.settings.data_dir / rel_path).unlink(missing_ok=True)
        return 3


@pytest.fixture
def settings(tmp_path):
    return API_SETTINGS.model_copy(update={"data_dir": tmp_path, "max_upload_mb": 1, "max_upload_files": 3})


@pytest.fixture
def make_ingest_api(make_api, pg, settings):
    """(client, backend, worker) with a real worker thread on the test database and a fake pipeline."""
    workers = []

    async def factory(fail=False):
        backend = FakeBackend(settings, fail=fail)
        worker = JobWorker(JobStore(pg), backend, settings, progress_interval=0)
        workers.append(worker)
        client = await make_api(settings, overrides={get_ingest_backend: lambda: backend,
                                                     get_job_worker: lambda: worker})
        return client, backend, worker

    yield factory
    for worker in workers:
        worker.stop()


@pytest.fixture
async def setup(make_ingest_api):
    return await make_ingest_api()


async def signed_in(api, pg, username, roles=(), status="active") -> dict:
    make_user(pg, username, roles=roles, status=status)
    return bearer(await login(api, username))


def files(*items) -> list:
    return [("files", (name, data)) for name, data in items]


async def finished(api, headers, worker, job_id) -> dict:
    assert worker.wait_idle(10), "job did not finish"
    return (await api.get(f"{P}/ingest/jobs/{job_id}", headers=headers)).json()


# ---------- preview ----------

async def test_preview_returns_chunks_without_saving(setup, pg, settings):
    api, _, _ = setup
    banker = await signed_in(api, pg, "banker", roles=["banking_specialist"])
    r = await api.post(f"{P}/ingest/preview", data={"category": "banking"}, files={"file": ("loans.md", MD)},
                       headers=banker)
    assert r.status_code == 200, r.json()
    body = r.json()
    assert body["rel_path"] == "ZX Bank/loans.md" and body["chunk_count"] == 1 and body["token_count"] == 12
    assert body["chunks"][0]["page_start"] == 1 and body["chunks"][0]["section"] == "Loans"
    assert body["warnings"] == ["one warning"]
    assert not any(settings.data_dir.iterdir()), "nothing saved"


@pytest.mark.parametrize("category, name, data, status, code", [
    ("cv", "loans.md", MD, 403, "category_forbidden"),
    ("nope", "loans.md", MD, 422, "invalid_category"),
    ("banking", "loans.exe", b"MZ", 415, "unsupported_file_type"),
    ("banking", "loans.pdf", MD, 415, "content_mismatch"),
    ("banking", "big.md", b"x" * (1024 * 1024 + 1), 413, "file_too_large"),
], ids=["other-category", "unknown-category", "bad-type", "bad-content", "too-large"])
async def test_preview_checks(setup, pg, category, name, data, status, code):
    api, _, _ = setup
    banker = await signed_in(api, pg, "banker", roles=["banking_specialist"])
    r = await api.post(f"{P}/ingest/preview", data={"category": category}, files={"file": (name, data)},
                       headers=banker)
    assert r.status_code == status and r.json()["error"]["code"] == code, r.json()


async def test_pending_user_cannot_ingest(setup, pg):
    api, _, _ = setup
    pending = await signed_in(api, pg, "waiting", status="pending")
    r = await api.post(f"{P}/ingest/preview", data={"category": "banking"}, files={"file": ("a.md", MD)},
                       headers=pending)
    assert r.json()["error"]["code"] == "pending_approval"


# ---------- upload and jobs ----------

async def test_upload_saves_files_and_runs_a_job(setup, pg, settings):
    api, backend, worker = setup
    banker = await signed_in(api, pg, "banker", roles=["banking_specialist"])
    r = await api.post(f"{P}/ingest/upload", data={"category": "banking"}, headers=banker,
                       files=files(("loans.md", MD), ("C:\\fakepath\\rates.md", b"# Rates")))
    assert r.status_code == 202, r.json()
    job = r.json()
    assert job["status"] == "queued" and job["params"]["paths"] == ["ZX Bank/loans.md", "ZX Bank/rates.md"]
    assert (settings.data_dir / "ZX Bank" / "rates.md").read_bytes() == b"# Rates"

    done = await finished(api, banker, worker, job["id"])
    assert done["status"] == "succeeded" and done["stage"] == "done" and done["started_at"] and done["finished_at"]
    assert done["report"]["ingested_files"] == 2 and done["report"]["failed_count"] == 1
    assert (done["done"], done["total"]) == (2, 2), "the last progress update is saved"
    assert backend.runs[0].paths == [settings.data_dir / "ZX Bank/loans.md", settings.data_dir / "ZX Bank/rates.md"]
    with session_scope(pg) as s:
        assert s.scalar(select(AuditLog.action).where(AuditLog.target == "banking")) == "ingest.uploaded"


async def test_upload_is_all_or_nothing(setup, pg, settings):
    api, backend, _ = setup
    banker = await signed_in(api, pg, "banker", roles=["banking_specialist"])
    r = await api.post(f"{P}/ingest/upload", data={"category": "banking"}, headers=banker,
                       files=files(("good.md", MD), ("bad.pdf", b"not a pdf")))
    assert r.status_code == 415
    r = await api.post(f"{P}/ingest/upload", data={"category": "banking"}, headers=banker,
                       files=files(("a.md", MD), ("A.md", MD)))
    assert r.status_code == 422
    r = await api.post(f"{P}/ingest/upload", data={"category": "banking"}, headers=banker,
                       files=files(*[(f"{i}.md", MD) for i in range(4)]))
    assert r.json()["error"]["code"] == "too_many_files"
    assert not any(settings.data_dir.iterdir()) and backend.runs == []


async def test_failed_job_records_the_error(make_ingest_api, pg):
    api, _, worker = await make_ingest_api(fail=True)
    banker = await signed_in(api, pg, "banker", roles=["banking_specialist"])
    job = (await api.post(f"{P}/ingest/upload", data={"category": "banking"}, headers=banker,
                          files=files(("a.md", MD)))).json()
    done = await finished(api, banker, worker, job["id"])
    assert done["status"] == "failed" and "pinecone exploded" in done["error"]


async def test_jobs_are_visible_to_their_creator_and_admins(setup, pg):
    api, _, worker = setup
    banker = await signed_in(api, pg, "banker", roles=["banking_specialist"])
    other = await signed_in(api, pg, "other", roles=["banking_specialist"])
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    job = (await api.post(f"{P}/ingest/upload", data={"category": "banking"}, headers=banker,
                          files=files(("a.md", MD)))).json()
    worker.wait_idle(10)
    assert (await api.get(f"{P}/ingest/jobs/{job['id']}", headers=other)).status_code == 404
    assert (await api.get(f"{P}/ingest/jobs", headers=other)).json()["total"] == 0
    assert (await api.get(f"{P}/ingest/jobs", headers=banker)).json()["total"] == 1
    listed = (await api.get(f"{P}/ingest/jobs", params={"status": "succeeded"}, headers=admin)).json()
    assert [j["id"] for j in listed["items"]] == [job["id"]]


async def test_run_needs_run_reindex(setup, pg):
    api, backend, worker = setup
    banker = await signed_in(api, pg, "banker", roles=["banking_specialist"])
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    r = await api.post(f"{P}/ingest/run", json={}, headers=banker)
    assert r.status_code == 403 and r.json()["error"]["code"] == "missing_permission"
    assert (await api.post(f"{P}/ingest/run", json={"categories": ["nope"]}, headers=admin)).status_code == 422

    job = (await api.post(f"{P}/ingest/run", json={"categories": ["cv"], "prune": True}, headers=admin)).json()
    assert job["params"] == {"categories": ["cv"], "prune": True}
    assert (await finished(api, admin, worker, job["id"]))["status"] == "succeeded"
    assert backend.runs[0].categories == ["cv"] and backend.runs[0].prune and not backend.runs[0].force


async def test_run_is_limited_to_the_callers_categories(setup, pg):
    from src.db.models import Role, RolePermission, RoleCategory

    api, backend, worker = setup
    with session_scope(pg) as s:
        s.add(Role(name="bank_reindexer", permissions=[RolePermission(permission="run_reindex")],
                   categories=[RoleCategory(category_slug="banking")]))
    reindexer = await signed_in(api, pg, "reindexer", roles=["bank_reindexer"])

    for body in ({"prune": True}, {"categories": ["banking"], "refit_sparse": True}):
        r = await api.post(f"{P}/ingest/run", json=body, headers=reindexer)
        assert r.status_code == 403 and r.json()["error"]["code"] == "category_forbidden", body
    assert (await api.post(f"{P}/ingest/run", json={"categories": ["cv"]}, headers=reindexer)).status_code == 403

    job = (await api.post(f"{P}/ingest/run", json={}, headers=reindexer)).json()
    assert job["params"] == {"categories": ["banking"]}, "omitting categories means the caller's, not all"
    await finished(api, reindexer, worker, job["id"])
    assert backend.runs[0].categories == ["banking"]


async def test_restart_fails_running_jobs_and_resumes_queued_ones(pg, settings):
    with session_scope(pg) as s:
        s.add_all([Job(type="run", params={}, status="running", stage="prepare", done=0, total=0),
                   Job(type="run", params={"force": True}, status="queued", stage="queued", done=0, total=0)])
    backend = FakeBackend(settings)
    worker = JobWorker(JobStore(pg), backend, settings)
    worker.start()
    assert worker.wait_idle(10)
    worker.stop()
    with session_scope(pg) as s:
        jobs = {j.id: (j.status, j.error) for j in s.scalars(select(Job).order_by(Job.id))}
    assert list(jobs.values()) == [("failed", INTERRUPTED), ("succeeded", None)]
    assert backend.runs[0].force


# ---------- files ----------

def add_files(engine, rows) -> None:
    with session_scope(engine) as s:
        for path, category in rows:
            s.add(IngestedFileRow(rel_path=path, category=category, file_hash="h", status="done", chunk_count=3,
                                  token_count=300, chunk_ids=["a", "b", "c"], warnings=[]))


async def test_file_list_is_scoped(setup, pg):
    api, _, _ = setup
    add_files(pg, [("Resumes/1.pdf", "cv"), ("Resumes/2.pdf", "cv"), ("ZX Bank/Loans.pdf", "banking")])
    hr = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])
    page = (await api.get(f"{P}/ingest/files", headers=hr)).json()
    assert page["total"] == 2 and {f["category"] for f in page["items"]} == {"cv"}
    assert (await api.get(f"{P}/ingest/files", params={"category": "banking"}, headers=hr)).status_code == 403
    assert [f["rel_path"] for f in (await api.get(f"{P}/ingest/files", params={"q": "2.PDF"},
                                                  headers=hr)).json()["items"]] == ["Resumes/2.pdf"]
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    assert (await api.get(f"{P}/ingest/files", headers=admin)).json()["total"] == 3


async def test_reingest_one_file(setup, pg, settings):
    api, backend, worker = setup
    (settings.data_dir / "Resumes").mkdir()
    (settings.data_dir / "Resumes" / "1.pdf").write_bytes(b"%PDF-1.4")
    (settings.data_dir / "ZX Bank").mkdir()
    (settings.data_dir / "ZX Bank" / "Loans.pdf").write_bytes(b"%PDF-1.4")
    hr = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])

    r = await api.post(f"{P}/ingest/files/reingest", json={"rel_path": "Resumes\\1.pdf"}, headers=hr)
    assert r.status_code == 202 and r.json()["params"] == {"category": "cv", "paths": ["Resumes/1.pdf"], "force": True}
    assert (await finished(api, hr, worker, r.json()["id"]))["status"] == "succeeded"
    assert backend.runs[0].force and backend.runs[0].paths == [settings.data_dir / "Resumes/1.pdf"]

    for rel_path, status, code in (("ZX Bank/Loans.pdf", 403, "category_forbidden"),
                                   ("../outside.pdf", 422, "invalid_path"),
                                   ("Resumes/missing.pdf", 404, "not_found")):
        r = await api.post(f"{P}/ingest/files/reingest", json={"rel_path": rel_path}, headers=hr)
        assert (r.status_code, r.json()["error"]["code"]) == (status, code), rel_path


async def test_delete_file(setup, pg, settings):
    api, backend, _ = setup
    add_files(pg, [("Resumes/1.pdf", "cv"), ("ZX Bank/Loans.pdf", "banking")])
    (settings.data_dir / "Resumes").mkdir()
    (settings.data_dir / "Resumes" / "1.pdf").write_bytes(b"%PDF-1.4")
    hr = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])

    r = await api.delete(f"{P}/ingest/files", params={"rel_path": "ZX Bank/Loans.pdf"}, headers=hr)
    assert r.status_code == 403
    r = await api.delete(f"{P}/ingest/files", params={"rel_path": "Resumes/1.pdf", "remove_from_disk": True},
                         headers=hr)
    assert r.json() == {"rel_path": "Resumes/1.pdf", "vectors_deleted": 3, "removed_from_disk": True}
    assert backend.deleted == ["Resumes/1.pdf"] and not (settings.data_dir / "Resumes" / "1.pdf").exists()
    with session_scope(pg) as s:
        assert s.scalar(select(AuditLog.details).where(AuditLog.action == "ingest.file_deleted"))["vectors"] == 3
    assert (await api.delete(f"{P}/ingest/files", params={"rel_path": "Resumes/none.pdf"},
                             headers=hr)).status_code == 404


async def test_delete_reports_an_unreachable_index(make_ingest_api, pg):
    api, _, _ = await make_ingest_api(fail=True)
    add_files(pg, [("Resumes/1.pdf", "cv")])
    hr = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])
    r = await api.delete(f"{P}/ingest/files", params={"rel_path": "Resumes/1.pdf"}, headers=hr)
    assert r.status_code == 503 and r.json()["error"]["code"] == "index_unavailable"
