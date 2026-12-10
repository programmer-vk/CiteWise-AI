"""Search, categories, index stats and administration, on the PostgreSQL test database (no network)."""

import pytest
from sqlalchemy import select

from src.api.deps import get_pinecone_stats, get_searcher
from src.auth.permissions import ALL_PERMISSIONS
from src.db.engine import session_scope
from src.db.models import AuditLog, IngestedFileRow, RefreshToken, Role, RoleCategory, RolePermission, SignupRequest
from src.retrieval.hybrid_retriever import SearchHit, SearchResults
from tests.api.conftest import API_SETTINGS, P, PASSWORD, bearer, login, make_user

pytestmark = [pytest.mark.anyio, pytest.mark.postgres]


class RecordingSearcher:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k=5, alpha=None, categories=None, rerank=None):
        self.calls.append({"query": query, "top_k": top_k, "alpha": alpha, "categories": categories, "rerank": rerank})
        hit = SearchHit("cv:abc:0000", 0.91, "Python, SQL, machine learning.",
                        {"context": "[cv] Resume 1", "category": "cv", "doc_title": "Resume 1", "section_path": "Skills",
                         "source_path": "data/Resumes/1.pdf", "source_file": "1.pdf", "page_start": 1.0,
                         "page_end": 1.0, "resume_id": "1"}, retrieval_score=0.42, rerank_score=0.91)
        return SearchResults([hit], candidates=30, reranked=True)


PINECONE = {"exists": True, "total_vectors": 11715, "dimension": 768, "namespaces": {"default": 11715}}


@pytest.fixture
def searcher():
    return RecordingSearcher()


@pytest.fixture
async def api(make_api, searcher):
    return await make_api(overrides={get_searcher: lambda: searcher, get_pinecone_stats: lambda: lambda: PINECONE})


async def signed_in(api, pg, username, roles=(), status="active") -> dict:
    make_user(pg, username, roles=roles, status=status)
    return bearer(await login(api, username))


def make_role(engine, name, permissions, categories=()) -> None:
    with session_scope(engine) as s:
        s.add(Role(name=name, permissions=[RolePermission(permission=p) for p in permissions],
                   categories=[RoleCategory(category_slug=c) for c in categories]))


def actions(engine) -> list[str]:
    with session_scope(engine) as s:
        return list(s.scalars(select(AuditLog.action)))


# ---------- search ----------

async def test_search_defaults_to_the_users_categories(api, pg, searcher):
    hr = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])
    r = await api.post(f"{P}/search", json={"query": "  python developer  "}, headers=hr)
    assert r.status_code == 200, r.json()
    body = r.json()
    assert searcher.calls[0]["categories"] == ["cv"] and searcher.calls[0]["query"] == "python developer"
    assert body["categories"] == ["cv"] and body["alpha"] == API_SETTINGS.cv_alpha, "resumes use CV_ALPHA"
    assert body["reranked"] and body["candidates"] == 30
    result = body["results"][0]
    assert result["source_file"] == "1.pdf" and result["page_start"] == 1 and result["resume_id"] == "1"
    assert result["retrieval_score"] == 0.42 and result["rerank_score"] == 0.91


async def test_search_rejects_categories_outside_access(api, pg, searcher):
    hr = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])
    r = await api.post(f"{P}/search", json={"query": "loans", "categories": ["banking"]}, headers=hr)
    assert r.status_code == 403 and r.json()["error"]["code"] == "category_forbidden"
    r = await api.post(f"{P}/search", json={"query": "x", "categories": ["nope"]}, headers=hr)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_category"
    assert searcher.calls == []


async def test_admin_searches_everything_or_what_they_choose(api, pg, searcher):
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    await api.post(f"{P}/search", json={"query": "seats", "top_k": 3, "alpha": 0.9, "rerank": False}, headers=admin)
    await api.post(f"{P}/search", json={"query": "x", "categories": ["banking", "aviation", "banking"]}, headers=admin)
    first, second = searcher.calls
    assert first["categories"] is None and (first["top_k"], first["alpha"], first["rerank"]) == (3, 0.9, False)
    assert second["categories"] == ["aviation", "banking"] and second["alpha"] == API_SETTINGS.hybrid_alpha


async def test_search_needs_the_permission(api, pg):
    pending = await signed_in(api, pg, "waiting", status="pending")
    assert (await api.post(f"{P}/search", json={"query": "x"}, headers=pending)).json()["error"]["code"] == \
        "pending_approval"
    make_role(pg, "chat_only", ["chat"], ["cv"])
    chatter = await signed_in(api, pg, "chatter", roles=["chat_only"])
    r = await api.post(f"{P}/search", json={"query": "x"}, headers=chatter)
    assert r.status_code == 403 and r.json()["error"]["code"] == "missing_permission"


async def test_search_with_narrowed_api_key(api, pg, searcher):
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    key = (await api.post(f"{P}/me/api-keys", json={"name": "k", "categories": ["education"]}, headers=admin)).json()
    await api.post(f"{P}/search", json={"query": "x"}, headers={"X-API-Key": key["key"]})
    assert searcher.calls[0]["categories"] == ["education"]


# ---------- categories ----------

async def test_category_list_follows_access(api, pg):
    hr = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    assert [c["slug"] for c in (await api.get(f"{P}/categories", headers=hr)).json()] == ["cv"]
    every = (await api.get(f"{P}/categories", headers=admin)).json()
    assert len(every) == 6 and next(c for c in every if c["slug"] == "cv")["loader"] == "resume"


@pytest.mark.parametrize("body, status, code", [
    ({"slug": "cv", "folders": ["New"]}, 409, "conflict"),
    ({"slug": "mechanical", "folders": ["Resumes"]}, 422, "invalid_category"),          # folder taken
    ({"slug": "mechanical", "folders": ["bad/name"]}, 422, "invalid_category"),
    ({"slug": "mechanical", "folders": ["Mech"], "loader": "nope"}, 422, "invalid_loader"),
    ({"slug": "mechanical", "folders": ["Mech"], "chunk_size_tokens": 300, "chunk_overlap_tokens": 300}, 422,
     "invalid_category"),
    ({"slug": "Bad Slug", "folders": ["Mech"]}, 422, "validation_error"),
])
async def test_category_validation(api, pg, body, status, code):
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    r = await api.post(f"{P}/categories", json=body, headers=admin)
    assert r.status_code == status and r.json()["error"]["code"] == code, r.json()


async def test_create_and_edit_category(api, pg):
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    r = await api.post(f"{P}/categories", json={"slug": "mechanical", "folders": ["Mechanical"],
                                                "description": "Machine manuals", "chunk_size_tokens": 400},
                       headers=admin)
    assert r.status_code == 201 and r.json()["folders"] == ["Mechanical"]

    r = await api.patch(f"{P}/categories/mechanical", headers=admin,
                        json={"description": "Machine manuals and specs", "folders": ["Mechanical", "Manuals"],
                              "chunk_size_tokens": 0, "loader": "pdf"})
    assert r.status_code == 200, r.json()
    assert r.json()["folders"] == ["Mechanical", "Manuals"] and r.json()["chunk_size_tokens"] is None
    assert r.json()["loader"] == "pdf"
    assert (await api.patch(f"{P}/categories/mechanical", json={"loader": ""}, headers=admin)).json()["loader"] is None
    assert (await api.patch(f"{P}/categories/missing", json={}, headers=admin)).status_code == 404
    assert {"category.created", "category.updated"} <= set(actions(pg))

    hr = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])
    assert (await api.post(f"{P}/categories", json={"slug": "x2", "folders": ["X"]}, headers=hr)).status_code == 403


# ---------- index stats ----------

def add_files(engine, rows) -> None:
    with session_scope(engine) as s:
        for path, category, status, chunks in rows:
            s.add(IngestedFileRow(rel_path=path, category=category, file_hash="h", status=status,
                                  chunk_count=chunks, token_count=chunks * 100))


async def test_index_stats_are_scoped(api, pg, make_api):
    add_files(pg, [("Resumes/1.pdf", "cv", "done", 3), ("Resumes/2.pdf", "cv", "done", 2),
                   ("Resumes/3.pdf", "cv", "failed", 0), ("ZX Bank/a.pdf", "banking", "done", 7)])
    hr = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])
    stats = (await api.get(f"{P}/index/stats", headers=hr)).json()
    assert [c["category"] for c in stats["categories"]] == ["cv"]
    assert stats["categories"][0] | {"last_ingested_at": None} == {
        "category": "cv", "files": 2, "failed_files": 1, "chunks": 5, "tokens": 500, "last_ingested_at": None}
    assert stats["pinecone"] is None, "index-wide totals reveal other categories"

    admin = await signed_in(api, pg, "boss", roles=["admin"])
    stats = (await api.get(f"{P}/index/stats", headers=admin)).json()
    assert len(stats["categories"]) == 6 and stats["totals"]["chunks"] == 12
    assert next(c for c in stats["categories"] if c["category"] == "aviation")["files"] == 0
    assert stats["pinecone"]["total_vectors"] == 11715 and stats["pinecone"]["available"]

    def broken():
        raise RuntimeError("pinecone down")

    down = await make_api(overrides={get_pinecone_stats: lambda: broken})
    stats = (await down.get(f"{P}/index/stats", headers=admin)).json()
    assert stats["pinecone"]["available"] is False and stats["totals"]["files"] == 3


# ---------- users ----------

async def test_list_and_filter_users(api, pg):
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    make_user(pg, "alice", roles=["hr_specialist"])
    make_user(pg, "bob", status="pending")
    page = (await api.get(f"{P}/admin/users", params={"limit": 2}, headers=admin)).json()
    assert page["total"] == 3 and len(page["items"]) == 2
    assert [u["username"] for u in (await api.get(f"{P}/admin/users", params={"status": "pending"},
                                                  headers=admin)).json()["items"]] == ["bob"]
    assert [u["username"] for u in (await api.get(f"{P}/admin/users", params={"role": "hr_specialist"},
                                                  headers=admin)).json()["items"]] == ["alice"]
    assert [u["username"] for u in (await api.get(f"{P}/admin/users", params={"q": "ALI"},
                                                  headers=admin)).json()["items"]] == ["alice"]


async def test_admin_creates_user(api, pg):
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    body = {"username": "Carol", "email": "carol@example.com", "password": PASSWORD, "roles": ["banking_specialist"]}
    r = await api.post(f"{P}/admin/users", json=body, headers=admin)
    assert r.status_code == 201 and r.json()["status"] == "active" and r.json()["categories"] == ["banking"]
    assert (await login(api, "carol"))["token_type"] == "bearer"
    assert (await api.post(f"{P}/admin/users", json=body, headers=admin)).status_code == 409
    weak = await api.post(f"{P}/admin/users", json={**body, "username": "dave", "email": "d@example.com",
                                                    "password": "short"}, headers=admin)
    assert weak.json()["error"]["code"] == "weak_password"
    unknown = await api.post(f"{P}/admin/users", json={**body, "username": "erin", "email": "e@example.com",
                                                       "roles": ["ghost"]}, headers=admin)
    assert unknown.json()["error"]["code"] == "invalid_role"


async def test_disable_activate_roles_and_unlock(api, pg):
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    alice_id = make_user(pg, "alice", roles=["hr_specialist"])
    alice = bearer(await login(api, "alice"))

    r = await api.patch(f"{P}/admin/users/{alice_id}", json={"status": "disabled"}, headers=admin)
    assert r.status_code == 200 and r.json()["status"] == "disabled"
    assert (await api.get(f"{P}/auth/me", headers=alice)).json()["error"]["code"] == "account_disabled"
    with session_scope(pg) as s:
        assert all(t.revoked_at for t in s.scalars(select(RefreshToken).where(RefreshToken.user_id == alice_id)))

    r = await api.patch(f"{P}/admin/users/{alice_id}", headers=admin,
                        json={"status": "active", "roles": ["banking_specialist", "education_specialist"],
                              "full_name": " Alice  A ", "unlock": True})
    detail = r.json()
    assert detail["roles"] == ["banking_specialist", "education_specialist"] and detail["full_name"] == "Alice A"
    assert detail["categories"] == ["banking", "education"]
    me = (await api.get(f"{P}/auth/me", headers=bearer(await login(api, "alice")))).json()
    assert me["categories"] == ["banking", "education"], "role changes apply immediately"


async def test_activating_a_pending_user_approves_their_request(api, pg):
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    await api.post(f"{P}/auth/signup", json={"username": "newbie", "email": "newbie@example.com", "password": PASSWORD,
                                             "requested_role": "hr_specialist"})
    user_id = (await api.get(f"{P}/admin/users", params={"status": "pending"}, headers=admin)).json()["items"][0]["id"]
    await api.patch(f"{P}/admin/users/{user_id}", json={"status": "active", "roles": ["hr_specialist"]}, headers=admin)
    with session_scope(pg) as s:
        assert s.scalar(select(SignupRequest.status).where(SignupRequest.user_id == user_id)) == "approved"


async def test_admins_cant_change_themselves(api, pg):
    admin_id = make_user(pg, "boss", roles=["admin"])
    admin = bearer(await login(api, "boss"))
    for body in ({"status": "disabled"}, {"roles": []}):
        r = await api.patch(f"{P}/admin/users/{admin_id}", json=body, headers=admin)
        assert r.status_code == 403 and r.json()["error"]["code"] == "self_change"
    assert (await api.patch(f"{P}/admin/users/{admin_id}", json={"full_name": "Boss"}, headers=admin)).status_code == 200


async def test_no_privilege_escalation(api, pg):
    make_role(pg, "hr_manager", ["manage_users", "manage_roles", "chat", "search", "ingest", "manage_files"], ["cv"])
    manager = await signed_in(api, pg, "manager", roles=["hr_manager"])
    alice_id = make_user(pg, "alice", roles=["hr_specialist"])
    admin_id = make_user(pg, "boss", roles=["admin"])

    for user_id, body in ((alice_id, {"roles": ["admin"]}), (alice_id, {"roles": ["banking_specialist"]}),
                          (admin_id, {"status": "disabled"}), (alice_id, {"roles": ["hr_specialist", "hr_manager"]})):
        r = await api.patch(f"{P}/admin/users/{user_id}", json=body, headers=manager)
        expected = 200 if body.get("roles") == ["hr_specialist", "hr_manager"] else 403
        assert r.status_code == expected, (body, r.json())
    r = await api.post(f"{P}/admin/roles", json={"name": "sneaky", "permissions": ["view_audit"]}, headers=manager)
    assert r.status_code == 403 and r.json()["error"]["code"] == "exceeds_own_access"
    r = await api.post(f"{P}/admin/roles", json={"name": "sneaky", "permissions": ["chat"], "categories": ["banking"]},
                       headers=manager)
    assert r.status_code == 403

    await api.post(f"{P}/auth/signup", json={"username": "newbie", "email": "newbie@example.com", "password": PASSWORD,
                                             "requested_role": "banking_specialist"})
    req_id = (await api.get(f"{P}/admin/signup-requests", headers=manager)).json()[0]["id"]
    r = await api.post(f"{P}/admin/signup-requests/{req_id}/approve", json={}, headers=manager)
    assert r.status_code == 403, "can't approve a role outside your own access"
    r = await api.post(f"{P}/admin/signup-requests/{req_id}/approve", json={"roles": ["hr_specialist"]}, headers=manager)
    assert r.status_code == 200


# ---------- roles ----------

async def test_role_lifecycle(api, pg):
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    r = await api.post(f"{P}/admin/roles", headers=admin, json={
        "name": "bank_analyst", "description": "Reads bank docs", "permissions": ["chat", "search"],
        "categories": ["banking"], "requestable": True})
    assert r.status_code == 201, r.json()
    role = r.json()
    assert role["permissions"] == ["chat", "search"] and role["users"] == 0
    assert "bank_analyst" in {x["name"] for x in (await api.get(f"{P}/auth/signup/roles")).json()}

    analyst_id = make_user(pg, "ana", roles=["bank_analyst"])
    r = await api.patch(f"{P}/admin/roles/{role['id']}", headers=admin,
                        json={"permissions": ["chat", "search", "ingest"], "categories": ["banking", "automotive"]})
    assert r.status_code == 200 and r.json()["users"] == 1 and r.json()["categories"] == ["automotive", "banking"]
    me = (await api.get(f"{P}/auth/me", headers=bearer(await login(api, "ana")))).json()
    assert me["categories"] == ["automotive", "banking"] and "ingest" in me["permissions"]

    r = await api.delete(f"{P}/admin/roles/{role['id']}", headers=admin)
    assert r.status_code == 409 and r.json()["error"]["code"] == "role_in_use"
    await api.patch(f"{P}/admin/users/{analyst_id}", json={"roles": []}, headers=admin)
    assert (await api.delete(f"{P}/admin/roles/{role['id']}", headers=admin)).status_code == 204
    assert (await api.get(f"{P}/admin/roles/{role['id']}", headers=admin)).status_code == 404
    assert {"role.created", "role.updated", "role.deleted"} <= set(actions(pg))


async def test_role_rules(api, pg):
    admin = await signed_in(api, pg, "boss", roles=["admin"])
    admin_role = next(r for r in (await api.get(f"{P}/admin/roles", headers=admin)).json() if r["name"] == "admin")
    r = await api.patch(f"{P}/admin/roles/{admin_role['id']}", json={"permissions": ["chat"]}, headers=admin)
    assert r.status_code == 403 and r.json()["error"]["code"] == "system_role"
    r = await api.patch(f"{P}/admin/roles/{admin_role['id']}", json={"description": "Everything"}, headers=admin)
    assert r.status_code == 200 and set(r.json()["permissions"]) == {str(p) for p in ALL_PERMISSIONS}
    assert (await api.delete(f"{P}/admin/roles/{admin_role['id']}", headers=admin)).status_code == 403

    for body, code in (({"name": "open_door", "permissions": ["manage_users"], "requestable": True}, "invalid_role"),
                       ({"name": "ghosts", "categories": ["ghost"]}, "invalid_category"),
                       ({"name": "hr_specialist"}, "conflict")):
        r = await api.post(f"{P}/admin/roles", json=body, headers=admin)
        assert r.json()["error"]["code"] == code, r.json()


# ---------- audit ----------

async def test_audit_log(api, pg):
    admin_id = make_user(pg, "boss", roles=["admin"])
    admin = bearer(await login(api, "boss"))
    await api.post(f"{P}/auth/signup", json={"username": "newbie", "email": "newbie@example.com", "password": PASSWORD,
                                             "requested_role": "hr_specialist"})
    req_id = (await api.get(f"{P}/admin/signup-requests", headers=admin)).json()[0]["id"]
    await api.post(f"{P}/admin/signup-requests/{req_id}/approve", json={}, headers=admin)

    page = (await api.get(f"{P}/admin/audit", headers=admin)).json()
    assert page["total"] == 2 and page["items"][0]["action"] == "signup.approved"
    assert page["items"][0]["username"] == "boss" and page["items"][0]["details"]["roles"] == ["hr_specialist"]
    only = (await api.get(f"{P}/admin/audit", params={"action": "signup", "user_id": admin_id}, headers=admin)).json()
    assert [i["action"] for i in only["items"]] == ["signup.approved"]
    assert (await api.get(f"{P}/admin/audit", params={"action": "user"}, headers=admin)).json()["total"] == 1

    hr = await signed_in(api, pg, "recruiter", roles=["hr_specialist"])
    assert (await api.get(f"{P}/admin/audit", headers=hr)).status_code == 403
