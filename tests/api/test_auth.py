"""Authentication, sign-up approval and API keys, end to end against the PostgreSQL test database."""

import pytest
from sqlalchemy import select

from src.db.engine import session_scope
from src.db.models import AuditLog, User
from tests.api.conftest import API_SETTINGS, PASSWORD, bearer, login, make_user

pytestmark = [pytest.mark.anyio, pytest.mark.postgres]
P = "/api/v1"


async def signup(api, username="newbie", role="hr_specialist", **extra):
    body = {"username": username, "email": f"{username}@example.com", "password": PASSWORD,
            "full_name": "New  Person", "requested_role": role, "reason": "I hire people", **extra}
    return await api.post(f"{P}/auth/signup", json=body)


# ---------- sign-up and approval ----------

async def test_signup_roles_lists_only_requestable(api):
    roles = (await api.get(f"{P}/auth/signup/roles")).json()
    names = {r["name"] for r in roles}
    assert "hr_specialist" in names and "admin" not in names
    assert next(r for r in roles if r["name"] == "hr_specialist")["categories"] == ["cv"]


async def test_signup_creates_pending_account_without_access(api):
    r = await signup(api)
    assert r.status_code == 201 and r.json()["status"] == "pending"
    tokens = await login(api, "newbie")
    me = (await api.get(f"{P}/auth/me", headers=bearer(tokens))).json()
    assert me["status"] == "pending" and me["categories"] == [] and me["roles"] == []
    assert me["pending_request"] == "hr_specialist" and me["full_name"] == "New Person"
    blocked = await api.get(f"{P}/me/api-keys", headers=bearer(tokens))
    assert blocked.status_code == 403 and blocked.json()["error"]["code"] == "pending_approval"


@pytest.mark.parametrize("change, status, code", [
    ({"password": "short"}, 422, "weak_password"),
    ({"requested_role": "admin"}, 422, "invalid_role"),
    ({"requested_role": "no_such_role"}, 422, "invalid_role"),
    ({"username": "x"}, 422, "validation_error"),
    ({"email": "not-an-email"}, 422, "validation_error"),
])
async def test_signup_validation(api, change, status, code):
    body = {"username": "valid_user", "email": "valid@example.com", "password": PASSWORD,
            "requested_role": "hr_specialist", **change}
    r = await api.post(f"{P}/auth/signup", json=body)
    assert r.status_code == status and r.json()["error"]["code"] == code


async def test_duplicate_signup_conflicts_case_insensitively(api):
    assert (await signup(api, "Taken")).status_code == 201
    again = await api.post(f"{P}/auth/signup", json={"username": "other", "email": "TAKEN@example.com",
                                                     "password": PASSWORD, "requested_role": "hr_specialist"})
    assert again.status_code == 409


async def test_signup_disabled_and_auto_approve(make_api):
    off = await make_api(API_SETTINGS.model_copy(update={"signup_enabled": False}))
    assert (await signup(off)).json()["error"]["code"] == "signup_disabled"
    auto = await make_api(API_SETTINGS.model_copy(update={"signup_auto_approve": True}))
    assert (await signup(auto, "instant")).json()["status"] == "active"
    me = (await auto.get(f"{P}/auth/me", headers=bearer(await login(auto, "instant")))).json()
    assert me["roles"] == ["hr_specialist"] and me["categories"] == ["cv"]


async def test_admin_approves_and_access_follows(api, pg):
    make_user(pg, "boss", roles=["admin"])
    await signup(api, "recruiter")
    admin = bearer(await login(api, "boss"))
    pending = (await api.get(f"{P}/admin/signup-requests", headers=admin)).json()
    assert [p["username"] for p in pending] == ["recruiter"] and pending[0]["requested_role"] == "hr_specialist"

    approved = await api.post(f"{P}/admin/signup-requests/{pending[0]['id']}/approve", headers=admin,
                              json={"roles": ["hr_specialist", "technical_specialist"], "note": "ok"})
    assert approved.status_code == 200 and approved.json()["status"] == "approved"
    again = await api.post(f"{P}/admin/signup-requests/{pending[0]['id']}/approve", headers=admin, json={})
    assert again.status_code == 409

    me = (await api.get(f"{P}/auth/me", headers=bearer(await login(api, "recruiter")))).json()
    assert me["status"] == "active" and me["categories"] == ["cv", "technical"]
    assert {"chat", "search", "ingest", "manage_files"} == set(me["permissions"])
    with session_scope(pg) as s:
        actions = set(s.scalars(select(AuditLog.action)))
    assert {"user.signup", "signup.approved"} <= actions


async def test_admin_rejects(api, pg):
    make_user(pg, "boss", roles=["admin"])
    await signup(api, "stranger")
    admin = bearer(await login(api, "boss"))
    request_id = (await api.get(f"{P}/admin/signup-requests", headers=admin)).json()[0]["id"]
    rejected = await api.post(f"{P}/admin/signup-requests/{request_id}/reject", headers=admin, json={"note": "unknown"})
    assert rejected.json()["status"] == "rejected"
    r = await api.post(f"{P}/auth/token", data={"username": "stranger", "password": PASSWORD})
    assert r.status_code == 403 and r.json()["error"]["code"] == "request_rejected"


async def test_admin_endpoints_need_permission(api, pg):
    assert (await api.get(f"{P}/admin/signup-requests")).status_code == 401
    make_user(pg, "hr", roles=["hr_specialist"])
    r = await api.get(f"{P}/admin/signup-requests", headers=bearer(await login(api, "hr")))
    assert r.status_code == 403 and r.json()["error"]["code"] == "missing_permission"


# ---------- sign-in, lockout, tokens ----------

async def test_bad_credentials_are_indistinguishable(api, pg):
    make_user(pg, "alice")
    wrong_pw = await api.post(f"{P}/auth/token", data={"username": "alice", "password": "nope-nope-nope"})
    no_user = await api.post(f"{P}/auth/token", data={"username": "ghost", "password": "nope-nope-nope"})
    assert wrong_pw.status_code == no_user.status_code == 401
    assert wrong_pw.json()["error"]["message"] == no_user.json()["error"]["message"]


async def test_login_with_email_and_unauthenticated_me(api, pg):
    make_user(pg, "alice")
    assert (await login(api, "ALICE@example.com"))["token_type"] == "bearer"
    r = await api.get(f"{P}/auth/me")
    assert r.status_code == 401 and r.headers["WWW-Authenticate"] == "Bearer"


async def test_lockout_after_repeated_failures(api, pg):
    make_user(pg, "alice")
    for _ in range(API_SETTINGS.login_max_failures):
        await api.post(f"{P}/auth/token", data={"username": "alice", "password": "wrong-password"})
    r = await api.post(f"{P}/auth/token", data={"username": "alice", "password": PASSWORD})
    assert r.status_code == 401 and r.json()["error"]["code"] == "account_locked"


async def test_login_rate_limit(make_api, pg):
    limited = await make_api(API_SETTINGS.model_copy(update={"rate_limit_login": "2/minute"}))
    make_user(pg, "alice")
    for _ in range(2):
        await limited.post(f"{P}/auth/token", data={"username": "alice", "password": PASSWORD})
    r = await limited.post(f"{P}/auth/token", data={"username": "alice", "password": PASSWORD})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0


async def test_refresh_rotation_and_reuse_detection(api, pg):
    make_user(pg, "alice")
    first = await login(api, "alice")
    second = (await api.post(f"{P}/auth/refresh", json={"refresh_token": first["refresh_token"]})).json()
    assert second["refresh_token"] != first["refresh_token"]
    assert (await api.get(f"{P}/auth/me", headers=bearer(second))).status_code == 200

    reused = await api.post(f"{P}/auth/refresh", json={"refresh_token": first["refresh_token"]})
    assert reused.status_code == 401 and reused.json()["error"]["code"] == "token_reused"
    after = await api.post(f"{P}/auth/refresh", json={"refresh_token": second["refresh_token"]})
    assert after.status_code == 401, "reuse revokes the whole sign-in"


async def test_logout_revokes_refresh(api, pg):
    make_user(pg, "alice")
    tokens = await login(api, "alice")
    assert (await api.post(f"{P}/auth/logout", json={"refresh_token": tokens["refresh_token"]})).status_code == 204
    assert (await api.post(f"{P}/auth/refresh", json={"refresh_token": tokens["refresh_token"]})).status_code == 401


async def test_change_password_signs_out_everywhere(api, pg):
    make_user(pg, "alice")
    tokens = await login(api, "alice")
    new = "An0ther-good-phrase"
    wrong = await api.post(f"{P}/auth/change-password", headers=bearer(tokens),
                           json={"current_password": "bad", "new_password": new})
    assert wrong.json()["error"]["code"] == "wrong_password"
    ok = await api.post(f"{P}/auth/change-password", headers=bearer(tokens),
                        json={"current_password": PASSWORD, "new_password": new})
    assert ok.status_code == 204
    assert (await api.get(f"{P}/auth/me", headers=bearer(tokens))).status_code == 401
    assert (await api.post(f"{P}/auth/refresh", json={"refresh_token": tokens["refresh_token"]})).status_code == 401
    fresh = await login(api, "alice", new)
    assert (await api.get(f"{P}/auth/me", headers=bearer(fresh))).status_code == 200


async def test_disabled_account_is_blocked(api, pg):
    user_id = make_user(pg, "alice")
    tokens = await login(api, "alice")
    with session_scope(pg) as s:
        s.get(User, user_id).status = "disabled"
    r = await api.get(f"{P}/auth/me", headers=bearer(tokens))
    assert r.status_code == 403 and r.json()["error"]["code"] == "account_disabled"


async def test_forged_token_rejected(api):
    r = await api.get(f"{P}/auth/me", headers={"Authorization": "Bearer abc.def.ghi"})
    assert r.status_code == 401


# ---------- API keys ----------

async def test_api_key_lifecycle(api, pg):
    make_user(pg, "multi", roles=["hr_specialist", "technical_specialist"])
    user = bearer(await login(api, "multi"))

    outside = await api.post(f"{P}/me/api-keys", headers=user, json={"name": "x", "categories": ["banking"]})
    assert outside.status_code == 403
    created = await api.post(f"{P}/me/api-keys", headers=user, json={"name": "ci", "categories": ["cv"]})
    assert created.status_code == 201
    key = created.json()["key"]

    me = (await api.get(f"{P}/auth/me", headers={"X-API-Key": key})).json()
    assert me["username"] == "multi" and me["categories"] == ["cv"], "the key narrows access to cv"
    nested = await api.post(f"{P}/me/api-keys", headers={"X-API-Key": key}, json={"name": "nested"})
    assert nested.status_code == 403, "keys can't mint keys"

    listed = (await api.get(f"{P}/me/api-keys", headers=user)).json()
    assert len(listed) == 1 and "key" not in listed[0] and listed[0]["last_used_at"]
    assert (await api.delete(f"{P}/me/api-keys/{listed[0]['id']}", headers=user)).status_code == 204
    assert (await api.get(f"{P}/auth/me", headers={"X-API-Key": key})).status_code == 401


async def test_cannot_revoke_someone_elses_key(api, pg):
    make_user(pg, "alice", roles=["hr_specialist"])
    make_user(pg, "bob", roles=["hr_specialist"])
    alice = bearer(await login(api, "alice"))
    key_id = (await api.post(f"{P}/me/api-keys", headers=alice, json={"name": "mine"})).json()["id"]
    r = await api.delete(f"{P}/me/api-keys/{key_id}", headers=bearer(await login(api, "bob")))
    assert r.status_code == 404
