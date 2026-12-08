import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from config import Settings
from src.api.deps import get_db
from src.api.routers import health as health_router
from src.api.routers.health import Check

pytestmark = pytest.mark.anyio
P = "/api/v1"


async def test_liveness(client):
    r = await client.get(f"{P}/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": "0.1.0", "environment": "development"}


async def test_endpoints_use_the_apps_own_settings():
    import httpx

    from src.api.main import create_app

    prod = create_app(Settings(_env_file=None, environment="production", api_version="9.9.9", api_docs_enabled=False,
                               jwt_secret_key="s" * 40))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=prod), base_url="http://test") as c:
        assert (await c.get(f"{P}/health")).json() == {"status": "ok", "version": "9.9.9", "environment": "production"}
        assert (await c.get("/docs")).status_code == 404, "docs can be switched off"


def test_app_refuses_to_start_without_jwt_secret(monkeypatch):
    from src.api.main import create_app

    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)  # set in CI
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        create_app(Settings(_env_file=None))


async def test_request_id_generated_and_echoed(client):
    r = await client.get(f"{P}/health")
    assert len(r.headers["X-Request-ID"]) == 32


async def test_incoming_request_id_reused_only_when_well_formed(client):
    assert (await client.get(f"{P}/health", headers={"X-Request-ID": "trace-abc-12345"})).headers["X-Request-ID"] \
        == "trace-abc-12345"
    replaced = (await client.get(f"{P}/health", headers={"X-Request-ID": "bad id\nwith newline"})).headers["X-Request-ID"]
    assert replaced != "bad id\nwith newline" and len(replaced) == 32


async def test_unknown_route_uses_error_envelope(client):
    r = await client.get(f"{P}/does-not-exist")
    assert r.status_code == 404
    error = r.json()["error"]
    assert error["code"] == "not_found" and error["request_id"] == r.headers["X-Request-ID"]


async def test_app_error(client):
    r = await client.get(f"{P}/_test/missing")
    assert r.status_code == 404 and r.json()["error"]["message"] == "Thing 42 not found"


async def test_validation_error_lists_fields(client):
    r = await client.get(f"{P}/_test/items", params={"count": "many"})
    assert r.status_code == 422
    error = r.json()["error"]
    assert error["code"] == "validation_error"
    assert error["details"][0]["field"] == "query.count"


async def test_http_exception_keeps_headers(client):
    r = await client.get(f"{P}/_test/denied")
    assert r.status_code == 401 and r.headers["WWW-Authenticate"] == "Bearer"
    assert r.json()["error"]["code"] == "unauthorized"


async def test_unhandled_error_is_generic(client):
    r = await client.get(f"{P}/_test/boom")
    assert r.status_code == 500
    body = r.json()["error"]
    assert body["code"] == "internal_error" and "secret" not in r.text
    assert body["request_id"] == r.headers["X-Request-ID"]


async def test_cors_allows_only_configured_origins(client):
    preflight = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "Authorization"}
    ok = await client.options(f"{P}/health", headers={"Origin": "http://localhost:8501", **preflight})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:8501"
    bad = await client.options(f"{P}/health", headers={"Origin": "http://evil.example", **preflight})
    assert "access-control-allow-origin" not in bad.headers


async def test_docs_and_openapi_served(client):
    assert (await client.get("/docs")).status_code == 200
    spec = (await client.get(f"{P}/openapi.json")).json()
    assert f"{P}/health/ready" in spec["paths"]


# ---------- readiness against the PostgreSQL test database ----------

@pytest.fixture
async def ready_client(app, client, pg_engine, pg_url, monkeypatch):
    engine = create_async_engine(pg_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def test_db():
        async with sessions() as session:
            yield session

    app.dependency_overrides[get_db] = test_db
    monkeypatch.setattr(health_router, "check_pinecone", lambda settings: Check(name="pinecone", ok=True, detail="stub"))
    yield client
    app.dependency_overrides.clear()
    await engine.dispose()


@pytest.mark.postgres
async def test_ready_when_dependencies_ok(ready_client, tmp_path, monkeypatch):
    bm25 = tmp_path / "bm25.json"
    bm25.write_text("{}")
    monkeypatch.setattr(Settings, "bm25_params_path", property(lambda self: bm25))
    r = await ready_client.get(f"{P}/health/ready")
    assert r.status_code == 200, r.json()
    checks = {c["name"]: c for c in r.json()["checks"]}
    assert checks["database"]["ok"] and checks["database"]["detail"].startswith("schema ")
    assert checks["prompts"]["ok"] and checks["openai_key"]["ok"]


@pytest.mark.postgres
async def test_not_ready_reports_failing_check(ready_client, tmp_path, monkeypatch):
    monkeypatch.setattr(Settings, "bm25_params_path", property(lambda self: tmp_path / "none"))
    r = await ready_client.get(f"{P}/health/ready")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert [c["name"] for c in body["checks"] if not c["ok"]] == ["bm25"]


# ---------- hardening (phase 8) ----------

async def test_security_headers(client):
    api = await client.get(f"{P}/health")
    assert api.headers["x-content-type-options"] == "nosniff" and api.headers["x-frame-options"] == "DENY"
    assert api.headers["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"
    assert api.headers["cache-control"] == "no-store" and api.headers["referrer-policy"] == "no-referrer"
    assert "strict-transport-security" not in api.headers, "HSTS only in production"
    docs = await client.get("/docs")
    assert "cdn.jsdelivr.net" in docs.headers["content-security-policy"], "Swagger UI can still load"
    missing = await client.get(f"{P}/_test/missing")
    assert missing.headers["x-frame-options"] == "DENY", "errors get the headers too"


async def test_hsts_in_production():
    import httpx

    from src.api.main import create_app

    app = create_app(Settings(_env_file=None, environment="production", jwt_secret_key="s" * 40,
                              api_base_url="https://rag.example.com"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        r = await c.get(f"{P}/health")
    assert r.headers["strict-transport-security"].startswith("max-age=31536000")


def test_production_refuses_wildcard_cors():
    from src.api.main import create_app

    with pytest.raises(RuntimeError, match="CORS_ORIGINS"):
        create_app(Settings(_env_file=None, environment="production", jwt_secret_key="s" * 40, cors_origins="*"))


async def test_request_body_limits(client):
    big = b'{"x": "' + b"a" * (1024 * 1024) + b'"}'
    r = await client.post(f"{P}/auth/signup", content=big, headers={"content-type": "application/json"})
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"
    assert r.headers["x-request-id"] and r.headers["x-frame-options"] == "DENY"

    async def chunks():  # no Content-Length: counted as it arrives
        for _ in range(3):
            yield b"a" * 600_000

    r = await client.post(f"{P}/auth/signup", content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"

    upload = await client.post(f"{P}/ingest/preview", data={"category": "cv"},
                               files={"file": ("big.md", b"x" * (2 * 1024 * 1024))})
    assert upload.status_code == 401, "uploads may exceed 1 MB (rejected here only for lack of sign-in)"


async def test_openapi_has_examples_and_tags(client):
    schema = (await client.get(f"{P}/openapi.json")).json()
    assert schema["components"]["schemas"]["SignupIn"]["examples"][0]["requested_role"] == "hr_specialist"
    assert schema["components"]["schemas"]["MessageIn"]["examples"]
    assert {"chat", "ingestion", "admin"} <= {t["name"] for t in schema["tags"]}
