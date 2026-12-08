import asyncio

import httpx
import pytest
from fastapi import APIRouter, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from config import Settings, seed_categories
from src.api.deps import get_chat_service, get_db
from src.api.errors import NotFound
from src.api.main import create_app
from src.auth.passwords import hash_password
from src.auth.roles import seed_roles
from src.auth.tokens import utcnow
from src.db.engine import session_scope
from src.db.models import Role, User, UserRole

API_SETTINGS = Settings(_env_file=None, openai_api_key="test", cors_origins="http://localhost:8501,http://ui.example",
                        jwt_secret_key="test-secret-" + "x" * 40, rate_limit_login="100/minute",
                        rate_limit_signup="100/hour", login_max_failures=3)
PASSWORD = "Str0ng-pass-phrase"
P = "/api/v1"


@pytest.fixture
def anyio_backend():
    # psycopg's async mode needs a selector loop; the asyncio default on Windows is Proactor.
    return "asyncio", {"loop_factory": asyncio.SelectorEventLoop}


def _test_routes() -> APIRouter:
    router = APIRouter(prefix="/_test")

    @router.get("/boom")
    async def boom():
        raise RuntimeError("secret internal detail")

    @router.get("/missing")
    async def missing():
        raise NotFound("Thing 42 not found")

    @router.get("/items")
    async def items(count: int):
        return {"count": count}

    @router.get("/denied")
    async def denied():
        raise HTTPException(401, "Not signed in", headers={"WWW-Authenticate": "Bearer"})

    return router


async def _no_database():
    yield None  # the plain `client` has no database (never the one in .env); tests that need one use `api`


@pytest.fixture
def app():
    application = create_app(API_SETTINGS)
    application.include_router(_test_routes(), prefix=API_SETTINGS.api_prefix)
    application.dependency_overrides[get_db] = _no_database
    return application


@pytest.fixture
async def client(app):
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


# ---------- API on the PostgreSQL test database ----------

@pytest.fixture
async def make_api(pg, pg_url):
    """Factory for API clients on the test database (fresh roles/categories each test).

    `chat` replaces the ChatService (tests pass one built on fake models); `overrides` maps other
    dependencies to replacements.
    """
    seed_categories(pg)
    with session_scope(pg) as s:
        seed_roles(s)
    engine = create_async_engine(pg_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    clients = []

    async def override_db():
        async with sessions() as session:
            yield session

    async def factory(settings=API_SETTINGS, chat=None, overrides=None) -> httpx.AsyncClient:
        app = create_app(settings)
        app.dependency_overrides[get_db] = override_db
        if chat is not None:
            app.dependency_overrides[get_chat_service] = lambda: chat
        app.dependency_overrides.update(overrides or {})
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        clients.append(client)
        return client

    yield factory
    for c in clients:
        await c.aclose()
    await engine.dispose()


@pytest.fixture
async def api(make_api):
    return await make_api()


def make_user(engine, username, *, status="active", roles=(), password=PASSWORD) -> int:
    with session_scope(engine) as s:
        user = User(username=username, email=f"{username}@example.com", password_hash=hash_password(password),
                    status=status, password_changed_at=utcnow())
        s.add(user)
        s.flush()
        for name in roles:
            s.add(UserRole(user_id=user.id, role_id=s.scalar(select(Role.id).where(Role.name == name))))
        return user.id


async def login(api, username, password=PASSWORD) -> dict:
    r = await api.post(f"{P}/auth/token", data={"username": username, "password": password})
    assert r.status_code == 200, r.json()
    return r.json()


def bearer(tokens: dict) -> dict:
    return {"Authorization": f"Bearer {tokens['access_token']}"}
