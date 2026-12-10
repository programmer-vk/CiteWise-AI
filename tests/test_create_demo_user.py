import sys

import pytest
from sqlalchemy import select

from config import seed_categories
from src.auth.access import access_from_user
from src.auth.passwords import verify_password
from src.db.engine import session_scope
from src.db.models import User

pytestmark = pytest.mark.postgres

PASSWORD = "visitor-pass-2026-x"


def run(monkeypatch, pg, *args, password=PASSWORD) -> int:
    from scripts import create_demo_user

    monkeypatch.setattr("src.db.engine.get_engine", lambda: pg)
    monkeypatch.setenv("DEMO_PASSWORD", password)
    monkeypatch.setattr(sys, "argv", ["create_demo_user", "--password-env", "DEMO_PASSWORD", *args])
    return create_demo_user.main()


def demo_access(pg, username="demo"):
    with session_scope(pg) as s:
        user = s.scalar(select(User).where(User.username == username))
        return access_from_user(user), user.password_hash


def test_demo_user_is_read_only_and_never_sees_resumes(monkeypatch, pg):
    seed_categories(pg)
    assert run(monkeypatch, pg) == 0
    access, password_hash = demo_access(pg)
    assert access.is_active and access.permissions == {"chat", "search", "view_evaluation"}
    assert not access.all_categories and "cv" not in access.categories and "banking" in access.categories
    assert verify_password(PASSWORD, password_hash)[0]


def test_running_again_resets_the_password(monkeypatch, pg):
    seed_categories(pg)
    run(monkeypatch, pg)
    assert run(monkeypatch, pg, password="another-visit-pass-99") == 0
    access, password_hash = demo_access(pg)
    assert verify_password("another-visit-pass-99", password_hash)[0] and access.permissions == {"chat", "search", "view_evaluation"}


def test_refuses_weak_password(monkeypatch, pg):
    seed_categories(pg)
    with pytest.raises(SystemExit):
        run(monkeypatch, pg, password="short")
