"""Staying signed in across page reloads: restore from the cookie, keep it in step, forget it on sign-out."""

from types import SimpleNamespace

import pytest

from app import session_cookie


class FakeClient:
    def __init__(self, tokens=None, refresh_ok=True):
        self.tokens = dict(tokens or {})
        self.refresh_ok, self.refreshed = refresh_ok, []

    @property
    def signed_in(self):
        return bool(self.tokens.get("access_token"))

    def refresh(self):
        self.refreshed.append(self.tokens.get("refresh_token"))
        if not self.refresh_ok:
            self.tokens.clear()
            return False
        self.tokens.update(access_token="new-access", refresh_token="rotated-refresh")
        return True


@pytest.fixture
def env(monkeypatch):
    """Session state as a dict, a cookie jar, and the scripts the page would run."""
    state, scripts = {}, []
    monkeypatch.setattr(session_cookie, "state", state)
    jar = {}
    monkeypatch.setattr(session_cookie.st, "context", SimpleNamespace(cookies=jar))
    monkeypatch.setattr(session_cookie.st, "html", lambda body, **kw: scripts.append(body))
    return SimpleNamespace(state=state, jar=jar, scripts=scripts)


def test_a_reload_signs_in_again_from_the_cookie_and_stores_the_rotated_token(env):
    env.jar[session_cookie.COOKIE] = "old-refresh%2Fwith%2Fslashes"
    client = FakeClient()
    session_cookie.restore(client)
    assert client.refreshed == ["old-refresh/with/slashes"] and client.signed_in
    session_cookie.sync(client)
    assert len(env.scripts) == 1 and "citewise_session=rotated-refresh" in env.scripts[0]
    assert "SameSite=Strict" in env.scripts[0] and "Secure" in env.scripts[0]
    session_cookie.sync(client)
    assert len(env.scripts) == 1, "unchanged token: nothing written again"


def test_an_expired_cookie_is_deleted(env):
    env.jar[session_cookie.COOKIE] = "revoked"
    client = FakeClient(refresh_ok=False)
    session_cookie.restore(client)
    assert not client.signed_in
    session_cookie.sync(client)
    assert "Max-Age=0" in env.scripts[-1]


def test_restore_runs_once_per_session_and_never_after_sign_out(env):
    env.jar[session_cookie.COOKIE] = "refresh"
    client = FakeClient()
    session_cookie.forget()            # the user signed out in this session
    session_cookie.restore(client)
    assert client.refreshed == [] and not client.signed_in
    session_cookie.sync(client)
    assert "Max-Age=0" in env.scripts[-1], "the cookie is deleted"


def test_signing_in_writes_the_cookie(env):
    client = FakeClient()
    session_cookie.restore(client)     # no cookie yet
    client.tokens.update(access_token="a", refresh_token="fresh")  # the sign-in form
    session_cookie.sync(client)
    assert "citewise_session=fresh" in env.scripts[-1]


def test_no_request_context_is_harmless(env, monkeypatch):
    monkeypatch.setattr(session_cookie.st, "context", SimpleNamespace(cookies=object()))  # no .get
    client = FakeClient()
    session_cookie.restore(client)
    assert client.refreshed == []
