"""Keep people signed in across page reloads.

Streamlit keeps session state per browser connection, and a reload opens a new connection, so the API
tokens held in session state were lost and every reload signed the user out. The refresh token is now also
kept in a cookie: a new connection exchanges it for fresh tokens (POST /auth/refresh), and the cookie is
rewritten whenever the token rotates and deleted on sign-out (the API revokes the token too).

The cookie is SameSite=Strict and Secure, and expires with the refresh token. It is written by a small
script because Streamlit has no API for setting cookies; it is read from the connection's request headers.
"""

from urllib.parse import quote, unquote

import streamlit as st

from config.settings import get_settings

COOKIE = "citewise_session"
_SYNCED = "_session_cookie"        # the refresh token the cookie holds, as last written in this session
_SIGNED_OUT = "_signed_out"        # set by sign_out: don't restore from this connection's (stale) cookie

state = st.session_state


def restore(client) -> None:
    """First run of a connection with no tokens: sign in again from the cookie, if it holds a valid token."""
    if client.signed_in or _SYNCED in state or state.get(_SIGNED_OUT):
        return
    try:
        raw = st.context.cookies.get(COOKIE)
    except Exception:  # noqa: BLE001 - no request context (e.g. the app test harness)
        raw = None
    token = unquote(raw) if isinstance(raw, str) else ""
    state[_SYNCED] = token or None
    if token:
        client.tokens["refresh_token"] = token
        client.refresh()  # on failure (expired or revoked) the tokens are cleared and sync() deletes the cookie


def sync(client) -> None:
    """Write the cookie when the refresh token changed (sign-in, rotation), delete it when it's gone."""
    current = client.tokens.get("refresh_token")
    if current == state.get(_SYNCED):
        return
    state[_SYNCED] = current
    if current:
        max_age = get_settings().jwt_refresh_days * 86400
        cookie = f"{COOKIE}={quote(current, safe='')}; Max-Age={max_age}; Path=/; SameSite=Strict; Secure"
    else:
        cookie = f"{COOKIE}=; Max-Age=0; Path=/; SameSite=Strict; Secure"
    st.html(f"<script>document.cookie = {cookie!r};</script>", unsafe_allow_javascript=True)


def forget() -> None:
    """After sign-out: delete the cookie on the next run, and don't restore from this connection's copy."""
    state[_SIGNED_OUT] = True
    state[_SYNCED] = "signed-out"  # differs from the (now empty) token, so sync() deletes the cookie
