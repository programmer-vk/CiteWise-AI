"""Streamlit helpers shared by the pages: the API client for this browser session, the signed-in user,
error display and source rendering. The app talks to the API only (see app/api_client.py)."""

import httpx
import streamlit as st

from app.api_client import ApiClient, ApiError
from config.settings import get_settings

state = st.session_state


@st.cache_resource
def _http() -> httpx.Client:
    """One connection pool for every browser session (httpx clients are thread-safe)."""
    return httpx.Client(timeout=60.0)


def api() -> ApiClient:
    """The API client for this browser session; its tokens live in the session state."""
    return ApiClient(get_settings().api_base_url, state.setdefault("auth", {}), http=_http())


def me() -> dict | None:
    """The signed-in user (loaded once per rerun by streamlit_app.py), or None."""
    return state.get("me")


def can(permission: str) -> bool:
    user = me()
    return bool(user and user["status"] == "active" and permission in user["permissions"])


def sign_out() -> None:
    from app import session_cookie

    api().logout()
    for key in list(state.keys()):
        del state[key]
    session_cookie.forget()


def show_error(exc: Exception, prefix: str = "") -> None:
    """Show an API error; a session that can't be renewed goes back to the sign-in page."""
    if isinstance(exc, ApiError) and exc.status == 401 and not api().signed_in:
        state.pop("me", None)
        st.warning("Your session has ended. Please sign in again.")
        st.rerun()
    if isinstance(exc, httpx.HTTPError):
        st.error(f"{prefix}Can't reach the API at {get_settings().api_base_url}. Is it running "
                 "(`python -m scripts.run_api`)?")
        return
    st.error(f"{prefix}{exc}")


def call(fn, *args, error_prefix: str = "", **kwargs):
    """Run an API call; on failure show the error and return None."""
    try:
        return fn(*args, **kwargs)
    except (ApiError, httpx.HTTPError) as exc:
        show_error(exc, error_prefix)
        return None


def md(text: str) -> str:
    """Streamlit renders $...$ as LaTeX; prices like $42 must stay literal."""
    return text.replace("$", "\\$")


def location(source: dict) -> str:
    if "page_start" in source:
        start, end = source["page_start"], source.get("page_end", source["page_start"])
        return f"p. {start}" if start == end else f"pp. {start}-{end}"
    if "slide_start" in source:
        start, end = source["slide_start"], source.get("slide_end", source["slide_start"])
        return f"slide {start}" if start == end else f"slides {start}-{end}"
    return ""


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", icon=":material/menu_book:"):
        for source in sources:
            if source["kind"] == "web":
                st.markdown(f"**[{source['tag']}]** :blue-badge[web] [{md(source['title'])}]({source['url']})")
            elif source["kind"] == "attachment":
                section = f" › {source['section']}" if source.get("section") else ""
                st.markdown(f"**[{source['tag']}]** :violet-badge[:material/attach_file: attached] "
                            f"{md(source.get('source_file', '') + section)}")
                where = location(source)
                if where:
                    st.caption(where)
            else:
                title = source.get("doc_title", "")
                section = f" › {source['section']}" if source.get("section") else ""
                relevance = f"relevance {source['rerank_score']:.2f}" if "rerank_score" in source else ""
                where = " · ".join(x for x in (source.get("category"), source.get("source_path"), location(source),
                                               relevance) if x)
                st.markdown(f"**[{source['tag']}]** {md(title + section)}")
                st.caption(md(where))
            snippet = source.get("snippet", "")
            if snippet:
                st.caption(md(snippet[:400] + (" ..." if len(snippet) > 400 else "")))
