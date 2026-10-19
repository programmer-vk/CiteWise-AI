"""The Streamlit app with a fake API client (no server): page choice, sign-in, chat streaming, tabs."""

import pytest
from streamlit.testing.v1 import AppTest

from app.api_client import ApiClient, ApiError
from config import PROJECT_ROOT

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")

HR = {"id": 2, "username": "recruiter", "email": "r@example.com", "full_name": "", "status": "active",
      "roles": ["hr_specialist"], "permissions": ["chat", "ingest", "manage_files", "search"], "categories": ["cv"],
      "all_categories": False, "pending_request": None, "created_at": "2026-10-19T00:00:00Z"}
PENDING = {**HR, "status": "pending", "roles": [], "permissions": [], "categories": [], "pending_request": "hr_specialist"}
ADMIN = {**HR, "id": 1, "username": "boss", "roles": ["admin"], "all_categories": True,
         "permissions": ["chat", "ingest", "manage_categories", "manage_files", "manage_roles", "manage_users",
                         "run_reindex", "search", "view_audit"], "categories": ["cv", "banking"]}
CONVERSATION = {"id": "t1", "title": "Python devs", "created_at": None, "updated_at": "2026-10-19T10:00:00Z",
                "message_count": 2}


@pytest.fixture
def fake_api(monkeypatch):
    """Replace every ApiClient call the pages make; returns a dict to tweak responses."""
    responses = {"me": HR, "conversations": [], "history": []}
    calls = []

    def fake(name, value=None):
        def method(self, *args, **kwargs):
            calls.append(name)
            result = responses.get(name, value)
            if isinstance(result, Exception):
                raise result
            return result(self, *args, **kwargs) if callable(result) else result
        monkeypatch.setattr(ApiClient, name, method)

    def login(self, username, password):
        self.tokens.update(access_token="a", refresh_token="r")

    def ask_stream(self, conversation_id, content, allow_web=True):
        responses["conversations"] = [CONVERSATION]
        responses["history"] = [{"role": "user", "content": content, "sources": []},
                                {"role": "assistant", "content": "Two candidates [1].", "sources": []}]
        yield "status", {"text": "Understood as: Python devs (cv)"}
        yield "token", {"text": "Two candidates [1]."}
        yield "done", {"answer": "Two candidates [1].", "sources": [], "conversation": CONVERSATION}

    monkeypatch.setattr(ApiClient, "login", login)
    monkeypatch.setattr(ApiClient, "ask_stream", ask_stream)
    fake("me")
    fake("chat_options", {"web_search_available": False, "max_question_chars": 2000})
    fake("conversations", lambda self: responses["conversations"])
    fake("conversation", lambda self, cid: {**CONVERSATION, "messages": responses["history"],
                                            "attachments": responses.get("attachments", [])})
    fake("remove_attachment", lambda self, cid, aid: responses.setdefault("removed", []).append(aid))
    fake("create_conversation", {**CONVERSATION, "message_count": 0})
    fake("categories", [{"slug": "cv", "description": "Resumes", "folders": ["Resumes"], "loader": "resume",
                         "chunk_size_tokens": None, "chunk_overlap_tokens": None, "created_at": None}])
    fake("index_stats", {"categories": [], "totals": {"category": "(total)", "files": 0, "failed_files": 0,
                                                      "chunks": 0, "tokens": 0, "last_ingested_at": None},
                         "bm25_fitted_at": None, "embedding_model": "m", "embedding_dimensions": 768,
                         "pinecone": None})
    fake("files", {"items": [], "total": 0})
    fake("jobs", {"items": [], "total": 0})
    fake("signup_requests", [])
    fake("signup_roles", [{"name": "hr_specialist", "description": "HR", "categories": ["cv"]}])
    fake("users", {"items": [], "total": 0})
    fake("roles", [])
    fake("audit", {"items": [], "total": 0})
    fake("logout")
    fake("api_keys", lambda self: responses.get("api_keys", []))
    responses["calls"] = calls
    return responses


def signed_in(user: dict) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["auth"] = {"access_token": "a", "refresh_token": "r"}
    return at


def test_signed_out_shows_the_sign_in_form(fake_api):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert [t.label for t in at.text_input] == ["Username or email", "Password"]
    assert "me" not in fake_api["calls"], "no API call without a session"


def test_sign_in_opens_chat_and_streams_an_answer(fake_api):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input[0].input("recruiter")
    at.text_input[1].input("secret-password")
    at.button[0].click().run()
    assert not at.exception
    assert any("Ask your documents" in m.value for m in at.markdown)
    examples = [b.label for b in at.button if b.label.endswith("experience")]
    assert examples == ["Find candidates with Python and machine learning experience"], "only the user's categories"

    at.chat_input[0].set_value("Find Python devs").run()
    assert not at.exception
    assert any("Two candidates" in m.value for m in at.markdown)
    assert "Python devs" in [b.label for b in at.sidebar.button], "the new conversation is listed"


def test_pending_user_sees_the_pending_page(fake_api):
    fake_api["me"] = PENDING
    at = signed_in(PENDING).run()
    assert not at.exception
    assert any("pending" in m.value for m in at.markdown)
    assert "chat_options" not in fake_api["calls"]


def test_disabled_account_goes_back_to_sign_in(fake_api):
    fake_api["me"] = ApiError(403, "account_disabled", "This account is disabled")
    at = signed_in(HR).run()
    assert not at.exception
    assert [w.value for w in at.warning] == ["This account is disabled"]
    assert at.session_state["auth"] == {}


def test_ingestion_tabs_follow_permissions(fake_api):
    at = signed_in(HR)
    at.run()
    at.switch_page("views/ingestion.py").run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Upload & ingest", "Index status", "Manage files", "Jobs"]


def test_creating_an_api_key_shows_it_once(fake_api, monkeypatch):
    created = []

    def create_api_key(self, name, categories=None, expires_in_days=None):
        created.append((name, categories, expires_in_days))
        fake_api["api_keys"] = [{"id": 1, "name": name, "prefix": "abc123", "categories": categories,
                                 "expires_at": None, "last_used_at": None, "revoked_at": None,
                                 "created_at": "2026-10-19T00:00:00Z"}]
        return {"key": "rag_abc123_secret", "id": 1}

    monkeypatch.setattr(ApiClient, "create_api_key", create_api_key)
    at = signed_in(ADMIN)
    fake_api["me"] = ADMIN
    at.run()
    at.switch_page("views/account.py").run()
    name_input = next(t for t in at.text_input if t.label == "Name")
    name_input.input("nightly report")
    next(b for b in at.button if b.label == "Create key").click().run()
    assert not at.exception, at.exception
    assert created == [("nightly report", None, 90)]
    assert [c.value for c in at.code] == ["rag_abc123_secret"], "the new key is shown once"
    at.run()
    assert not at.code, "and not again after the next rerun"


def test_admin_pages_render(fake_api):
    fake_api["me"] = ADMIN
    at = signed_in(ADMIN)
    at.run()
    at.switch_page("views/admin.py").run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Sign-up requests", "Users", "Roles", "Audit log"]
    at.switch_page("views/ingestion.py").run()
    assert not at.exception and "Full run" in [t.label for t in at.tabs]
    at.switch_page("views/account.py").run()
    assert not at.exception and not at.error, [e.value for e in at.error]


def test_attached_files_are_listed_and_can_be_removed(fake_api):
    fake_api["conversations"] = [CONVERSATION]
    fake_api["history"] = [{"role": "user", "content": "Summarise the memo", "sources": []},
                           {"role": "assistant", "content": "It targets 5,000 farmers [1].",
                            "sources": [{"tag": "1", "kind": "attachment", "source_file": "memo.md",
                                         "section": "Memo", "page_start": 1, "page_end": 1, "snippet": "5,000"}]}]
    fake_api["attachments"] = [{"id": "abc123", "filename": "memo.md", "size_bytes": 80, "chunk_count": 3,
                                "token_count": 30, "warnings": [], "created_at": None}]
    at = signed_in(HR)
    at.session_state["thread_id"] = "t1"
    at.run()
    assert not at.exception
    assert any("memo.md" in m.value and "3 parts" in m.value for m in at.markdown)
    assert any("attached" in m.value and "memo.md" in m.value for m in at.markdown), "the source is labelled"
    next(b for b in at.button if b.key == "detach_abc123").click().run()
    assert fake_api["removed"] == ["abc123"]
