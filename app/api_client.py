"""HTTP client for the RAG API, used by the Streamlit app (no Streamlit imports, so it is unit-tested).

    api = ApiClient("http://localhost:8010", tokens={})
    api.login("alice", "password")          # stores the access + refresh tokens in `tokens`
    for event, data in api.ask_stream(conversation_id, "How many seats?"):
        ...

An expired access token is refreshed once automatically (the refresh token rotates). If that fails,
`tokens` is cleared and ApiError(401) is raised, so the caller can show the sign-in page.
"""

import json
from collections.abc import Iterator, MutableMapping

import httpx

API_PREFIX = "/api/v1"
# (connect, read, write, pool): answers can take a while between tokens. A plain tuple, not httpx.Timeout,
# so it also works with clients built on httpx2 (FastAPI's TestClient on recent Starlette).
STREAM_TIMEOUT = (30.0, 300.0, 30.0, 30.0)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, request_id: str | None = None,
                 details: list | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.request_id, self.details = status, code, message, request_id, details

    @classmethod
    def from_response(cls, response: httpx.Response) -> "ApiError":
        try:
            error = response.json().get("error") or {}
        except (ValueError, AttributeError):
            error = {}
        message = error.get("message") or f"HTTP {response.status_code}"
        if error.get("details"):
            message += ": " + "; ".join(f"{d.get('field', '').removeprefix('body.')} {d.get('message', '')}".strip()
                                        for d in error["details"])
        return cls(response.status_code, error.get("code", "error"), message,
                   error.get("request_id") or response.headers.get("x-request-id"), error.get("details"))

    def __str__(self) -> str:
        return self.message + (f" (request id {self.request_id})" if self.request_id and self.status >= 500 else "")


class ApiClient:
    def __init__(self, base_url: str, tokens: MutableMapping | None = None, http: httpx.Client | None = None,
                 timeout: float = 60.0):
        self.base = base_url.rstrip("/") + API_PREFIX
        self.tokens = tokens if tokens is not None else {}
        self.http = http or httpx.Client(timeout=timeout)

    # ---------- plumbing ----------

    @property
    def signed_in(self) -> bool:
        return bool(self.tokens.get("access_token"))

    def _headers(self) -> dict:
        token = self.tokens.get("access_token")
        return {"Authorization": f"Bearer {token}"} if token else {}

    def _store(self, pair: dict) -> None:
        self.tokens["access_token"] = pair["access_token"]
        self.tokens["refresh_token"] = pair["refresh_token"]

    def refresh(self) -> bool:
        """Exchange the refresh token for new tokens (e.g. a refresh token restored from a cookie)."""
        return self._refresh()

    def _refresh(self) -> bool:
        refresh_token = self.tokens.get("refresh_token")
        if not refresh_token:
            return False
        response = self.http.post(f"{self.base}/auth/refresh", json={"refresh_token": refresh_token})
        if response.status_code != 200:
            self.tokens.clear()
            return False
        self._store(response.json())
        return True

    def request(self, method: str, path: str, *, retry: bool = True, **kwargs) -> httpx.Response:
        response = self.http.request(method, self.base + path, headers=self._headers(), **kwargs)
        if response.status_code == 401 and retry and self.signed_in and self._refresh():
            return self.request(method, path, retry=False, **kwargs)
        if response.status_code == 401 and self.signed_in:
            self.tokens.clear()  # the session can't be renewed: sign in again
        if response.status_code >= 400:
            raise ApiError.from_response(response)
        return response

    def _json(self, method: str, path: str, **kwargs):
        response = self.request(method, path, **kwargs)
        return response.json() if response.content else None

    def get(self, path: str, **params):
        return self._json("GET", path, params={k: v for k, v in params.items() if v is not None})

    def post(self, path: str, body: dict | None = None, **kwargs):
        return self._json("POST", path, json=body if body is not None else {}, **kwargs)

    def patch(self, path: str, body: dict):
        return self._json("PATCH", path, json=body)

    def delete(self, path: str, **params):
        return self._json("DELETE", path, params={k: v for k, v in params.items() if v is not None})

    # ---------- auth ----------

    def login(self, username: str, password: str) -> None:
        response = self.http.post(f"{self.base}/auth/token", data={"username": username, "password": password})
        if response.status_code != 200:
            raise ApiError.from_response(response)
        self._store(response.json())

    def logout(self) -> None:
        refresh_token = self.tokens.get("refresh_token")
        self.tokens.clear()
        if refresh_token:
            try:
                self.http.post(f"{self.base}/auth/logout", json={"refresh_token": refresh_token})
            except httpx.HTTPError:
                pass  # signed out locally either way

    def signup(self, **fields) -> dict:
        return self.post("/auth/signup", fields)

    def signup_roles(self) -> list[dict]:
        return self.get("/auth/signup/roles")

    def me(self) -> dict:
        return self.get("/auth/me")

    def change_password(self, current: str, new: str) -> None:
        self.post("/auth/change-password", {"current_password": current, "new_password": new})
        self.tokens.clear()  # every session ends; sign in again with the new password

    def api_keys(self) -> list[dict]:
        return self.get("/me/api-keys")

    def create_api_key(self, name: str, categories: list[str] | None = None, expires_in_days: int | None = None) -> dict:
        return self.post("/me/api-keys", {"name": name, "categories": categories, "expires_in_days": expires_in_days})

    def revoke_api_key(self, key_id: int) -> None:
        self.delete(f"/me/api-keys/{key_id}")

    # ---------- chat ----------

    def chat_options(self) -> dict:
        return self.get("/chat/options")

    def conversations(self) -> list[dict]:
        return self.get("/chat/conversations")

    def create_conversation(self, title: str | None = None) -> dict:
        return self.post("/chat/conversations", {"title": title})

    def conversation(self, conversation_id: str) -> dict:
        return self.get(f"/chat/conversations/{conversation_id}")

    def rename_conversation(self, conversation_id: str, title: str) -> dict:
        return self.patch(f"/chat/conversations/{conversation_id}", {"title": title})

    def delete_conversation(self, conversation_id: str) -> None:
        self.delete(f"/chat/conversations/{conversation_id}")

    def attachments(self, conversation_id: str) -> list[dict]:
        return self.get(f"/chat/conversations/{conversation_id}/attachments")

    def attach(self, conversation_id: str, filename: str, data: bytes) -> dict:
        """Attach a file to a conversation; its answers then also use the file."""
        return self._json("POST", f"/chat/conversations/{conversation_id}/attachments",
                          files={"file": (filename, data)})

    def remove_attachment(self, conversation_id: str, attachment_id: str) -> None:
        self.delete(f"/chat/conversations/{conversation_id}/attachments/{attachment_id}")

    def ask(self, conversation_id: str, content: str, allow_web: bool = True) -> dict:
        return self.post(f"/chat/conversations/{conversation_id}/messages", {"content": content, "allow_web": allow_web})

    def ask_stream(self, conversation_id: str, content: str, allow_web: bool = True,
                   _retry: bool = True) -> Iterator[tuple[str, dict]]:
        """Yield (event, data) pairs: ("status", {"text"}), ("token", {"text"}), then ("done", {...}) or ("error", {...})."""
        url = f"{self.base}/chat/conversations/{conversation_id}/messages/stream"
        with self.http.stream("POST", url, json={"content": content, "allow_web": allow_web},
                              headers=self._headers(), timeout=STREAM_TIMEOUT) as response:
            if response.status_code == 401 and _retry and self.signed_in and self._refresh():
                retry = True
            else:
                retry = False
                if response.status_code >= 400:
                    response.read()
                    if response.status_code == 401:
                        self.tokens.clear()
                    raise ApiError.from_response(response)
                yield from parse_sse(response.iter_lines())
        if retry:
            yield from self.ask_stream(conversation_id, content, allow_web, _retry=False)

    # ---------- search and catalogue ----------

    def search(self, query: str, **options) -> dict:
        return self.post("/search", {"query": query, **options})

    def categories(self) -> list[dict]:
        return self.get("/categories")

    def create_category(self, **fields) -> dict:
        return self.post("/categories", fields)

    def update_category(self, slug: str, **fields) -> dict:
        return self.patch(f"/categories/{slug}", fields)

    def index_stats(self) -> dict:
        return self.get("/index/stats")

    # ---------- ingestion ----------

    def preview(self, category: str, filename: str, data: bytes) -> dict:
        return self._json("POST", "/ingest/preview", data={"category": category}, files={"file": (filename, data)})

    def upload(self, category: str, files: list[tuple[str, bytes]]) -> dict:
        return self._json("POST", "/ingest/upload", data={"category": category},
                          files=[("files", (name, data)) for name, data in files])

    def run_ingestion(self, **options) -> dict:
        return self.post("/ingest/run", options)

    def job(self, job_id: int) -> dict:
        return self.get(f"/ingest/jobs/{job_id}")

    def jobs(self, limit: int = 20, status: str | None = None) -> dict:
        return self.get("/ingest/jobs", limit=limit, status=status)

    def files(self, **filters) -> dict:
        return self.get("/ingest/files", **filters)

    def reingest(self, rel_path: str) -> dict:
        return self.post("/ingest/files/reingest", {"rel_path": rel_path})

    def delete_file(self, rel_path: str, remove_from_disk: bool = False) -> dict:
        return self.delete("/ingest/files", rel_path=rel_path, remove_from_disk=str(remove_from_disk).lower())

    # ---------- administration ----------

    def signup_requests(self, status: str = "pending") -> list[dict]:
        return self.get("/admin/signup-requests", status=status)

    def approve(self, request_id: int, roles: list[str] | None = None, note: str = "") -> dict:
        return self.post(f"/admin/signup-requests/{request_id}/approve", {"roles": roles, "note": note})

    def reject(self, request_id: int, note: str = "") -> dict:
        return self.post(f"/admin/signup-requests/{request_id}/reject", {"note": note})

    def users(self, **filters) -> dict:
        return self.get("/admin/users", **filters)

    def user(self, user_id: int) -> dict:
        return self.get(f"/admin/users/{user_id}")

    def create_user(self, **fields) -> dict:
        return self.post("/admin/users", fields)

    def update_user(self, user_id: int, **changes) -> dict:
        return self.patch(f"/admin/users/{user_id}", changes)

    def roles(self) -> list[dict]:
        return self.get("/admin/roles")

    def create_role(self, **fields) -> dict:
        return self.post("/admin/roles", fields)

    def update_role(self, role_id: int, **changes) -> dict:
        return self.patch(f"/admin/roles/{role_id}", changes)

    def delete_role(self, role_id: int) -> None:
        self.delete(f"/admin/roles/{role_id}")

    def audit(self, **filters) -> dict:
        return self.get("/admin/audit", **filters)

    # ---------- evaluation and usage ----------

    def eval_overview(self) -> dict:
        return self.get("/eval/overview")

    def eval_runs(self, limit: int = 50) -> list[dict]:
        return self.get("/eval/runs", limit=limit)

    def eval_results(self, run_id: str, **filters) -> list[dict]:
        return self.get(f"/eval/runs/{run_id}/results", **filters)

    def eval_compare(self, a: str, b: str) -> dict:
        return self.get("/eval/compare", a=a, b=b)

    def eval_estimate(self, **options) -> dict:
        return self.get("/eval/estimate", **{k: v for k, v in options.items() if v is not None})

    def start_eval(self, **options) -> dict:
        return self.post("/eval/runs", {k: v for k, v in options.items() if v is not None})

    def resume_eval(self, run_id: str) -> dict:
        return self.post(f"/eval/runs/{run_id}/resume")

    def usage_summary(self, days: int = 30) -> dict:
        return self.get("/usage/summary", days=days)


def parse_sse(lines) -> Iterator[tuple[str, dict]]:
    """Parse a text/event-stream into (event, JSON data) pairs; comments (keep-alives) are skipped."""
    event, data = "message", []
    for line in lines:
        if not line:
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        yield event, json.loads("\n".join(data))
