"""Request id + access log, security headers and body-size limits, as plain ASGI middleware
(safe for streaming responses)."""

import json
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.api.context import request_id_var
from src.common.logger import get_logger

log = get_logger("api.access")

REQUEST_ID_HEADER = "X-Request-ID"
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
_QUIET_PATHS = ("/health",)  # polled by load balancers; logged at debug level only


class RequestContextMiddleware:
    """Gives every request an id (reusing a well-formed incoming X-Request-ID), returns it in the
    response header, makes it available to handlers and logs, and writes one access-log line."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
        request_id = incoming if _VALID_REQUEST_ID.match(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status = 500

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            path = scope.get("path", "")
            level = log.debug if path.endswith(_QUIET_PATHS) and status < 400 else log.info
            level("%s %s -> %s %.0fms rid=%s", scope.get("method"), path, status, elapsed_ms, request_id)
            request_id_var.reset(token)


# Swagger UI (/docs) loads its script and styles from jsDelivr and runs an inline bootstrap script.
DOCS_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; img-src 'self' data: https:; "
            "frame-ancestors 'none'")
API_CSP = "default-src 'none'; frame-ancestors 'none'"


class SecurityHeadersMiddleware:
    """Hardening headers on every response. Headers a handler already set are left alone."""

    def __init__(self, app: ASGIApp, *, api_prefix: str = "/api", hsts: bool = False):
        self.app, self.api_prefix, self.hsts = app, api_prefix, hsts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        docs = path in ("/docs", "/docs/oauth2-redirect")
        headers = {
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Cross-Origin-Opener-Policy": "same-origin",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
            "Content-Security-Policy": DOCS_CSP if docs else API_CSP,
        }
        if path.startswith(self.api_prefix):
            headers["Cache-Control"] = "no-store"  # responses carry personal data and tokens
        if self.hsts:
            headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                for name, value in headers.items():
                    if name not in response_headers:
                        response_headers[name] = value
            await send(message)

        await self.app(scope, receive, send_with_headers)


class BodyTooLarge(HTTPException):
    """An HTTPException, so FastAPI passes it through body parsing to the 413 error handler."""

    def __init__(self, limit: int):
        super().__init__(413, f"The request body is larger than {limit // (1024 * 1024) or 1} MB")


class BodySizeLimitMiddleware:
    """Reject request bodies over a limit: `upload_bytes` for upload paths, `default_bytes` elsewhere.

    The declared Content-Length is checked first; bodies without one (chunked) are counted as they
    arrive and cut off at the limit.
    """

    def __init__(self, app: ASGIApp, *, default_bytes: int, upload_bytes: int, upload_paths: tuple[str, ...]):
        self.app, self.default_bytes, self.upload_bytes, self.upload_paths = app, default_bytes, upload_bytes, upload_paths

    def _limit(self, path: str) -> int:
        return self.upload_bytes if path.endswith(self.upload_paths) else self.default_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self._limit(scope.get("path", ""))
        declared = Headers(scope=scope).get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            await self._reject(scope, send, limit)
            return

        received, started = 0, False

        async def counting_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise BodyTooLarge(limit)
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except BodyTooLarge:
            if not started:
                await self._reject(scope, send, limit)

    @staticmethod
    async def _reject(scope: Scope, send: Send, limit: int) -> None:
        request_id = scope.get("state", {}).get("request_id")
        body = json.dumps({"error": {"code": "payload_too_large",
                                     "message": f"The request body is larger than {limit // (1024 * 1024) or 1} MB",
                                     "request_id": request_id}}).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                                (b"connection", b"close")]})
        await send({"type": "http.response.body", "body": body})
