"""In-memory sliding-window rate limits (per API process).

Enough for one API instance; with several instances behind a load balancer, move the counters to
Redis or PostgreSQL so limits are shared.
"""

import math
import re
import threading
import time
from collections import defaultdict, deque

from fastapi import Request

from src.api.errors import AppError

_PERIODS = {"second": 1, "minute": 60, "hour": 3600, "day": 86400}
_LIMIT = re.compile(r"^\s*(\d+)\s*/\s*(second|minute|hour|day)\s*$")


class RateLimited(AppError):
    status_code, code = 429, "rate_limited"


def parse_limit(spec: str) -> tuple[int, int]:
    match = _LIMIT.match(spec)
    if not match:
        raise ValueError(f"Rate limit must look like '5/minute', got {spec!r}")
    return int(match.group(1)), _PERIODS[match.group(2)]


class RateLimiter:
    def __init__(self, clock=time.monotonic):
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._clock = clock

    def hit(self, key: str, spec: str) -> None:
        """Count one request for `key`; raise RateLimited when over the limit."""
        limit, window = parse_limit(spec)
        now = self._clock()
        with self._lock:
            hits = self._hits[key]
            while hits and hits[0] <= now - window:
                hits.popleft()
            if len(hits) >= limit:
                retry_after = max(1, math.ceil(hits[0] + window - now))
                raise RateLimited("Too many requests. Try again later.",
                                  headers={"Retry-After": str(retry_after)})
            hits.append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._hits.pop(key, None)


def client_ip(request: Request, trust_proxy_headers: bool, proxy_hops: int = 1) -> str:
    """The caller's address. Behind proxies, each one appends the address it saw to X-Forwarded-For,
    so the entry `proxy_hops` from the right is the real client; anything left of it is client-supplied."""
    if trust_proxy_headers:
        hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
        if hops:
            return hops[-min(proxy_hops, len(hops))][:64]
    return (request.client.host if request.client else "unknown")[:64]
