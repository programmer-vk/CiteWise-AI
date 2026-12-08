from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import jwt
import pytest

from config import Settings
from src.api.ratelimit import RateLimited, RateLimiter, client_ip, parse_limit
from src.auth.access import access_from_user
from src.auth.passwords import hash_password, password_problems, verify_password
from src.auth.tokens import (InvalidToken, api_key_matches, create_access_token, decode_access_token, new_api_key,
                             parse_api_key)

SETTINGS = Settings(_env_file=None, jwt_secret_key="x" * 48)


def test_password_hash_roundtrip():
    stored = hash_password("correct horse battery")
    assert stored.startswith("$argon2id$")
    assert verify_password("correct horse battery", stored)[0]
    assert not verify_password("wrong", stored)[0]


@pytest.mark.parametrize("password, fragment", [
    ("short1", "at least 10"),
    ("aaaaaaaaaaaa", "different characters"),
    (" leading space pw", "spaces"),
    ("my-alice-password", "username"),
    ("x" * 129, "at most 128"),
])
def test_password_rules(password, fragment):
    problems = password_problems(password, min_length=10, username="alice", email="alice@example.com")
    assert any(fragment in p for p in problems), problems


def test_good_password_passes():
    assert password_problems("Tr0ub4dor&3-horse", min_length=10, username="alice", email="alice@x.io") == []


def test_access_token_roundtrip_and_tampering():
    token, lifetime = create_access_token(7, SETTINGS, pwd_version=123)
    claims = decode_access_token(token, SETTINGS)
    assert (claims.user_id, claims.password_version, lifetime) == (7, 123, 1800)
    with pytest.raises(InvalidToken):
        decode_access_token(token[:-2] + "xx", SETTINGS)
    with pytest.raises(InvalidToken):
        decode_access_token(token, Settings(_env_file=None, jwt_secret_key="y" * 48))
    with pytest.raises(InvalidToken):
        decode_access_token(token, Settings(_env_file=None, jwt_secret_key="x" * 48, jwt_audience="other"))


def test_expired_and_foreign_tokens_rejected():
    old = datetime.now(timezone.utc) - timedelta(hours=2)
    expired, _ = create_access_token(7, SETTINGS, pwd_version=1, now=old)
    with pytest.raises(InvalidToken, match="expired"):
        decode_access_token(expired, SETTINGS)
    no_type = jwt.encode({"sub": "7", "iat": 1, "exp": 9999999999, "jti": "j", "pwv": 1, "iss": SETTINGS.jwt_issuer,
                          "aud": SETTINGS.jwt_audience}, SETTINGS.jwt_secret, algorithm="HS256")
    with pytest.raises(InvalidToken):
        decode_access_token(no_type, SETTINGS)
    unsigned = jwt.encode({"sub": "7"}, key=None, algorithm="none")
    with pytest.raises(InvalidToken):
        decode_access_token(unsigned, SETTINGS)


def test_weak_jwt_secret_refused():
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        Settings(_env_file=None, jwt_secret_key="too-short").jwt_secret


def test_api_key_format():
    key, prefix, digest = new_api_key()
    assert key.startswith(f"rag_{prefix}_") and parse_api_key(key) == prefix
    assert api_key_matches(key, digest) and not api_key_matches(key + "x", digest)
    for bad in ("", "rag_short_x", "abc_123456789012_" + "a" * 40, "rag_" + prefix):
        assert parse_api_key(bad) is None


def _role(name, perms=(), cats=(), all_categories=False):
    return SimpleNamespace(name=name, all_categories=all_categories,
                           permissions=[SimpleNamespace(permission=p) for p in perms],
                           categories=[SimpleNamespace(category_slug=c) for c in cats])


def test_access_is_union_of_roles_and_api_key_only_narrows():
    user = SimpleNamespace(id=1, username="u", status="active",
                           roles=[_role("hr", ["chat"], ["cv"]), _role("tech", ["chat", "ingest"], ["technical"])])
    access = access_from_user(user)
    assert access.can("ingest") and not access.can("manage_users")
    assert access.allowed_categories(["cv", "banking", "technical"]) == ["cv", "technical"]
    narrowed = access_from_user(user, api_key_categories=["cv", "banking"])
    assert narrowed.allowed_categories(["cv", "banking", "technical"]) == ["cv"] and narrowed.via_api_key


def test_admin_sees_all_categories_and_pending_sees_none():
    admin = access_from_user(SimpleNamespace(id=1, username="a", status="active",
                                             roles=[_role("admin", ["chat"], all_categories=True)]))
    assert admin.allowed_categories(["cv", "new"]) == ["cv", "new"]
    pending = access_from_user(SimpleNamespace(id=2, username="p", status="pending", roles=[]))
    assert pending.allowed_categories(["cv"]) == [] and not pending.can("chat")


def test_rate_limiter_window():
    now = [1000.0]
    limiter = RateLimiter(clock=lambda: now[0])
    for _ in range(3):
        limiter.hit("k", "3/minute")
    with pytest.raises(RateLimited) as exc:
        limiter.hit("k", "3/minute")
    assert exc.value.status_code == 429 and int(exc.value.headers["Retry-After"]) == 60
    now[0] += 61
    limiter.hit("k", "3/minute")
    assert parse_limit("10 / hour") == (10, 3600)
    with pytest.raises(ValueError):
        parse_limit("ten per hour")


def test_client_ip_ignores_spoofed_forwarded_entries():
    def request(forwarded=None):
        headers = {"x-forwarded-for": forwarded} if forwarded else {}
        return SimpleNamespace(headers=headers, client=SimpleNamespace(host="10.0.0.1"))

    spoofed = request("6.6.6.6, 203.0.113.7")  # the client sent 6.6.6.6; the proxy appended the real address
    assert client_ip(spoofed, trust_proxy_headers=False) == "10.0.0.1", "headers ignored unless trusted"
    assert client_ip(spoofed, trust_proxy_headers=True) == "203.0.113.7"
    assert client_ip(request("203.0.113.7, 35.191.0.1"), True, proxy_hops=2) == "203.0.113.7", "load balancer + Cloud Run"
    assert client_ip(request("203.0.113.7"), True, proxy_hops=2) == "203.0.113.7", "fewer entries than hops"
    assert client_ip(request(), True) == "10.0.0.1"
