"""Access tokens (JWT), refresh tokens and API keys.

Refresh tokens and API keys are random secrets; only their SHA-256 hash is stored. That is
appropriate here because they carry 256 bits of entropy (unlike passwords, which use Argon2).
"""

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt

from config.settings import Settings

ALGORITHM = "HS256"
API_KEY_PREFIX = "rag"


@dataclass(frozen=True)
class AccessClaims:
    user_id: int
    issued_at: datetime
    token_id: str
    password_version: int  # password_changed_at in ms when the token was issued


def password_version(password_changed_at: datetime) -> int:
    return int(password_changed_at.timestamp() * 1000)


class InvalidToken(Exception):
    pass


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def create_access_token(user_id: int, settings: Settings, pwd_version: int,
                        now: datetime | None = None) -> tuple[str, int]:
    """Returns (token, lifetime in seconds). Changing the password changes pwd_version, which voids the token."""
    now = now or utcnow()
    lifetime = settings.jwt_access_minutes * 60
    claims = {
        "sub": str(user_id),
        "pwv": pwd_version,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=lifetime)).timestamp()),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "jti": uuid.uuid4().hex,
        "typ": "access",
    }
    return jwt.encode(claims, settings.jwt_secret, algorithm=ALGORITHM), lifetime


def decode_access_token(token: str, settings: Settings) -> AccessClaims:
    try:
        claims = jwt.decode(token, settings.jwt_secret, algorithms=[ALGORITHM], audience=settings.jwt_audience,
                            issuer=settings.jwt_issuer, options={"require": ["sub", "iat", "exp", "jti", "pwv"]})
    except jwt.ExpiredSignatureError as exc:
        raise InvalidToken("Token expired") from exc
    except jwt.PyJWTError as exc:
        raise InvalidToken("Invalid token") from exc
    if claims.get("typ") != "access" or not str(claims["sub"]).isdigit() or not isinstance(claims["pwv"], int):
        raise InvalidToken("Invalid token")
    return AccessClaims(int(claims["sub"]), datetime.fromtimestamp(claims["iat"], timezone.utc), claims["jti"],
                        claims["pwv"])


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def new_refresh_token() -> tuple[str, str]:
    """(token for the client, hash for the database)."""
    token = secrets.token_urlsafe(32)
    return token, sha256_hex(token)


def new_family_id() -> str:
    return uuid.uuid4().hex


def new_api_key() -> tuple[str, str, str]:
    """(full key shown once, public prefix, hash for the database). Format: rag_<prefix>_<secret>."""
    prefix = secrets.token_hex(6)
    key = f"{API_KEY_PREFIX}_{prefix}_{secrets.token_urlsafe(32)}"
    return key, prefix, sha256_hex(key)


def parse_api_key(key: str) -> str | None:
    """The prefix of a well-formed key, else None."""
    parts = key.split("_", 2)
    if len(parts) != 3 or parts[0] != API_KEY_PREFIX or len(parts[1]) != 12 or len(parts[2]) < 32:
        return None
    return parts[1]


def api_key_matches(key: str, stored_hash: str) -> bool:
    return hmac.compare_digest(sha256_hex(key), stored_hash)
