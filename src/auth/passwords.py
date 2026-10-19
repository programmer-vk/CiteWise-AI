"""Password hashing (Argon2id via pwdlib) and the password rules for new passwords."""

from functools import lru_cache

from pwdlib import PasswordHash

MAX_PASSWORD_LENGTH = 128  # bounds hashing cost for absurd inputs


@lru_cache
def _hasher() -> PasswordHash:
    return PasswordHash.recommended()


def hash_password(password: str) -> str:
    return _hasher().hash(password)


def verify_password(password: str, password_hash: str) -> tuple[bool, str | None]:
    """(matches, new hash if the stored one should be upgraded to current parameters)."""
    return _hasher().verify_and_update(password, password_hash)


@lru_cache
def _dummy_hash() -> str:
    return hash_password("dummy-password-for-timing")


def burn_verify_time(password: str) -> None:
    """Spend the same time as a real check, so unknown usernames can't be detected by timing."""
    _hasher().verify(password, _dummy_hash())


def password_problems(password: str, *, min_length: int, username: str = "", email: str = "") -> list[str]:
    problems = []
    if len(password) < min_length:
        problems.append(f"must be at least {min_length} characters")
    if len(password) > MAX_PASSWORD_LENGTH:
        problems.append(f"must be at most {MAX_PASSWORD_LENGTH} characters")
    if password.strip() != password or not password.strip():
        problems.append("must not start or end with spaces")
    lowered = password.casefold()
    for value in (username, email.split("@")[0] if email else ""):
        if value and len(value) >= 3 and value.casefold() in lowered:
            problems.append("must not contain your username or email name")
            break
    if len(set(password)) < 4:
        problems.append("must use more than a few different characters")
    return problems
