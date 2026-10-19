"""Sign-up, sign-in, tokens, passwords, API keys and sign-up approval."""

import math
from datetime import datetime, timedelta, timezone

from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import Settings
from src.api.errors import AppError, Conflict, Forbidden, NotFound, Unauthorized
from src.api.schemas.auth import ApiKeyIn, SignupIn, TokenPair
from src.api.services.audit import audit
from src.auth.access import AccessContext, UserStatus
from src.auth.passwords import burn_verify_time, hash_password, password_problems, verify_password
from src.auth.tokens import (create_access_token, new_api_key, new_family_id, new_refresh_token, password_version,
                             sha256_hex, utcnow)
from src.db.models import ApiKey, CategoryRow, RefreshToken, Role, SignupRequest, User, UserRole

BAD_CREDENTIALS = "Incorrect username or password"
MAX_ACTIVE_API_KEYS = 10


def _aware(value: datetime | None) -> datetime | None:
    return value.replace(tzinfo=timezone.utc) if value and value.tzinfo is None else value


def _password_error(problems: list[str]) -> AppError:
    return AppError("Password " + "; ".join(problems), code="weak_password", status_code=422,
                    details=[{"field": "body.password", "message": p, "type": "weak_password"} for p in problems])


async def load_user(db: AsyncSession, user_id: int) -> User | None:
    return await db.scalar(select(User).where(User.id == user_id).execution_options(populate_existing=True))


async def all_category_slugs(db: AsyncSession) -> list[str]:
    return list(await db.scalars(select(CategoryRow.slug).order_by(CategoryRow.created_at, CategoryRow.slug)))


# ---------- sign-up ----------

async def requestable_roles(db: AsyncSession) -> list[Role]:
    return list(await db.scalars(select(Role).where(Role.requestable.is_(True)).order_by(Role.name)))


async def signup(db: AsyncSession, data: SignupIn, settings: Settings, ip: str) -> User:
    if not settings.signup_enabled:
        raise Forbidden("Sign-up is currently disabled", code="signup_disabled")
    problems = password_problems(data.password, min_length=settings.password_min_length,
                                 username=data.username, email=data.email)
    if problems:
        raise _password_error(problems)
    role = await db.scalar(select(Role).where(Role.name == data.requested_role, Role.requestable.is_(True)))
    if role is None:
        raise AppError("Choose one of the roles from GET /auth/signup/roles", code="invalid_role", status_code=422)
    taken = await db.scalar(select(User.id).where(or_(User.username == data.username, User.email == data.email)))
    if taken:
        raise Conflict("That username or email is already registered")

    auto = settings.signup_auto_approve
    now = utcnow()
    user = User(username=data.username, email=data.email, full_name=data.full_name,
                password_hash=hash_password(data.password),
                status=UserStatus.ACTIVE if auto else UserStatus.PENDING, password_changed_at=now)
    db.add(user)
    try:
        await db.flush()
    except IntegrityError:  # registered concurrently
        await db.rollback()
        raise Conflict("That username or email is already registered") from None
    db.add(SignupRequest(user_id=user.id, requested_role_id=role.id, reason=data.reason,
                         status="approved" if auto else "pending", reviewed_at=now if auto else None,
                         review_note="auto-approved" if auto else ""))
    if auto:
        db.add(UserRole(user_id=user.id, role_id=role.id))
    audit(db, "user.signup", actor_id=user.id, target=user.username, ip=ip,
          details={"requested_role": role.name, "auto_approved": auto})
    await db.commit()
    return user


# ---------- sign-in and tokens ----------

async def authenticate(db: AsyncSession, login: str, password: str, settings: Settings, ip: str) -> User:
    login = login.strip().lower()
    user = await db.scalar(select(User).where(or_(User.username == login, User.email == login)))
    if user is None:
        burn_verify_time(password)
        raise Unauthorized(BAD_CREDENTIALS)

    now = utcnow()
    locked_until = _aware(user.locked_until)
    if locked_until and locked_until > now:
        minutes = math.ceil((locked_until - now).total_seconds() / 60)
        raise Unauthorized(f"Too many failed sign-in attempts. Try again in {minutes} minute(s).", code="account_locked")

    matches, upgraded_hash = verify_password(password, user.password_hash)
    if not matches:
        user.failed_logins += 1
        if user.failed_logins >= settings.login_max_failures:
            user.failed_logins = 0
            user.locked_until = now + timedelta(minutes=settings.login_lockout_minutes)
            audit(db, "user.locked", actor_id=user.id, target=user.username, ip=ip)
        await db.commit()
        raise Unauthorized(BAD_CREDENTIALS)

    if user.status == UserStatus.DISABLED:
        raise Forbidden("This account is disabled", code="account_disabled")
    if user.status == UserStatus.REJECTED:
        raise Forbidden("Your access request was rejected", code="request_rejected")

    user.failed_logins = 0
    user.locked_until = None
    user.last_login_at = now
    if upgraded_hash:
        user.password_hash = upgraded_hash
    await db.commit()
    return user


async def issue_tokens(db: AsyncSession, user: User, settings: Settings, *, family_id: str | None = None,
                       user_agent: str = "", ip: str = "") -> TokenPair:
    access, lifetime = create_access_token(user.id, settings, password_version(_aware(user.password_changed_at)))
    raw, digest = new_refresh_token()
    refresh_lifetime = settings.jwt_refresh_days * 86400
    db.add(RefreshToken(user_id=user.id, token_hash=digest, family_id=family_id or new_family_id(),
                        expires_at=utcnow() + timedelta(seconds=refresh_lifetime),
                        user_agent=user_agent[:255], ip=ip[:64]))
    await db.commit()
    return TokenPair(access_token=access, expires_in=lifetime, refresh_token=raw, refresh_expires_in=refresh_lifetime)


async def _revoke(db: AsyncSession, *conditions) -> None:
    await db.execute(update(RefreshToken).where(*conditions, RefreshToken.revoked_at.is_(None))
                     .values(revoked_at=utcnow()))


async def rotate_refresh(db: AsyncSession, raw: str, settings: Settings, *, user_agent: str, ip: str) -> TokenPair:
    row = await db.scalar(select(RefreshToken).where(RefreshToken.token_hash == sha256_hex(raw)).with_for_update())
    if row is None:
        raise Unauthorized("Invalid refresh token")
    if row.revoked_at is not None:
        # A used token came back: someone may have copied it. End every session of this sign-in.
        await _revoke(db, RefreshToken.family_id == row.family_id)
        audit(db, "auth.refresh_reuse", actor_id=row.user_id, ip=ip, details={"family_id": row.family_id})
        await db.commit()
        raise Unauthorized("This refresh token was already used. Please sign in again.", code="token_reused")
    if _aware(row.expires_at) <= utcnow():
        raise Unauthorized("Refresh token expired. Please sign in again.")

    user = await load_user(db, row.user_id)
    if user is None or user.status in (UserStatus.DISABLED, UserStatus.REJECTED):
        await _revoke(db, RefreshToken.family_id == row.family_id)
        await db.commit()
        raise Unauthorized("Invalid refresh token")
    row.revoked_at = utcnow()
    return await issue_tokens(db, user, settings, family_id=row.family_id, user_agent=user_agent, ip=ip)


async def logout(db: AsyncSession, raw: str) -> None:
    row = await db.scalar(select(RefreshToken).where(RefreshToken.token_hash == sha256_hex(raw)))
    if row is not None:
        await _revoke(db, RefreshToken.family_id == row.family_id)
        await db.commit()


async def change_password(db: AsyncSession, user: User, current: str, new: str, settings: Settings, ip: str) -> None:
    matches, _ = verify_password(current, user.password_hash)
    if not matches:
        raise AppError("Current password is incorrect", code="wrong_password", status_code=400)
    problems = password_problems(new, min_length=settings.password_min_length, username=user.username, email=user.email)
    if new == current:
        problems.append("must differ from the current password")
    if problems:
        raise _password_error(problems)
    user.password_hash = hash_password(new)
    user.password_changed_at = utcnow()  # access tokens issued before this stop working
    await _revoke(db, RefreshToken.user_id == user.id)
    audit(db, "user.password_changed", actor_id=user.id, target=user.username, ip=ip)
    await db.commit()


# ---------- API keys ----------

async def create_api_key(db: AsyncSession, access: AccessContext, data: ApiKeyIn, ip: str) -> tuple[ApiKey, str]:
    if data.categories is not None:
        if not data.categories:
            raise AppError("Give at least one category, or omit `categories` for all of yours", status_code=422)
        outside = [c for c in data.categories if not access.can_access_category(c)]
        if outside:
            raise Forbidden(f"You can't access these categories: {', '.join(outside)}")
    active = await db.scalars(select(ApiKey.id).where(ApiKey.user_id == access.user_id, ApiKey.revoked_at.is_(None)))
    if len(list(active)) >= MAX_ACTIVE_API_KEYS:
        raise Conflict(f"You already have {MAX_ACTIVE_API_KEYS} active API keys; revoke one first")

    key, prefix, digest = new_api_key()
    expires = utcnow() + timedelta(days=data.expires_in_days) if data.expires_in_days else None
    row = ApiKey(user_id=access.user_id, name=data.name.strip(), prefix=prefix, key_hash=digest,
                 categories=sorted(set(data.categories)) if data.categories else None, expires_at=expires)
    db.add(row)
    audit(db, "api_key.created", actor_id=access.user_id, target=prefix, ip=ip, details={"name": row.name})
    await db.commit()
    await db.refresh(row)
    return row, key


async def list_api_keys(db: AsyncSession, user_id: int) -> list[ApiKey]:
    return list(await db.scalars(select(ApiKey).where(ApiKey.user_id == user_id).order_by(ApiKey.created_at.desc())))


async def revoke_api_key(db: AsyncSession, user_id: int, key_id: int, ip: str) -> None:
    row = await db.scalar(select(ApiKey).where(ApiKey.id == key_id, ApiKey.user_id == user_id))
    if row is None:
        raise NotFound("API key not found")
    if row.revoked_at is None:
        row.revoked_at = utcnow()
        audit(db, "api_key.revoked", actor_id=user_id, target=row.prefix, ip=ip)
        await db.commit()


# ---------- sign-up review (admins) ----------

async def list_signup_requests(db: AsyncSession, status: str | None) -> list[SignupRequest]:
    query = select(SignupRequest).order_by(SignupRequest.created_at)
    if status:
        query = query.where(SignupRequest.status == status)
    return list(await db.scalars(query))


async def _pending_request(db: AsyncSession, request_id: int) -> SignupRequest:
    req = await db.scalar(select(SignupRequest).where(SignupRequest.id == request_id).with_for_update())
    if req is None:
        raise NotFound("Sign-up request not found")
    if req.status != "pending":
        raise Conflict(f"This request was already {req.status}")
    return req


async def approve_signup(db: AsyncSession, request_id: int, actor: AccessContext, role_names: list[str] | None,
                         note: str, ip: str) -> SignupRequest:
    from src.api.services.admin import check_role_grantable  # admin builds on this module

    admin_id = actor.user_id
    req = await _pending_request(db, request_id)
    if role_names is None:
        if req.requested_role is None:
            raise AppError("The requested role no longer exists; choose roles to grant", status_code=422)
        role_names = [req.requested_role.name]
    roles = list(await db.scalars(select(Role).where(Role.name.in_(role_names))))
    missing = sorted(set(role_names) - {r.name for r in roles})
    if missing or not roles:
        raise AppError(f"Unknown roles: {', '.join(missing) or '(none given)'}", code="invalid_role", status_code=422)
    for role in roles:
        check_role_grantable(actor, role)

    have = set(await db.scalars(select(UserRole.role_id).where(UserRole.user_id == req.user_id)))
    for role in roles:
        if role.id not in have:
            db.add(UserRole(user_id=req.user_id, role_id=role.id, granted_by=admin_id))
    user = await load_user(db, req.user_id)
    user.status = UserStatus.ACTIVE
    req.status, req.reviewed_by, req.reviewed_at, req.review_note = "approved", admin_id, utcnow(), note
    audit(db, "signup.approved", actor_id=admin_id, target=user.username, ip=ip,
          details={"roles": sorted(r.name for r in roles), "request_id": req.id})
    await db.commit()
    return req


async def reject_signup(db: AsyncSession, request_id: int, admin_id: int, note: str, ip: str) -> SignupRequest:
    req = await _pending_request(db, request_id)
    user = await load_user(db, req.user_id)
    user.status = UserStatus.REJECTED
    req.status, req.reviewed_by, req.reviewed_at, req.review_note = "rejected", admin_id, utcnow(), note
    await _revoke(db, RefreshToken.user_id == req.user_id)
    audit(db, "signup.rejected", actor_id=admin_id, target=user.username, ip=ip, details={"request_id": req.id})
    await db.commit()
    return req
