"""User, role and audit administration.

Guards against privilege escalation: nobody can grant, revoke or build a role with more access than
they hold themselves, or manage a user who has more access than they do. Admins can't change their
own status or roles (another admin must), and the last active admin can't be removed.
"""

from datetime import datetime

from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import Settings
from src.api.errors import AppError, Conflict, Forbidden, NotFound
from src.api.schemas.admin import AuditOut, RoleIn, RoleOut, RolePatch, UserCreate, UserDetail, UserOut, UserPatch
from src.api.services.audit import audit
from src.api.services.auth import _aware, _password_error, load_user
from src.auth.access import AccessContext, UserStatus, access_from_user
from src.auth.passwords import hash_password, password_problems
from src.auth.permissions import SPECIALIST_PERMISSIONS
from src.auth.tokens import utcnow
from src.db.models import (ApiKey, AuditLog, CategoryRow, RefreshToken, Role, RoleCategory, RolePermission,
                           SignupRequest, User, UserRole)

EXCEEDS = "exceeds_own_access"


# ---------- access comparisons ----------

def _role_access(role: Role) -> tuple[set[str], bool, set[str]]:
    return ({p.permission for p in role.permissions}, role.all_categories, {c.category_slug for c in role.categories})


def check_role_grantable(actor: AccessContext, role: Role) -> None:
    if not actor.covers(*_role_access(role)):
        raise Forbidden(f"Role '{role.name}' has access you don't have, so you can't grant or revoke it", code=EXCEEDS)


def check_user_manageable(actor: AccessContext, user: User) -> None:
    target = access_from_user(user)
    if not actor.covers(set(target.permissions), target.all_categories, set(target.categories)):
        raise Forbidden("This user has access you don't have, so you can't change their account", code=EXCEEDS)


async def _active_admin_ids(db: AsyncSession) -> set[int]:
    query = (select(User.id).join(UserRole, UserRole.user_id == User.id).join(Role, Role.id == UserRole.role_id)
             .where(Role.all_categories.is_(True), User.status == UserStatus.ACTIVE))
    return set(await db.scalars(query))


async def _roles_by_name(db: AsyncSession, names: list[str]) -> list[Role]:
    names = sorted(set(names))
    roles = list(await db.scalars(select(Role).where(Role.name.in_(names)))) if names else []
    missing = sorted(set(names) - {r.name for r in roles})
    if missing:
        raise AppError(f"Unknown roles: {', '.join(missing)}", code="invalid_role", status_code=422)
    return roles


# ---------- users ----------

def user_out(user: User) -> UserOut:
    locked = _aware(user.locked_until)
    return UserOut(id=user.id, username=user.username, email=user.email, full_name=user.full_name,
                   status=user.status, roles=[r.name for r in user.roles], created_at=user.created_at,
                   last_login_at=user.last_login_at, locked_until=locked if locked and locked > utcnow() else None)


async def user_detail(db: AsyncSession, user: User) -> UserDetail:
    access = access_from_user(user)
    keys = await db.scalar(select(func.count()).select_from(ApiKey)
                           .where(ApiKey.user_id == user.id, ApiKey.revoked_at.is_(None)))
    return UserDetail(**user_out(user).model_dump(), permissions=sorted(access.permissions),
                      categories=sorted(access.categories), all_categories=access.all_categories,
                      active_api_keys=keys or 0)


async def list_users(db: AsyncSession, *, status: str | None, role: str | None, q: str | None,
                     limit: int, offset: int) -> tuple[list[User], int]:
    query = select(User)
    if status:
        query = query.where(User.status == status)
    if role:
        query = query.where(User.id.in_(select(UserRole.user_id).join(Role, Role.id == UserRole.role_id)
                                        .where(Role.name == role)))
    if q:
        like = f"%{q.strip().lower()}%"
        query = query.where(or_(User.username.like(like), User.email.like(like), func.lower(User.full_name).like(like)))
    total = await db.scalar(select(func.count()).select_from(query.subquery()))
    rows = await db.scalars(query.order_by(User.created_at.desc(), User.id.desc()).limit(limit).offset(offset))
    return list(rows), total or 0


async def get_user(db: AsyncSession, user_id: int) -> User:
    user = await load_user(db, user_id)
    if user is None:
        raise NotFound("User not found")
    return user


async def create_user(db: AsyncSession, data: UserCreate, actor: AccessContext, settings: Settings, ip: str) -> User:
    problems = password_problems(data.password, min_length=settings.password_min_length,
                                 username=data.username, email=data.email)
    if problems:
        raise _password_error(problems)
    roles = await _roles_by_name(db, data.roles)
    for role in roles:
        check_role_grantable(actor, role)
    taken = await db.scalar(select(User.id).where(or_(User.username == data.username, User.email == data.email)))
    if taken:
        raise Conflict("That username or email is already registered")

    user = User(username=data.username, email=data.email, full_name=data.full_name,
                password_hash=hash_password(data.password), status=UserStatus.ACTIVE, password_changed_at=utcnow())
    db.add(user)
    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        raise Conflict("That username or email is already registered") from None
    for role in roles:
        db.add(UserRole(user_id=user.id, role_id=role.id, granted_by=actor.user_id))
    audit(db, "user.created", actor_id=actor.user_id, target=user.username, ip=ip,
          details={"roles": [r.name for r in roles]})
    await db.commit()
    return await get_user(db, user.id)


async def update_user(db: AsyncSession, user_id: int, data: UserPatch, actor: AccessContext, ip: str) -> User:
    user = await get_user(db, user_id)
    changes: dict = {}
    if (data.status is not None or data.roles is not None) and user.id == actor.user_id:
        raise Forbidden("You can't change your own status or roles; ask another administrator", code="self_change")
    if data.status is not None or data.roles is not None or data.unlock:
        check_user_manageable(actor, user)
    was_admin = user.id in await _active_admin_ids(db)

    if data.full_name is not None:
        user.full_name = " ".join(data.full_name.split())
        changes["full_name"] = user.full_name

    if data.roles is not None:
        new_roles = await _roles_by_name(db, data.roles)
        current = {r.id: r for r in user.roles}
        wanted = {r.id: r for r in new_roles}
        for role in [*(current[i] for i in current.keys() - wanted.keys()), *(wanted[i] for i in wanted.keys() - current.keys())]:
            check_role_grantable(actor, role)
        removed, added = current.keys() - wanted.keys(), wanted.keys() - current.keys()
        if removed:
            await db.execute(UserRole.__table__.delete().where(UserRole.user_id == user.id,
                                                               UserRole.role_id.in_(removed)))
        for role_id in added:
            db.add(UserRole(user_id=user.id, role_id=role_id, granted_by=actor.user_id))
        changes["roles"] = sorted(r.name for r in new_roles)

    if data.status is not None and data.status != user.status:
        changes["status"] = {"from": user.status, "to": data.status}
        if data.status == UserStatus.ACTIVE and user.status == UserStatus.PENDING:
            await db.execute(update(SignupRequest)
                             .where(SignupRequest.user_id == user.id, SignupRequest.status == "pending")
                             .values(status="approved", reviewed_by=actor.user_id, reviewed_at=utcnow(),
                                     review_note="activated by an administrator"))
        if data.status == UserStatus.DISABLED:
            await db.execute(update(RefreshToken).where(RefreshToken.user_id == user.id,
                                                        RefreshToken.revoked_at.is_(None)).values(revoked_at=utcnow()))
        user.status = data.status

    if data.unlock:
        user.locked_until, user.failed_logins = None, 0
        changes["unlocked"] = True

    await db.flush()
    if was_admin and not await _active_admin_ids(db):
        await db.rollback()
        raise Conflict("This would leave no active administrator", code="last_admin")
    if changes:
        audit(db, "user.updated", actor_id=actor.user_id, target=user.username, ip=ip, details=changes)
    await db.commit()
    return await get_user(db, user.id)


# ---------- roles ----------

async def _user_counts(db: AsyncSession) -> dict[int, int]:
    rows = await db.execute(select(UserRole.role_id, func.count()).group_by(UserRole.role_id))
    return dict(rows.all())


def role_out(role: Role, users: int) -> RoleOut:
    permissions, all_categories, categories = _role_access(role)
    return RoleOut(id=role.id, name=role.name, description=role.description, is_system=role.is_system,
                   requestable=role.requestable, all_categories=all_categories, permissions=sorted(permissions),
                   categories=sorted(categories), users=users, created_at=role.created_at)


async def list_roles(db: AsyncSession) -> list[RoleOut]:
    counts = await _user_counts(db)
    return [role_out(r, counts.get(r.id, 0)) for r in await db.scalars(select(Role).order_by(Role.name))]


async def _role(db: AsyncSession, role_id: int) -> Role:
    role = await db.scalar(select(Role).where(Role.id == role_id).execution_options(populate_existing=True))
    if role is None:
        raise NotFound("Role not found")
    return role


async def role_detail(db: AsyncSession, role_id: int) -> RoleOut:
    role = await _role(db, role_id)
    return role_out(role, (await _user_counts(db)).get(role.id, 0))


async def _check_role_contents(db: AsyncSession, actor: AccessContext, permissions: set[str],
                               categories: set[str], requestable: bool) -> None:
    known = set(await db.scalars(select(CategoryRow.slug)))
    unknown = sorted(categories - known)
    if unknown:
        raise AppError(f"Unknown categories: {', '.join(unknown)}", code="invalid_category", status_code=422)
    if requestable and not permissions <= SPECIALIST_PERMISSIONS:
        extra = ", ".join(sorted(permissions - SPECIALIST_PERMISSIONS))
        raise AppError(f"A role offered on the sign-up form can't include: {extra}", code="invalid_role",
                       status_code=422)
    if not actor.covers(permissions, False, categories):
        raise Forbidden("You can't build a role with access you don't have", code=EXCEEDS)


def _set_grants(role: Role, permissions: set[str], categories: set[str]) -> None:
    """Make the role's rows match, keeping unchanged rows (no delete + re-insert of the same key)."""
    role.permissions = [p for p in role.permissions if p.permission in permissions] + [
        RolePermission(permission=p) for p in sorted(permissions - {p.permission for p in role.permissions})]
    role.categories = [c for c in role.categories if c.category_slug in categories] + [
        RoleCategory(category_slug=c) for c in sorted(categories - {c.category_slug for c in role.categories})]


async def create_role(db: AsyncSession, data: RoleIn, actor: AccessContext, ip: str) -> RoleOut:
    permissions, categories = {str(p) for p in data.permissions}, set(data.categories)
    await _check_role_contents(db, actor, permissions, categories, data.requestable)
    if await db.scalar(select(Role.id).where(Role.name == data.name)):
        raise Conflict(f"Role '{data.name}' already exists")
    role = Role(name=data.name, description=data.description.strip(), requestable=data.requestable,
                permissions=[RolePermission(permission=p) for p in sorted(permissions)],
                categories=[RoleCategory(category_slug=c) for c in sorted(categories)])
    db.add(role)
    audit(db, "role.created", actor_id=actor.user_id, target=data.name, ip=ip,
          details={"permissions": sorted(permissions), "categories": sorted(categories),
                   "requestable": data.requestable})
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise Conflict(f"Role '{data.name}' already exists") from None
    return await role_detail(db, role.id)


async def update_role(db: AsyncSession, role_id: int, data: RolePatch, actor: AccessContext, ip: str) -> RoleOut:
    role = await _role(db, role_id)
    changes = data.model_dump(exclude_unset=True, exclude_none=True)
    if role.is_system and set(changes) - {"description"}:
        raise Forbidden(f"'{role.name}' is a system role; only its description can change", code="system_role")
    check_role_grantable(actor, role)  # can't edit a role more powerful than yourself

    permissions, _, categories = _role_access(role)
    permissions = {str(p) for p in data.permissions} if data.permissions is not None else permissions
    categories = set(data.categories) if data.categories is not None else categories
    requestable = data.requestable if data.requestable is not None else role.requestable
    if not role.is_system:
        await _check_role_contents(db, actor, permissions, categories, requestable)
        _set_grants(role, permissions, categories)
        role.requestable = requestable
    if data.description is not None:
        role.description = data.description.strip()
    audit(db, "role.updated", actor_id=actor.user_id, target=role.name, ip=ip,
          details={k: (sorted(str(x) for x in v) if isinstance(v, list) else v) for k, v in changes.items()})
    await db.commit()
    return await role_detail(db, role.id)


async def delete_role(db: AsyncSession, role_id: int, actor: AccessContext, ip: str) -> None:
    role = await _role(db, role_id)
    if role.is_system:
        raise Forbidden(f"'{role.name}' is a system role and can't be deleted", code="system_role")
    check_role_grantable(actor, role)
    holders = (await _user_counts(db)).get(role.id, 0)
    if holders:
        raise Conflict(f"{holders} user(s) still hold '{role.name}'; remove it from them first", code="role_in_use")
    await db.delete(role)
    audit(db, "role.deleted", actor_id=actor.user_id, target=role.name, ip=ip)
    await db.commit()


# ---------- audit ----------

async def list_audit(db: AsyncSession, *, user_id: int | None, action: str | None, since: datetime | None,
                     until: datetime | None, limit: int, offset: int) -> tuple[list[AuditOut], int]:
    query = select(AuditLog, User.username).outerjoin(User, User.id == AuditLog.user_id)
    if user_id is not None:
        query = query.where(AuditLog.user_id == user_id)
    if action:
        # "signup" matches signup.approved and signup.rejected; "user.signup" matches only itself
        query = query.where(or_(AuditLog.action == action, AuditLog.action.startswith(f"{action}.", autoescape=True)))
    if since:
        query = query.where(AuditLog.created_at >= since)
    if until:
        query = query.where(AuditLog.created_at < until)
    total = await db.scalar(select(func.count()).select_from(query.subquery()))
    rows = await db.execute(query.order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).limit(limit).offset(offset))
    items = [AuditOut(id=log.id, created_at=log.created_at, user_id=log.user_id, username=username, action=log.action,
                      target=log.target, details=log.details or {}, ip=log.ip) for log, username in rows.all()]
    return items, total or 0
