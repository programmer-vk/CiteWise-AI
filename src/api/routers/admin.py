from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Query, status

from src.api.deps import DB, AppSettings, ClientIP, require
from src.api.errors import ERROR_RESPONSES
from src.api.schemas.admin import AuditOut, Page, RoleIn, RoleOut, RolePatch, UserCreate, UserDetail, UserOut, UserPatch
from src.api.schemas.auth import ApproveIn, RejectIn, SignupRequestOut
from src.api.services import admin as admin_service
from src.api.services import auth as service
from src.auth.access import AccessContext
from src.auth.permissions import Permission
from src.db.models import SignupRequest

router = APIRouter(prefix="/admin", tags=["admin"], responses=ERROR_RESPONSES)

UserManager = Annotated[AccessContext, require(Permission.MANAGE_USERS)]
RoleManager = Annotated[AccessContext, require(Permission.MANAGE_ROLES)]
AuditReader = Annotated[AccessContext, require(Permission.VIEW_AUDIT)]
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]


def _out(req: SignupRequest) -> SignupRequestOut:
    return SignupRequestOut(id=req.id, user_id=req.user_id, username=req.user.username, email=req.user.email,
                            full_name=req.user.full_name, requested_role=req.requested_role.name if req.requested_role else None,
                            reason=req.reason, status=req.status, created_at=req.created_at,
                            reviewed_at=req.reviewed_at, review_note=req.review_note)


# ---------- sign-up requests ----------

@router.get("/signup-requests", response_model=list[SignupRequestOut], summary="Sign-up requests (default: pending)")
async def signup_requests(admin: UserManager, db: DB,
                          status: Annotated[Literal["pending", "approved", "rejected", "all"], Query()] = "pending"
                          ) -> list[SignupRequestOut]:
    return [_out(r) for r in await service.list_signup_requests(db, None if status == "all" else status)]


@router.post("/signup-requests/{request_id}/approve", response_model=SignupRequestOut,
             summary="Approve a request: activate the account and grant roles")
async def approve(request_id: int, data: ApproveIn, admin: UserManager, db: DB, ip: ClientIP) -> SignupRequestOut:
    req = await service.approve_signup(db, request_id, admin, data.roles, data.note, ip)
    await db.refresh(req, ["user", "requested_role"])
    return _out(req)


@router.post("/signup-requests/{request_id}/reject", response_model=SignupRequestOut, summary="Reject a request")
async def reject(request_id: int, data: RejectIn, admin: UserManager, db: DB, ip: ClientIP) -> SignupRequestOut:
    req = await service.reject_signup(db, request_id, admin.user_id, data.note, ip)
    await db.refresh(req, ["user", "requested_role"])
    return _out(req)


# ---------- users ----------

@router.get("/users", response_model=Page[UserOut], summary="Users (filter by status, role or text)")
async def list_users(admin: UserManager, db: DB, limit: Limit = 50, offset: Offset = 0,
                     status: Annotated[Literal["pending", "active", "rejected", "disabled"] | None, Query()] = None,
                     role: Annotated[str | None, Query(description="Role name")] = None,
                     q: Annotated[str | None, Query(max_length=100, description="Part of username, email or name")] = None,
                     ) -> Page[UserOut]:
    users, total = await admin_service.list_users(db, status=status, role=role, q=q, limit=limit, offset=offset)
    return Page(items=[admin_service.user_out(u) for u in users], total=total, limit=limit, offset=offset)


@router.post("/users", response_model=UserDetail, status_code=status.HTTP_201_CREATED,
             summary="Create an active user with roles (no sign-up review)")
async def create_user(data: UserCreate, admin: UserManager, db: DB, ip: ClientIP, settings: AppSettings) -> UserDetail:
    user = await admin_service.create_user(db, data, admin, settings, ip)
    return await admin_service.user_detail(db, user)


@router.get("/users/{user_id}", response_model=UserDetail, summary="A user with their effective access")
async def get_user(user_id: int, admin: UserManager, db: DB) -> UserDetail:
    return await admin_service.user_detail(db, await admin_service.get_user(db, user_id))


@router.patch("/users/{user_id}", response_model=UserDetail,
              summary="Change a user's name, status (activate / disable) or roles, or unlock them")
async def update_user(user_id: int, data: UserPatch, admin: UserManager, db: DB, ip: ClientIP) -> UserDetail:
    return await admin_service.user_detail(db, await admin_service.update_user(db, user_id, data, admin, ip))


# ---------- roles ----------

@router.get("/roles", response_model=list[RoleOut], summary="Roles with their permissions, categories and holders")
async def list_roles(admin: RoleManager, db: DB) -> list[RoleOut]:
    return await admin_service.list_roles(db)


@router.post("/roles", response_model=RoleOut, status_code=status.HTTP_201_CREATED,
             summary="Create a role, e.g. a specialist for a new category")
async def create_role(data: RoleIn, admin: RoleManager, db: DB, ip: ClientIP) -> RoleOut:
    return await admin_service.create_role(db, data, admin, ip)


@router.get("/roles/{role_id}", response_model=RoleOut, summary="A role")
async def get_role(role_id: int, admin: RoleManager, db: DB) -> RoleOut:
    return await admin_service.role_detail(db, role_id)


@router.patch("/roles/{role_id}", response_model=RoleOut,
              summary="Edit a role (system roles: description only). Applies to its holders immediately.")
async def update_role(role_id: int, data: RolePatch, admin: RoleManager, db: DB, ip: ClientIP) -> RoleOut:
    return await admin_service.update_role(db, role_id, data, admin, ip)


@router.delete("/roles/{role_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Delete a role nobody holds (not system roles)")
async def delete_role(role_id: int, admin: RoleManager, db: DB, ip: ClientIP) -> None:
    await admin_service.delete_role(db, role_id, admin, ip)


# ---------- audit ----------

@router.get("/audit", response_model=Page[AuditOut], summary="Audit log, newest first")
async def audit_log(reader: AuditReader, db: DB, limit: Limit = 50, offset: Offset = 0,
                    user_id: Annotated[int | None, Query(description="Who acted")] = None,
                    action: Annotated[str | None, Query(max_length=64, description="e.g. 'signup' or 'role.created'")] = None,
                    since: Annotated[datetime | None, Query()] = None,
                    until: Annotated[datetime | None, Query()] = None) -> Page[AuditOut]:
    items, total = await admin_service.list_audit(db, user_id=user_id, action=action, since=since, until=until,
                                                  limit=limit, offset=offset)
    return Page(items=items, total=total, limit=limit, offset=offset)
