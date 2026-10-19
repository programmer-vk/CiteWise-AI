from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select

from src.api.deps import DB, AppSettings, ClientIP, CurrentAccess, CurrentUser, Limiter
from src.api.errors import ERROR_RESPONSES
from src.api.schemas.auth import (ChangePasswordIn, Me, RefreshIn, RequestableRole, SignupIn, SignupOut, TokenPair)
from src.api.services import auth as service
from src.db.models import Role, SignupRequest

router = APIRouter(prefix="/auth", tags=["auth"], responses=ERROR_RESPONSES)


def _user_agent(request: Request) -> str:
    return request.headers.get("user-agent", "")[:255]


@router.get("/signup/roles", response_model=list[RequestableRole], summary="Roles you can request when signing up")
async def signup_roles(db: DB) -> list[RequestableRole]:
    return [RequestableRole(name=r.name, description=r.description, categories=sorted(c.category_slug for c in r.categories))
            for r in await service.requestable_roles(db)]


@router.post("/signup", response_model=SignupOut, status_code=status.HTTP_201_CREATED,
             summary="Create an account and request a role")
async def signup(data: SignupIn, db: DB, settings: AppSettings, limiter: Limiter, ip: ClientIP) -> SignupOut:
    limiter.hit(f"signup:ip:{ip}", settings.rate_limit_signup)
    user = await service.signup(db, data, settings, ip)
    message = ("Your account is active." if user.status == "active"
               else "Account created. You can sign in now; documents become available once an administrator approves your request.")
    return SignupOut(id=user.id, username=user.username, status=user.status, message=message)


@router.post("/token", response_model=TokenPair, summary="Sign in with username (or email) and password")
async def token(form: Annotated[OAuth2PasswordRequestForm, Depends()], request: Request, db: DB,
                settings: AppSettings, limiter: Limiter, ip: ClientIP) -> TokenPair:
    limiter.hit(f"login:ip:{ip}", settings.rate_limit_login)
    limiter.hit(f"login:user:{form.username.strip().lower()}", settings.rate_limit_login)
    user = await service.authenticate(db, form.username, form.password, settings, ip)
    return await service.issue_tokens(db, user, settings, user_agent=_user_agent(request), ip=ip)


@router.post("/refresh", response_model=TokenPair, summary="Exchange a refresh token for new tokens")
async def refresh(data: RefreshIn, request: Request, db: DB, settings: AppSettings, limiter: Limiter,
                  ip: ClientIP) -> TokenPair:
    limiter.hit(f"refresh:ip:{ip}", settings.rate_limit_refresh)
    return await service.rotate_refresh(db, data.refresh_token, settings, user_agent=_user_agent(request), ip=ip)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="End this sign-in (revokes its refresh tokens)")
async def logout(data: RefreshIn, db: DB) -> None:
    await service.logout(db, data.refresh_token)


@router.get("/me", response_model=Me, summary="Your profile, status, roles and access")
async def me(user: CurrentUser, access: CurrentAccess, db: DB) -> Me:
    pending = await db.scalar(
        select(Role.name).join(SignupRequest, SignupRequest.requested_role_id == Role.id)
        .where(SignupRequest.user_id == user.id, SignupRequest.status == "pending"))
    known = await service.all_category_slugs(db)
    return Me(id=user.id, username=user.username, email=user.email, full_name=user.full_name, status=user.status,
              roles=list(access.roles), permissions=sorted(access.permissions),
              categories=access.allowed_categories(known) if access.is_active else [],
              all_categories=access.all_categories, pending_request=pending, created_at=user.created_at)


@router.post("/change-password", status_code=status.HTTP_204_NO_CONTENT,
             summary="Change your password (signs you out everywhere)")
async def change_password(data: ChangePasswordIn, user: CurrentUser, access: CurrentAccess, db: DB,
                          settings: AppSettings, ip: ClientIP) -> None:
    await service.change_password(db, user, data.current_password, data.new_password, settings, ip)
