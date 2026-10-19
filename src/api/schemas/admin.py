from datetime import datetime
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from src.api.schemas.auth import USERNAME_PATTERN
from src.auth.permissions import Permission

ROLE_NAME_PATTERN = r"^[a-z][a-z0-9_]{2,63}$"

T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    limit: int
    offset: int


# ---------- users ----------

class UserOut(BaseModel):
    id: int
    username: str
    email: str
    full_name: str
    status: str
    roles: list[str]
    created_at: datetime
    last_login_at: datetime | None
    locked_until: datetime | None = Field(description="Set while the account is locked after failed sign-ins")


class UserDetail(UserOut):
    permissions: list[str]
    categories: list[str]
    all_categories: bool
    active_api_keys: int


class UserCreate(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"username": "engineer1", "email": "engineer1@example.com", "full_name": "Arjun Mehta", "password": "Engin33r-pass!", "roles": ["technical_specialist"]}]})

    username: str = Field(pattern=USERNAME_PATTERN)
    email: EmailStr
    full_name: str = Field(default="", max_length=120)
    password: str = Field(min_length=1, max_length=128)
    roles: list[str] = Field(default_factory=list, description="Role names to grant; the account is active at once")

    @field_validator("username", "email")
    @classmethod
    def _lower(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("full_name")
    @classmethod
    def _strip(cls, value: str) -> str:
        return " ".join(value.split())


class UserPatch(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"status": "active", "roles": ["hr_specialist", "technical_specialist"]}]})

    full_name: str | None = Field(None, max_length=120)
    status: Literal["active", "disabled"] | None = Field(
        None, description="'active' also approves a pending sign-up; 'disabled' signs the user out everywhere")
    roles: list[str] | None = Field(None, description="The complete new set of roles (replaces the current ones)")
    unlock: bool = Field(False, description="Clear a lockout after failed sign-ins")


# ---------- roles ----------

class RoleOut(BaseModel):
    id: int
    name: str
    description: str
    is_system: bool
    requestable: bool
    all_categories: bool
    permissions: list[str]
    categories: list[str]
    users: int = Field(description="Users holding this role")
    created_at: datetime


class RoleIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"name": "mechanical_specialist", "description": "Mechanical specialist: machine manuals", "permissions": ["chat", "search", "ingest", "manage_files"], "categories": ["mechanical"], "requestable": True}]})

    name: str = Field(pattern=ROLE_NAME_PATTERN, description="3-64 characters: lowercase letters, digits, '_'")
    description: str = Field(default="", max_length=500)
    permissions: list[Permission] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    requestable: bool = Field(False, description="Offered on the sign-up form (chat/search/ingest/manage_files only)")


class RolePatch(BaseModel):
    description: str | None = Field(None, max_length=500)
    permissions: list[Permission] | None = None
    categories: list[str] | None = None
    requestable: bool | None = None


# ---------- audit ----------

class AuditOut(BaseModel):
    id: int
    created_at: datetime
    user_id: int | None
    username: str | None
    action: str
    target: str
    details: dict
    ip: str
