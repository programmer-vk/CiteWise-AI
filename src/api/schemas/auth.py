from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

USERNAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,31}$"


class SignupIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"username": "recruiter1", "email": "recruiter1@example.com", "full_name": "Riya Sharma", "password": "Recruit3r-pass!", "requested_role": "hr_specialist", "reason": "I screen candidates for engineering roles"}]})

    username: str = Field(pattern=USERNAME_PATTERN, description="3-32 characters: letters, digits, '.', '_' or '-'")
    email: EmailStr
    full_name: str = Field(default="", max_length=120)
    password: str = Field(min_length=1, max_length=128)
    requested_role: str = Field(description="Name of a role from GET /auth/signup/roles")
    reason: str = Field(default="", max_length=1000, description="Why you need this access")

    @field_validator("username", "email")
    @classmethod
    def _lower(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("full_name", "reason")
    @classmethod
    def _strip(cls, value: str) -> str:
        return " ".join(value.split()) if value else ""


class RequestableRole(BaseModel):
    name: str
    description: str
    categories: list[str]


class TokenPair(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Access token lifetime in seconds")
    refresh_token: str
    refresh_expires_in: int


class RefreshIn(BaseModel):
    refresh_token: str = Field(min_length=20, max_length=200)


class ChangePasswordIn(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=1, max_length=128)


class Me(BaseModel):
    id: int
    username: str
    email: str
    full_name: str
    status: str
    roles: list[str]
    permissions: list[str]
    categories: list[str] = Field(description="Categories you can access")
    all_categories: bool
    pending_request: str | None = Field(None, description="The role you asked for, while your request is pending")
    created_at: datetime


class SignupOut(BaseModel):
    id: int
    username: str
    status: str
    message: str


class ApiKeyIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"name": "nightly report", "categories": ["banking"], "expires_in_days": 90}]})

    name: str = Field(min_length=1, max_length=80)
    categories: list[str] | None = Field(None, description="Limit the key to some of your categories; omit for all")
    expires_in_days: int | None = Field(None, ge=1, le=365)


class ApiKeyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    prefix: str
    categories: list[str] | None
    expires_at: datetime | None
    last_used_at: datetime | None
    revoked_at: datetime | None
    created_at: datetime


class ApiKeyCreated(ApiKeyOut):
    key: str = Field(description="Shown once. Store it now; it can't be retrieved later.")


class SignupRequestOut(BaseModel):
    id: int
    user_id: int
    username: str
    email: str
    full_name: str
    requested_role: str | None
    reason: str
    status: str
    created_at: datetime
    reviewed_at: datetime | None
    review_note: str


class ApproveIn(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"roles": ["hr_specialist"], "note": "Approved for the hiring team"}]})

    roles: list[str] | None = Field(None, description="Roles to grant; default: the requested role")
    note: str = Field(default="", max_length=1000)


class RejectIn(BaseModel):
    note: str = Field(default="", max_length=1000)
