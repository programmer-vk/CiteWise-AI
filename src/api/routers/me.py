from fastapi import APIRouter, status

from src.api.deps import DB, ActiveAccess, ClientIP
from src.api.errors import ERROR_RESPONSES, Forbidden
from src.api.schemas.auth import ApiKeyCreated, ApiKeyIn, ApiKeyOut
from src.api.services import auth as service

router = APIRouter(prefix="/me/api-keys", tags=["api keys"], responses=ERROR_RESPONSES)


@router.get("", response_model=list[ApiKeyOut], summary="Your API keys (never the secret part)")
async def list_keys(access: ActiveAccess, db: DB) -> list[ApiKeyOut]:
    return [ApiKeyOut.model_validate(k) for k in await service.list_api_keys(db, access.user_id)]


@router.post("", response_model=ApiKeyCreated, status_code=status.HTTP_201_CREATED,
             summary="Create an API key for scripts (the key is shown only in this response)")
async def create_key(data: ApiKeyIn, access: ActiveAccess, db: DB, ip: ClientIP) -> ApiKeyCreated:
    if access.via_api_key:
        raise Forbidden("Sign in with your password to create API keys")
    row, key = await service.create_api_key(db, access, data, ip)
    return ApiKeyCreated(**ApiKeyOut.model_validate(row).model_dump(), key=key)


@router.delete("/{key_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Revoke an API key")
async def revoke_key(key_id: int, access: ActiveAccess, db: DB, ip: ClientIP) -> None:
    await service.revoke_api_key(db, access.user_id, key_id, ip)
