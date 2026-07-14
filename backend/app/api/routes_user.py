"""
User API routes — username-based identification (no password auth).
"""

from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException

from app.services.user_service import get_or_create_user

router = APIRouter(prefix="/api/user", tags=["user"])


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)


class LoginResponse(BaseModel):
    user_id: str
    username: str


@router.post("/login", response_model=LoginResponse)
async def login(request: LoginRequest) -> LoginResponse:
    """Look up or create a user by username. Returns the user_id.

    This is a simple identification endpoint — no passwords.
    """
    try:
        user_id = await get_or_create_user(request.username)
        return LoginResponse(
            user_id=user_id,
            username=request.username.strip().lower(),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
