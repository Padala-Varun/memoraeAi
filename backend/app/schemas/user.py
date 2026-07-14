"""
User document schema for MongoDB users collection.
"""

from datetime import datetime, timezone

from pydantic import BaseModel, Field


class UserDocument(BaseModel):
    """Schema for documents in the MongoDB `users` collection.

    user_id is a UUID string generated on first creation.
    """

    user_id: str = Field(..., description="UUID string, primary identifier.")
    username: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Display username (unique, case-insensitive lookup).",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_active: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
