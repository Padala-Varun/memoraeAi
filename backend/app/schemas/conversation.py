"""
Conversation message schema for MongoDB conversations collection.
"""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class ConversationMessage(BaseModel):
    """Schema for a single message in the conversations collection.

    Every message is stored immediately on arrival, BEFORE any
    downstream processing. This is the source of truth.
    """

    user_id: str = Field(..., description="Owner user ID. MUST always be set.")
    session_id: str = Field(..., description="Session identifier (UUID).")
    role: Literal["user", "assistant"] = Field(
        ..., description="Who sent this message."
    )
    content: str = Field(..., min_length=1, description="Message text content.")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ConversationTurn(BaseModel):
    """A pair of user + assistant messages for context retrieval."""

    user_message: str
    assistant_message: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
