"""
Conversation service — raw message storage in MongoDB.

Every message is stored IMMEDIATELY on arrival, BEFORE any
LLM processing. This is the source of truth and must never
depend on downstream steps succeeding.
"""

import logging
from datetime import datetime, timezone

from app.db.mongodb import conversations_collection
from app.schemas.conversation import ConversationMessage

logger = logging.getLogger(__name__)


async def store_message(
    user_id: str,
    session_id: str,
    role: str,
    content: str,
) -> str:
    """Store a conversation message in MongoDB immediately.

    Args:
        user_id: Owner user ID. MUST be provided.
        session_id: Session identifier.
        role: "user" or "assistant".
        content: Message text.

    Returns:
        str: The inserted document's ObjectId as a string.

    Raises:
        AssertionError: If user_id is empty (runtime guard).
    """
    assert user_id and user_id.strip(), "user_id MUST be provided for every message."
    assert role in ("user", "assistant"), f"Invalid role: {role}"

    message = ConversationMessage(
        user_id=user_id,
        session_id=session_id,
        role=role,  # pyrefly: ignore
        content=content,
        timestamp=datetime.now(timezone.utc),
    )

    collection = conversations_collection()
    result = await collection.insert_one(message.model_dump())
    doc_id = str(result.inserted_id)
    logger.debug(
        "Stored %s message for user=%s session=%s (id=%s)",
        role,
        user_id,
        session_id,
        doc_id,
    )
    return doc_id


async def get_recent_turns(
    user_id: str,
    session_id: str,
    limit: int = 6,
) -> list[dict[str, str]]:
    """Fetch the most recent conversation messages for context.

    Args:
        user_id: Owner user ID.
        session_id: Session to retrieve from.
        limit: Max number of messages to return.

    Returns:
        List of dicts with 'role' and 'content' keys, oldest first.
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    collection = conversations_collection()
    cursor = collection.find(
        {"user_id": user_id, "session_id": session_id},
        {"role": 1, "content": 1, "timestamp": 1, "_id": 0},
    ).sort("timestamp", -1).limit(limit)

    messages = await cursor.to_list(length=limit)
    # Return in chronological order (oldest first)
    messages.reverse()
    return [{"role": m["role"], "content": m["content"]} for m in messages]


async def get_full_session_text(
    user_id: str,
    session_id: str,
) -> str:
    """Get the full conversation text for a session as a single string.

    Used by the Memory Detector to validate source_quote against
    the actual conversation content.

    Args:
        user_id: Owner user ID.
        session_id: Session to retrieve from.

    Returns:
        Concatenated conversation text with role prefixes.
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    collection = conversations_collection()
    cursor = collection.find(
        {"user_id": user_id, "session_id": session_id},
        {"role": 1, "content": 1, "_id": 0},
    ).sort("timestamp", 1)

    messages = await cursor.to_list(length=1000)
    lines: list[str] = []
    for m in messages:
        prefix = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{prefix}: {m['content']}")
    return "\n".join(lines)
