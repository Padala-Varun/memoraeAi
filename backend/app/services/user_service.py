"""
User service — handles user creation and lookup in MongoDB.

Implements the simple username-based identification system
(no password auth). Every downstream operation uses the user_id
returned by get_or_create_user().
"""

import logging
import uuid
from datetime import datetime, timezone

from app.db.mongodb import users_collection

logger = logging.getLogger(__name__)


async def get_or_create_user(username: str) -> str:
    """Look up a user by username, or create a new one.

    Args:
        username: Display username (case-insensitive lookup).

    Returns:
        user_id (str): UUID string for this user.

    Raises:
        ValueError: If username is empty or invalid.
    """
    if not username or not username.strip():
        raise ValueError("Username must be a non-empty string.")

    username_clean = username.strip().lower()
    collection = users_collection()

    # Try to find existing user
    existing = await collection.find_one({"username": username_clean})
    if existing is not None:
        # Update last_active timestamp
        await collection.update_one(
            {"_id": existing["_id"]},
            {"$set": {"last_active": datetime.now(timezone.utc)}},
        )
        user_id: str = existing["user_id"]
        logger.info("User found: %s (user_id=%s)", username_clean, user_id)
        return user_id

    # Create new user
    user_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    user_doc = {
        "user_id": user_id,
        "username": username_clean,
        "created_at": now,
        "last_active": now,
    }
    await collection.insert_one(user_doc)
    logger.info("User created: %s (user_id=%s)", username_clean, user_id)
    return user_id
