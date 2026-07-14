"""
MongoDB connection manager and collection accessors.

Uses Motor (async driver) for FastAPI compatibility.
All collection accessors return typed references scoped
to the configured database.
"""

import logging
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase, AsyncIOMotorCollection  # pyrefly: ignore

from app.config import get_settings

logger = logging.getLogger(__name__)

# Module-level client singleton (initialized on first access)
_client: AsyncIOMotorClient | None = None  # pyrefly: ignore


def get_mongo_client() -> AsyncIOMotorClient:  # pyrefly: ignore
    """Get or create the singleton MongoDB async client."""
    global _client
    if _client is None:
        settings = get_settings()
        _client = AsyncIOMotorClient(
            settings.MONGODB_URI,
            serverSelectionTimeoutMS=5000,
        )
        logger.info("MongoDB client created for %s", settings.MONGODB_URI[:40] + "...")
    return _client


def get_database() -> AsyncIOMotorDatabase:  # pyrefly: ignore
    """Get the configured database reference."""
    settings = get_settings()
    client = get_mongo_client()
    return client[settings.MONGODB_DATABASE]


def users_collection() -> AsyncIOMotorCollection:  # pyrefly: ignore
    """Collection: users — stores user documents."""
    return get_database()["users"]


def conversations_collection() -> AsyncIOMotorCollection:  # pyrefly: ignore
    """Collection: conversations — raw message storage (source of truth)."""
    return get_database()["conversations"]


def audit_log_collection() -> AsyncIOMotorCollection:  # pyrefly: ignore
    """Collection: memory_audit_log — every dedup/conflict/forget action."""
    return get_database()["memory_audit_log"]


def profiles_collection() -> AsyncIOMotorCollection:  # pyrefly: ignore
    """Collection: profiles — user profile documents."""
    return get_database()["profiles"]


def goals_collection() -> AsyncIOMotorCollection:  # pyrefly: ignore
    """Collection: goals — user goal documents."""
    return get_database()["goals"]


async def close_mongo_client() -> None:
    """Close the MongoDB client connection. Call on app shutdown."""
    global _client
    if _client is not None:
        _client.close()
        _client = None
        logger.info("MongoDB client closed.")


async def create_indexes() -> None:
    """Create necessary indexes on MongoDB collections.
    Called once on application startup."""
    # Users: unique username index
    await users_collection().create_index("username", unique=True)

    # Conversations: compound index for efficient per-user session queries
    await conversations_collection().create_index(
        [("user_id", 1), ("session_id", 1), ("timestamp", 1)]
    )

    # Profiles: unique per user
    await profiles_collection().create_index("user_id", unique=True)

    # Goals: compound for per-user queries
    await goals_collection().create_index([("user_id", 1), ("status", 1)])

    # Audit log: per-user time-ordered
    await audit_log_collection().create_index(
        [("user_id", 1), ("timestamp", -1)]
    )

    logger.info("MongoDB indexes created/verified.")
