"""
Memory Store — routes scored memories to the correct database.

Handles:
  - Episodic → Qdrant (embed + deduplicate + store)
  - Semantic → Neo4j (deduplicate + conflict check + upsert)
  - Profile → MongoDB (upsert)
  - Goal → MongoDB (upsert)

Every write includes user_id (runtime assertion, not just type hint).
"""

import logging
import uuid
from datetime import datetime, timezone

from langchain_mistralai import MistralAIEmbeddings

from app.config import get_settings
from app.db.mongodb import profiles_collection, goals_collection, audit_log_collection
from app.schemas.memory import (
    ExtractedMemory,
    StoredEpisodicMemory,
    AuditLogEntry,
)
from app.services.deduplication import (
    check_episodic_duplicate,
    update_episodic_last_seen,
)
from app.services.conflict_detection import upsert_semantic_fact

logger = logging.getLogger(__name__)


def _get_embeddings() -> MistralAIEmbeddings:
    """Get the Mistral embedding model."""
    settings = get_settings()
    return MistralAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.MISTRAL_API_KEY,
    )


async def store_episodic_memory(
    user_id: str,
    memory: ExtractedMemory,
    importance_score: int,
    session_id: str | None = None,
) -> str | None:
    """Embed and store an episodic memory in Qdrant.

    Returns the point ID if stored, None if deduplicated.
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    from qdrant_client.http.models import PointStruct  # pyrefly: ignore
    from app.db.qdrant_db import get_qdrant_client

    settings = get_settings()

    # Generate embedding
    embeddings = _get_embeddings()
    vector = await embeddings.aembed_query(memory.content)

    # Deduplication check
    dup = await check_episodic_duplicate(user_id, memory.content, vector)
    if dup is not None:
        await update_episodic_last_seen(dup["point_id"], user_id)
        return None

    # Store in Qdrant
    point_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)

    payload = StoredEpisodicMemory(
        id=point_id,
        user_id=user_id,
        content=memory.content,
        source_quote=memory.source_quote,
        importance_score=importance_score,
        created_at=now,
        last_accessed_at=now,
        access_count=0,
        session_id=session_id,
    )

    client = get_qdrant_client()
    client.upsert(
        collection_name=settings.QDRANT_COLLECTION_NAME,
        points=[
            PointStruct(
                id=point_id,
                vector=vector,
                payload=payload.model_dump(mode="json"),
            )
        ],
    )

    logger.info("Stored episodic memory: id=%s content='%s'", point_id, memory.content[:50])
    return point_id


async def store_semantic_memory(
    user_id: str,
    memory: ExtractedMemory,
    importance_score: int,
) -> str:
    """Store a semantic fact in Neo4j with dedup and conflict handling.

    Returns: 'created' | 'updated' | 'conflict_resolved'
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."
    assert memory.subject and memory.predicate and memory.object, \
        "Semantic fact must have subject, predicate, and object."

    result = await upsert_semantic_fact(
        user_id=user_id,
        subject=memory.subject,
        predicate=memory.predicate,
        object_value=memory.object,
        confidence=memory.confidence,
        importance_score=importance_score,
        source_quote=memory.source_quote,
    )

    logger.info(
        "Semantic memory %s: (%s, %s, %s) for user %s",
        result, memory.subject, memory.predicate, memory.object, user_id,
    )
    return result


async def store_profile_update(
    user_id: str,
    memory: ExtractedMemory,
) -> None:
    """Upsert a profile update in MongoDB."""
    assert user_id and user_id.strip(), "user_id MUST be provided."

    collection = profiles_collection()
    now = datetime.now(timezone.utc)

    # Parse profile content into key-value or trait
    # The memory content is a free-form description, store it
    update: dict[str, object] = {
        "$set": {
            "user_id": user_id,
            "updated_at": now,
        },
        "$setOnInsert": {
            "created_at": now,
        },
        "$addToSet": {
            "source_quotes": memory.source_quote,
        },
    }

    # Try to extract structured info from content
    content_lower = memory.content.lower()
    if "name" in content_lower and memory.subject:
        update["$set"]["name"] = memory.object or memory.content  # pyrefly: ignore
    elif "prefer" in content_lower:
        # Add to preferences dict
        update["$set"][f"preferences.{memory.predicate or 'general'}"] = (  # pyrefly: ignore
            memory.object or memory.content
        )
    else:
        # Add as a trait
        update["$addToSet"]["traits"] = memory.content  # pyrefly: ignore

    await collection.update_one(
        {"user_id": user_id},
        update,
        upsert=True,
    )
    logger.info("Profile updated for user %s: '%s'", user_id, memory.content[:50])


async def store_goal(
    user_id: str,
    memory: ExtractedMemory,
    importance_score: int,
) -> None:
    """Upsert a goal in MongoDB."""
    assert user_id and user_id.strip(), "user_id MUST be provided."

    collection = goals_collection()
    now = datetime.now(timezone.utc)

    # Check if goal already exists to avoid $inc/$setOnInsert conflict
    existing = await collection.find_one(
        {"user_id": user_id, "description": memory.content}
    )

    if existing:
        await collection.update_one(
            {"user_id": user_id, "description": memory.content},
            {
                "$set": {
                    "status": "active",
                    "importance_score": importance_score,
                    "source_quote": memory.source_quote,
                    "last_accessed_at": now,
                },
                "$inc": {"access_count": 1},
            },
        )
    else:
        await collection.insert_one({
            "user_id": user_id,
            "description": memory.content,
            "status": "active",
            "importance_score": importance_score,
            "source_quote": memory.source_quote,
            "priority": min(importance_score, 10),
            "created_at": now,
            "last_accessed_at": now,
            "access_count": 1,
        })
    logger.info("Goal stored for user %s: '%s'", user_id, memory.content[:50])


async def store_memory(
    user_id: str,
    memory: ExtractedMemory,
    importance_score: int,
    session_id: str | None = None,
) -> dict[str, str]:
    """Route a scored memory to the correct database based on its type.

    Args:
        user_id: Owner user ID. MUST be provided.
        memory: The extracted memory to store.
        importance_score: Importance rating (1-10).
        session_id: Optional session ID for episodic context.

    Returns:
        Dict with 'type', 'action', and optionally 'id'.
    """
    assert user_id and user_id.strip(), "user_id MUST be provided for every store."

    if memory.type == "episodic":
        point_id = await store_episodic_memory(
            user_id, memory, importance_score, session_id
        )
        return {
            "type": "episodic",
            "action": "stored" if point_id else "deduplicated",
            "id": point_id or "",
        }

    elif memory.type == "semantic_fact":
        result = await store_semantic_memory(user_id, memory, importance_score)
        return {"type": "semantic_fact", "action": result}

    elif memory.type == "profile_update":
        await store_profile_update(user_id, memory)
        return {"type": "profile_update", "action": "upserted"}

    elif memory.type == "goal":
        await store_goal(user_id, memory, importance_score)
        return {"type": "goal", "action": "upserted"}

    else:
        logger.warning("Unknown memory type: %s", memory.type)
        return {"type": memory.type, "action": "skipped"}
