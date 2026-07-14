"""
Deduplication service — checks for duplicate memories before storage.

Handles three types:
  - Episodic (Qdrant): cosine similarity > 0.90 = duplicate
  - Semantic (Neo4j): same (user_id, subject, predicate) = duplicate or conflict
  - Profile/Goals (MongoDB): upsert handles dedup naturally
"""

import logging
from datetime import datetime, timezone

from app.config import get_settings
from app.db.mongodb import audit_log_collection
from app.schemas.memory import AuditLogEntry, ExtractedMemory

logger = logging.getLogger(__name__)


async def check_episodic_duplicate(
    user_id: str,
    content: str,
    embedding: list[float],
) -> dict[str, object] | None:
    """Check if an episodic memory is a duplicate via Qdrant similarity search.

    Args:
        user_id: Owner user ID.
        content: Memory content text.
        embedding: Pre-computed embedding vector.

    Returns:
        None if no duplicate found.
        Dict with 'point_id' and 'score' if duplicate found (score > threshold).
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    from qdrant_client.http.models import Filter, FieldCondition, MatchValue  # pyrefly: ignore
    from app.db.qdrant_db import get_qdrant_client

    settings = get_settings()
    client = get_qdrant_client()

    try:
        results = client.query_points(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            query=embedding,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="user_id",
                        match=MatchValue(value=user_id),
                    )
                ]
            ),
            limit=3,
            with_payload=True,
        )

        for point in results.points:
            if point.score >= settings.DEDUP_SIMILARITY_THRESHOLD:
                logger.info(
                    "Episodic duplicate found (score=%.3f): existing='%s' new='%s'",
                    point.score,
                    str(point.payload.get("content", ""))[:50],  # pyrefly: ignore
                    content[:50],
                )

                # Log the dedup action
                audit = AuditLogEntry(
                    user_id=user_id,
                    action="dedup_update",
                    memory_type="episodic",
                    memory_id=str(point.id),
                    details=f"Duplicate detected (score={point.score:.3f}). Updated last_seen.",
                )
                await audit_log_collection().insert_one(audit.model_dump())

                return {"point_id": point.id, "score": point.score}

    except Exception as e:
        logger.error("Episodic dedup check failed: %s", e)

    return None


async def check_semantic_duplicate(
    user_id: str,
    subject: str,
    predicate: str,
    object_value: str,
) -> dict[str, object]:
    """Check for semantic fact duplicates or conflicts in Neo4j.

    Args:
        user_id: Owner user ID.
        subject: Subject of the triple.
        predicate: Predicate of the triple.
        object_value: Object of the triple.

    Returns:
        Dict with:
          - 'status': 'new' | 'duplicate' | 'conflict'
          - 'existing_object': (only for conflict) the old value
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    from app.db.neo4j_db import get_neo4j_driver

    settings = get_settings()
    driver = get_neo4j_driver()

    try:
        async with driver.session(database=settings.NEO4J_DATABASE) as session:
            # Check for existing relationship with same subject+predicate for this user
            result = await session.run(
                """
                MATCH (s:Entity {name: $subject, user_id: $user_id})
                      -[r:RELATES_TO {predicate: $predicate, status: 'active'}]->
                      (o:Entity {user_id: $user_id})
                RETURN o.name AS existing_object, r.confidence AS confidence
                LIMIT 1
                """,
                subject=subject.lower(),
                predicate=predicate.lower(),
                user_id=user_id,
            )

            record = await result.single()

            if record is None:
                return {"status": "new"}

            existing_object = record["existing_object"]
            if existing_object.lower() == object_value.lower():
                # Same fact — it's a duplicate, boost confidence
                logger.info(
                    "Semantic duplicate: (%s, %s, %s) for user %s",
                    subject, predicate, object_value, user_id,
                )
                audit = AuditLogEntry(
                    user_id=user_id,
                    action="dedup_skip",
                    memory_type="semantic_fact",
                    details=f"Duplicate triple ({subject}, {predicate}, {object_value}). Confidence boosted.",
                )
                await audit_log_collection().insert_one(audit.model_dump())
                return {"status": "duplicate"}
            else:
                # Different object — conflict!
                logger.info(
                    "Semantic conflict: (%s, %s) was '%s', now '%s' for user %s",
                    subject, predicate, existing_object, object_value, user_id,
                )
                return {"status": "conflict", "existing_object": existing_object}

    except Exception as e:
        logger.error("Semantic dedup check failed: %s", e)
        # On error, treat as new to avoid losing data
        return {"status": "new"}


async def update_episodic_last_seen(
    point_id: str | int,
    user_id: str,
) -> None:
    """Update the last_seen timestamp on an existing Qdrant point (dedup hit)."""
    assert user_id and user_id.strip(), "user_id MUST be provided."

    from app.db.qdrant_db import get_qdrant_client

    settings = get_settings()
    client = get_qdrant_client()

    try:
        client.set_payload(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            payload={
                "last_accessed_at": datetime.now(timezone.utc).isoformat(),
            },
            points=[point_id],  # pyrefly: ignore
        )
        logger.debug("Updated last_seen for point %s", point_id)
    except Exception as e:
        logger.error("Failed to update last_seen for point %s: %s", point_id, e)


async def boost_semantic_confidence(
    user_id: str,
    subject: str,
    predicate: str,
) -> None:
    """Increment confidence on an existing semantic fact (dedup hit)."""
    assert user_id and user_id.strip(), "user_id MUST be provided."

    from app.db.neo4j_db import get_neo4j_driver

    settings = get_settings()
    driver = get_neo4j_driver()

    try:
        async with driver.session(database=settings.NEO4J_DATABASE) as session:
            await session.run(
                """
                MATCH (s:Entity {name: $subject, user_id: $user_id})
                      -[r:RELATES_TO {predicate: $predicate, status: 'active'}]->
                      (o:Entity {user_id: $user_id})
                SET r.confidence = CASE WHEN r.confidence < 1.0
                    THEN r.confidence + 0.05 ELSE 1.0 END,
                    r.last_confirmed_at = datetime(),
                    r.access_count = COALESCE(r.access_count, 0) + 1
                """,
                subject=subject.lower(),
                predicate=predicate.lower(),
                user_id=user_id,
            )
    except Exception as e:
        logger.error("Failed to boost semantic confidence: %s", e)
