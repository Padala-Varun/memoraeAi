"""
Conflict Detection — handles semantic fact conflicts in Neo4j.

When a new fact has the same (user_id, subject, predicate) as an
existing one but a DIFFERENT object:
  1. Mark the existing relationship as "outdated"
  2. Create the new relationship as "active"

Never hard-deletes — outdated facts are kept for auditability.
Only the hard_forget background job removes outdated facts after
the retention period.
"""

import logging
from datetime import datetime, timezone

from app.config import get_settings
from app.db.mongodb import audit_log_collection
from app.schemas.memory import AuditLogEntry

logger = logging.getLogger(__name__)


async def upsert_semantic_fact(
    user_id: str,
    subject: str,
    predicate: str,
    object_value: str,
    confidence: float,
    importance_score: int,
    source_quote: str = "",
) -> str:
    """Insert or update a semantic fact with full conflict handling.

    This is the Cypher helper that encapsulates conflict detection
    and resolution end-to-end.

    Args:
        user_id: Owner user ID. MUST be provided.
        subject: Entity the fact is about.
        predicate: Relationship or attribute.
        object_value: Value of the attribute.
        confidence: Confidence score (0-1).
        importance_score: Importance rating (1-10).
        source_quote: Original source text from conversation.

    Returns:
        'created' | 'updated' | 'conflict_resolved'
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    from app.db.neo4j_db import get_neo4j_driver

    settings = get_settings()
    driver = get_neo4j_driver()
    now = datetime.now(timezone.utc).isoformat()

    async with driver.session(database=settings.NEO4J_DATABASE) as session:
        # Step 1: Check for existing active relationship
        check_result = await session.run(
            """
            MATCH (s:Entity {name: $subject, user_id: $user_id})
                  -[r:RELATES_TO {predicate: $predicate, status: 'active'}]->
                  (o:Entity {user_id: $user_id})
            RETURN o.name AS existing_object, id(r) AS rel_id
            LIMIT 1
            """,
            subject=subject.lower(),
            predicate=predicate.lower(),
            user_id=user_id,
        )

        record = await check_result.single()

        if record is not None:
            existing_object = record["existing_object"]

            if existing_object.lower() == object_value.lower():
                # Same fact — just update confidence and timestamp
                await session.run(
                    """
                    MATCH (s:Entity {name: $subject, user_id: $user_id})
                          -[r:RELATES_TO {predicate: $predicate, status: 'active'}]->
                          (o:Entity {user_id: $user_id})
                    SET r.confidence = CASE WHEN $confidence > r.confidence
                            THEN $confidence ELSE r.confidence END,
                        r.last_confirmed_at = datetime($now),
                        r.access_count = COALESCE(r.access_count, 0) + 1
                    """,
                    subject=subject.lower(),
                    predicate=predicate.lower(),
                    user_id=user_id,
                    confidence=confidence,
                    now=now,
                )
                logger.info(
                    "Semantic fact updated: (%s, %s, %s) for user %s",
                    subject, predicate, object_value, user_id,
                )
                return "updated"

            else:
                # CONFLICT — different object value
                # Step 2a: Mark existing as outdated
                await session.run(
                    """
                    MATCH (s:Entity {name: $subject, user_id: $user_id})
                          -[r:RELATES_TO {predicate: $predicate, status: 'active'}]->
                          (o:Entity {user_id: $user_id})
                    SET r.status = 'outdated',
                        r.outdated_at = datetime($now)
                    """,
                    subject=subject.lower(),
                    predicate=predicate.lower(),
                    user_id=user_id,
                    now=now,
                )

                # Log the conflict
                audit_outdated = AuditLogEntry(
                    user_id=user_id,
                    action="conflict_outdated",
                    memory_type="semantic_fact",
                    details=(
                        f"Marked outdated: ({subject}, {predicate}, {existing_object}). "
                        f"Replaced by: ({subject}, {predicate}, {object_value})"
                    ),
                )
                await audit_log_collection().insert_one(audit_outdated.model_dump())

                logger.info(
                    "Semantic conflict resolved: (%s, %s) '%s' → '%s' for user %s",
                    subject, predicate, existing_object, object_value, user_id,
                )

        # Step 3: Create the new relationship (for both new and conflict cases)
        await session.run(
            """
            MERGE (s:Entity {name: $subject, user_id: $user_id})
            MERGE (o:Entity {name: $object_value, user_id: $user_id})
            CREATE (s)-[r:RELATES_TO {
                predicate: $predicate,
                status: 'active',
                confidence: $confidence,
                importance_score: $importance_score,
                source_quote: $source_quote,
                created_at: datetime($now),
                last_accessed_at: datetime($now),
                access_count: 0
            }]->(o)
            """,
            subject=subject.lower(),
            object_value=object_value.lower(),
            predicate=predicate.lower(),
            user_id=user_id,
            confidence=confidence,
            importance_score=importance_score,
            source_quote=source_quote,
            now=now,
        )

        result_action = "conflict_resolved" if record is not None and record["existing_object"].lower() != object_value.lower() else "created"

        if result_action == "created":
            audit_created = AuditLogEntry(
                user_id=user_id,
                action="conflict_created",
                memory_type="semantic_fact",
                details=f"Created: ({subject}, {predicate}, {object_value})",
            )
            await audit_log_collection().insert_one(audit_created.model_dump())

        return result_action
