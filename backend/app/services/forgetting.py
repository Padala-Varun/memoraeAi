"""
Forgetting service — hard forgetting (background job) and
explicit user-triggered forgetting.

Hard forgetting runs as a standalone script (not inline in request path):
  - Delete Qdrant points: importance < 3 AND last_accessed > 30 days
  - Delete Neo4j relationships: status=outdated AND outdated_at > 60 days
  - Log every deletion to MongoDB memory_audit_log

Explicit user-triggered forgetting:
  - Finds and removes specific matching memory across all DBs
  - Logs the action to audit log
"""

import logging
from datetime import datetime, timezone, timedelta

from app.config import get_settings
from app.db.mongodb import audit_log_collection
from app.schemas.memory import AuditLogEntry

logger = logging.getLogger(__name__)


async def hard_forget_episodic(dry_run: bool = False) -> int:
    """Delete low-importance, stale episodic memories from Qdrant.

    Criteria: importance_score < threshold AND last_accessed_at > N days ago.

    Args:
        dry_run: If True, only count and log without deleting.

    Returns:
        Number of points deleted (or would be deleted in dry_run).
    """
    from qdrant_client.http.models import (  # pyrefly: ignore
        Filter,
        FieldCondition,
        Range,
    )
    from app.db.qdrant_db import get_qdrant_client

    settings = get_settings()
    client = get_qdrant_client()
    cutoff = (
        datetime.now(timezone.utc)
        - timedelta(days=settings.HARD_FORGET_EPISODIC_DAYS)
    ).isoformat()

    # Scroll through points matching the criteria
    deleted_count = 0

    try:
        # Qdrant scroll with filter
        scroll_result = client.scroll(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="importance_score",
                        range=Range(lt=settings.HARD_FORGET_IMPORTANCE_THRESHOLD),  # pyrefly: ignore
                    ),
                ]
            ),
            limit=100,
            with_payload=True,
        )

        points_to_delete: list[str] = []
        for point in scroll_result[0]:
            payload = point.payload or {}
            last_accessed = payload.get("last_accessed_at", "")

            if isinstance(last_accessed, str) and last_accessed < cutoff:
                user_id = str(payload.get("user_id", "unknown"))

                if not dry_run:
                    # Log before deleting
                    audit = AuditLogEntry(
                        user_id=user_id,
                        action="hard_forget_deleted",
                        memory_type="episodic",
                        memory_id=str(point.id),
                        details=(
                            f"Hard forget: importance={payload.get('importance_score')}, "
                            f"last_accessed={last_accessed}"
                        ),
                    )
                    await audit_log_collection().insert_one(audit.model_dump())

                points_to_delete.append(str(point.id))
                deleted_count += 1

        if points_to_delete and not dry_run:
            client.delete(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                points_selector=points_to_delete,  # pyrefly: ignore
            )

        action = "Would delete" if dry_run else "Deleted"
        logger.info(
            "Hard forget (episodic): %s %d points.", action, deleted_count
        )

    except Exception as e:
        logger.error("Hard forget episodic failed: %s", e)

    return deleted_count


async def hard_forget_semantic(dry_run: bool = False) -> int:
    """Delete outdated semantic facts from Neo4j.

    Criteria: status=outdated AND outdated_at > N days ago.

    Args:
        dry_run: If True, only count and log without deleting.

    Returns:
        Number of relationships deleted (or would be deleted in dry_run).
    """
    from app.db.neo4j_db import get_neo4j_driver

    settings = get_settings()
    driver = get_neo4j_driver()
    cutoff = (
        datetime.now(timezone.utc)
        - timedelta(days=settings.HARD_FORGET_SEMANTIC_DAYS)
    )

    try:
        async with driver.session(database=settings.NEO4J_DATABASE) as session:
            if dry_run:
                result = await session.run(
                    """
                    MATCH (s:Entity)-[r:RELATES_TO {status: 'outdated'}]->(o:Entity)
                    WHERE r.outdated_at < datetime($cutoff)
                    RETURN count(r) AS count
                    """,
                    cutoff=cutoff.isoformat(),
                )
                record = await result.single()
                count = record["count"] if record else 0
                logger.info("Hard forget (semantic): Would delete %d relationships.", count)
                return count  # pyrefly: ignore

            # Fetch before deleting to log
            result = await session.run(
                """
                MATCH (s:Entity)-[r:RELATES_TO {status: 'outdated'}]->(o:Entity)
                WHERE r.outdated_at < datetime($cutoff)
                RETURN s.name AS subject, r.predicate AS predicate,
                       o.name AS object, s.user_id AS user_id
                """,
                cutoff=cutoff.isoformat(),
            )

            records = await result.data()

            for rec in records:
                audit = AuditLogEntry(
                    user_id=rec.get("user_id", "unknown"),
                    action="hard_forget_deleted",
                    memory_type="semantic_fact",
                    details=(
                        f"Hard forget outdated: ({rec['subject']}, "
                        f"{rec['predicate']}, {rec['object']})"
                    ),
                )
                await audit_log_collection().insert_one(audit.model_dump())

            # Delete
            delete_result = await session.run(
                """
                MATCH (s:Entity)-[r:RELATES_TO {status: 'outdated'}]->(o:Entity)
                WHERE r.outdated_at < datetime($cutoff)
                DELETE r
                RETURN count(*) AS deleted
                """,
                cutoff=cutoff.isoformat(),
            )
            del_record = await delete_result.single()
            deleted_count = del_record["deleted"] if del_record else 0  # pyrefly: ignore

            logger.info(
                "Hard forget (semantic): Deleted %d outdated relationships.",
                deleted_count,
            )
            return deleted_count  # pyrefly: ignore

    except Exception as e:
        logger.error("Hard forget semantic failed: %s", e)
        return 0


async def explicit_forget(
    user_id: str,
    search_text: str,
) -> dict[str, int]:
    """Handle explicit user forget request — search and delete across all DBs.

    Args:
        user_id: Owner user ID.
        search_text: Text describing what the user wants forgotten.

    Returns:
        Dict with counts of deleted items per type.
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    from langchain_mistralai import MistralAIEmbeddings
    from qdrant_client.http.models import Filter, FieldCondition, MatchValue  # pyrefly: ignore
    from app.db.qdrant_db import get_qdrant_client
    from app.db.neo4j_db import get_neo4j_driver

    settings = get_settings()
    deleted = {"episodic": 0, "semantic": 0, "goals": 0}

    # 1. Search and delete from Qdrant
    try:
        embeddings = MistralAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            api_key=settings.MISTRAL_API_KEY,
        )
        query_vector = await embeddings.aembed_query(search_text)
        client = get_qdrant_client()

        results = client.query_points(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            query=query_vector,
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
            if point.score > 0.75:  # High similarity = likely match
                audit = AuditLogEntry(
                    user_id=user_id,
                    action="user_forget_request",
                    memory_type="episodic",
                    memory_id=str(point.id),
                    details=f"User requested forget: '{search_text[:60]}'",
                )
                await audit_log_collection().insert_one(audit.model_dump())
                client.delete(
                    collection_name=settings.QDRANT_COLLECTION_NAME,
                    points_selector=[str(point.id)],  # pyrefly: ignore
                )
                deleted["episodic"] += 1

    except Exception as e:
        logger.error("Explicit forget (Qdrant) failed: %s", e)

    # 2. Search and delete from Neo4j
    try:
        driver = get_neo4j_driver()
        search_lower = search_text.lower()
        async with driver.session(database=settings.NEO4J_DATABASE) as session:
            result = await session.run(
                """
                MATCH (s:Entity {user_id: $user_id})
                      -[r:RELATES_TO {status: 'active'}]->
                      (o:Entity {user_id: $user_id})
                WHERE toLower(s.name) CONTAINS $search
                   OR toLower(o.name) CONTAINS $search
                   OR toLower(r.predicate) CONTAINS $search
                SET r.status = 'outdated', r.outdated_at = datetime()
                RETURN count(r) AS updated
                """,
                user_id=user_id,
                search=search_lower,
            )
            record = await result.single()
            if record and record["updated"] > 0:
                audit = AuditLogEntry(
                    user_id=user_id,
                    action="user_forget_request",
                    memory_type="semantic_fact",
                    details=f"User forget: marked {record['updated']} facts as outdated for '{search_text[:60]}'",
                )
                await audit_log_collection().insert_one(audit.model_dump())
                deleted["semantic"] = record["updated"]

    except Exception as e:
        logger.error("Explicit forget (Neo4j) failed: %s", e)

    # 3. Search and delete goals from MongoDB
    try:
        from app.db.mongodb import goals_collection
        result = await goals_collection().update_many(
            {
                "user_id": user_id,
                "status": "active",
                "description": {"$regex": search_text, "$options": "i"},
            },
            {"$set": {"status": "abandoned"}},
        )
        if result.modified_count > 0:
            audit = AuditLogEntry(
                user_id=user_id,
                action="user_forget_request",
                memory_type="goal",
                details=f"User forget: abandoned {result.modified_count} goal(s) matching '{search_text[:60]}'",
            )
            await audit_log_collection().insert_one(audit.model_dump())
            deleted["goals"] = result.modified_count

    except Exception as e:
        logger.error("Explicit forget (MongoDB goals) failed: %s", e)

    logger.info(
        "Explicit forget for user %s ('%s'): %s",
        user_id, search_text[:40], deleted,
    )
    return deleted
