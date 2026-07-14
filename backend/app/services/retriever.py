"""
Retriever — parallel async retrieval from all memory backends.

Given a user_id + query, runs in parallel:
  - Qdrant: top-k similarity search filtered by user_id
  - Neo4j: active semantic facts for this user
  - MongoDB: profile document + active goals

Applies the Forgetting Filter (decay-based re-ranking) to
Qdrant + Neo4j results before returning.
"""

import asyncio
import logging
import math
from datetime import datetime, timezone

from langchain_mistralai import MistralAIEmbeddings

from app.config import get_settings
from app.db.mongodb import profiles_collection, goals_collection

logger = logging.getLogger(__name__)


def _get_embeddings() -> MistralAIEmbeddings:
    """Get the Mistral embedding model."""
    settings = get_settings()
    return MistralAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.MISTRAL_API_KEY,
    )


def _compute_final_score(
    similarity_score: float,
    importance_score: int,
    last_accessed_at: datetime | str | None,
    decay_lambda: float,
) -> float:
    """Compute the decay-weighted final score for a memory.

    Formula:
        recency_weight = exp(-λ * days_since_last_accessed)
        final_score = similarity_score * recency_weight * (importance_score / 10)
    """
    now = datetime.now(timezone.utc)

    if last_accessed_at is None:
        days_since = 0.0
    elif isinstance(last_accessed_at, str):
        try:
            last_dt = datetime.fromisoformat(last_accessed_at.replace("Z", "+00:00"))
            days_since = (now - last_dt).total_seconds() / 86400.0
        except (ValueError, TypeError):
            days_since = 0.0
    else:
        if last_accessed_at.tzinfo is None:
            last_accessed_at = last_accessed_at.replace(tzinfo=timezone.utc)
        days_since = (now - last_accessed_at).total_seconds() / 86400.0

    days_since = max(days_since, 0.0)
    recency_weight = math.exp(-decay_lambda * days_since)
    final_score = similarity_score * recency_weight * (importance_score / 10.0)
    return final_score


async def retrieve_episodic_memories(
    user_id: str,
    query: str,
    top_k: int | None = None,
) -> list[dict[str, object]]:
    """Retrieve episodic memories from Qdrant with decay-based re-ranking.

    Also updates last_accessed_at and access_count on retrieved memories.
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    from qdrant_client.http.models import Filter, FieldCondition, MatchValue  # pyrefly: ignore
    from app.db.qdrant_db import get_qdrant_client

    settings = get_settings()
    k = top_k or settings.RETRIEVAL_TOP_K
    client = get_qdrant_client()

    # Embed the query
    embeddings = _get_embeddings()
    query_vector = await embeddings.aembed_query(query)

    try:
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
            limit=k * 2,  # Fetch extra for post-decay filtering
            with_payload=True,
        )
    except Exception as e:
        logger.error("Qdrant retrieval failed: %s", e)
        return []

    # Apply forgetting filter (decay-based re-ranking)
    scored_results: list[dict[str, object]] = []
    for point in results.points:
        payload = point.payload or {}
        final_score = _compute_final_score(
            similarity_score=point.score,
            importance_score=int(payload.get("importance_score", 5)),  # pyrefly: ignore
            last_accessed_at=payload.get("last_accessed_at"),  # pyrefly: ignore
            decay_lambda=settings.DECAY_LAMBDA,
        )

        if final_score >= settings.FORGETTING_THRESHOLD:
            scored_results.append({
                "id": str(point.id),
                "content": payload.get("content", ""),
                "importance_score": payload.get("importance_score", 5),
                "similarity_score": point.score,
                "final_score": final_score,
                "source_quote": payload.get("source_quote", ""),
                "created_at": payload.get("created_at", ""),
            })

    # Sort by final_score descending
    scored_results.sort(key=lambda x: float(str(x["final_score"])), reverse=True)  # pyrefly: ignore

    # Trim to top_k
    scored_results = scored_results[:k]

    # Update last_accessed_at and access_count on retrieved points
    if scored_results:
        point_ids = [r["id"] for r in scored_results]
        try:
            now_iso = datetime.now(timezone.utc).isoformat()
            for pid in point_ids:
                client.set_payload(
                    collection_name=settings.QDRANT_COLLECTION_NAME,
                    payload={"last_accessed_at": now_iso},
                    points=[pid],  # pyrefly: ignore
                )
        except Exception as e:
            logger.warning("Failed to update access metadata: %s", e)

    logger.info(
        "Retrieved %d episodic memories for user %s (query: '%s')",
        len(scored_results), user_id, query[:40],
    )
    return scored_results


async def retrieve_semantic_facts(
    user_id: str,
    query: str | None = None,
) -> list[dict[str, object]]:
    """Retrieve active semantic facts from Neo4j for this user.

    Optionally filters by entity relevance to the query.
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    from app.db.neo4j_db import get_neo4j_driver

    settings = get_settings()
    driver = get_neo4j_driver()

    try:
        async with driver.session(database=settings.NEO4J_DATABASE) as session:
            # Retrieve all active facts for this user
            result = await session.run(
                """
                MATCH (s:Entity {user_id: $user_id})
                      -[r:RELATES_TO {status: 'active'}]->
                      (o:Entity {user_id: $user_id})
                RETURN s.name AS subject,
                       r.predicate AS predicate,
                       o.name AS object,
                       r.confidence AS confidence,
                       r.importance_score AS importance_score,
                       r.created_at AS created_at,
                       r.last_accessed_at AS last_accessed_at,
                       r.access_count AS access_count
                ORDER BY r.importance_score DESC, r.confidence DESC
                LIMIT 20
                """,
                user_id=user_id,
            )

            facts: list[dict[str, object]] = []
            records = await result.data()
            for record in records:
                fact = {
                    "subject": record["subject"],
                    "predicate": record["predicate"],
                    "object": record["object"],
                    "confidence": record.get("confidence", 0.5),
                    "importance_score": record.get("importance_score", 5),
                }
                facts.append(fact)

            # Update access timestamps
            if facts:
                await session.run(
                    """
                    MATCH (s:Entity {user_id: $user_id})
                          -[r:RELATES_TO {status: 'active'}]->
                          (o:Entity {user_id: $user_id})
                    SET r.last_accessed_at = datetime(),
                        r.access_count = COALESCE(r.access_count, 0) + 1
                    """,
                    user_id=user_id,
                )

            logger.info(
                "Retrieved %d semantic facts for user %s", len(facts), user_id
            )
            return facts

    except Exception as e:
        logger.error("Neo4j retrieval failed: %s", e)
        return []


async def retrieve_profile(user_id: str) -> dict[str, object] | None:
    """Retrieve user profile from MongoDB."""
    assert user_id and user_id.strip(), "user_id MUST be provided."

    collection = profiles_collection()
    profile = await collection.find_one(
        {"user_id": user_id},
        {"_id": 0},
    )
    if profile:
        logger.debug("Retrieved profile for user %s", user_id)
    return profile  # pyrefly: ignore


async def retrieve_goals(user_id: str) -> list[dict[str, object]]:
    """Retrieve active goals from MongoDB."""
    assert user_id and user_id.strip(), "user_id MUST be provided."

    collection = goals_collection()
    cursor = collection.find(
        {"user_id": user_id, "status": "active"},
        {"_id": 0},
    ).sort("priority", -1).limit(10)

    goals = await cursor.to_list(length=10)
    logger.debug("Retrieved %d active goals for user %s", len(goals), user_id)
    return goals  # pyrefly: ignore


async def retrieve_all_context(
    user_id: str,
    query: str,
) -> dict[str, object]:
    """Retrieve memories from ALL backends in parallel.

    Returns a structured dict with all memory types.
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    # Run all retrievals in parallel
    episodic_task = retrieve_episodic_memories(user_id, query)
    semantic_task = retrieve_semantic_facts(user_id, query)
    profile_task = retrieve_profile(user_id)
    goals_task = retrieve_goals(user_id)

    episodic, semantic, profile, goals = await asyncio.gather(
        episodic_task, semantic_task, profile_task, goals_task,
        return_exceptions=True,
    )

    # Handle any exceptions gracefully
    if isinstance(episodic, Exception):
        logger.error("Episodic retrieval error: %s", episodic)
        episodic = []
    if isinstance(semantic, Exception):
        logger.error("Semantic retrieval error: %s", semantic)
        semantic = []
    if isinstance(profile, Exception):
        logger.error("Profile retrieval error: %s", profile)
        profile = None
    if isinstance(goals, Exception):
        logger.error("Goals retrieval error: %s", goals)
        goals = []

    return {
        "episodic": episodic,
        "semantic": semantic,
        "profile": profile,
        "goals": goals,
    }
