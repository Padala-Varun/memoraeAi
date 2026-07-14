"""
Neo4j graph database connection manager.

Manages the async driver lifecycle, provides session helpers,
and includes the schema constraint setup for semantic memory.
"""

import logging

from neo4j import AsyncGraphDatabase, AsyncDriver  # pyrefly: ignore

from app.config import get_settings

logger = logging.getLogger(__name__)

_driver: AsyncDriver | None = None  # pyrefly: ignore


def get_neo4j_driver() -> AsyncDriver:  # pyrefly: ignore
    """Get or create the singleton Neo4j async driver."""
    global _driver
    if _driver is None:
        settings = get_settings()
        _driver = AsyncGraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD),
        )
        logger.info("Neo4j driver created for %s", settings.NEO4J_URI)
    return _driver


async def verify_connectivity() -> bool:
    """Test the Neo4j connection. Returns True if successful."""
    driver = get_neo4j_driver()
    settings = get_settings()
    try:
        await driver.verify_connectivity()
        logger.info("Neo4j connectivity verified (database: %s).", settings.NEO4J_DATABASE)
        return True
    except Exception as e:
        logger.error("Neo4j connectivity check failed: %s", e)
        return False


async def setup_constraints() -> None:
    """Create Neo4j constraints and indexes for the semantic memory schema.

    Graph model:
        (:User {user_id})
        (:Entity {name, user_id})
        (:User)-[:HAS_FACT]->(:Fact {subject, predicate, object, status, ...})
        (:Entity)-[:SUBJECT_OF]->(:Fact)
        (:Fact)-[:OBJECT_IS]->(:Entity)

    Alternative simpler model (used here):
        (:Entity {name, user_id})-[r:RELATES_TO {predicate, object_value, status, ...}]->(:Entity {name, user_id})
    """
    driver = get_neo4j_driver()
    settings = get_settings()

    async with driver.session(database=settings.NEO4J_DATABASE) as session:
        # Constraint: unique entity per user
        await session.run(
            "CREATE CONSTRAINT entity_user_unique IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE (e.user_id, e.name) IS UNIQUE"
        )

        # Index on Entity.user_id for fast filtered lookups
        await session.run(
            "CREATE INDEX entity_user_idx IF NOT EXISTS "
            "FOR (e:Entity) ON (e.user_id)"
        )

        logger.info("Neo4j constraints and indexes created/verified.")


async def close_neo4j_driver() -> None:
    """Close the Neo4j driver. Call on app shutdown."""
    global _driver
    if _driver is not None:
        await _driver.close()
        _driver = None
        logger.info("Neo4j driver closed.")
