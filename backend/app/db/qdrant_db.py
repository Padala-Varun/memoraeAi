"""
Qdrant vector database connection manager.

Manages the client lifecycle and ensures the episodic_memories
collection exists with the correct vector configuration.
"""

import logging

from qdrant_client import QdrantClient
from qdrant_client.http.models import (  # pyrefly: ignore
    Distance,
    VectorParams,
    PayloadSchemaType,
)

from app.config import get_settings

logger = logging.getLogger(__name__)

_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    """Get or create the singleton Qdrant client."""
    global _client
    if _client is None:
        settings = get_settings()
        _client = QdrantClient(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
            timeout=10,
        )
        logger.info("Qdrant client created for %s", settings.QDRANT_URL[:50] + "...")
    return _client


def ensure_collection() -> None:
    """Create the episodic_memories collection if it doesn't exist.

    Vector config: mistral-embed outputs 1024-dim vectors, cosine distance.
    Payload indexes on user_id for filtered search.
    """
    settings = get_settings()
    client = get_qdrant_client()
    collection_name = settings.QDRANT_COLLECTION_NAME

    # Check if collection already exists
    collections = client.get_collections().collections
    existing_names = [c.name for c in collections]

    if collection_name in existing_names:
        logger.info("Qdrant collection '%s' already exists.", collection_name)
        return

    # Create collection with vector config
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=settings.EMBEDDING_DIMENSION,
            distance=Distance.COSINE,
        ),
    )

    # Create payload index on user_id for efficient filtered queries
    client.create_payload_index(
        collection_name=collection_name,
        field_name="user_id",
        field_schema=PayloadSchemaType.KEYWORD,
    )

    logger.info(
        "Qdrant collection '%s' created (dim=%d, cosine).",
        collection_name,
        settings.EMBEDDING_DIMENSION,
    )


def close_qdrant_client() -> None:
    """Close the Qdrant client. Call on app shutdown."""
    global _client
    if _client is not None:
        _client.close()
        _client = None
        logger.info("Qdrant client closed.")
