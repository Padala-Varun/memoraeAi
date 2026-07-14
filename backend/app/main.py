"""
FastAPI application entrypoint.

Manages:
- Lifespan: connect all DBs on startup, close on shutdown
- CORS middleware for React frontend
- Route registration
"""

import logging
from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db.mongodb import create_indexes, close_mongo_client
from app.db.qdrant_db import ensure_collection, close_qdrant_client
from app.db.neo4j_db import verify_connectivity, setup_constraints, close_neo4j_driver
from app.api.routes_user import router as user_router
from app.api.routes_chat import router as chat_router
from app.api.routes_memory import router as memory_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:  # pyrefly: ignore
    """Application lifespan: startup and shutdown hooks."""
    settings = get_settings()
    logger.info("MemoraeAI starting up (env=%s)...", settings.APP_ENV)

    # --- Startup ---
    # MongoDB indexes
    try:
        await create_indexes()
        logger.info("✓ MongoDB connected and indexes ready.")
    except Exception as e:
        logger.error("✗ MongoDB startup failed: %s", e)

    # Qdrant collection
    try:
        ensure_collection()
        logger.info("✓ Qdrant connected and collection ready.")
    except Exception as e:
        logger.error("✗ Qdrant startup failed: %s", e)

    # Neo4j connectivity and constraints
    try:
        connected = await verify_connectivity()
        if connected:
            await setup_constraints()
            logger.info("✓ Neo4j connected and constraints ready.")
        else:
            logger.warning("✗ Neo4j connectivity check failed — will retry on first use.")
    except Exception as e:
        logger.error("✗ Neo4j startup failed: %s", e)

    logger.info("MemoraeAI startup complete. Serving requests.")

    yield  # --- Application runs ---

    # --- Shutdown ---
    logger.info("MemoraeAI shutting down...")
    await close_mongo_client()
    close_qdrant_client()
    await close_neo4j_driver()
    logger.info("All connections closed. Goodbye.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="MemoraeAI",
        description="Multi-Agent Memory System with Episodic, Semantic, Profile & Goals layers",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS for React frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(user_router)
    app.include_router(chat_router)
    app.include_router(memory_router)

    @app.get("/health")
    async def health_check() -> dict[str, str]:
        return {"status": "ok", "service": "memorae-ai"}

    return app


# Application instance for uvicorn
app = create_app()
