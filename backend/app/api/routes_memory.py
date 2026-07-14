"""
Memory API routes — inspect and manage stored memories.

Provides endpoints for viewing and deleting user memories
across all storage backends (Qdrant, Neo4j, MongoDB).
"""

from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException

from app.services.retriever import retrieve_all_context
from app.services.forgetting import explicit_forget

router = APIRouter(prefix="/api/memories", tags=["memories"])


class MemoryListRequest(BaseModel):
    user_id: str = Field(..., min_length=1)


class ForgetRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    search_text: str = Field(
        ...,
        min_length=1,
        description="Text describing what to forget.",
    )


@router.post("/list")
async def list_memories(request: MemoryListRequest) -> dict[str, object]:
    """List all stored memories for a user across all backends."""
    if not request.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required.")

    context = await retrieve_all_context(
        user_id=request.user_id,
        query="",  # Empty query returns all memories
    )

    return {
        "user_id": request.user_id,
        "episodic": context.get("episodic", []),
        "semantic": context.get("semantic", []),
        "profile": context.get("profile"),
        "goals": context.get("goals", []),
    }


@router.post("/forget")
async def forget_memory(request: ForgetRequest) -> dict[str, object]:
    """Explicitly forget memories matching the search text.

    Searches and removes matching memories from all backends,
    logging every action to the audit log.
    """
    if not request.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required.")

    results = await explicit_forget(
        user_id=request.user_id,
        search_text=request.search_text,
    )

    total = sum(results.values())
    return {
        "status": "completed",
        "deleted": results,
        "total_deleted": total,
        "message": f"Removed {total} memory(ies) matching '{request.search_text}'.",
    }
