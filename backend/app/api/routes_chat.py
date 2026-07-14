"""
Chat API routes — message ingestion and response generation.

Handles:
1. Immediate raw storage of user message (source of truth)
2. Response generation via LangGraph (retrieve → context → LLM)
3. Async memory extraction triggered after response (non-blocking)
"""

import asyncio
import uuid

from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException

from app.services.conversation_service import store_message, get_recent_turns
from app.graphs.response_generation import generate_response
from app.graphs.memory_extraction import run_memory_extraction

router = APIRouter(prefix="/api/chat", tags=["chat"])


class ChatRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    session_id: str | None = Field(
        default=None,
        description="Session ID. Auto-generated if not provided.",
    )
    message: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    session_id: str
    response: str
    memories_extracted: bool = False


class HistoryRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    limit: int = Field(default=20, ge=1, le=100)


async def _background_memory_extraction(user_id: str, session_id: str) -> None:
    """Run memory extraction in the background (non-blocking).

    This never adds latency to the chat response.
    """
    try:
        results = await run_memory_extraction(user_id, session_id)
        if results:
            import logging
            logger = logging.getLogger(__name__)
            logger.info(
                "Background extraction complete: %d memories for user=%s session=%s",
                len(results), user_id, session_id,
            )
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error("Background memory extraction failed: %s", e)


@router.post("/send", response_model=ChatResponse)
async def send_message(request: ChatRequest) -> ChatResponse:
    """Send a message and receive an AI response with memory context.

    Flow:
    1. Store user message in MongoDB immediately (source of truth)
    2. Generate response via LangGraph (retrieve context → build → LLM)
    3. Store assistant message
    4. Trigger async memory extraction (non-blocking, after response)
    """
    if not request.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required.")

    session_id = request.session_id or str(uuid.uuid4())

    # Step 1: Store user message IMMEDIATELY (source of truth)
    await store_message(
        user_id=request.user_id,
        session_id=session_id,
        role="user",
        content=request.message,
    )

    # Step 2: Generate response via LangGraph pipeline
    response_text = await generate_response(
        user_id=request.user_id,
        session_id=session_id,
        user_message=request.message,
    )

    # Step 3: Store assistant response
    await store_message(
        user_id=request.user_id,
        session_id=session_id,
        role="assistant",
        content=response_text,
    )

    # Step 4: Trigger async memory extraction (non-blocking)
    asyncio.create_task(
        _background_memory_extraction(request.user_id, session_id)
    )

    return ChatResponse(
        session_id=session_id,
        response=response_text,
        memories_extracted=True,
    )


@router.post("/history")
async def get_history(request: HistoryRequest) -> list[dict[str, str]]:
    """Get recent conversation history for a session."""
    if not request.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required.")

    messages = await get_recent_turns(
        user_id=request.user_id,
        session_id=request.session_id,
        limit=request.limit,
    )
    return messages


class SessionsRequest(BaseModel):
    user_id: str = Field(..., min_length=1)


class SessionInfo(BaseModel):
    session_id: str
    title: str
    created_at: str
    message_count: int


@router.post("/sessions", response_model=list[SessionInfo])
async def list_sessions(request: SessionsRequest) -> list[SessionInfo]:
    """List all chat sessions for a user, with title from first message.

    Returns sessions ordered by most recent first.
    """
    if not request.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required.")

    from app.db.mongodb import conversations_collection

    collection = conversations_collection()

    # Aggregate to get distinct sessions with first message and count
    pipeline = [
        {"$match": {"user_id": request.user_id}},
        {"$sort": {"timestamp": 1}},
        {"$group": {
            "_id": "$session_id",
            "first_message": {"$first": "$content"},
            "first_role": {"$first": "$role"},
            "created_at": {"$first": "$timestamp"},
            "message_count": {"$sum": 1},
        }},
        {"$sort": {"created_at": -1}},
        {"$limit": 50},
    ]

    sessions: list[SessionInfo] = []
    async for doc in collection.aggregate(pipeline):
        # Use first user message as title, fallback to first message
        title = doc["first_message"]
        if len(title) > 60:
            title = title[:57] + "..."

        sessions.append(SessionInfo(
            session_id=doc["_id"],
            title=title,
            created_at=doc["created_at"].isoformat() if hasattr(doc["created_at"], "isoformat") else str(doc["created_at"]),
            message_count=doc["message_count"],
        ))

    return sessions

