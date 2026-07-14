"""
Memory Extraction LangGraph — detect → score → store pipeline.

Runs ASYNCHRONOUSLY after the response is sent to the user,
so it never adds latency to the chat response.

StateGraph nodes:
  detect_memory → score_importance → store_memory
  (dedup and conflict are handled internally by store_memory)
"""

import logging
from typing import TypedDict

from langgraph.graph import StateGraph, END

from app.services.memory_detector import detect_memories
from app.services.importance_scorer import score_memories
from app.services.memory_store import store_memory
from app.services.conversation_service import get_recent_turns, get_full_session_text
from app.schemas.memory import ExtractedMemory

logger = logging.getLogger(__name__)


class MemoryExtractionState(TypedDict):
    """State flowing through the memory extraction graph."""

    user_id: str
    session_id: str
    recent_turns: list[dict[str, str]]
    conversation_text: str
    extracted_memories: list[ExtractedMemory]
    scored_memories: list[tuple[ExtractedMemory, int]]  # pyrefly: ignore
    store_results: list[dict[str, str]]
    error: str | None


async def detect_node(state: MemoryExtractionState) -> dict:  # pyrefly: ignore
    """LangGraph node: Run the two-pass memory detector."""
    try:
        result = await detect_memories(
            conversation_text=state["conversation_text"],
            recent_turns=state["recent_turns"],
        )

        if result.nothing_to_extract:
            logger.info("Detect node: nothing to extract.")
            return {"extracted_memories": [], "error": None}

        logger.info("Detect node: %d memories extracted.", len(result.memories))
        return {"extracted_memories": result.memories, "error": None}

    except Exception as e:
        logger.error("Detect node failed: %s", e)
        return {"extracted_memories": [], "error": str(e)}


async def score_node(state: MemoryExtractionState) -> dict:  # pyrefly: ignore
    """LangGraph node: Score extracted memories for importance."""
    if not state["extracted_memories"]:
        return {"scored_memories": [], "error": None}

    try:
        scored = await score_memories(state["extracted_memories"])
        logger.info("Score node: %d memories scored above threshold.", len(scored))
        return {"scored_memories": scored, "error": None}

    except Exception as e:
        logger.error("Score node failed: %s", e)
        return {"scored_memories": [], "error": str(e)}


async def store_node(state: MemoryExtractionState) -> dict:  # pyrefly: ignore
    """LangGraph node: Store scored memories to appropriate backends."""
    if not state["scored_memories"]:
        return {"store_results": [], "error": None}

    results: list[dict[str, str]] = []

    for memory, importance in state["scored_memories"]:
        try:
            result = await store_memory(
                user_id=state["user_id"],
                memory=memory,
                importance_score=importance,
                session_id=state["session_id"],
            )
            results.append(result)
            logger.info(
                "Store node: %s → %s", result["type"], result["action"]
            )
        except Exception as e:
            logger.error(
                "Store node failed for '%s': %s", memory.content[:40], e
            )
            results.append({"type": memory.type, "action": "error", "error": str(e)})

    return {"store_results": results, "error": None}


def should_continue_to_score(state: MemoryExtractionState) -> str:
    """Conditional edge: skip scoring if no memories extracted."""
    if state.get("extracted_memories"):
        return "score_importance"
    return END


def should_continue_to_store(state: MemoryExtractionState) -> str:
    """Conditional edge: skip storage if no memories scored."""
    if state.get("scored_memories"):
        return "store_memory"
    return END


def build_memory_extraction_graph() -> StateGraph:
    """Build the memory extraction LangGraph."""
    graph = StateGraph(MemoryExtractionState)

    # Add nodes
    graph.add_node("detect_memory", detect_node)
    graph.add_node("score_importance", score_node)
    graph.add_node("store_memory", store_node)

    # Set entry point
    graph.set_entry_point("detect_memory")

    # Add conditional edges
    graph.add_conditional_edges(
        "detect_memory",
        should_continue_to_score,
        {
            "score_importance": "score_importance",
            END: END,
        },
    )
    graph.add_conditional_edges(
        "score_importance",
        should_continue_to_store,
        {
            "store_memory": "store_memory",
            END: END,
        },
    )
    graph.add_edge("store_memory", END)

    return graph


# Compiled graph (singleton)
_compiled_graph = None


def get_memory_extraction_graph():  # pyrefly: ignore
    """Get the compiled memory extraction graph."""
    global _compiled_graph
    if _compiled_graph is None:
        graph = build_memory_extraction_graph()
        _compiled_graph = graph.compile()
    return _compiled_graph


async def run_memory_extraction(
    user_id: str,
    session_id: str,
) -> list[dict[str, str]]:
    """Run the full memory extraction pipeline for a conversation.

    This should be called ASYNCHRONOUSLY after the response is sent.

    Args:
        user_id: Owner user ID.
        session_id: Session to extract memories from.

    Returns:
        List of store results.
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    # Get recent conversation turns
    recent_turns = await get_recent_turns(user_id, session_id, limit=6)
    conversation_text = await get_full_session_text(user_id, session_id)

    if not recent_turns:
        logger.info("No conversation turns to extract from.")
        return []

    # Run the graph
    compiled = get_memory_extraction_graph()
    initial_state: MemoryExtractionState = {
        "user_id": user_id,
        "session_id": session_id,
        "recent_turns": recent_turns,
        "conversation_text": conversation_text,
        "extracted_memories": [],
        "scored_memories": [],
        "store_results": [],
        "error": None,
    }

    result = await compiled.ainvoke(initial_state)
    store_results = result.get("store_results", [])

    logger.info(
        "Memory extraction complete for user %s, session %s: %d memories processed.",
        user_id, session_id, len(store_results),
    )
    return store_results
