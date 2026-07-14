"""
Response Generation LangGraph — retrieve → build_context → call_llm.

This is the SYNCHRONOUS path triggered per user message.
It retrieves relevant memories, builds context, and generates a response.
"""

import logging
from typing import TypedDict

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

from app.config import get_settings
from app.services.retriever import retrieve_all_context
from app.services.context_builder import build_context, build_system_prompt
from app.services.conversation_service import get_recent_turns

logger = logging.getLogger(__name__)


class ResponseState(TypedDict):
    """State flowing through the response generation graph."""

    user_id: str
    session_id: str
    user_message: str
    retrieved_context: dict[str, object]
    context_string: str
    system_prompt: str
    conversation_turns: list[dict[str, str]]
    response: str
    error: str | None


async def retrieve_node(state: ResponseState) -> dict:  # pyrefly: ignore
    """LangGraph node: Retrieve relevant memories from all backends."""
    try:
        context = await retrieve_all_context(
            user_id=state["user_id"],
            query=state["user_message"],
        )
        turns = await get_recent_turns(
            user_id=state["user_id"],
            session_id=state["session_id"],
            limit=6,
        )
        logger.info(
            "Retrieve node: episodic=%d, semantic=%d, has_profile=%s, goals=%d",
            len(context.get("episodic", [])),  # pyrefly: ignore
            len(context.get("semantic", [])),  # pyrefly: ignore
            context.get("profile") is not None,
            len(context.get("goals", [])),  # pyrefly: ignore
        )
        return {
            "retrieved_context": context,
            "conversation_turns": turns,
            "error": None,
        }
    except Exception as e:
        logger.error("Retrieve node failed: %s", e)
        return {
            "retrieved_context": {},
            "conversation_turns": [],
            "error": str(e),
        }


async def build_context_node(state: ResponseState) -> dict:  # pyrefly: ignore
    """LangGraph node: Build structured context string from retrieved data."""
    try:
        ctx = state.get("retrieved_context", {})
        context_str = build_context(
            profile=ctx.get("profile"),  # pyrefly: ignore
            goals=ctx.get("goals", []),  # pyrefly: ignore
            semantic_facts=ctx.get("semantic", []),  # pyrefly: ignore
            episodic_memories=ctx.get("episodic", []),  # pyrefly: ignore
            conversation_turns=state.get("conversation_turns", []),
        )
        system_prompt = build_system_prompt(context_str)

        logger.debug("Context built: %d chars", len(context_str))
        return {
            "context_string": context_str,
            "system_prompt": system_prompt,
            "error": None,
        }
    except Exception as e:
        logger.error("Build context node failed: %s", e)
        return {
            "context_string": "",
            "system_prompt": build_system_prompt(""),
            "error": str(e),
        }


async def call_llm_node(state: ResponseState) -> dict:  # pyrefly: ignore
    """LangGraph node: Generate response using Mistral with memory context."""
    settings = get_settings()

    try:
        llm = ChatMistralAI(
            model=settings.REASONING_MODEL,
            api_key=settings.MISTRAL_API_KEY,
            temperature=0.7,
            max_tokens=1000,
        )

        messages = [
            SystemMessage(content=state["system_prompt"]),
            HumanMessage(content=state["user_message"]),
        ]

        response = await llm.ainvoke(messages)
        response_text = response.content if hasattr(response, 'content') else str(response)

        logger.info("LLM response generated: %d chars", len(str(response_text)))
        return {"response": str(response_text), "error": None}

    except Exception as e:
        logger.error("Call LLM node failed: %s", e)
        return {
            "response": "I'm sorry, I encountered an error generating a response. Please try again.",
            "error": str(e),
        }


def build_response_graph() -> StateGraph:
    """Build the response generation LangGraph."""
    graph = StateGraph(ResponseState)

    # Add nodes
    graph.add_node("retrieve_context", retrieve_node)
    graph.add_node("build_context", build_context_node)
    graph.add_node("call_llm", call_llm_node)

    # Linear pipeline
    graph.set_entry_point("retrieve_context")
    graph.add_edge("retrieve_context", "build_context")
    graph.add_edge("build_context", "call_llm")
    graph.add_edge("call_llm", END)

    return graph


# Compiled graph (singleton)
_compiled_graph = None


def get_response_graph():  # pyrefly: ignore
    """Get the compiled response generation graph."""
    global _compiled_graph
    if _compiled_graph is None:
        graph = build_response_graph()
        _compiled_graph = graph.compile()
    return _compiled_graph


async def generate_response(
    user_id: str,
    session_id: str,
    user_message: str,
) -> str:
    """Generate an LLM response with full memory context.

    Args:
        user_id: Owner user ID.
        session_id: Current session ID.
        user_message: The user's message.

    Returns:
        The generated response text.
    """
    assert user_id and user_id.strip(), "user_id MUST be provided."

    compiled = get_response_graph()
    initial_state: ResponseState = {
        "user_id": user_id,
        "session_id": session_id,
        "user_message": user_message,
        "retrieved_context": {},
        "context_string": "",
        "system_prompt": "",
        "conversation_turns": [],
        "response": "",
        "error": None,
    }

    result = await compiled.ainvoke(initial_state)
    return result.get("response", "I'm sorry, I couldn't generate a response.")
