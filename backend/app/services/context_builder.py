"""
Context Builder — assembles a structured context block for the LLM.

Order of priority (highest first):
  1. User profile (name, preferences)
  2. Active goals
  3. Relevant semantic facts (from Neo4j)
  4. Relevant episodic memories (from Qdrant)
  5. Last N raw conversation turns (from MongoDB)

Truncates lowest-priority sections first if over the token budget.
"""

import logging

from app.config import get_settings

logger = logging.getLogger(__name__)

# Rough token estimation: ~4 chars per token for English text
CHARS_PER_TOKEN = 4


def _estimate_tokens(text: str) -> int:
    """Rough token count estimation."""
    return len(text) // CHARS_PER_TOKEN


def _format_profile(profile: dict[str, object] | None) -> str:
    """Format user profile into a context block."""
    if not profile:
        return ""

    lines: list[str] = ["## User Profile"]
    if profile.get("name"):
        lines.append(f"- Name: {profile['name']}")
    if profile.get("preferences"):
        prefs = profile["preferences"]
        if isinstance(prefs, dict):
            for k, v in prefs.items():
                lines.append(f"- Preference ({k}): {v}")
    if profile.get("traits"):
        traits = profile["traits"]
        if isinstance(traits, list) and traits:
            lines.append(f"- Traits: {', '.join(str(t) for t in traits)}")

    return "\n".join(lines) if len(lines) > 1 else ""


def _format_goals(goals: list[dict[str, object]]) -> str:
    """Format active goals into a context block."""
    if not goals:
        return ""

    lines: list[str] = ["## Active Goals"]
    for g in goals:
        desc = g.get("description", "")
        priority = g.get("priority", "?")
        lines.append(f"- [{priority}/10] {desc}")

    return "\n".join(lines)


def _format_semantic_facts(facts: list[dict[str, object]]) -> str:
    """Format semantic facts into a context block."""
    if not facts:
        return ""

    lines: list[str] = ["## Known Facts"]
    for f in facts:
        subj = f.get("subject", "?")
        pred = f.get("predicate", "?")
        obj = f.get("object", "?")
        lines.append(f"- {subj} → {pred} → {obj}")

    return "\n".join(lines)


def _format_episodic_memories(memories: list[dict[str, object]]) -> str:
    """Format episodic memories into a context block."""
    if not memories:
        return ""

    lines: list[str] = ["## Relevant Memories"]
    for m in memories:
        content = m.get("content", "")
        score = m.get("final_score", "?")
        lines.append(f"- {content} (relevance: {score})")

    return "\n".join(lines)


def _format_conversation_turns(turns: list[dict[str, str]]) -> str:
    """Format recent conversation turns into a context block."""
    if not turns:
        return ""

    lines: list[str] = ["## Recent Conversation"]
    for t in turns:
        role = "User" if t["role"] == "user" else "Assistant"
        lines.append(f"{role}: {t['content']}")

    return "\n".join(lines)


def build_context(
    profile: dict[str, object] | None,
    goals: list[dict[str, object]],
    semantic_facts: list[dict[str, object]],
    episodic_memories: list[dict[str, object]],
    conversation_turns: list[dict[str, str]],
    token_budget: int | None = None,
) -> str:
    """Assemble the final context block for the LLM.

    Args:
        profile: User profile dict (from MongoDB).
        goals: Active goals list (from MongoDB).
        semantic_facts: Semantic facts list (from Neo4j).
        episodic_memories: Episodic memories list (from Qdrant).
        conversation_turns: Recent conversation turns (from MongoDB).
        token_budget: Max tokens for context. Uses config default if None.

    Returns:
        Formatted context string, truncated to fit budget.
    """
    settings = get_settings()
    budget = token_budget or settings.CONTEXT_TOKEN_BUDGET

    # Build sections in priority order (highest priority first)
    sections = [
        ("profile", _format_profile(profile)),
        ("goals", _format_goals(goals)),
        ("semantic", _format_semantic_facts(semantic_facts)),
        ("episodic", _format_episodic_memories(episodic_memories)),
        ("conversation", _format_conversation_turns(conversation_turns)),
    ]

    # Start with all sections, remove lowest-priority first if over budget
    # Priority order for truncation (first to remove): episodic, semantic, goals, profile
    truncation_order = ["episodic", "semantic", "goals", "profile", "conversation"]

    included_sections: list[str] = [text for _, text in sections if text]
    context = "\n\n".join(included_sections)

    if _estimate_tokens(context) <= budget:
        logger.debug(
            "Context built: ~%d tokens (budget: %d)",
            _estimate_tokens(context),
            budget,
        )
        return context

    # Need to truncate — remove sections from lowest priority
    section_map = {name: text for name, text in sections if text}
    for section_name in truncation_order:
        if section_name in section_map:
            del section_map[section_name]

            # Rebuild and check
            remaining = [
                text for name, text in sections
                if text and name in section_map
            ]
            context = "\n\n".join(remaining)

            if _estimate_tokens(context) <= budget:
                logger.info(
                    "Context truncated (removed '%s'): ~%d tokens",
                    section_name,
                    _estimate_tokens(context),
                )
                return context

    # If still over budget after removing all optional sections,
    # hard-truncate the remaining text
    max_chars = budget * CHARS_PER_TOKEN
    context = context[:max_chars]
    logger.warning(
        "Context hard-truncated to %d chars (~%d tokens)",
        max_chars,
        budget,
    )
    return context


def build_system_prompt(context: str) -> str:
    """Build the full system prompt including memory context.

    Args:
        context: The assembled context block from build_context().

    Returns:
        Complete system prompt for the LLM.
    """
    base_prompt = (
        "You are MemoraeAI, a helpful AI assistant with persistent memory. "
        "You remember facts, preferences, goals, and past interactions with the user. "
        "Use the context below to personalize your responses. "
        "Be warm, helpful, and reference relevant memories naturally — "
        "don't explicitly say 'I remember that you said...' unless asked. "
        "If something contradicts your memory, gently ask for clarification.\n\n"
    )

    if context:
        return f"{base_prompt}--- Memory Context ---\n{context}\n--- End Context ---"
    else:
        return base_prompt
