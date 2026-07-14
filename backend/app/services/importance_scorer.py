"""
Importance Scorer — LLM-based scoring of extracted memories (1-10).

Provides an explicit scoring rubric with calibration examples to ensure
consistent scoring. Memories scoring below MIN_IMPORTANCE_SCORE (3) are
discarded and not stored.
"""

import logging
from typing import Literal

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from app.config import get_settings
from app.schemas.memory import ExtractedMemory

logger = logging.getLogger(__name__)


class ScoredMemory(BaseModel):
    """Output schema for a single scored memory."""

    index: int = Field(..., description="Index of the memory being scored.")
    score: int = Field(..., ge=1, le=10, description="Importance score 1-10.")
    reasoning: str = Field(..., description="Brief rationale for the score.")


class ImportanceScores(BaseModel):
    """Batch output from the importance scorer."""

    scores: list[ScoredMemory] = Field(default_factory=list)


SCORING_SYSTEM_PROMPT = """You are an importance scorer for a personal AI memory system. Score each extracted memory from 1-10 based on how valuable it is to remember for future conversations.

## Scoring Rubric:

**1-2 (Trivial):** Generic small talk, temporary states, or information with no future usefulness.
- Example (score 2): "User mentioned it's raining today" — weather is transient, not personally relevant.

**3-4 (Low):** Mildly interesting but unlikely to be referenced again. Context-dependent, low specificity.
- Example (score 3): "User said they had coffee this morning" — routine action, low future relevance.

**5-6 (Moderate):** Useful personal information that could inform future interactions. Has some specificity.
- Example (score 5): "User prefers email over phone calls" — useful preference, moderate specificity.
- Example (score 6): "User is learning Python" — relevant skill/interest, good future usefulness.

**7-8 (Important):** Significant personal facts, clear preferences, or meaningful life events.
- Example (score 7): "User works as a data scientist at Google" — career info, highly useful context.
- Example (score 8): "User's mother was recently diagnosed with diabetes" — emotionally significant, medically relevant.

**9-10 (Critical):** Core identity information, major life events, strong preferences, or explicit goals.
- Example (score 9): "User is allergic to penicillin" — safety-critical medical information.
- Example (score 10): "User said they are getting married next month" — major life milestone.

## Criteria (weighted):
1. **Personal relevance** (30%): How directly does this relate to the user personally?
2. **Specificity** (25%): Is this concrete and detailed, or vague and generic?
3. **Future usefulness** (25%): How likely is this to be relevant in future conversations?
4. **Emotional weight** (20%): Does this carry emotional significance?

Score each memory independently. Be calibrated — most memories should fall in the 4-7 range.
"""


async def score_memories(
    memories: list[ExtractedMemory],
) -> list[tuple[ExtractedMemory, int]]:
    """Score a list of extracted memories for importance.

    Args:
        memories: List of memories to score.

    Returns:
        List of (memory, score) tuples, filtered to only include
        memories above the minimum importance threshold.
    """
    if not memories:
        return []

    settings = get_settings()
    llm = ChatMistralAI(
        model=settings.REASONING_MODEL,
        api_key=settings.MISTRAL_API_KEY,
        temperature=0.0,
        max_tokens=1500,
    )
    structured_llm = llm.with_structured_output(ImportanceScores)

    # Format memories for scoring
    memory_descriptions = "\n".join(
        f"[{i}] type={m.type}, content=\"{m.content}\""
        for i, m in enumerate(memories)
    )

    try:
        result: ImportanceScores = await structured_llm.ainvoke([
            SystemMessage(content=SCORING_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Score these extracted memories:\n\n{memory_descriptions}"
            ),
        ])
    except Exception as e:
        logger.error("Importance Scorer failed: %s", e)
        # Default to score 5 if LLM fails — don't lose memories due to scorer error
        return [(m, 5) for m in memories]

    # Map scores back to memories
    score_map: dict[int, int] = {}
    for scored in result.scores:
        if 0 <= scored.index < len(memories):
            score_map[scored.index] = scored.score
            logger.debug(
                "Scored [%d] = %d: %s — %s",
                scored.index,
                scored.score,
                memories[scored.index].content[:50],
                scored.reasoning[:50],
            )

    # Filter by minimum importance threshold
    min_score = settings.MIN_IMPORTANCE_SCORE
    scored_memories: list[tuple[ExtractedMemory, int]] = []

    for i, mem in enumerate(memories):
        score = score_map.get(i, 5)  # Default to 5 if not scored
        if score >= min_score:
            scored_memories.append((mem, score))
        else:
            logger.info(
                "Discarded (importance %d < %d): %s",
                score,
                min_score,
                mem.content[:60],
            )

    logger.info(
        "Importance Scorer: %d/%d memories passed threshold (>= %d).",
        len(scored_memories),
        len(memories),
        min_score,
    )

    return scored_memories
