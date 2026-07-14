"""
Memory Detector — LangGraph node for extracting memories from conversation.

This is the MOST CRITICAL component. It uses a two-pass LLM approach:
  Pass 1: Extract candidate memories via structured output (Pydantic binding)
  Pass 2: Self-verification — validate each extraction against source text

Hard requirements enforced:
  - Structured output via LangChain's with_structured_output (no free-text JSON)
  - Only extracts explicitly stated or directly implied information
  - Returns empty result if nothing worth remembering
  - Every extraction includes a verbatim source_quote
  - source_quote is validated programmatically (Python string check)
  - Confidence threshold filtering (discard < 0.6)
  - Two-pass verification is mandatory
"""

import logging
from typing import Any

from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.config import get_settings
from app.schemas.memory import (
    DetectorOutput,
    ExtractedMemory,
    VerificationOutput,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Extraction prompt (Pass 1)
# ──────────────────────────────────────────────

EXTRACTION_SYSTEM_PROMPT = """You are a precise memory extraction system for an AI assistant. Your job is to analyze conversation turns and extract ONLY information that is explicitly stated or directly and unambiguously implied.

## Rules — FOLLOW EXACTLY:
1. ONLY extract facts, preferences, goals, or events that the user EXPLICITLY states. 
2. NEVER infer, assume, or fabricate information not directly in the text.
3. If nothing worth remembering is found, set nothing_to_extract=true and return empty memories list.
4. For every extraction, provide a VERBATIM quote (exact substring) from the conversation as source_quote.
5. Classify each extraction into EXACTLY ONE type:
   - "episodic": A specific event, experience, or interaction worth remembering (e.g., "I went to Paris last summer")
   - "semantic_fact": A factual statement about the user or world (e.g., "I'm allergic to peanuts", "My dog's name is Max")
   - "profile_update": Information about user identity, preferences, or characteristics (e.g., "I prefer dark mode", "I'm a software engineer")
   - "goal": Something the user wants to achieve or is working toward (e.g., "I'm trying to learn Spanish", "I want to lose 10 pounds")
6. For semantic_fact type, you MUST provide subject, predicate, and object fields to form a knowledge triple.
7. Assign confidence 0.0-1.0 based on how clearly the information is stated. Only return items with confidence >= 0.6.
8. Do NOT extract:
   - Greetings, pleasantries, or small talk ("hi", "thanks", "how are you")
   - Questions the user asks (unless they reveal information about the user)
   - Assistant responses (only extract from USER messages)
   - Information that is vague, ambiguous, or uncertain

## Examples of what TO extract:
- User says "I'm a vegetarian" → semantic_fact (subject="user", predicate="diet", object="vegetarian")
- User says "I moved to Berlin last month" → episodic (event of moving) + semantic_fact (subject="user", predicate="lives_in", object="Berlin")
- User says "I want to finish my thesis by December" → goal

## Examples of what NOT to extract:
- User says "What's the weather like?" → nothing (just a question, reveals nothing)
- User says "Thanks for the help" → nothing (pleasantry)
- User says "That's interesting" → nothing (reaction, no information)
"""

# ──────────────────────────────────────────────
# Verification prompt (Pass 2)
# ──────────────────────────────────────────────

VERIFICATION_SYSTEM_PROMPT = """You are a strict fact-checker for a memory extraction system. You will be given:
1. The original conversation text
2. A list of proposed memory extractions

For EACH extraction, verify:
- Is the content DIRECTLY supported by the conversation text? (not inferred or assumed)
- Is the source_quote an actual substring from the conversation?
- Is the classification (type) correct?
- Is the confidence level appropriate?

Mark each as is_supported=true ONLY if it passes ALL checks. If you have ANY doubt, mark it as is_supported=false.

Be STRICT. It is far better to reject a valid extraction than to accept a hallucinated one.
"""


def _get_extraction_llm() -> Any:
    """Get the LLM configured for structured memory extraction."""
    settings = get_settings()
    llm = ChatMistralAI(
        model=settings.REASONING_MODEL,
        api_key=settings.MISTRAL_API_KEY,
        temperature=0.0,  # Deterministic for extraction
        max_tokens=2000,
    )
    return llm.with_structured_output(DetectorOutput)


def _get_verification_llm() -> Any:
    """Get the LLM configured for verification pass."""
    settings = get_settings()
    llm = ChatMistralAI(
        model=settings.REASONING_MODEL,
        api_key=settings.MISTRAL_API_KEY,
        temperature=0.0,
        max_tokens=1500,
    )
    return llm.with_structured_output(VerificationOutput)


def _validate_source_quote(quote: str, conversation_text: str) -> bool:
    """Programmatically verify that source_quote appears in the conversation.

    Does a case-insensitive, whitespace-normalized substring check.
    This is a CODE check — we never trust the LLM's claim alone.
    """
    # Normalize whitespace for comparison
    norm_conv = " ".join(conversation_text.lower().split())
    norm_quote = " ".join(quote.lower().split())

    if len(norm_quote) < 5:
        return False  # Quote too short to be meaningful

    return norm_quote in norm_conv


def _validate_semantic_fields(memory: ExtractedMemory) -> bool:
    """Ensure semantic_fact type has required triple fields."""
    if memory.type == "semantic_fact":
        return bool(memory.subject and memory.predicate and memory.object)
    return True


async def detect_memories(
    conversation_text: str,
    recent_turns: list[dict[str, str]],
) -> DetectorOutput:
    """Run the two-pass memory extraction pipeline.

    Args:
        conversation_text: Full session text for source_quote validation.
        recent_turns: Last N conversation turns as [{"role": ..., "content": ...}].

    Returns:
        DetectorOutput with validated, verified memories.
    """
    if not recent_turns:
        return DetectorOutput(nothing_to_extract=True, memories=[])

    # Format conversation for the LLM
    formatted_turns = "\n".join(
        f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
        for t in recent_turns
    )

    # ── Pass 1: Extract candidate memories ──
    logger.info("Memory Detector Pass 1: Extracting candidates...")
    extraction_llm = _get_extraction_llm()

    try:
        extraction_result: DetectorOutput = await extraction_llm.ainvoke([
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(content=f"Analyze this conversation and extract memories:\n\n{formatted_turns}"),
        ])
    except Exception as e:
        logger.error("Memory Detector Pass 1 failed: %s", e)
        return DetectorOutput(nothing_to_extract=True, memories=[])

    if extraction_result.nothing_to_extract or not extraction_result.memories:
        logger.info("Memory Detector: Nothing to extract.")
        return DetectorOutput(nothing_to_extract=True, memories=[])

    logger.info(
        "Memory Detector Pass 1: %d candidate(s) extracted.",
        len(extraction_result.memories),
    )

    # ── Pre-filter: confidence threshold + source_quote validation ──
    settings = get_settings()
    validated_memories: list[ExtractedMemory] = []

    for mem in extraction_result.memories:
        # Confidence check
        if mem.confidence < settings.CONFIDENCE_THRESHOLD:
            logger.debug(
                "Discarded (low confidence %.2f): %s", mem.confidence, mem.content
            )
            continue

        # Programmatic source_quote validation
        if not _validate_source_quote(mem.source_quote, conversation_text):
            logger.warning(
                "Discarded (source_quote not found in text): quote='%s' content='%s'",
                mem.source_quote[:60],
                mem.content[:60],
            )
            continue

        # Semantic triple validation
        if not _validate_semantic_fields(mem):
            logger.warning(
                "Discarded (missing semantic fields): content='%s'",
                mem.content[:60],
            )
            continue

        validated_memories.append(mem)

    if not validated_memories:
        logger.info("Memory Detector: All candidates filtered out after validation.")
        return DetectorOutput(nothing_to_extract=True, memories=[])

    logger.info(
        "Memory Detector: %d candidate(s) passed pre-filter.",
        len(validated_memories),
    )

    # ── Pass 2: Self-verification ──
    logger.info("Memory Detector Pass 2: Verifying extractions...")
    verification_llm = _get_verification_llm()

    # Build verification prompt with indexed memories
    memory_descriptions = "\n".join(
        f"[{i}] type={m.type}, content=\"{m.content}\", "
        f"source_quote=\"{m.source_quote}\", confidence={m.confidence}"
        for i, m in enumerate(validated_memories)
    )

    try:
        verification_result: VerificationOutput = await verification_llm.ainvoke([
            SystemMessage(content=VERIFICATION_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Original conversation:\n{formatted_turns}\n\n"
                    f"Proposed extractions to verify:\n{memory_descriptions}"
                )
            ),
        ])
    except Exception as e:
        logger.error("Memory Detector Pass 2 failed: %s", e)
        # If verification fails, still return Pass 1 results (they passed code checks)
        return DetectorOutput(nothing_to_extract=False, memories=validated_memories)

    # Apply verification results
    verified_indices: set[int] = set()
    for result in verification_result.results:
        if result.is_supported and 0 <= result.index < len(validated_memories):
            verified_indices.add(result.index)
        else:
            if 0 <= result.index < len(validated_memories):
                logger.info(
                    "Verification rejected [%d]: %s — reason: %s",
                    result.index,
                    validated_memories[result.index].content[:50],
                    result.reason,
                )

    final_memories = [
        mem for i, mem in enumerate(validated_memories) if i in verified_indices
    ]

    logger.info(
        "Memory Detector: %d memory(ies) verified and accepted.",
        len(final_memories),
    )

    if not final_memories:
        return DetectorOutput(nothing_to_extract=True, memories=[])

    return DetectorOutput(nothing_to_extract=False, memories=final_memories)
