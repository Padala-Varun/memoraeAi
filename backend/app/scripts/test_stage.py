"""
Test script for the Memory Pipeline — validates each stage with
example conversations covering:
  1. A new fact (should be stored)
  2. A duplicate fact (should be deduplicated)
  3. A contradicting fact (should trigger conflict resolution)
  4. Irrelevant small talk (should NOT be stored)

Run from backend directory:
  python -m app.scripts.test_stage
"""

import asyncio
import logging
import json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("test_stage")


# ── Test Conversations ──

TEST_CONVERSATIONS = [
    {
        "name": "1. New Fact — should extract and store",
        "turns": [
            {"role": "user", "content": "Hi, my name is Varun and I work as a machine learning engineer at Google."},
            {"role": "assistant", "content": "Nice to meet you, Varun! That's exciting — ML engineering at Google must involve some fascinating projects."},
        ],
        "expect": "Should extract: name=Varun, job=ML engineer, company=Google",
    },
    {
        "name": "2. Duplicate Fact — should deduplicate",
        "turns": [
            {"role": "user", "content": "As I mentioned before, I'm a machine learning engineer at Google."},
            {"role": "assistant", "content": "Yes, I remember! How's work going?"},
        ],
        "expect": "Should detect duplicate and update existing memory instead of creating new one",
    },
    {
        "name": "3. Contradicting Fact — should trigger conflict",
        "turns": [
            {"role": "user", "content": "Actually, I recently switched jobs. I now work at OpenAI as a research scientist."},
            {"role": "assistant", "content": "Congratulations on the move! Research at OpenAI sounds amazing."},
        ],
        "expect": "Should mark old fact (works at Google) as outdated and create new fact (works at OpenAI)",
    },
    {
        "name": "4. Irrelevant Small Talk — should NOT store",
        "turns": [
            {"role": "user", "content": "Hey, what's up? How are you doing today?"},
            {"role": "assistant", "content": "I'm doing great, thanks for asking! How can I help you today?"},
            {"role": "user", "content": "Nothing much, just checking in. Thanks!"},
            {"role": "assistant", "content": "No problem! Feel free to reach out anytime."},
        ],
        "expect": "Should return nothing_to_extract=true — no memories stored",
    },
]


async def test_memory_detector() -> None:
    """Test the memory detector on all example conversations."""
    from app.services.memory_detector import detect_memories

    logger.info("=" * 60)
    logger.info("Testing Memory Detector")
    logger.info("=" * 60)

    for test in TEST_CONVERSATIONS:
        logger.info("\n--- %s ---", test["name"])
        logger.info("Expected: %s", test["expect"])

        # Build conversation text
        conv_text = "\n".join(
            f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
            for t in test["turns"]
        )

        result = await detect_memories(
            conversation_text=conv_text,
            recent_turns=test["turns"],
        )

        logger.info("Result: nothing_to_extract=%s", result.nothing_to_extract)
        if result.memories:
            for i, mem in enumerate(result.memories):
                logger.info(
                    "  [%d] type=%s confidence=%.2f content='%s'",
                    i, mem.type, mem.confidence, mem.content[:60],
                )
                if mem.subject:
                    logger.info(
                        "       triple=(%s, %s, %s)",
                        mem.subject, mem.predicate, mem.object,
                    )
                logger.info("       source_quote='%s'", mem.source_quote[:60])
        else:
            logger.info("  (no memories extracted)")

        logger.info("")


async def test_importance_scorer() -> None:
    """Test the importance scorer with sample memories."""
    from app.services.importance_scorer import score_memories
    from app.schemas.memory import ExtractedMemory

    logger.info("=" * 60)
    logger.info("Testing Importance Scorer")
    logger.info("=" * 60)

    test_memories = [
        ExtractedMemory(
            type="semantic_fact",
            content="User's name is Varun",
            source_quote="my name is Varun",
            confidence=0.95,
            subject="user",
            predicate="name",
            object="Varun",
        ),
        ExtractedMemory(
            type="episodic",
            content="User mentioned it's raining today",
            source_quote="it's raining today",
            confidence=0.7,
        ),
        ExtractedMemory(
            type="semantic_fact",
            content="User is allergic to peanuts",
            source_quote="I'm allergic to peanuts",
            confidence=0.9,
            subject="user",
            predicate="allergy",
            object="peanuts",
        ),
        ExtractedMemory(
            type="goal",
            content="User wants to learn Rust programming",
            source_quote="I want to learn Rust",
            confidence=0.85,
        ),
    ]

    scored = await score_memories(test_memories)

    for mem, score in scored:
        logger.info(
            "  Score=%d type=%s content='%s'",
            score, mem.type, mem.content[:50],
        )

    logger.info("Passed threshold: %d/%d", len(scored), len(test_memories))


async def test_full_pipeline() -> None:
    """Test the full pipeline with user creation, chat, and memory extraction."""
    from app.services.user_service import get_or_create_user
    from app.services.conversation_service import store_message
    from app.graphs.memory_extraction import run_memory_extraction

    logger.info("=" * 60)
    logger.info("Testing Full Pipeline (user → chat → extract)")
    logger.info("=" * 60)

    # Create test user
    user_id = await get_or_create_user("test_pipeline_user")
    session_id = "test-session-001"

    # Store test messages
    test_messages = [
        ("user", "Hi! I'm Varun, I'm 25 years old and I love playing chess."),
        ("assistant", "Nice to meet you, Varun! Chess is a great game. Do you play competitively?"),
        ("user", "Yes, I'm rated around 1800 ELO. I also want to start learning Go (the board game)."),
        ("assistant", "That's a solid rating! Go is fascinating — it has very different strategic elements from chess."),
    ]

    for role, content in test_messages:
        await store_message(user_id, session_id, role, content)

    # Run memory extraction
    results = await run_memory_extraction(user_id, session_id)

    logger.info("Pipeline results:")
    for r in results:
        logger.info("  %s → %s", r.get("type"), r.get("action"))

    logger.info("Full pipeline test complete.")


async def main() -> None:
    """Run all tests."""
    logger.info("MemoraeAI — Memory Pipeline Test Suite")
    logger.info("=" * 60)

    # Test 1: Memory Detector
    await test_memory_detector()

    # Test 2: Importance Scorer
    await test_importance_scorer()

    # Test 3: Full Pipeline
    await test_full_pipeline()

    logger.info("\n" + "=" * 60)
    logger.info("All tests complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
