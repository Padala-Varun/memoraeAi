"""
Hard Forget — standalone background cleanup script.

Run independently of the main server (cron job or manual):
  python -m app.scripts.hard_forget

Deletes:
  - Qdrant points: importance < 3 AND last_accessed > 30 days
  - Neo4j relationships: status=outdated AND outdated_at > 60 days

Logs every deletion to MongoDB memory_audit_log before removing.
"""

import asyncio
import logging
import sys

# Setup logging for standalone execution
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("hard_forget")


async def main(dry_run: bool = False) -> None:
    """Run the hard forget cleanup across all backends."""
    from app.services.forgetting import hard_forget_episodic, hard_forget_semantic

    mode = "DRY RUN" if dry_run else "LIVE"
    logger.info("=" * 60)
    logger.info("Hard Forget Cleanup — %s MODE", mode)
    logger.info("=" * 60)

    # Episodic cleanup (Qdrant)
    logger.info("--- Episodic Memory Cleanup (Qdrant) ---")
    episodic_count = await hard_forget_episodic(dry_run=dry_run)
    logger.info("Episodic: %d items %s.", episodic_count, "would be deleted" if dry_run else "deleted")

    # Semantic cleanup (Neo4j)
    logger.info("--- Semantic Memory Cleanup (Neo4j) ---")
    semantic_count = await hard_forget_semantic(dry_run=dry_run)
    logger.info("Semantic: %d items %s.", semantic_count, "would be deleted" if dry_run else "deleted")

    logger.info("=" * 60)
    logger.info("Cleanup complete. Total: %d items.", episodic_count + semantic_count)
    logger.info("=" * 60)


if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv
    asyncio.run(main(dry_run=dry_run))
