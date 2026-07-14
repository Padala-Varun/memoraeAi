"""
Core memory schemas — used by the Memory Detector, storage layer,
and retriever. These enforce structured output from the LLM and
define the shape of data persisted in Qdrant / Neo4j / MongoDB.
"""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator


# ──────────────────────────────────────────────
# Memory Detector output schemas
# (bound to LLM structured output / tool calling)
# ──────────────────────────────────────────────

class ExtractedMemory(BaseModel):
    """A single memory extracted by the Memory Detector.

    Fields:
        type: Classification of the memory.
        content: Human-readable description of the memory.
        source_quote: Verbatim substring from the conversation that
                      justifies this extraction. Validated in code.
        confidence: Model confidence in the extraction (0.0–1.0).
        subject: (semantic_fact only) The entity the fact is about.
        predicate: (semantic_fact only) The relationship or attribute.
        object: (semantic_fact only) The value of that attribute.
    """

    type: Literal["episodic", "semantic_fact", "profile_update", "goal"] = Field(
        ..., description="Classification of the memory type."
    )
    content: str = Field(
        ...,
        min_length=3,
        description="Human-readable description of the extracted memory.",
    )
    source_quote: str = Field(
        ...,
        min_length=3,
        description="Verbatim quote from the conversation that justifies this extraction.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for this extraction (0.0–1.0).",
    )

    # Semantic-fact-specific fields (optional for other types)
    subject: str | None = Field(
        default=None,
        description="Entity the fact is about (required for semantic_fact).",
    )
    predicate: str | None = Field(
        default=None,
        description="Relationship or attribute (required for semantic_fact).",
    )
    object: str | None = Field(
        default=None,
        description="Value of the attribute (required for semantic_fact).",
    )

    @field_validator("subject", "predicate", "object")
    @classmethod
    def semantic_fields_must_be_set_for_facts(
        cls, v: str | None, info: object  # pyrefly: ignore
    ) -> str | None:
        """Semantic triple fields are validated at the service layer
        to allow the LLM to return partial data that we can filter."""
        return v


class DetectorOutput(BaseModel):
    """Output schema for the Memory Detector LangGraph node.

    If nothing_to_extract is True, memories MUST be empty.
    """

    nothing_to_extract: bool = Field(
        ...,
        description="Set to true if no memories worth storing are found.",
    )
    memories: list[ExtractedMemory] = Field(
        default_factory=list,
        description="List of extracted memories. Empty if nothing_to_extract is true.",
    )


class VerificationResult(BaseModel):
    """Output of the self-verification pass over extracted memories."""

    index: int = Field(..., description="Index of the memory being verified.")
    is_supported: bool = Field(
        ...,
        description="Whether this extraction is directly supported by the source text.",
    )
    reason: str = Field(
        ..., description="Brief explanation for the verification decision."
    )


class VerificationOutput(BaseModel):
    """Batch output from the verification LLM pass."""

    results: list[VerificationResult] = Field(default_factory=list)


# ──────────────────────────────────────────────
# Stored memory schemas (persisted in DBs)
# ──────────────────────────────────────────────

class StoredEpisodicMemory(BaseModel):
    """Shape of an episodic memory point payload stored in Qdrant.

    The vector itself is stored separately by Qdrant; this schema
    covers only the payload metadata.
    """

    id: str = Field(..., description="UUID for this memory point.")
    user_id: str = Field(..., description="Owner user ID. MUST always be set.")
    content: str = Field(..., description="Text content of the memory.")
    source_quote: str = Field(..., description="Original source text from conversation.")
    importance_score: int = Field(
        ..., ge=1, le=10, description="Importance rating (1–10)."
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    access_count: int = Field(default=0, ge=0)
    session_id: str | None = Field(default=None, description="Session during which this memory was created.")


class StoredSemanticFact(BaseModel):
    """Shape of a semantic fact stored as a Neo4j relationship.

    Represents a (subject)--[predicate]-->(object) triple
    scoped to a specific user.
    """

    user_id: str = Field(..., description="Owner user ID. MUST always be set.")
    subject: str = Field(..., description="Entity the fact is about.")
    predicate: str = Field(..., description="Relationship or attribute name.")
    object: str = Field(..., description="Value of the attribute.")
    confidence: float = Field(..., ge=0.0, le=1.0)
    status: Literal["active", "outdated"] = Field(default="active")
    importance_score: int = Field(
        ..., ge=1, le=10, description="Importance rating (1–10)."
    )
    source_quote: str = Field(default="", description="Original source text.")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    access_count: int = Field(default=0, ge=0)
    outdated_at: datetime | None = Field(
        default=None,
        description="When this fact was marked outdated (conflict replacement).",
    )


class StoredGoal(BaseModel):
    """A user goal stored in MongoDB."""

    user_id: str = Field(..., description="Owner user ID. MUST always be set.")
    description: str = Field(..., description="Goal description text.")
    status: Literal["active", "completed", "abandoned"] = Field(default="active")
    priority: int = Field(default=5, ge=1, le=10, description="Priority (1–10).")
    importance_score: int = Field(
        default=5, ge=1, le=10, description="Importance rating (1–10)."
    )
    source_quote: str = Field(default="", description="Original source text.")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    access_count: int = Field(default=0, ge=0)


class StoredProfile(BaseModel):
    """User profile document stored in MongoDB.

    Accumulates profile updates over time via upsert.
    """

    user_id: str = Field(..., description="Owner user ID. MUST always be set.")
    name: str | None = Field(default=None, description="User's name if known.")
    preferences: dict[str, str] = Field(
        default_factory=dict,
        description="Key-value pairs of user preferences.",
    )
    traits: list[str] = Field(
        default_factory=list,
        description="Personality traits or characteristics.",
    )
    source_quotes: list[str] = Field(
        default_factory=list,
        description="Source quotes that led to profile updates.",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ──────────────────────────────────────────────
# Audit log schema
# ──────────────────────────────────────────────

class AuditLogEntry(BaseModel):
    """Entry written to MongoDB memory_audit_log on every
    dedup, conflict, forget, or delete action."""

    user_id: str = Field(..., description="Owner user ID.")
    action: Literal[
        "dedup_skip",
        "dedup_update",
        "conflict_outdated",
        "conflict_created",
        "hard_forget_deleted",
        "user_forget_request",
        "importance_discard",
    ] = Field(..., description="Type of audit action.")
    memory_type: Literal["episodic", "semantic_fact", "profile_update", "goal"]
    memory_id: str | None = Field(default=None, description="ID of affected memory.")
    details: str = Field(default="", description="Human-readable details.")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
