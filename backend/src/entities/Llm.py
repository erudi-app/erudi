"""SQLAlchemy entity for LLM model catalog and metadata.

This entity represents the complete lifecycle of an LLM model in Erudi:
- **Remote models**: Browsable from HuggingFace (local=0).
- **Downloading**: Temporary placeholder during download (local=2).
- **Local models**: Downloaded and ready for inference (local=1).
- **Cloud models**: Served by a provider of the user's (local=3, #901).
- **KB-attached**: Specialized assistants with Knowledge Base (is_attached_to_kb=True).

Relationships:
    - kb: One-to-one with KnowledgeBase (if is_attached_to_kb=True).

Example:
    from src.entities.Llm import Llm

    # Create remote model entry
    llm = Llm(
        name="Llama-3-8B-Instruct",
        local=0,
        link="meta-llama/Meta-Llama-3-8B-Instruct",
        type="llama",
        param_size=8.0,
        quantized=False
    )
"""

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    text,
)
from src.database.core import Base
from src.entities.Provider import Provider
from sqlalchemy.orm import relationship, validates

# ``Llm.local`` of a provider's model (#901).
CLOUD = 3


def is_cloud(llm) -> bool:
    """Whether ``llm`` (a row, or any object standing for one) is a provider's
    model: nothing of it is on this computer."""
    return getattr(llm, "local", None) == CLOUD


class Llm(Base):
    """SQLAlchemy model for LLM catalog entries with download state and KB attachment.

    Represents a single LLM model in the database, tracking its download status,
    metadata, and optional Knowledge Base attachment. Models can be remote (browsable),
    downloading (temporary), or local (ready for inference).

    Attributes:
        id: Primary key (auto-increment).
        name: Human-readable model name (e.g., "Llama-3-8B-Instruct").
        local: Download state - 0=remote (HuggingFace), 1=local (ready), 2=downloading,
            3=cloud (a provider's model: no file on this computer, ever).
        link: HuggingFace repo ID (if remote) or local filesystem path (if local).
        type: Model family (e.g., "llama", "qwen", "mistral", "gemma").
        description: Optional user annotation or HuggingFace description.
        model_metadata: JSON string with additional metadata (vocab size, context length).
        quantized: Boolean - False=not quantized (full precision), True=pre-quantized (MLX/GGUF format).
        param_size: Model size in billions of parameters (2, 4, 8, 16, 70, etc.),
            or None when the size could not be measured (#201).
        is_attached_to_kb: Boolean - False=standalone model, True=specialized KB assistant.
        kb_id: Foreign key to KnowledgeBase (if is_attached_to_kb=True).
        kb: Relationship to KnowledgeBase entity (one-to-one).

    Constraints:
        - local must be 0 (remote), 1 (local), 2 (downloading) or 3 (cloud).
        - a cloud row, and only it, has a provider, the provider's id for the
          model and its place in the picker (``ck_llms_cloud``).
        - param_size must be positive when known (None allowed for unknown).
        - name must not be empty.

    Example:
        >>> llm = Llm(name="Qwen2.5-7B", local=1, link="backend/data/models/42", type="qwen", param_size=7.0)
        >>> db.add(llm)
        >>> db.commit()
    """

    __tablename__ = "llms"
    __table_args__ = (
        # Once per provider; the assistants made from it name it too.
        Index(
            "uq_llms_provider_model",
            "provider_id",
            "provider_model",
            unique=True,
            postgresql_where=text("NOT is_attached_to_kb"),
        ),
        CheckConstraint(
            "(local = 3) = (provider_id IS NOT NULL AND provider_model IS NOT NULL "
            "AND in_picker IS NOT NULL)",
            name="ck_llms_cloud",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True, nullable=False)
    local = Column(Integer, nullable=False)
    link = Column(String, nullable=True)
    type = Column(String, nullable=False)
    description = Column(String, nullable=True)
    model_metadata = Column(String, nullable=True)
    quantized = Column(Boolean, default=False, nullable=False)
    # Tool-calling capability, detected once at post-download from the model's
    # chat template (#84). NULL = unknown (remote/not-yet-downloaded); the
    # agent treats NULL/False as "not tool-capable" -> systematic KB path.
    supports_tools = Column(Boolean, nullable=True)
    # Verified tool-call WIRE capability (#298): supports_tools says the chat
    # template declares tools; this says the active engine's server actually
    # parses the model's tool-call output into a structured call (per-model
    # wire property, #273 matrix — e.g. Qwen3-4B-2507 declares tools but
    # matches no mlx-vlm parser, #295). Detected post-download / backfilled at
    # startup. NULL = unverified; only an explicit True routes agentic KB.
    supports_tools_wire = Column(Boolean, nullable=True)
    # Captured sampling FACTS from the base repo (#388, closes #136-A): a
    # whitelisted subset of generation_config.json, the context window from
    # config.json and whether the chat template knows enable_thinking. Captured
    # at snapshot time (base repo = Model_Config.link / first base_model:* tag),
    # copied to the local row at download, refreshed post-download best-effort.
    # A cloud model's row holds here what its provider says of it
    # (``src.cloud.listing``): context_length under the same key.
    # NEVER the resolved defaults: src.database.generation_hints resolves
    # ``curated > hf > fallback`` at read time, so a curated change applies to
    # downloaded rows without a backfill. NULL = no hints = today's constants.
    generation_hints = Column(JSON, nullable=True)
    # Structured catalog facts (1.6.0, src.database.catalog_facts): family,
    # line, kind, generation, name size, TOTAL parameters, mixture-of-experts
    # or dense, release date, downloads and likes of the base repository.
    # Built with the catalog for its rows, copied to the installed row at
    # download, and completed at startup for a row installed before them.
    # SQL NULL or JSON null (an explicit None) = no facts: an installed model
    # with no family.
    catalog_facts = Column(JSON, nullable=True)
    # Chat-readiness (#182): True = instruction-tuned / conversational model (the
    # official chat variant users want), False = a non-conversational release.
    # Set at discovery from HuggingFace's `conversational` tag (instruct-suffix
    # backstop). Recommendations lead with conversational models, and the catalog
    # lists sort them first, because most users just want to chat and don't know
    # the IT-vs-base distinction. NULL = unknown (pre-#182 rows, re-set on resync).
    conversational = Column(Boolean, nullable=True)
    # Capability category (#122): general / code / reasoning / math / vision /
    # medical / function / safety. Derived at discovery from pipeline_tag + card
    # tags + slug (see src.database.catalog_classify.categorize). Groups the
    # catalog into sections in the UI. Remote rows only; defaults to "general".
    category = Column(String, default="general", nullable=False)
    # Nullable: a genuinely unmeasured size is stored as NULL (unknown), never a
    # plausible constant (#201). Downstream (hardware-fit gauge, prompting strategy)
    # treats NULL as "size unknown" rather than trusting a laundered default.
    param_size = Column(Float, default=None, nullable=True)
    # Real size of the artifact, in bytes. Catalog rows: the files the
    # downloader would fetch from the quant repo (MLX: the whole single-artifact
    # repo; GGUF: the chosen quant + mmproj + small aux), captured at snapshot
    # time from the same repo_info call that feeds the Size line. Local rows:
    # the measured on-disk footprint written at download completion. NULL =
    # unknown (an estimate-backed row, or a snapshot that predates the column);
    # the frontend then falls back to its per-parameter estimate. BigInteger:
    # a 70B quant is ~40 GB, past a 4-byte integer.
    artifact_size_bytes = Column(BigInteger, default=None, nullable=True)
    is_attached_to_kb = Column(Boolean, default=False, nullable=False)
    kb_id = Column(Integer, ForeignKey("knowledge_base.id", ondelete="SET NULL"), nullable=True)

    # A cloud model (#901): its provider, the id the provider knows it by, and
    # whether the model picker shows it (the switch of the Providers card). A
    # KB assistant made from one carries the same provider and id.
    provider_id = Column(Integer, ForeignKey("providers.id", ondelete="CASCADE"), nullable=True)
    provider_model = Column(String, nullable=True)
    in_picker = Column(Boolean, nullable=True)

    provider = relationship(Provider)
    kb = relationship("KnowledgeBase", back_populates="llm", uselist=False)
    # No delete cascade: conversations survive model deletion (#225). The
    # conversations.llm_id FK is ON DELETE SET NULL; passive_deletes lets
    # PostgreSQL null the FK server-side instead of the ORM loading and
    # rewriting every child row.
    conversations = relationship("Conversation", back_populates="llm", passive_deletes=True)

    @validates("name")
    def validate_name(self, key, value):
        """Ensure name is not empty.

        Args:
            key: Column name being validated ('name').
            value: Proposed value for the name field.

        Returns:
            str: Stripped name value if valid.

        Raises:
            ValueError: If name is empty or whitespace-only.
        """
        if not value or not value.strip():
            raise ValueError("LLM name cannot be empty")
        return value.strip()

    @validates("local")
    def validate_local(self, key, value):
        """Ensure local is 0 (remote), 1 (ready), 2 (downloading) or 3 (cloud).

        Args:
            key: Column name being validated ('local').
            value: Proposed integer value for download state.

        Returns:
            int: The validated local state value.

        Raises:
            ValueError: If value is not 0, 1, 2 or 3.
        """
        if value not in (0, 1, 2, CLOUD):
            raise ValueError(
                f"Invalid local state: {value}. "
                f"Must be 0 (remote), 1 (ready), 2 (downloading) or {CLOUD} (cloud)"
            )
        return value

    @validates("artifact_size_bytes")
    def validate_artifact_size_bytes(self, key, value):
        """A known artifact size is a positive byte count; None means unknown.

        Zero or negative is never a measurement (an empty directory walk, a
        listing without sizes) and must not masquerade as one -- callers store
        None in that case so the UI keeps its estimate.
        """
        if value is None:
            return None
        if value <= 0:
            raise ValueError(f"artifact_size_bytes must be positive, got {value}")
        return int(value)

    @validates("param_size")
    def validate_param_size(self, key, value):
        """Ensure a known param_size is positive; allow None for unknown (#201).

        Args:
            key: Column name being validated ('param_size').
            value: Proposed float value for parameter size in billions, or None
                when the size could not be measured.

        Returns:
            Optional[float]: The validated parameter size, or None.

        Raises:
            ValueError: If a non-null param_size is zero or negative.
        """
        if value is None:
            return None
        if value <= 0:
            raise ValueError(f"param_size must be positive, got {value}")
        return value

    @validates("type")
    def validate_type(self, key, value):
        """Ensure type is not empty.

        Args:
            key: Column name being validated ('type').
            value: Proposed string value for model family type.

        Returns:
            str: Stripped type value if valid.

        Raises:
            ValueError: If type is empty or whitespace-only.
        """
        if not value or not value.strip():
            raise ValueError("LLM type cannot be empty")
        return value.strip()
