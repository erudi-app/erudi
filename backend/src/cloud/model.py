"""One cloud model, as plain values: what a turn needs to call it.

Read from the model's row and its provider's once, at the top of a turn, a
title or a compaction, so nothing later depends on the session they came from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# The window of a model whose provider gives none.
DEFAULT_WINDOW = 128_000


@dataclass(frozen=True)
class CloudModel:
    """``model`` is the provider's own id for it; ``secret_name`` names the
    provider's key in the credential store, None for a provider without one;
    ``facts`` is what the provider's list says (``ListedModel.facts``)."""

    llm_id: Any
    provider_id: int
    protocol: str
    base_url: str
    secret_name: Optional[str]
    provider_name: str
    model: str
    facts: dict = field(default_factory=dict)

    @classmethod
    def of(cls, llm: Any) -> "CloudModel":
        provider = llm.provider
        return cls(
            llm_id=llm.id,
            provider_id=provider.id,
            protocol=provider.protocol,
            base_url=provider.base_url,
            secret_name=provider.secret_name,
            provider_name=provider.name,
            model=llm.provider_model,
            facts=dict(llm.generation_hints or {}),
        )

    @property
    def window(self) -> int:
        return self.facts.get("context_length") or DEFAULT_WINDOW

    @property
    def sees_images(self) -> bool:
        """Unless the provider says it does not, or refused some: most lists
        say nothing, and a refusal is told (``failures.IMAGES_REFUSED``)."""
        return self.facts.get("images") is not False
