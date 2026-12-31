"""SQLAlchemy entity for a cloud provider (#901).

A provider is data: a name, one of the two protocols the app speaks and the
address it is spoken at. The database never holds its key: ``key_ref`` names
the entry of the system's credential store that does
(``src.core.secret_store``), None for a provider used without one (Ollama, LM
Studio). Its models are rows of ``llms`` (``local = 3``), which go with it.
"""

import uuid

from sqlalchemy import CheckConstraint, Column, DateTime, Integer, String
from sqlalchemy.sql import func

from src.database.core import Base

PROTOCOL_OPENAI = "openai"
PROTOCOL_ANTHROPIC = "anthropic"


def new_key_ref() -> str:
    return uuid.uuid4().hex


class Provider(Base):
    """One provider.

    Attributes:
        id: Primary key.
        name: What the user calls it.
        protocol: ``openai`` or ``anthropic``.
        base_url: Where it answers, as ``src.cloud.address`` normalises it.
        key_ref: The name of its key's entry in the credential store, or None.
        created_at: Server-stamped; providers are listed in that order.
    """

    __tablename__ = "providers"
    __table_args__ = (
        CheckConstraint("protocol IN ('openai', 'anthropic')", name="ck_providers_protocol"),
    )

    id = Column(Integer, primary_key=True)
    name = Column(String(80), nullable=False)
    protocol = Column(String(12), nullable=False)
    base_url = Column(String(500), nullable=False)
    key_ref = Column(String(32), nullable=True)
    created_at = Column(DateTime, server_default=func.now(), nullable=False)

    @property
    def secret_name(self) -> str | None:
        """The name of its key in ``src.core.secret_store``."""
        return f"providers/{self.key_ref}" if self.key_ref else None

    @property
    def reach(self) -> str:
        """What its address reaches: ``computer``, ``network`` or ``internet``."""
        from src.cloud.address import reach

        return reach(self.base_url)
