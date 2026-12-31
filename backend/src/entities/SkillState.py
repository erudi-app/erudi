"""SQLAlchemy entity for what the files of a skill do not say (#542).

The skills are folders (``src.skills.library``); a row holds whether one is
switched on and where it came from, by the folder's name. A skill without a
row was added to the folder by hand, and is on. A folder removed by hand
leaves its row, which the next folder of that name takes up.
"""

from sqlalchemy import Boolean, Column, String

from src.database.core import Base


class SkillState(Base):
    """One skill's state.

    Attributes:
        name: The skill's folder name (primary key).
        enabled: Off, the agent does not see it.
        origin: ``imported``, ``conversation`` or ``added``
            (``src.skills.library``); the built-in skill's is not read.
    """

    __tablename__ = "skills_state"

    name = Column(String(64), primary_key=True)
    enabled = Column(Boolean, nullable=False)
    origin = Column(String(16), nullable=False)
