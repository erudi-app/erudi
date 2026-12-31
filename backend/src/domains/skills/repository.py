"""Data access for the state of the skills (#542): synchronous, on the
caller's session; the caller commits."""

from __future__ import annotations

from sqlalchemy.orm import Session

from src.entities.SkillState import SkillState
from src.skills import library


class SkillStateRepository:
    def __init__(self, db: Session):
        self.db = db

    def states(self) -> dict:
        return {
            row.name: library.State(bool(row.enabled), row.origin)
            for row in self.db.query(SkillState)
        }

    def save(self, name: str, state: library.State) -> None:
        self.db.merge(SkillState(name=name, enabled=state.enabled, origin=state.origin))
        self.db.flush()

    def forget(self, name: str) -> None:
        self.db.query(SkillState).filter(SkillState.name == name).delete()


def all_skills(db: Session) -> list:
    """Every skill with its state. Blocking (it reads files)."""
    return library.skills(SkillStateRepository(db).states())


def one_skill(db: Session, name: str) -> library.Skill:
    """One skill with its state; ``UnknownSkill``. Blocking (it reads files)."""
    skill = library.lookup(name, SkillStateRepository(db).states())
    if skill is None:
        raise library.UnknownSkill(name)
    return skill


def record_installed(name: str) -> None:
    """A skill the user let the agent install, in a session of its own: it is
    called from the turn, outside any request's."""
    from src.domains.permissions import store

    db = store._default_session_factory()()
    try:
        SkillStateRepository(db).save(name, library.State(True, library.CONVERSATION))
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
