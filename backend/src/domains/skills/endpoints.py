"""Routes of the agent's skills, for the user (#542), under ``/erudi/skills``.

The folders are the store (``src.skills.library``): what is listed is what is on
the disk now. The database only holds whether each is on, and where it came
from.
"""

import os
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from src.core.exceptions import (
    SkillNotFoundException,
    SkillRefusedException,
    StateConflictException,
)
from src.core.logging import logger
from src.database.core import get_db
from src.domains.skills.repository import SkillStateRepository, all_skills, one_skill
from src.domains.skills.schemas import SkillImport, SkillItem, SkillList, SkillsFolder, SkillUpdate
from src.launcher.runtime_paths import ensure_home_dir
from src.skills import library
from src.skills.package import InvalidPackage, read_path

router = APIRouter(prefix="/skills", tags=["skills"])


def _refused(message: str, reason: str, **detail) -> StateConflictException:
    return StateConflictException(message, status_code=409, detail={"reason": reason, **detail})


async def _on_files(work, *args):
    """``work`` on the files, in a thread, its failures as the API's: 404, 422
    with ``detail.reason`` (``InvalidPackage``), or a 409 whose
    ``detail.reason`` is ``already_installed``, ``built_in`` (the name is the
    built-in skill's), ``no_trash`` or ``in_use`` (the system refused: open in
    another program, read-only, a full disk)."""
    try:
        return await run_in_threadpool(work, *args)
    except library.UnknownSkill as exc:
        raise SkillNotFoundException() from exc
    except InvalidPackage as exc:
        raise SkillRefusedException(exc.reason) from exc
    except library.AlreadyInstalled as exc:
        reason = "built_in" if exc.origin == library.BUILT_IN else "already_installed"
        raise _refused("There is a skill of this name.", reason, name=exc.name) from exc
    except library.NoTrash as exc:
        raise _refused("The Trash of this disk keeps nothing.", "no_trash") from exc
    except OSError as exc:
        # The error's own text names files of the user's.
        logger.warning(f"The skills folder could not be changed: {type(exc).__name__}")
        raise _refused("The skills folder could not be changed.", "in_use") from exc


def _item(skill: library.Skill) -> SkillItem:
    files, scripts = (0, 0) if skill.problem == "link" else library.count_files(skill.folder)
    return SkillItem(
        name=skill.name,
        description=skill.description,
        origin=skill.origin,
        enabled=skill.enabled,
        problem=skill.problem,
        files=files,
        scripts=scripts,
    )


@router.get("/", response_model=SkillList)
async def list_skills(db: Session = Depends(get_db)):
    """Every skill, the built-in one first, then by name, with the folders
    that are no skill and why.

    Example:
        GET /erudi/skills/
        -> {"items": [{"name": "skill-creator", "description": "...", "origin": "built_in",
            "enabled": true, "problem": null, "files": 5, "scripts": 0}]}
    """
    return await _on_files(lambda: SkillList(items=[_item(skill) for skill in all_skills(db)]))


@router.post("/import", response_model=SkillItem, status_code=201)
async def import_skill(payload: SkillImport, db: Session = Depends(get_db)):
    """Install the skill at ``path``, a folder or a zip of this computer.
    Nothing in it is run. A name that is taken is a 409
    (``already_installed``, or ``built_in``, with the ``name``) unless ``replace``."""

    def work() -> SkillItem:
        if not os.path.isabs(payload.path):
            raise InvalidPackage("unreadable")
        package = read_path(Path(payload.path))
        ensure_home_dir()
        over = library.installed(package.name) if payload.replace else None
        name = library.install(package, over=over)
        SkillStateRepository(db).save(name, library.State(True, library.IMPORTED))
        db.commit()
        logger.info(f"Skill imported: {name!r}, files={len(package.files)}")
        return _item(one_skill(db, name))

    return await _on_files(work)


@router.post("/folder", response_model=SkillsFolder)
async def the_folder():
    """The skills folder, for "Open the folder", made if it does not exist yet:
    a folder the user puts there is a skill."""

    def make() -> SkillsFolder:
        ensure_home_dir()
        folder = library.skills_folder()
        folder.mkdir(exist_ok=True)
        return SkillsFolder(path=str(folder))

    return await _on_files(make)


@router.patch("/{name}", response_model=SkillItem)
async def switch_skill(name: str, payload: SkillUpdate, db: Session = Depends(get_db)):
    """Switch a skill on or off, from the next question of every conversation."""

    def work() -> SkillItem:
        skill = one_skill(db, name)
        SkillStateRepository(db).save(skill.name, library.State(payload.enabled, skill.origin))
        db.commit()
        logger.info(f"Skill {skill.name!r} switched {'on' if payload.enabled else 'off'}")
        return _item(one_skill(db, skill.name))

    return await _on_files(work)


@router.delete("/{name}", status_code=204)
async def delete_skill(name: str, db: Session = Depends(get_db)):
    """Send a skill to the Trash. The built-in one is not in the folder: 404."""

    def work() -> None:
        removed = library.remove(name)
        SkillStateRepository(db).forget(removed)
        db.commit()
        logger.info(f"Skill deleted by the user: {removed!r}")

    await _on_files(work)
