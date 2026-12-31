"""Deleting an installed model's weights and row, never under a running child.

Shared by ``DELETE /llms/{id}`` (a base model) and by the end of a model update
(``src.domains.llms.model_update``).
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Optional

from src.core import config
from src.core.logging import logger
from src.domains.llms.repository import Llm_Repository, remove_tree_reporting
from src.engines.base_engine import (
    HOLDER_UNLOAD,
    GenerationHolder,
    ModelRef,
    pending_load_serves,
)
from src.entities.Llm import Llm


def is_resident(llm_id: int, weights: Optional[str] = None) -> bool:
    """Whether the loaded child is keyed to ``llm_id``, or runs on a file
    under the folder ``weights``: a KB assistant is loaded under its own id
    from the base's weights, so the id alone would miss it (#762)."""
    engine = config.LLM_Engine
    if engine is None:
        return False
    by_id = str(getattr(engine, "_model_id", None)) == str(llm_id)
    return by_id or bool(weights and engine.serves_artifact_under(Path(weights)))


async def unload_if_resident(llm_id: int, weights: Optional[str] = None) -> None:
    """Stop the inference child when the delete would leave it on dead ground.

    Deleting the model in memory without this leaves its child running on a
    path that no longer exists: the accelerator stays busy after the one
    action that should free it, and Diagnostics keeps naming a model the user
    just deleted, until the idle sweep (the Settings idle delay, checked every
    30 s; never with the delay at Never) happens to notice (#521).

    ``is_resident`` says when the child goes. The base-model branch alone calls
    this; an assistant delete keeps the files, so it goes through
    ``_rekey_or_unload_before_assistant_delete`` instead (#755).

    Takes the same lock as that sweep, so it can never land under a generation.
    A load of this model a stopped request left running in the background
    (#818) is stopped under it, never waited for: it would spawn a child on
    the weights about to go. Called per delete branch rather than once up
    front: a delete refused with 409 (dependent assistants, no opt-in) must
    not unload anything.
    """
    engine = config.LLM_Engine
    if engine is None:
        return
    model = ModelRef(llm_id, weights)
    if not is_resident(llm_id, weights) and not pending_load_serves(model):
        return
    async with engine.generation_guard(
        GenerationHolder(HOLDER_UNLOAD), model=model, stop_load=True
    ):
        # Checked again under the lock: the guard waited for whatever held it
        # (a load of another model brings that model up and keys it), and a
        # stopped load of this one left nothing to unload.
        if not is_resident(llm_id, weights):
            return
        await asyncio.to_thread(engine.cleanup)
    logger.info(f"Unloaded model {llm_id} before deleting it")


def delete_model_files(llm_id: int, link: Optional[str]) -> None:
    """Delete an installed model's folder, and a leftover ``temp_<id>`` beside
    it. Blocking. What cannot be removed (Windows, a file another process
    still holds open) is reported, and the next start's orphan sweep takes it:
    its row is gone by then."""
    if not link or not os.path.exists(link):
        return
    left = remove_tree_reporting(link)
    if left:
        logger.warning(
            f"Could not remove every file of model {llm_id}: {link} "
            f"({left} bytes still on disk; startup cleanup will reclaim it)"
        )
    else:
        logger.info(f"Deleted model files: {link}")
    temp_path = config.LLM_DIR / f"temp_{llm_id}"
    if os.path.exists(str(temp_path)):
        logger.warning(f"Deleting residual temp files associated to llm: {temp_path}")
        remove_tree_reporting(temp_path)


def delete_model(llm: Llm, llm_repo: Llm_Repository) -> None:
    """The files, then the row (flushed; the caller commits)."""
    delete_model_files(llm.id, llm.link)
    llm_repo.delete(llm)
