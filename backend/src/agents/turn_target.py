"""Where a turn runs: on this computer's engine, or at a cloud provider (#901).

``turn_target`` is asked once, at the top of a turn, a title, a compaction or
a context count, from the model's row. What the runner needs from a model it
then asks the target or its ``engine``, and never what kind of model it is.

The runner reads its engine through optional probes (a window, a memory brake,
a prefix cache, a child that died...): an engine without one goes without. So
a cloud target hands it ``Cloud_Seat``, which has the few answers that mean
something for a model elsewhere, and none of the rest: no lock is taken,
nothing is loaded, unloaded or waited for on this computer.
"""

from __future__ import annotations

import contextlib
import functools
from typing import Any, AsyncContextManager, Callable, Optional

from fastapi.concurrency import run_in_threadpool

from src.cloud import keys
from src.cloud.failures import IMAGES_REFUSED, TOOLS_REFUSED
from src.cloud.model import CloudModel
from src.core import config
from src.core.exceptions import CloudCallException
from src.core.logging import logger
from src.database.generation_hints import SamplingDefaults
from src.engines.base_engine import (
    GenerationHolder,
    ModelRef,
    background_reload_reason,
    run_load_detached,
)
from src.entities.Llm import is_cloud


class Local_Target:
    """This computer's engine, serving ``llm``."""

    def __init__(self, llm: Any):
        self.engine = config.LLM_Engine
        self.model = ModelRef.of(llm)

    def guard(self, holder: GenerationHolder) -> AsyncContextManager:
        """The generation lock, waited for."""
        return self.engine.generation_guard(holder, model=self.model)

    def try_guard(self, holder: GenerationHolder) -> AsyncContextManager:
        """The generation lock, or ``EngineBusyException``."""
        return self.engine.try_generation_guard(holder, model=self.model)

    def reload_reason(self) -> Optional[str]:
        return background_reload_reason(self.model)

    async def client(
        self,
        build: Callable,
        holder: GenerationHolder,
        *,
        reload_reason: Optional[str] = None,
        report_failure: bool = True,
        **params: Any,
    ) -> Any:
        """The chat client of the turn; the child is loaded for it when it is
        not up. A Stop during the load leaves at once and the load finishes in
        the background (#818): it is handed the model's plain id and folder,
        never the row, whose session is closed by then."""
        return await run_load_detached(
            functools.partial(build, self.model, **params),
            self.model,
            holder,
            reload_reason=reload_reason,
            report_failure=report_failure,
        )

    async def second_client(self, build: Callable, **params: Any) -> Any:
        """Another client of the child ``client`` brought up."""
        return await run_in_threadpool(build, self.model, **params)

    async def learn(self, failure: BaseException) -> None:
        """Nothing: what a local model can do is read from its files."""


class Cloud_Seat:
    """What the runner may ask of a model that is not on this computer."""

    def __init__(self, cloud: CloudModel):
        self.cloud = cloud
        # The handle a loaded child would have: its window is always there.
        self._model = {"context_tokens": cloud.window}

    def effective_context_tokens(self) -> int:
        return self.cloud.window

    def loaded_child_serves(self, llm_id: Any, link: Any = None) -> bool:
        return True


class Cloud_Target:
    """A provider's model. ``client`` and ``second_client`` take the parameters
    of the local factory and keep what a provider understands."""

    def __init__(self, llm: Any):
        self.cloud = CloudModel.of(llm)
        self.engine = Cloud_Seat(self.cloud)

    def guard(self, holder: GenerationHolder) -> AsyncContextManager:
        return contextlib.nullcontext()

    def try_guard(self, holder: GenerationHolder) -> AsyncContextManager:
        return contextlib.nullcontext()

    def reload_reason(self) -> Optional[str]:
        return None

    async def client(
        self,
        build: Callable,
        holder: GenerationHolder,
        *,
        reload_reason: Optional[str] = None,
        report_failure: bool = True,
        **params: Any,
    ) -> Any:
        return await self.second_client(build, **params)

    async def second_client(
        self,
        build: Callable,
        *,
        temperature: float,
        top_p: float,
        sampling: Optional[SamplingDefaults] = None,
        effort_plan: Any = None,
        disable_thinking: bool = False,
        call_log_label: Optional[str] = None,
        **_of_a_local_child: Any,
    ) -> Any:
        from src.agents.cloud_model import build_cloud_chat_model

        # A title is the one call that turns the reasoning off for its length.
        title = disable_thinking
        moved = {}
        if sampling is not None and not title:
            # A value still where it started is the app's, not the user's: the
            # provider's own default applies.
            asked = {"temperature": temperature, "top_p": top_p}
            moved = {name: v for name, v in asked.items() if v != getattr(sampling, name)}
        key = await keys.read(self.cloud.secret_name)
        return await run_in_threadpool(
            build_cloud_chat_model,
            self.cloud,
            key,
            sampling=moved,
            effort_plan=effort_plan,
            title=title,
            call_log_label=call_log_label,
        )

    async def learn(self, failure: BaseException) -> None:
        """Keep what a refusal says of the model, so the next message fits it:
        the window, when it is smaller than the one it was given, that it reads
        no image, that it calls no tool."""
        from src.domains.providers.repository import remember_facts

        if not isinstance(failure, CloudCallException):
            return
        facts: dict = {}
        limit = failure.context_tokens
        if limit is not None and 0 < limit < self.cloud.window:
            facts["context_length"] = limit
        if failure.kind == IMAGES_REFUSED:
            facts["images"] = False
        if failure.kind == TOOLS_REFUSED:
            facts["tools"] = False
        if not facts:
            return
        try:
            await run_in_threadpool(remember_facts, self.cloud.llm_id, facts)
        except Exception:
            # The turn still has its failure to say; the next one asks again.
            logger.warning("What a provider said of a model was not kept", exc_info=True)


def turn_target(llm: Any) -> "Local_Target | Cloud_Target":
    """Where ``llm`` runs."""
    return Cloud_Target(llm) if is_cloud(llm) else Local_Target(llm)
