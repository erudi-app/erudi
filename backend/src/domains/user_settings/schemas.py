"""Pydantic validation schemas for the user-settings domain (issue #310).

One singleton resource: the app-wide user settings. It carries the global
web-search default (#310), the interface language (#385), the three update
switches (check, download, install, #563), the inference backend, the default
reasoning effort, the default compaction threshold (#607), the idle unload
delay (#619), the system notifications switch, the catalog refresh switch
(#403), the agent memory switch (#578) and its use by cloud models (#901); new settings slot in as additional fields.
"""

from typing import Annotated, Literal, Optional

from pydantic import AfterValidator, BaseModel, Field, model_validator

from src.entities.UserSettings import IDLE_UNLOAD_MINUTES
from src.engines.working_window import (
    COMPACTION_THRESHOLD_MAX,
    COMPACTION_THRESHOLD_MIN,
    COMPACTION_THRESHOLD_STEP,
)

LanguageCode = Literal["en", "fr", "es", "zh"]
InferenceBackend = Literal["auto", "cpu"]
# Mirrors src.agents.reasoning_effort.REASONING_EFFORT_LEVELS (a Literal cannot
# be built from a runtime tuple without losing the OpenAPI enum); the entity
# validator enforces the same list on the way to the database.
ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh"]


def _offered_idle_delay(value: int) -> int:
    if value not in IDLE_UNLOAD_MINUTES:
        raise ValueError(f"must be one of {IDLE_UNLOAD_MINUTES}")
    return value


# How long an unused model stays loaded, in minutes, 0 for never (#619): one
# of the entity's IDLE_UNLOAD_MINUTES. Strict, like the threshold: a bool, a
# float or a numeric string is refused (a Literal would take False as 0).
IdleUnloadMinutes = Annotated[
    int,
    Field(strict=True, json_schema_extra={"enum": list(IDLE_UNLOAD_MINUTES)}),
    AfterValidator(_offered_idle_delay),
]
# The share of the working window, in whole percent, at which a conversation
# compacts (#607): 50 to 90 in steps of 5. Strict: a bool, a float or a
# numeric string is refused, not coerced. The entity validators enforce the
# same scale on the way to the database.
CompactionThreshold = Annotated[
    int,
    Field(
        strict=True,
        ge=COMPACTION_THRESHOLD_MIN,
        le=COMPACTION_THRESHOLD_MAX,
        multiple_of=COMPACTION_THRESHOLD_STEP,
    ),
]


class UserSettingsResponse(BaseModel):
    """Response schema for the user-settings singleton.

    Attributes:
        web_search_enabled: Global default for the web_search agent tool.
            New conversations on a model without a saved value copy it at
            creation; the per-conversation toggle owns it afterwards.
        language: Interface language code the frontend renders in.
        auto_update_enabled: "Check for updates": whether the Electron main
            process asks the update feed for a new version on its own and shows
            a banner when there is one. Off makes the two opt-ins inert.
        auto_download_updates: "Download updates automatically": whether a
            version the check finds is downloaded without asking.
        auto_install_updates: "Install downloaded updates when I quit": whether
            a downloaded version is installed when the app quits.
        inference_backend: "auto" to let hardware detection pick the engine,
            "cpu" to run models on the CPU build regardless of the GPU.
        default_reasoning_effort: Global default for how much a model may
            deliberate before answering. New conversations
            on a model without a saved level start at it.
        default_compaction_threshold: Global default for the share of the
            working window, in percent, at which a conversation compacts. New
            conversations on a model without a saved threshold copy it.
        idle_unload_minutes: How long the chat model stays loaded once
            unused, in minutes (5, 15, 30 or 60), or 0 to never unload it for
            being idle. Applies to the running engine at once.
        system_notifications_enabled: "System notifications": whether the
            app shows a system notification when an answer ends in a
            conversation the user is not looking at. The badges ignore it.
        catalog_refresh_enabled: "Refresh the model catalog": whether the
            backend looks for a newer model catalog after the start, then
            once a day. Off, it keeps the one it has and asks nothing.
        agent_memory_enabled: Whether the agent has a memory (#578). Off, no
            conversation reads or writes one, notes included; the files stay.
        cloud_memory_enabled: Whether a conversation on a cloud model may use
            the global memory (#901); its own notes work either way.
    """

    web_search_enabled: bool = Field(
        ...,
        description="Global default for the web_search agent tool (new conversations inherit it)",
    )
    language: LanguageCode = Field(
        ...,
        description="Interface language code (en, fr, es, zh)",
    )
    auto_update_enabled: bool = Field(
        ...,
        description="Whether the app checks for a new version on its own (notify only)",
    )
    auto_download_updates: bool = Field(
        ...,
        description="Whether a version the check finds is downloaded without asking",
    )
    auto_install_updates: bool = Field(
        ...,
        description="Whether a downloaded version is installed when the app quits",
    )
    inference_backend: InferenceBackend = Field(
        ...,
        description="Inference backend preference (auto: detect hardware, cpu: force the CPU build)",
    )
    default_reasoning_effort: ReasoningEffort = Field(
        ...,
        description="Default reasoning effort new conversations inherit (none, low, medium, high, xhigh)",
    )
    default_compaction_threshold: CompactionThreshold = Field(
        ...,
        description="Default compaction threshold new conversations inherit, in percent (50-90, step 5)",
    )
    idle_unload_minutes: IdleUnloadMinutes = Field(
        ...,
        description="Minutes an unused model stays loaded (5, 15, 30, 60), 0 for never",
    )
    system_notifications_enabled: bool = Field(
        ...,
        description="Whether an answer that ends out of sight shows a system notification",
    )
    catalog_refresh_enabled: bool = Field(
        ...,
        description="Whether the app looks for a newer model catalog on its own, once a day",
    )
    agent_memory_enabled: bool = Field(
        ...,
        description="Whether the agent reads and writes memories, in every conversation",
    )
    cloud_memory_enabled: bool = Field(
        ...,
        description="Whether a cloud model reads and writes the global memory",
    )

    class Config:
        from_attributes = True


class UserSettingsUpdate(BaseModel):
    """Request schema for updating the user-settings singleton (PUT).

    Partial update: every field is optional and an omitted field is left
    untouched, but an empty payload is rejected (nothing to update).
    """

    web_search_enabled: Optional[bool] = Field(
        None,
        description="Enable or disable the global web-search default",
    )
    language: Optional[LanguageCode] = Field(
        None,
        description="Interface language code (en, fr, es, zh)",
    )
    auto_update_enabled: Optional[bool] = Field(
        None,
        description="Allow or refuse the automatic update check",
    )
    auto_download_updates: Optional[bool] = Field(
        None,
        description="Allow or refuse downloading a version the check finds without asking",
    )
    auto_install_updates: Optional[bool] = Field(
        None,
        description="Allow or refuse installing a downloaded version when the app quits",
    )
    inference_backend: Optional[InferenceBackend] = Field(
        None,
        description="Inference backend preference (auto or cpu); applies on the next app start",
    )
    default_reasoning_effort: Optional[ReasoningEffort] = Field(
        None,
        description="Default reasoning effort for new conversations (none, low, medium, high, xhigh)",
    )
    default_compaction_threshold: Optional[CompactionThreshold] = Field(
        None,
        description="Default compaction threshold for new conversations, in percent (50-90, step 5)",
    )
    idle_unload_minutes: Optional[IdleUnloadMinutes] = Field(
        None,
        description="Minutes an unused model stays loaded (5, 15, 30, 60), 0 for never; applies at once",
    )
    system_notifications_enabled: Optional[bool] = Field(
        None,
        description="Show or stop the system notifications of answers that end out of sight",
    )
    catalog_refresh_enabled: Optional[bool] = Field(
        None,
        description="Allow or refuse the daily look for a newer model catalog",
    )
    agent_memory_enabled: Optional[bool] = Field(
        None,
        description="Turn the agent's memory on or off, in every conversation",
    )
    cloud_memory_enabled: Optional[bool] = Field(
        None,
        description="Let cloud models use the global memory, or not",
    )

    @model_validator(mode="after")
    def require_at_least_one_field(self):
        if (
            self.web_search_enabled is None
            and self.language is None
            and self.auto_update_enabled is None
            and self.auto_download_updates is None
            and self.auto_install_updates is None
            and self.inference_backend is None
            and self.default_reasoning_effort is None
            and self.default_compaction_threshold is None
            and self.idle_unload_minutes is None
            and self.system_notifications_enabled is None
            and self.catalog_refresh_enabled is None
            and self.agent_memory_enabled is None
            and self.cloud_memory_enabled is None
        ):
            raise ValueError("At least one setting must be provided")
        return self
