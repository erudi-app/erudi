"""What the routes of the cloud providers (#901) take and answer.

A key only ever comes in. Its fields carry no constraint and no field beside one
is required: a request pydantic refuses is answered with the value it refused,
which for a missing field is the whole body.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Protocol = Literal["openai", "anthropic"]
Reach = Literal["computer", "network", "internet"]

MAX_CONTEXT = 100_000_000


class ProviderCreate(BaseModel):
    name: str = Field("", max_length=80, description="The address stands for an empty one")
    protocol: Protocol = "openai"
    base_url: str = Field("", description="Where the provider answers, version included")
    key: Optional[str] = Field(None, description="Its API key; none for a server without keys")


class ProviderUpdate(BaseModel):
    """Partial. The protocol of a provider never changes."""

    name: Optional[str] = Field(None, min_length=1, max_length=80)
    base_url: Optional[str] = None
    key: Optional[str] = Field(None, description="A new API key")
    remove_key: bool = False


class ProviderTest(BaseModel):
    protocol: Protocol = "openai"
    base_url: str = ""
    key: Optional[str] = None
    provider_id: Optional[int] = Field(
        None, description="Try with the key this provider has, when none is given"
    )


class ProviderTestResult(BaseModel):
    result: str = Field(
        ..., description="ok, no_list (it answers, without a list of models), or what went wrong"
    )
    models: Optional[int] = Field(None, description="How many chat models it lists")
    detail: Optional[str] = Field(None, description="The provider's own sentence, if any")


class ProviderResponse(BaseModel):
    id: int
    name: str
    protocol: Protocol
    base_url: str
    reach: Reach = Field(..., description="This computer, its network, or the internet")
    has_key: bool
    key_hint: Optional[str] = Field(None, description="The start and the end of the key")
    reachable: Optional[bool] = Field(None, description="None: not asked yet")
    models_listed: int
    models_shown: int = Field(..., description="Those the model picker shows")
    assistants: int = Field(..., description="Those made from one of its models")
    conversations: int = Field(..., description="Those on one of its models or assistants")


class ProvidersResponse(BaseModel):
    providers: List[ProviderResponse]
    key_location: Literal["system", "file"] = Field(
        ..., description="Where a key is kept: the system's credential store, or Erudi's file"
    )


class ProviderModel(BaseModel):
    """A row of a provider's table of models."""

    id: int = Field(..., description="The model's id in Erudi (llms.id)")
    model: str = Field(..., description="The provider's id for it")
    name: str
    context_window: int
    context_known: bool = Field(..., description="False: the default, no one said")
    in_picker: bool
    by_hand: bool


class ProviderModelsPage(BaseModel):
    models: List[ProviderModel]
    total: int = Field(..., description="Those the search keeps")
    page: int
    pages: int


class ProviderModelAdd(BaseModel):
    model: str = Field(..., description="The provider's id for the model")


class ProviderModelUpdate(BaseModel):
    in_picker: Optional[bool] = None
    context_window: Optional[int] = Field(None, ge=1024, le=MAX_CONTEXT)


class PickerModel(BaseModel):
    """A cloud model as the picker, the header and the settings window need it."""

    model_config = ConfigDict(protected_namespaces=())

    id: int
    name: str
    in_picker: bool = Field(..., description="False: only a conversation still uses it")
    context_window: int
    supports_vision: bool
    supports_tools: bool


class PickerProvider(BaseModel):
    id: int
    name: str
    protocol: Protocol
    reach: Reach
    reachable: Optional[bool] = None
    models: List[PickerModel]


class ProviderReachability(BaseModel):
    id: int
    reachable: bool
