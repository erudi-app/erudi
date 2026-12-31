"""Routes of the cloud providers (#901), under ``/erudi/providers``.

A refusal is a 4xx whose ``detail.reason`` the interface words; what a
provider answered badly is a 502 with the ``kind`` of ``src.cloud.failures`` as
its reason."""

from typing import List

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from src.database.core import get_db
from src.domains.providers.schemas import (
    PickerProvider,
    ProviderCreate,
    ProviderModel,
    ProviderModelAdd,
    ProviderModelsPage,
    ProviderModelUpdate,
    ProviderReachability,
    ProviderResponse,
    ProvidersResponse,
    ProviderTest,
    ProviderTestResult,
    ProviderUpdate,
)
from src.domains.providers.services import Provider_Service

router = APIRouter(prefix="/providers", tags=["providers"])


def get_service(db: Session = Depends(get_db)) -> Provider_Service:
    return Provider_Service(db)


@router.get("/", response_model=ProvidersResponse)
async def get_providers(service: Provider_Service = Depends(get_service)):
    """Every provider, for the Settings card, and where keys are kept."""
    return await service.all()


@router.post("/", response_model=ProviderResponse, status_code=status.HTTP_201_CREATED)
async def create_provider(
    payload: ProviderCreate, service: Provider_Service = Depends(get_service)
):
    """Add a provider: its key to the credential store, its chat models to the
    database, the five newest of them to the picker. One that cannot be reached
    is added without models; a key it refuses is not."""
    return await service.create(payload)


@router.post("/test", response_model=ProviderTestResult)
async def try_provider(payload: ProviderTest, service: Provider_Service = Depends(get_service)):
    """Whether a provider being typed answers. Nothing is saved."""
    return await service.test(payload)


@router.get("/picker", response_model=List[PickerProvider])
async def get_picker(service: Provider_Service = Depends(get_service)):
    """The cloud models the picker offers, by provider."""
    return await service.picker()


@router.post("/check", response_model=List[ProviderReachability])
async def check_providers(service: Provider_Service = Depends(get_service)):
    """Ask every provider whether it answers (no key is sent)."""
    return await service.check()


@router.patch("/{provider_id}", response_model=ProviderResponse)
async def update_provider(
    provider_id: int, payload: ProviderUpdate, service: Provider_Service = Depends(get_service)
):
    """Change its name, its address or its key. Another scheme, host or port
    asks for the key again (409, ``key_needed_again``)."""
    return await service.update(provider_id, payload)


@router.delete("/{provider_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_provider(provider_id: int, service: Provider_Service = Depends(get_service)):
    """Delete it, its key and its models. Its conversations stay, and ask for
    another model."""
    await service.delete(provider_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{provider_id}/refresh", response_model=ProviderResponse)
async def refresh_provider(provider_id: int, service: Provider_Service = Depends(get_service)):
    """Read its list of models again."""
    return await service.refresh(provider_id)


@router.get("/{provider_id}/models", response_model=ProviderModelsPage)
async def get_provider_models(
    provider_id: int,
    q: str = Query("", max_length=200),
    page: int = Query(1, ge=1, le=100_000),
    service: Provider_Service = Depends(get_service),
):
    """A page of its models, those the picker shows first."""
    return await service.models(provider_id, q, page)


@router.post(
    "/{provider_id}/models", response_model=ProviderModel, status_code=status.HTTP_201_CREATED
)
async def add_provider_model(
    provider_id: int, payload: ProviderModelAdd, service: Provider_Service = Depends(get_service)
):
    """Add a model by the id the provider knows it by."""
    return await service.add_model(provider_id, payload.model)


@router.patch("/{provider_id}/models/{llm_id}", response_model=ProviderModel)
async def update_provider_model(
    provider_id: int,
    llm_id: int,
    payload: ProviderModelUpdate,
    service: Provider_Service = Depends(get_service),
):
    """Show it in the picker or not, or set its context window."""
    return await service.update_model(provider_id, llm_id, payload)


@router.delete("/{provider_id}/models/{llm_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_provider_model(
    provider_id: int, llm_id: int, service: Provider_Service = Depends(get_service)
):
    """Remove a model that was added by hand."""
    await service.remove_model(provider_id, llm_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
