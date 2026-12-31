"""The cloud providers of the user (#901): adding, changing, listing.

Two promises. A key is in the credential store only while a provider names it:
written before the row that names it, deleted before the row that no longer
does, the whole of it once begun. And it is only ever sent to the origin it was
given for: another scheme, host or port asks for it again. What changes a
provider reads it, waits (for its list, for the store), then writes: one at a
time on each provider (``_alone_on``).
"""

from __future__ import annotations

import asyncio
from typing import Coroutine, List, Optional, Tuple
from weakref import WeakValueDictionary

from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from src.cloud import address, failures, keys, reachability
from src.cloud.address import AddressRefused
from src.cloud.listing import MAX_ID_CHARS, ListedModel, list_models
from src.cloud.model import CloudModel
from src.core import secret_store
from src.core.exceptions import (
    CloudCallException,
    ProviderNotFoundException,
    ProviderRefusedException,
)
from src.core.logging import logger
from src.domains.providers.repository import (
    BY_HAND,
    Provider_Repository,
    hold_context,
)
from src.domains.providers.schemas import (
    PickerModel,
    PickerProvider,
    ProviderCreate,
    ProviderModel,
    ProviderModelsPage,
    ProviderModelUpdate,
    ProviderReachability,
    ProviderResponse,
    ProvidersResponse,
    ProviderTest,
    ProviderTestResult,
    ProviderUpdate,
)
from src.engines.base_engine import wait_shielded
from src.entities.Llm import Llm
from src.entities.Provider import Provider, new_key_ref

PAGE_SIZE = 8

INVALID_KEY = "invalid_key"
KEY_NEEDED_AGAIN = "key_needed_again"
INVALID_MODEL = "invalid_model"
MODEL_KNOWN = "model_known"

OK = "ok"
NO_LIST = "no_list"


# The lock of each provider being changed, there while someone holds it.
_locks: WeakValueDictionary = WeakValueDictionary()


def _alone_on(provider_id: int) -> asyncio.Lock:
    return _locks.setdefault(provider_id, asyncio.Lock())


async def _to_its_end(work: Coroutine):
    """``work`` whole, even for a request cancelled meanwhile (the app quits)."""
    task = asyncio.create_task(work)
    if await wait_shielded(task):
        raise asyncio.CancelledError()
    return task.result()


def _checked_address(raw: str, protocol: str) -> str:
    try:
        return address.normalized(raw, protocol)
    except AddressRefused as exc:
        raise ProviderRefusedException(exc.reason) from None


def _checked_key(raw: Optional[str]) -> Optional[str]:
    """The key without the spaces a paste brings, None for an empty field."""
    key = (raw or "").strip()
    if not key:
        return None
    if not keys.is_valid(key):
        raise ProviderRefusedException(INVALID_KEY)
    return key


class Provider_Service:
    def __init__(self, db: Session):
        self.db = db
        self.repo = Provider_Repository(db)

    # ------------------------------------------------------------ the providers

    async def all(self) -> ProvidersResponse:
        """Every provider, for the Settings card, each with the ends of its
        key: this reads the credential store, which the picker never does."""
        providers = await run_in_threadpool(self.repo.all)
        return ProvidersResponse(
            providers=[await self._shown(provider) for provider in providers],
            key_location=await secret_store.location(),
        )

    async def create(self, payload: ProviderCreate) -> ProviderResponse:
        base_url = _checked_address(payload.base_url, payload.protocol)
        key = _checked_key(payload.key)
        listed, reached = await self._list_now(base_url, payload.protocol, key)

        key_ref = new_key_ref() if key else None
        name = Provider(key_ref=key_ref).secret_name

        async def write() -> Provider:
            try:
                if key:
                    await keys.save(name, key)
                return await run_in_threadpool(self._insert, payload, base_url, key_ref, listed)
            except Exception:
                await keys.forget(name)
                raise

        provider = await _to_its_end(write())
        reachability.note(provider.id, reached)
        logger.info(
            f"Provider added: id={provider.id}, protocol={provider.protocol}, "
            f"key={'yes' if key else 'no'}, models={len(listed)}"
        )
        return await self._shown(provider)

    def _insert(
        self,
        payload: ProviderCreate,
        base_url: str,
        key_ref: Optional[str],
        listed: List[ListedModel],
    ) -> Provider:
        provider = self.repo.add(
            name=(payload.name.strip() or base_url)[:80],
            protocol=payload.protocol,
            base_url=base_url,
            key_ref=key_ref,
        )
        self.repo.take_list(provider.id, listed)
        self.db.commit()
        self.db.refresh(provider)
        return provider

    async def update(self, provider_id: int, payload: ProviderUpdate) -> ProviderResponse:
        async with _alone_on(provider_id):
            return await self._update(await self._get(provider_id), payload)

    async def _update(self, provider: Provider, payload: ProviderUpdate) -> ProviderResponse:
        base_url = provider.base_url
        if payload.base_url is not None:
            base_url = _checked_address(payload.base_url, provider.protocol)
        key = _checked_key(payload.key)
        old_secret = provider.secret_name
        moved = address.origin(base_url) != address.origin(provider.base_url)
        if moved and old_secret and key is None and not payload.remove_key:
            raise ProviderRefusedException(KEY_NEEDED_AGAIN, status_code=409)

        changed = base_url != provider.base_url or key is not None or payload.remove_key
        listed, reached = [], False
        if changed:
            tried = key or (None if payload.remove_key else await keys.read(old_secret))
            listed, reached = await self._list_now(base_url, provider.protocol, tried)

        # A new entry, never the old one overwritten: a failure on the way
        # leaves the provider with the key and the address it had.
        key_ref = new_key_ref() if key else None if payload.remove_key else provider.key_ref
        new_secret = Provider(key_ref=key_ref).secret_name

        def change() -> None:
            if payload.name is not None:
                provider.name = payload.name.strip() or provider.name
            provider.base_url = base_url
            provider.key_ref = key_ref
            if listed:
                self.repo.take_list(provider.id, listed)
            self.db.flush()

        async def write() -> None:
            try:
                if key:
                    await keys.save(new_secret, key)
                await run_in_threadpool(change)
                if old_secret != new_secret:
                    await keys.forget(old_secret)
                await run_in_threadpool(self.db.commit)
            except Exception:
                await run_in_threadpool(self.db.rollback)
                if key:
                    await keys.forget(new_secret)
                raise

        await _to_its_end(write())
        await run_in_threadpool(self.db.refresh, provider)
        if changed:
            reachability.note(provider.id, reached)
        return await self._shown(provider)

    async def delete(self, provider_id: int) -> None:
        async with _alone_on(provider_id):
            provider = await self._get(provider_id)

            def remove() -> None:
                self.repo.delete(provider)
                self.db.commit()

            async def write() -> None:
                await keys.forget(provider.secret_name)
                await run_in_threadpool(remove)

            await _to_its_end(write())
        reachability.forget(provider_id)
        logger.info(f"Provider deleted: id={provider_id}")

    async def test(self, payload: ProviderTest) -> ProviderTestResult:
        """Whether a provider being typed answers, before it is saved. The key
        a provider already has is tried only at the origin it was given for."""
        base_url = _checked_address(payload.base_url, payload.protocol)
        key = _checked_key(payload.key)
        if key is None and payload.provider_id is not None:
            provider = await self._get(payload.provider_id)
            if address.origin(base_url) == address.origin(provider.base_url):
                key = await keys.read(provider.secret_name)
        try:
            listed = await list_models(base_url, payload.protocol, key)
        except CloudCallException as exc:
            return ProviderTestResult(result=exc.kind, detail=exc.message)
        if listed is None:
            return ProviderTestResult(result=NO_LIST)
        return ProviderTestResult(result=OK, models=sum(model.chat for model in listed))

    # --------------------------------------------------------------- the models

    async def refresh(self, provider_id: int) -> ProviderResponse:
        """Read its list again, and forget what refusals told of its models. A
        provider without a list keeps the models it has."""
        async with _alone_on(provider_id):
            return await self._refresh(await self._get(provider_id))

    async def _refresh(self, provider: Provider) -> ProviderResponse:
        try:
            listed = await list_models(
                provider.base_url, provider.protocol, await keys.read(provider.secret_name)
            )
        except CloudCallException as exc:
            if exc.kind == failures.UNREACHABLE:
                reachability.note(provider.id, False)
            raise
        reachability.note(provider.id, True)

        def write() -> None:
            self.repo.forget_told(provider.id)
            if listed:
                self.repo.take_list(provider.id, _chat(listed))
            self.db.commit()

        await run_in_threadpool(write)
        return await self._shown(provider)

    async def models(self, provider_id: int, search: str, page: int) -> ProviderModelsPage:
        """A page past the last one (the list got shorter) is the last one."""
        await self._get(provider_id)
        rows, total, page = await run_in_threadpool(
            self.repo.models_page, provider_id, search, page, PAGE_SIZE
        )
        return ProviderModelsPage(
            models=[_row(row) for row in rows],
            total=total,
            page=page,
            pages=max(1, -(-total // PAGE_SIZE)),
        )

    async def add_model(self, provider_id: int, raw: str) -> ProviderModel:
        """A model the provider does not list, by the id it knows it by."""
        await self._get(provider_id)
        model = raw.strip()
        if not model or len(model) > MAX_ID_CHARS or not model.isprintable():
            raise ProviderRefusedException(INVALID_MODEL)

        def write() -> Llm:
            if self.repo.model_called(provider_id, model) is not None:
                raise ProviderRefusedException(MODEL_KNOWN, status_code=409)
            row = self.repo.add_model(
                provider_id, ListedModel(model, model), shown=True, **{BY_HAND: True}
            )
            self.db.commit()
            return row

        return _row(await run_in_threadpool(write))

    async def update_model(
        self, provider_id: int, llm_id: int, payload: ProviderModelUpdate
    ) -> ProviderModel:
        row = await self._model(provider_id, llm_id)

        def write() -> None:
            if payload.in_picker is not None:
                row.in_picker = payload.in_picker
            if payload.context_window is not None:
                for same in self.repo.rows_of(row):
                    hold_context(same, payload.context_window)
            self.db.commit()

        await run_in_threadpool(write)
        return _row(row)

    async def remove_model(self, provider_id: int, llm_id: int) -> None:
        """Only one typed by hand: a listed one would come back."""
        row = await self._model(provider_id, llm_id)
        if not (row.generation_hints or {}).get(BY_HAND):
            raise ProviderRefusedException(INVALID_MODEL)

        def write() -> None:
            self.repo.delete_models(provider_id, [row])
            self.db.commit()

        await run_in_threadpool(write)

    # --------------------------------------------------------------- the picker

    async def picker(self) -> List[PickerProvider]:
        """The cloud half of the model picker: no key read, nothing asked."""

        def read() -> List[PickerProvider]:
            rows = self.repo.picker_models()
            return [
                PickerProvider(
                    id=provider.id,
                    name=provider.name,
                    protocol=provider.protocol,
                    reach=provider.reach,
                    reachable=reachability.known(provider.id),
                    models=[_picked(row) for row in rows if row.provider_id == provider.id],
                )
                for provider in self.repo.all()
            ]

        return await run_in_threadpool(read)

    async def check(self) -> List[ProviderReachability]:
        """Ask every provider whether it answers, without its key."""
        providers = await run_in_threadpool(self.repo.all)
        await reachability.check([(p.id, p.base_url, p.protocol) for p in providers])
        return [
            ProviderReachability(id=p.id, reachable=bool(reachability.known(p.id)))
            for p in providers
        ]

    # ------------------------------------------------------------------- shared

    async def _get(self, provider_id: int) -> Provider:
        provider = await run_in_threadpool(self.repo.get, provider_id)
        if provider is None:
            raise ProviderNotFoundException(provider_id)
        return provider

    async def _model(self, provider_id: int, llm_id: int) -> Llm:
        row = await run_in_threadpool(self.repo.model, provider_id, llm_id)
        if row is None:
            raise ProviderNotFoundException(provider_id)
        return row

    async def _list_now(
        self, base_url: str, protocol: str, key: Optional[str]
    ) -> Tuple[List[ListedModel], bool]:
        """Its chat models, none for a provider without a list or that cannot
        give it now, and whether it answered: it can be saved all the same. A
        key it refuses cannot."""
        try:
            return _chat(await list_models(base_url, protocol, key) or []), True
        except CloudCallException as exc:
            if exc.kind in failures.TRANSIENT:
                return [], exc.kind != failures.UNREACHABLE
            raise

    async def _shown(self, provider: Provider) -> ProviderResponse:
        counts = await run_in_threadpool(self.repo.counts, provider.id)
        hint = None
        if provider.secret_name is not None:
            try:
                hint = keys.shown(await keys.read(provider.secret_name))
            except CloudCallException as exc:
                # The card says a key is there and not what it is; a turn that
                # needs it says why it cannot be read.
                logger.warning(f"The key of provider {provider.id} cannot be read: {exc.message}")
        return ProviderResponse(
            id=provider.id,
            name=provider.name,
            protocol=provider.protocol,
            base_url=provider.base_url,
            reach=provider.reach,
            has_key=provider.key_ref is not None,
            key_hint=hint,
            reachable=reachability.known(provider.id),
            **counts,
        )


def _chat(listed: List[ListedModel]) -> List[ListedModel]:
    return [model for model in listed if model.chat]


def _row(llm: Llm) -> ProviderModel:
    facts = llm.generation_hints or {}
    return ProviderModel(
        id=llm.id,
        model=llm.provider_model,
        name=llm.name,
        context_window=CloudModel.of(llm).window,
        context_known="context_length" in facts,
        in_picker=llm.in_picker,
        by_hand=bool(facts.get(BY_HAND)),
    )


def _picked(llm: Llm) -> PickerModel:
    cloud = CloudModel.of(llm)
    return PickerModel(
        id=llm.id,
        name=llm.name,
        in_picker=llm.in_picker,
        context_window=cloud.window,
        supports_vision=cloud.sees_images,
        supports_tools=bool(llm.supports_tools),
    )
