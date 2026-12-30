"""The providers and their models in the database (#901)."""

from typing import Iterable, List, Optional, Tuple

from sqlalchemy import case, func
from sqlalchemy.orm import Session

from src.cloud.listing import ListedModel
from src.database import core
from src.entities.Conversation import Conversation
from src.entities.Llm import CLOUD, Llm
from src.entities.Provider import Provider

# ``Llm.type`` of a cloud model: a family is what a local prompt is written for.
CLOUD_TYPE = "cloud"

# Facts of a model's row that are not the provider's list's: a window the user
# set, or that a refusal gave, holds against what the list says later.
BY_HAND = "by_hand"
CONTEXT_HELD = "context_held"


class Provider_Repository:
    """Synchronous, on the caller's session; the caller commits."""

    def __init__(self, db: Session):
        self.db = db

    def all(self) -> List[Provider]:
        return self.db.query(Provider).order_by(Provider.id).all()

    def get(self, provider_id: int) -> Optional[Provider]:
        return self.db.get(Provider, provider_id)

    def add(self, **values) -> Provider:
        provider = Provider(**values)
        self.db.add(provider)
        self.db.flush()
        return provider

    def delete(self, provider: Provider) -> None:
        """With its models (server-side cascade); their conversations stay,
        without a model."""
        self.db.delete(provider)

    def counts(self, provider_id: int) -> Tuple[int, int, int]:
        """How many models it has, how many the picker shows, and how many
        conversations are on one of them (ephemeral ones aside)."""
        listed, shown = (
            self.db.query(func.count(Llm.id), func.count(Llm.id).filter(Llm.in_picker))
            .filter(Llm.provider_id == provider_id)
            .one()
        )
        conversations = (
            self.db.query(func.count(Conversation.id))
            .join(Llm, Conversation.llm_id == Llm.id)
            .filter(Llm.provider_id == provider_id, Conversation.ephemeral.is_(False))
            .scalar()
        )
        return listed, shown, conversations

    def models_page(
        self, provider_id: int, search: str, page: int, size: int
    ) -> Tuple[List[Llm], int, int]:
        """One page of its models, the shown ones first then by name, how many
        the search keeps, and the page this is (the last one at most)."""
        query = self.db.query(Llm).filter(Llm.provider_id == provider_id)
        for word in search.split():
            query = query.filter(
                Llm.name.icontains(word, autoescape=True)
                | Llm.provider_model.icontains(word, autoescape=True)
            )
        total = query.count()
        page = min(page, max(1, -(-total // size)))
        rows = (
            query.order_by(
                case((Llm.in_picker, 0), else_=1), func.lower(Llm.name), Llm.provider_model
            )
            .offset((page - 1) * size)
            .limit(size)
            .all()
        )
        return rows, total, page

    def model(self, provider_id: int, llm_id: int) -> Optional[Llm]:
        return (
            self.db.query(Llm)
            .filter(Llm.id == llm_id, Llm.provider_id == provider_id)
            .one_or_none()
        )

    def model_called(self, provider_id: int, model: str) -> Optional[Llm]:
        return (
            self.db.query(Llm)
            .filter(Llm.provider_id == provider_id, Llm.provider_model == model)
            .one_or_none()
        )

    def add_model(self, provider_id: int, listed: ListedModel, *, shown: bool, **facts) -> Llm:
        llm = Llm(
            name=listed.name,
            local=CLOUD,
            type=CLOUD_TYPE,
            provider_id=provider_id,
            provider_model=listed.id,
            in_picker=shown,
            supports_tools=listed.tools is not False,
            supports_tools_wire=listed.tools is not False,
            generation_hints={**listed.facts(), **facts},
        )
        self.db.add(llm)
        self.db.flush()
        return llm

    def take_list(
        self, provider_id: int, listed: Iterable[ListedModel], shown: Iterable[str] = ()
    ) -> None:
        """Make its models those of ``listed``: the new ones are added (in the
        picker when named in ``shown``), the known ones brought up to date,
        those it no longer offers removed, unless typed by hand."""
        shown = set(shown)
        rows = {
            row.provider_model: row
            for row in self.db.query(Llm).filter(Llm.provider_id == provider_id)
        }
        for model in listed:
            row = rows.pop(model.id, None)
            if row is None:
                self.add_model(provider_id, model, shown=model.id in shown)
                continue
            row.name = model.name
            row.supports_tools = row.supports_tools_wire = model.tools is not False
            row.generation_hints = _up_to_date(row.generation_hints or {}, model.facts())
        for row in rows.values():
            if not (row.generation_hints or {}).get(BY_HAND):
                self.db.delete(row)

    def picker_models(self) -> List[Llm]:
        """The models the picker shows, and those it does not but a
        conversation is still on, the newest first."""
        used = self.db.query(Conversation.llm_id).filter(Conversation.llm_id.isnot(None))
        rows = (
            self.db.query(Llm)
            .filter(Llm.local == CLOUD, Llm.in_picker.is_(True) | Llm.id.in_(used))
            .order_by(Llm.name)
            .all()
        )
        return sorted(rows, key=lambda row: -(row.generation_hints or {}).get("released_at", 0))


def _up_to_date(known: dict, listed: dict) -> dict:
    facts = dict(listed)
    if known.get(CONTEXT_HELD):
        facts[CONTEXT_HELD] = True
        facts["context_length"] = known["context_length"]
    if "images" not in listed and "images" in known:
        facts["images"] = known["images"]
    return facts


def hold_context(llm: Llm, tokens: int) -> None:
    """Set the model's window, for good."""
    llm.generation_hints = {
        **(llm.generation_hints or {}),
        "context_length": tokens,
        CONTEXT_HELD: True,
    }


def remember_facts(llm_id: int, facts: dict) -> None:
    """Keep on a cloud model's row what a refusal said of it
    (``Cloud_Target.learn``); nothing for a model gone meanwhile. Its own
    session: a turn's may be anywhere."""
    db = core.SessionLocal()
    try:
        llm = db.get(Llm, llm_id)
        if llm is None or llm.local != CLOUD:
            return
        window = facts.get("context_length")
        if window is not None:
            hold_context(llm, window)
        if "images" in facts:
            llm.generation_hints = {**(llm.generation_hints or {}), "images": facts["images"]}
        db.commit()
    finally:
        db.close()
