"""The providers and their models in the database (#901)."""

from typing import Dict, List, Optional, Tuple

from sqlalchemy import case, func
from sqlalchemy.orm import Session

from src.cloud.listing import ListedModel, starting_models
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
# The names of those a refusal told, which reading the list again forgets.
TOLD = "told"

# The provider's models themselves, without the KB assistants made from them.
_OFFERED = Llm.is_attached_to_kb.is_(False)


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
        without a model, and the assistants made from them are orphaned."""
        self._orphan_assistants(Llm.provider_id == provider.id)
        self.db.delete(provider)

    def delete_models(self, provider_id: int, models: List[Llm]) -> None:
        names = [llm.provider_model for llm in models]
        self._orphan_assistants(Llm.provider_id == provider_id, Llm.provider_model.in_(names))
        for llm in models:
            self.db.delete(llm)

    def _orphan_assistants(self, *made_from) -> None:
        """The KB assistants that lose their model are left as those of a
        deleted local model are: here, without weights, with their documents
        and their conversations, until the user binds them to another one."""
        self.db.query(Llm).filter(*made_from, Llm.is_attached_to_kb.is_(True)).update(
            {"local": 1, "provider_id": None, "provider_model": None, "in_picker": None}
        )

    def rows_of(self, llm: Llm) -> List[Llm]:
        """The model of ``llm`` and every assistant made from it: what is
        learnt of one holds for all."""
        return (
            self.db.query(Llm)
            .filter(Llm.provider_id == llm.provider_id, Llm.provider_model == llm.provider_model)
            .all()
        )

    def counts(self, provider_id: int) -> Dict[str, int]:
        """Its models, those the picker shows, the assistants made from them,
        and the conversations on any of these (ephemeral ones aside)."""
        listed, shown, assistants = (
            self.db.query(
                func.count(Llm.id).filter(_OFFERED),
                func.count(Llm.id).filter(_OFFERED, Llm.in_picker),
                func.count(Llm.id).filter(~_OFFERED),
            )
            .filter(Llm.provider_id == provider_id)
            .one()
        )
        conversations = (
            self.db.query(func.count(Conversation.id))
            .join(Llm, Conversation.llm_id == Llm.id)
            .filter(Llm.provider_id == provider_id, Conversation.ephemeral.is_(False))
            .scalar()
        )
        return {
            "models_listed": listed,
            "models_shown": shown,
            "assistants": assistants,
            "conversations": conversations,
        }

    def models_page(
        self, provider_id: int, search: str, page: int, size: int
    ) -> Tuple[List[Llm], int, int]:
        """One page of its models, the shown ones first then by name, how many
        the search keeps, and the page this is (the last one at most)."""
        query = self.db.query(Llm).filter(Llm.provider_id == provider_id, _OFFERED)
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
            .filter(Llm.id == llm_id, Llm.provider_id == provider_id, _OFFERED)
            .one_or_none()
        )

    def model_called(self, provider_id: int, model: str) -> Optional[Llm]:
        return (
            self.db.query(Llm)
            .filter(Llm.provider_id == provider_id, Llm.provider_model == model, _OFFERED)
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
            generation_hints={**listed.facts(), **facts},
        )
        set_tools(llm, listed.tools)
        self.db.add(llm)
        return llm

    def forget_told(self, provider_id: int) -> None:
        """Forget what refusals told of its models: a list read again is how
        the user has a wrong one undone."""
        for row in self.db.query(Llm).filter(Llm.provider_id == provider_id):
            facts = row.generation_hints or {}
            told = facts.get(TOLD, ())
            if told:
                row.generation_hints = {
                    name: fact for name, fact in facts.items() if name not in (TOLD, *told)
                }
                set_tools(row, row.generation_hints.get("tools"))

    def take_list(self, provider_id: int, listed: List[ListedModel]) -> None:
        """Make its models those of ``listed``: the new ones are added, the
        known ones brought up to date, those it no longer offers removed,
        unless typed by hand. The newest are in the picker when the provider
        had none of them: it was added while it did not answer, or its address
        leads to another service."""
        rows: Dict[str, Llm] = {}
        assistants: Dict[str, List[Llm]] = {}
        for row in self.db.query(Llm).filter(Llm.provider_id == provider_id):
            if row.is_attached_to_kb:
                assistants.setdefault(row.provider_model, []).append(row)
            else:
                rows[row.provider_model] = row
        shown = set() if any(m.id in rows for m in listed) else set(starting_models(listed))
        for model in listed:
            row = rows.pop(model.id, None)
            if row is None:
                self.add_model(provider_id, model, shown=model.id in shown)
                continue
            row.name = model.name
            for same in (row, *assistants.get(model.id, ())):
                same.generation_hints = _up_to_date(same.generation_hints or {}, model)
                set_tools(same, same.generation_hints.get("tools"))
        gone = [row for row in rows.values() if not (row.generation_hints or {}).get(BY_HAND)]
        self.delete_models(provider_id, gone)

    def picker_models(self) -> List[Llm]:
        """The models the picker shows, and those it does not but a
        conversation is still on, the newest first."""
        used = self.db.query(Conversation.llm_id).filter(Conversation.llm_id.isnot(None))
        rows = (
            self.db.query(Llm)
            .filter(Llm.local == CLOUD, _OFFERED, Llm.in_picker.is_(True) | Llm.id.in_(used))
            .order_by(Llm.name)
            .all()
        )
        return sorted(rows, key=lambda row: -(row.generation_hints or {}).get("released_at", 0))


def set_tools(llm: Llm, verdict: Optional[bool]) -> None:
    """Whether the model calls tools: unless its provider said it does not."""
    llm.supports_tools = llm.supports_tools_wire = verdict is not False


def _up_to_date(known: dict, model: ListedModel) -> dict:
    """The facts of the list; a window the user set, or a refusal gave, holds."""
    facts = model.facts()
    if known.get(CONTEXT_HELD):
        facts[CONTEXT_HELD] = True
        facts["context_length"] = known["context_length"]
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
        for same in Provider_Repository(db).rows_of(llm):
            said = dict(facts)
            window = said.pop("context_length", None)
            if window is not None:
                hold_context(same, window)
            if said:
                known = same.generation_hints or {}
                told = sorted({*known.get(TOLD, ()), *said})
                same.generation_hints = {**known, **said, TOLD: told}
            if "tools" in said:
                set_tools(same, said["tools"])
        db.commit()
    finally:
        db.close()
