"""The catalog ranking: a league of duels on the benchmarks official model cards publish.

Built with the catalog, at build time only (``python -m src.database.catalog_snapshot``):

1. ``benchmark_reader`` reads the official card (README tables and ``model-index``) of
   every general base row of the 15 retained families. ``.eval_results`` files are
   read as a cross-check, reported, never ranked.
2. A model with evidence enough (``is_eligible``: 3 capabilities, or 5 benchmarks)
   plays every other one (``league``). A match is one round per capability both
   published at least one shared benchmark of; a round is worth 1 point, shared by the
   share of those benchmarks each one wins (a tie is half). A benchmark one of them did
   not publish counts neither for nor against. The strengths are Bradley-Terry over the
   round points, with a half-point draw against an average opponent as the prior, so a
   model with few matches does not run away. The rating is ``1000 + 400 log10``
   (strength), Elo-like.
3. Each read row gets ``catalog_facts["benchmarks"]`` (the card's sha256, the publisher
   context it was read with and the values ranked) and ``catalog_facts["ranking"]`` (position, rating, round points, rounds
   played), or ``None``.
4. ``guard`` compares the run with the previous one (the bundled snapshot being
   replaced) and blocks the publication on a regression; ``RankingRun.summary_lines``
   lists what a maintainer reads: unknown names, refused aliases, ambiguities.

Pure but for ``HubCardSource``: the league, the guard and the summary are unit-tested on
recorded cards.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

from src.database.benchmark_reader import (
    UNKNOWN_CONTEXT,
    Context,
    best_values,
    publisher_context,
    read_card,
)
from src.database.benchmark_vocab import CAP_OF, CAPABILITIES
from src.core.logging import logger
from src.database.catalog_facts import KIND_GENERAL

# ============ Eligibility ============

# Evidence a model needs to be ranked: this many capabilities, or this many benchmarks.
ELIGIBLE_MIN_CAPABILITIES = 3
ELIGIBLE_MIN_BENCHMARKS = 5


def is_eligible(values: Mapping[str, float]) -> bool:
    capabilities = {CAP_OF[b] for b in values if CAP_OF.get(b)}
    return (
        len(capabilities) >= ELIGIBLE_MIN_CAPABILITIES
        or len([b for b in values if CAP_OF.get(b)]) >= ELIGIBLE_MIN_BENCHMARKS
    )


# ============ The league ============


@dataclass(frozen=True)
class Round:
    """One capability of a match: the duels on the benchmarks both published, and the
    share of the round's point the first model wins."""

    capability: str
    duels: Tuple[Tuple[str, float, float], ...]  # (benchmark, first's value, second's value)
    share: float


def play_match(a: Mapping[str, float], b: Mapping[str, float]) -> List[Round]:
    """The rounds ``a`` plays against ``b``, in capability order."""
    rounds: List[Round] = []
    for capability in CAPABILITIES:
        duels = tuple(
            (bench, a[bench], b[bench])
            for bench in sorted(a)
            if bench in b and CAP_OF.get(bench) == capability
        )
        if not duels:
            continue
        won = sum(1.0 if va > vb else 0.0 if va < vb else 0.5 for _bench, va, vb in duels)
        rounds.append(Round(capability, duels, won / len(duels)))
    return rounds


@dataclass(frozen=True)
class Standing:
    position: int  # 1 = the strongest
    rating: int
    points: float  # round points won
    rounds: int  # rounds played

    def to_facts(self) -> Dict[str, Any]:
        return {
            "position": self.position,
            "rating": self.rating,
            "points": round(self.points, 4),
            "rounds": self.rounds,
        }


# The draw against an average opponent every model plays once (Bradley-Terry prior).
_PRIOR = 0.5
_MAX_ITERATIONS = 10000
_TOLERANCE = 1e-12


def league(values: Mapping[str, Mapping[str, float]]) -> Dict[str, Standing]:
    """The standings of every model of ``values`` (model -> benchmark -> value).

    Deterministic: models and benchmarks are taken in sorted order, and the same
    input always gives the same standings. Eligibility is the caller's choice.
    """
    models = sorted(values)
    wins: Dict[Tuple[str, str], float] = {}
    games: Dict[Tuple[str, str], int] = {}
    for a, b in itertools.combinations(models, 2):
        rounds = play_match(values[a], values[b])
        if not rounds:
            continue
        won = sum(r.share for r in rounds)
        wins[(a, b)], wins[(b, a)] = won, len(rounds) - won
        games[(a, b)] = games[(b, a)] = len(rounds)
    opponents: Dict[str, List[str]] = {m: [] for m in models}
    for a, b in games:
        opponents[a].append(b)
    for m in models:
        opponents[m].sort()
    strength = {m: 1.0 for m in models}
    for _ in range(_MAX_ITERATIONS):
        new = {}
        for i in models:
            won = sum(wins[(i, j)] for j in opponents[i]) + _PRIOR
            den = sum(games[(i, j)] / (strength[i] + strength[j]) for j in opponents[i])
            den += 2 * _PRIOR / (strength[i] + 1)
            new[i] = won / den
        if not new:
            break
        mean = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        new = {m: v / mean for m, v in new.items()}
        change = max(abs(math.log(new[m] / strength[m])) for m in models)
        strength = new
        if change < _TOLERANCE:
            break
    order = sorted(models, key=lambda m: (-strength[m], m))
    return {
        m: Standing(
            position=order.index(m) + 1,
            rating=round(1000 + 400 * math.log10(strength[m])),
            points=sum(wins[(m, j)] for j in opponents[m]),
            rounds=sum(games[(m, j)] for j in opponents[m]),
        )
        for m in models
    }


# ============ Reading the cards ============

CARD_READ = "read"
CARD_GATED = "gated"
CARD_MISSING = "missing"
CARD_FAILED = "failed"


@dataclass(frozen=True)
class CardFetch:
    """What fetching a card gave: its text when ``status`` is ``read``."""

    status: str
    text: Optional[str] = None
    error: Optional[str] = None


class CardSource(Protocol):
    def publisher_repos(self, org: str) -> Optional[List[str]]:
        """Every repository id of ``org``; ``None`` when they could not be listed."""
        ...

    def readme(self, repo: str) -> CardFetch: ...

    def eval_files(self, repo: str) -> Dict[str, str]: ...


def card_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)


def card_front_matter(text: str) -> Optional[Dict[str, Any]]:
    """The card's YAML front matter (``model-index`` lives there), or ``None``."""
    import yaml

    m = _FRONT_MATTER.match(text or "")
    if not m:
        return None
    try:
        data = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        # A front matter YAML cannot parse holds no model-index the reader could use.
        return None
    return data if isinstance(data, dict) else None


@dataclass
class CardReport:
    """One card of the run, for the summary."""

    repo: str
    family: str
    status: str
    values: int = 0
    eligible: bool = False
    error: Optional[str] = None


@dataclass
class RankingRun:
    """What the reader and the league did in one catalog build."""

    cards: List[CardReport] = field(default_factory=list)
    unknown_names: Counter = field(default_factory=Counter)
    refused_aliases: Counter = field(default_factory=Counter)
    ambiguities: List[Tuple[str, str]] = field(default_factory=list)
    # Benchmark tables where no column names the card's model (a comparison of other
    # checkpoints, a header variant the reader refuses), per card.
    unidentified: Counter = field(default_factory=Counter)
    eval_disagreements: List[Tuple[str, str, float, float]] = field(default_factory=list)
    # Cards read with the strict context: their publisher's list failed or lacks them.
    unknown_context: List[str] = field(default_factory=list)
    guard: Optional["GuardVerdict"] = None

    def summary_lines(self, top: int = 40) -> List[str]:
        by_status = Counter(c.status for c in self.cards)
        ranked = [c for c in self.cards if c.eligible]
        lines = [
            f"Ranking: {len(self.cards)} cards of the retained families "
            f"({', '.join(f'{k} {v}' for k, v in sorted(by_status.items()))}); "
            f"{sum(c.values for c in self.cards)} values read for the ranking, "
            f"{len(ranked)} models ranked",
        ]
        families = sorted({c.family for c in self.cards})
        lines.append(
            "Ranked models per family: "
            + ", ".join(f"{f} {sum(1 for c in ranked if c.family == f)}" for f in families)
        )
        unread = [c for c in self.cards if c.status != CARD_READ]
        if unread:
            lines.append(
                "Cards not read: "
                + ", ".join(
                    f"{c.repo} ({c.status}{': ' + c.error if c.error else ''})" for c in unread
                )
            )
        if self.unknown_context:
            lines.append(
                "Publisher's repositories unknown, cards read strictly: "
                + ", ".join(self.unknown_context)
            )
        empty = [c.repo for c in self.cards if c.status == CARD_READ and not c.values]
        if empty:
            lines.append(
                "Cards read without a ranked value (results in images, or names the "
                f"vocabulary lacks): {', '.join(empty)}"
            )
        if self.unknown_names:
            lines.append(
                "Benchmark names the vocabulary does not know, by frequency: "
                + ", ".join(f"{n} ({k})" for n, k in self.unknown_names.most_common(top))
            )
        if self.refused_aliases:
            lines.append(
                "Assumed aliases refused (holes, not values): "
                + ", ".join(f"{n} ({k})" for n, k in sorted(self.refused_aliases.items()))
            )
        if self.unidentified:
            lines.append(
                "Benchmark tables where no column names the card's model: "
                + ", ".join(f"{repo} ({n})" for repo, n in sorted(self.unidentified.items()))
            )
        for repo, note in self.ambiguities:
            lines.append(f"Ambiguity: {repo}: {note}")
        for repo, bench, eval_value, table_value in self.eval_disagreements:
            lines.append(
                f".eval_results disagrees: {repo} {bench}: {eval_value:g} "
                f"(card table {table_value:g})"
            )
        if self.guard is not None:
            lines.extend(self.guard.lines())
        return lines


def _read_one(
    repo: str, source: CardSource, context: Context, run: RankingRun
) -> Tuple[CardFetch, Dict[str, float]]:
    fetch = source.readme(repo)
    if fetch.status != CARD_READ or fetch.text is None:
        return fetch, {}
    res = read_card(
        repo,
        fetch.text,
        eval_files=source.eval_files(repo),
        card_data=card_front_matter(fetch.text),
        context=context,
    )
    values = best_values(res)
    for r in res.readings:
        if r.source == "eval_results":
            continue
        if r.benchmark is None and r.mode not in ("tools", "heavy"):
            run.unknown_names[r.raw_name] += 1
        elif r.assumed:
            run.refused_aliases[f"{r.raw_name} -> {r.benchmark}"] += 1
    for note in res.notes:
        if "ambiguous" in note:
            run.ambiguities.append((repo, note))
        elif "no column identifies" in note:
            run.unidentified[repo] += 1
    for r in res.readings:
        if (
            r.source == "eval_results"
            and r.benchmark in values
            and r.mode is None
            and abs(r.value - values[r.benchmark]) > 1e-6
        ):
            run.eval_disagreements.append((repo, r.benchmark, r.value, values[r.benchmark]))
    return fetch, values


def ranked_scope(facts: Optional[Mapping[str, Any]]) -> bool:
    """Whether a base row's card is read for the ranking: a general model of one of the
    retained families (a coder, a guard or a vision-only model is not ranked)."""
    return bool(facts) and bool(facts.get("family")) and facts.get("kind") == KIND_GENERAL


def rank_catalog(
    base_rows: Sequence[Any],
    source: CardSource,
) -> RankingRun:
    """Read the cards of ``base_rows`` (catalog ``Llm`` rows with ``catalog_facts``), play
    the league, and write ``benchmarks`` and ``ranking`` into each row's facts."""
    run = RankingRun()
    by_repo: Dict[str, List[Any]] = {}
    for row in base_rows:
        facts = row.catalog_facts if isinstance(row.catalog_facts, dict) else None
        if not facts:
            continue
        if not ranked_scope(facts):
            row.catalog_facts = {**facts, "benchmarks": None, "ranking": None}
            continue
        by_repo.setdefault(facts["base_repo"], []).append(row)
    values_of: Dict[str, Dict[str, float]] = {}
    sha_of: Dict[str, str] = {}
    context_of: Dict[str, Context] = {}
    listed: Dict[str, Optional[List[str]]] = {}
    for repo in sorted(by_repo):
        family = by_repo[repo][0].catalog_facts["family"]
        org = repo.split("/", 1)[0]
        if org not in listed:
            listed[org] = source.publisher_repos(org)
        context_of[repo] = publisher_context(repo, listed[org])
        if context_of[repo] is UNKNOWN_CONTEXT:
            run.unknown_context.append(repo)
        fetch, values = _read_one(repo, source, context_of[repo], run)
        run.cards.append(CardReport(repo, family, fetch.status, len(values), error=fetch.error))
        if fetch.status == CARD_READ and fetch.text is not None:
            sha_of[repo] = card_sha256(fetch.text)
            values_of[repo] = values
    eligible = {repo: v for repo, v in values_of.items() if is_eligible(v)}
    standings = league(eligible)
    for card in run.cards:
        card.eligible = card.repo in standings
    for repo, rows in by_repo.items():
        benchmarks = (
            {
                "card_sha256": sha_of[repo],
                "context": context_of[repo].to_facts(),
                "values": dict(sorted(values_of[repo].items())),
            }
            if repo in sha_of
            else None
        )
        ranking = standings[repo].to_facts() if repo in standings else None
        for row in rows:
            row.catalog_facts = {**row.catalog_facts, "benchmarks": benchmarks, "ranking": ranking}
    return run


# ============ The Hub ============


class HubCardSource:
    """Cards read from the Hugging Face Hub. ``hf_api`` is an anonymous client
    (``config.anonymous_hf_api``): a card reads the same on every machine."""

    def __init__(self, hf_api: Any) -> None:
        self._hf_api = hf_api

    def publisher_repos(self, org: str) -> Optional[List[str]]:
        try:
            return sorted(m.id for m in self._hf_api.list_models(author=org)) or None
        except Exception as e:
            # The org's cards are read with the strict context, and the summary names them.
            logger.warning(f"Listing the repositories of {org} failed: {type(e).__name__}")
            return None

    def readme(self, repo: str) -> CardFetch:
        from huggingface_hub.errors import (
            EntryNotFoundError,
            GatedRepoError,
            RepositoryNotFoundError,
        )

        try:
            path = self._hf_api.hf_hub_download(repo_id=repo, filename="README.md")
        except GatedRepoError:
            return CardFetch(CARD_GATED)
        except (EntryNotFoundError, RepositoryNotFoundError):
            return CardFetch(CARD_MISSING)
        except Exception as e:
            # A card the Hub did not serve this run is a hole for this run; the guard
            # weighs the values it costs against the previous run.
            return CardFetch(CARD_FAILED, error=type(e).__name__)
        with open(path, "rb") as f:
            return CardFetch(CARD_READ, f.read().decode("utf-8", errors="replace"))

    def eval_files(self, repo: str) -> Dict[str, str]:
        try:
            names = [
                n
                for n in (s.rfilename for s in self._hf_api.model_info(repo).siblings or [])
                if n.startswith(".eval_results/") and n.endswith((".yaml", ".yml"))
            ]
            out = {}
            for name in sorted(names):
                path = self._hf_api.hf_hub_download(repo_id=repo, filename=name)
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    out[name] = f.read()
            return out
        except Exception:
            # The cross-check is optional: without the files there is nothing to compare.
            return {}


# ============ The publication guard ============

# Thresholds against the previous run (the bundled snapshot the build replaces).
MIN_VALUES_KEPT = 0.90  # ranked values may not fall below 90 % of the previous run's
MAX_MODELS_LOST_SHARE = 0.10  # ranked models may not fall by more than 10 %...
MAX_MODELS_LOST = 3  # ...nor by more than 3


@dataclass
class GuardVerdict:
    blocked: bool
    reasons: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def lines(self) -> List[str]:
        head = "Ranking guard: BLOCKED" if self.blocked else "Ranking guard: passed"
        return (
            [head] + [f"  blocks: {r}" for r in self.reasons] + [f"  note: {n}" for n in self.notes]
        )


def _facts_by_repo(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    out: Dict[str, Mapping[str, Any]] = {}
    for facts in rows:
        if isinstance(facts, Mapping) and ranked_scope(facts):
            out.setdefault(facts["base_repo"], facts)
    return out


def _ranked_values(facts: Mapping[str, Any]) -> int:
    if not facts.get("ranking") or not facts.get("benchmarks"):
        return 0
    return len(facts["benchmarks"].get("values") or {})


def guard(
    previous: Iterable[Mapping[str, Any]], current: Iterable[Mapping[str, Any]]
) -> GuardVerdict:
    """Whether the ranking of ``current`` may replace that of ``previous`` (both: the
    ``catalog_facts`` of base rows).

    Blocks when a card whose sha256 did not change gives a different value, or loses
    one, for a benchmark it ranked before (the reader is deterministic: that is a
    regression); when the ranked values fall below ``MIN_VALUES_KEPT`` of the previous
    run's; when the ranked models fall by more than ``MAX_MODELS_LOST_SHARE`` or more than
    ``MAX_MODELS_LOST``; or when a family that had a ranked model has none, unless every
    card of its previously ranked models changed. A value an unchanged card gains (a
    vocabulary grown since) is noted, never blocking.
    """
    prev, cur = _facts_by_repo(previous), _facts_by_repo(current)
    verdict = GuardVerdict(blocked=False)
    if not any(f.get("benchmarks") for f in prev.values()):
        verdict.notes.append("no previous ranking to compare with")
        return verdict
    for repo in sorted(prev.keys() & cur.keys()):
        old, new = prev[repo].get("benchmarks"), cur[repo].get("benchmarks")
        if not old or not new or old.get("card_sha256") != new.get("card_sha256"):
            continue
        old_values, new_values = old.get("values") or {}, new.get("values") or {}
        for bench in sorted(old_values):
            if bench not in new_values:
                verdict.reasons.append(f"{repo}: unchanged card, {bench} is no longer read")
            elif new_values[bench] != old_values[bench]:
                verdict.reasons.append(
                    f"{repo}: unchanged card, {bench} reads {new_values[bench]:g} "
                    f"instead of {old_values[bench]:g}"
                )
        gained = sorted(set(new_values) - set(old_values))
        if gained:
            verdict.notes.append(f"{repo}: unchanged card, now also reads {', '.join(gained)}")
    prev_values = sum(_ranked_values(f) for f in prev.values())
    cur_values = sum(_ranked_values(f) for f in cur.values())
    if prev_values and cur_values < MIN_VALUES_KEPT * prev_values:
        verdict.reasons.append(
            f"ranked values fell from {prev_values} to {cur_values} "
            f"(floor {MIN_VALUES_KEPT:.0%})"
        )
    prev_ranked = {r for r, f in prev.items() if f.get("ranking")}
    cur_ranked = {r for r, f in cur.items() if f.get("ranking")}
    lost = len(prev_ranked) - len(cur_ranked)
    if lost > MAX_MODELS_LOST or lost > MAX_MODELS_LOST_SHARE * len(prev_ranked):
        verdict.reasons.append(
            f"ranked models fell from {len(prev_ranked)} to {len(cur_ranked)} "
            f"(at most {MAX_MODELS_LOST_SHARE:.0%} and {MAX_MODELS_LOST} may go)"
        )
    families = sorted({prev[r]["family"] for r in prev_ranked})
    for family in families:
        if any(cur[r]["family"] == family for r in cur_ranked):
            continue
        before = [r for r in prev_ranked if prev[r]["family"] == family]
        unchanged = [
            r
            for r in before
            if r in cur
            and (cur[r].get("benchmarks") or {}).get("card_sha256")
            == (prev[r].get("benchmarks") or {}).get("card_sha256")
        ]
        if unchanged:
            verdict.reasons.append(
                f"family {family} has no ranked model any more, "
                f"though the card of {', '.join(sorted(unchanged))} did not change"
            )
        else:
            verdict.notes.append(f"family {family} has no ranked model any more; its cards changed")
    verdict.blocked = bool(verdict.reasons)
    return verdict
