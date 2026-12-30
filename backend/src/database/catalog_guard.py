"""What stops a catalog from being published: the verdict, and the checks on its rows.

Nobody reads the weekly catalog before it is signed and published, and the build never fails
on a Hub that answers badly: a listing that fails leaves its rows out, a file that cannot be
read leaves its field empty. So each run is held to the previous one, here for the rows and
their content, in ``catalog_ranking.guard`` for the ranking.

Every reason to block has a short stable code. The maintainer publishes a blocked run by
naming the codes, for one format, each with why (``parse_acceptances``); any other reason
still blocks.

The floors come from the committed snapshots of June to December 2026: the figure beside
each is the worst step from one build to the next, for either format.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Sequence, Tuple

Rows = Sequence[Mapping[str, Any]]

# The catalog's formats (``BaseEngine.FORMAT_TAG``).
FORMATS = ("mlx", "gguf")

# Base rows, community rows. Worst: 353 to 318 community rows, 90 %.
MIN_ROWS_KEPT = 0.85
# Base rows of a publisher that had at least five. Worst: 50 % (SmolLM, 10 to 5 and 8 to 4);
# within a week, 72 % (Nemotron, 18 to 13).
MIN_PUBLISHER_ROWS_KEPT = 0.40
MIN_ROWS_OF_A_PUBLISHER = 5


class Reason(NamedTuple):
    code: str
    text: str


@dataclass
class GuardVerdict:
    reasons: List[Reason] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    # The codes the maintainer lifted for this run, each with why.
    accepted: Dict[str, str] = field(default_factory=dict)

    @property
    def blocking(self) -> List[Reason]:
        return [r for r in self.reasons if r.code not in self.accepted]

    @property
    def blocked(self) -> bool:
        return bool(self.blocking)

    def accept(self, acceptances: Mapping[str, str]) -> None:
        """Lift the reasons of these codes, for this run. The others go on blocking."""
        raised = {r.code for r in self.reasons}
        for code, why in acceptances.items():
            if code in raised:
                self.accepted[code] = why
            else:
                self.notes.append(f"accepted for nothing, this run does not raise it: {code}")

    def lines(self) -> List[str]:
        out = [f"Publication guard: {'BLOCKED' if self.blocked else 'passed'}"]
        for code, text in self.reasons:
            if code in self.accepted:
                out.append(f"  accepted [{code}] {text} (maintainer: {self.accepted[code]})")
            else:
                out.append(f"  blocks [{code}] {text}")
        return out + [f"  note: {n}" for n in self.notes]


_ACCEPTANCE = re.compile(r"(?P<format>[a-z]+)/(?P<code>[a-z0-9.-]+)\s*:\s*(?P<why>\S.*)", re.S)


def parse_acceptances(text: str) -> Dict[str, Dict[str, str]]:
    """The regressions a maintainer accepts, by format then code, from
    ``<format>/<code>: <why>`` entries separated by ``;``. Raises ``ValueError`` on anything
    else: a reason that names no code lifts nothing."""
    out: Dict[str, Dict[str, str]] = {}
    for entry in filter(None, (part.strip() for part in text.split(";"))):
        match = _ACCEPTANCE.fullmatch(entry)
        if match is None or match["format"] not in FORMATS:
            raise ValueError(
                f"{entry!r} is not <format>/<code>: <why>, with a format of {', '.join(FORMATS)}"
            )
        out.setdefault(match["format"], {})[match["code"]] = match["why"].strip()
    if not out:
        raise ValueError("no regression is named: <format>/<code>: <why>")
    return out


def slug(name: Any) -> str:
    """A publisher's or a family's name as the end of a code."""
    return re.sub(r"[^a-z0-9.]+", "-", str(name).lower()).strip("-")


# ============ The rows ============


def _split(rows: Rows) -> Tuple[Tuple[str, Rows], ...]:
    return (
        ("base", [r for r in rows if r.get("is_base")]),
        ("community", [r for r in rows if not r.get("is_base")]),
    )


def missing_rows(previous: Rows, current: Rows) -> List[Reason]:
    """Where ``current`` is too short to replace ``previous``."""
    reasons = []
    for (kind, before), (_, after) in zip(_split(previous), _split(current)):
        if len(after) < MIN_ROWS_KEPT * len(before):
            text = f"the {kind} rows fell from {len(before)} to {len(after)}"
            reasons.append(Reason(f"{kind}-rows", f"{text} (floor {MIN_ROWS_KEPT:.0%})"))
    had, has = (
        Counter(r.get("type") for r in rows if r.get("is_base")) for rows in (previous, current)
    )
    for publisher, rows in sorted(had.items(), key=lambda item: str(item[0])):
        if rows >= MIN_ROWS_OF_A_PUBLISHER and has[publisher] < MIN_PUBLISHER_ROWS_KEPT * rows:
            text = f"the base rows of {publisher} fell from {rows} to {has[publisher]}"
            floor = f"(floor {MIN_PUBLISHER_ROWS_KEPT:.0%})"
            reasons.append(Reason(f"publisher-{slug(publisher)}", f"{text} {floor}"))
    return reasons


# ============ Their content ============


def _date(row: Mapping[str, Any]) -> Any:
    if row.get("is_base"):
        return (row.get("catalog_facts") or {}).get("release_date")
    return "Created:" in (row.get("model_metadata") or "")


def _settings(row: Mapping[str, Any]) -> Any:
    return (row.get("generation_hints") or {}).get("generation_config")


# What a failed read empties: code, name, how to read it, and the least share of the rows
# that carry it now, over the share that did.
_CONTENT: Tuple[Tuple[str, str, Callable[[Mapping[str, Any]], Any], float], ...] = (
    # Worst: 100 % to 99.4 %.
    ("size", "a download size", lambda r: r.get("artifact_size_bytes"), 0.95),
    # Worst: 100 % to 100 %.
    ("date", "a publication date", _date, 0.95),
    # Worst: 99.4 % to 98.4 %.
    ("hints", "facts read from the repository", lambda r: r.get("generation_hints"), 0.95),
    # Worst: 62.6 % to 56.5 % and 43.1 % to 38.7 %, 90 % of what it was: half the publishers
    # state none, so the share moves with the rows.
    ("sampling", "sampling settings", _settings, 0.80),
    # No history, the field is new; as volatile as the settings, it follows the names.
    ("lineup", "a lineup", lambda r: (r.get("catalog_facts") or {}).get("lineup"), 0.80),
)


def emptied_rows(previous: Rows, current: Rows) -> List[Reason]:
    """Where the rows of ``current`` are there without what they carried, or repeated."""
    reasons = []
    for (kind, before), (_, after) in zip(_split(previous), _split(current)):
        if not before or not after:
            continue
        for code, name, read, floor in _CONTENT:
            had = sum(1 for r in before if read(r)) / len(before)
            has = sum(1 for r in after if read(r)) / len(after)
            if has < floor * had:
                text = f"{has:.1%} of the {kind} rows carry {name}, {had:.1%} did"
                reasons.append(Reason(f"{kind}-{code}", f"{text} (floor {floor * had:.1%})"))
    # The build keeps one row per repository: none was repeated in any snapshot since July.
    repeated = sorted(k for k, n in Counter(r.get("link") for r in current).items() if n > 1)
    if repeated:
        shown = ", ".join(map(str, repeated[:3])) + (", ..." if len(repeated) > 3 else "")
        reasons.append(Reason("repeated-links", f"{len(repeated)} links are repeated: {shown}"))
    return reasons
