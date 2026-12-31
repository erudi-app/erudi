"""Structured catalog facts, and the Update target of an installed model.

Pure and framework-free, like ``catalog_classify``: every function takes plain
data (repo ids, dicts, numbers), so the rules are unit-tested in isolation.
``seed.py`` builds a row's facts when the catalog is built, and
``src.domains.llms.updates`` applies the Update rule on ``GET /llms/local``.

A catalog row stores two kinds of facts in ``Llm.catalog_facts``:

* **Hub facts**, read when the catalog is built: the total parameter count
  (``safetensors.total`` of the base repository, never the active count a
  mixture-of-experts name states), the architecture (``config.json``: a model
  with experts is a mixture of experts), whether the base is multimodal (its
  pipeline), its release date (the base repository's creation), its downloads
  and its likes.
* **Name facts**, derived from the base repository id by ``derive_lineage``:
  the family (one of the 15 retained publishers, or none), the line (what one
  version counter counts: ``deepseek-v`` and ``deepseek-r`` are two lines),
  the kind (``general`` or a specialised kind), the generation (version, date
  suffix, preview), the size the name states, whether the checkpoint is a
  thinking-only variant, and the lineup key (line, kind and architecture).

The Update rule reads the name facts again from the repository id with the
code that runs, on both sides, so an installed model and its candidates are
always judged by one derivation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from src.database.catalog_classify import VISION_PIPELINES

# ============ Families ============

# The 15 retained families: (Hub org, family name, pattern the lowercased model
# name must match). The org alone is not enough: NVIDIA also publishes Cosmos and
# ChatQA, Google publishes T5 and SigLIP, Tencent publishes 3D and video models.
FAMILIES: Tuple[Tuple[str, str, str], ...] = (
    ("Qwen", "Qwen", r"^qwen"),
    ("deepseek-ai", "DeepSeek", r"^deepseek"),
    ("zai-org", "GLM", r"glm"),
    ("moonshotai", "Kimi", r"^kimi"),
    ("MiniMaxAI", "MiniMax", r"^minimax"),
    (
        "mistralai",
        "Mistral",
        r"^(mistral|ministral|magistral|devstral|mixtral|codestral|pixtral|voxtral|leanstral)",
    ),
    ("google", "Gemma", r"gemma"),
    ("meta-llama", "Llama", r"llama|prompt-guard"),
    ("Amazon-FMR", "Amazon Ergo", r"^ergo"),
    ("meta-models", "Meta Muse", r"^muse"),
    ("nvidia", "NVIDIA Nemotron", r"nemotron"),
    ("ibm-granite", "IBM Granite", r"^granite"),
    ("openai", "gpt-oss", r"^gpt-oss"),
    ("tencent", "Tencent Hy", r"^(hy-?\d|hunyuan)"),
    ("XiaomiMiMo", "Xiaomi MiMo", r"^mimo"),
)
_FAMILY_BY_ORG: Dict[str, Tuple[str, str]] = {org: (name, rx) for org, name, rx in FAMILIES}

# ============ Kinds ============

KIND_GENERAL = "general"
KIND_VISION = "vision"

# Specialised kinds, first match wins (a distill names its teacher's reasoning,
# a guard model may say "vision"). A name matching none is ``general``: the
# family's general chat lineup, thinking and instruct checkpoints alike.
KINDS: Tuple[Tuple[str, str], ...] = (
    ("pretrained", r"(^|-)(base|pretrain|pretrained|pt)(-|$)"),
    ("distill", r"distill|-qwen3-\d|r1-0528-qwen"),
    ("guard", r"guard|shield|safeguard|safety|reward"),
    ("translation", r"(^|-)mt(-|$)|translat"),
    ("task", r"chart2csv"),
    ("medical", r"^med|medgemma|cellgemma"),
    ("function", r"function"),
    ("agent", r"autoglm|phone|webvia|ui2code|agentworld|webworld|kimi-dev|embodied"),
    ("embedding", r"embed|rerank"),
    ("speech", r"audio|speech|asr|tts|voxtral"),
    ("media", r"hunyuan3d|hunyuanvideo|(^|-)(3d|video|image)(-|$)"),
    ("coder", r"coder|devstral|codestral|-code(-|$)|leanstral|codegemma"),
    ("math", r"math|prover"),
    (
        "vision",
        r"(^|-)vl\d?(-|$)|vision|\d+(\.\d+)?v(-|$)|glm-\d(\.\d)?v|pixtral|paligemma|glyph"
        r"|ocr|parse|docling",
    ),
    ("diffusion", r"diffusion"),
    ("lab", r"(^|-)labs(-|$)"),
)

# The kinds a conversation is held with. The others answer a task (a guard, a translation).
_CHAT_KINDS = frozenset({KIND_GENERAL, KIND_VISION, "coder", "math"})

# ============ Name parsing ============

# A size token: ``8b``, ``0.6b``, ``270m``, ``e4b`` (effective size), with an
# optional active count (``30b-a3b``).
_SIZE = re.compile(r"(?<![a-z0-9.])(e?)(\d+(?:\.\d+)?)([bmt])(?:-?a(\d+(?:\.\d+)?)b)?(?![a-z0-9])")
# Mixtral's ``8x7b``.
_EXPERT_SIZE = re.compile(r"(?<![a-z0-9.])(\d+)x(\d+(?:\.\d+)?)b(?![a-z0-9])")
# A name that states experts: ``-a3b`` (active count), ``-16e`` (expert count),
# ``8x7b``. The publisher's own naming, read when the config cannot be.
_MOE_IN_NAME = re.compile(r"(^|-)a\d+(\.\d+)?[bm](-|$)|-\d+e(-|$)|\d+x\d+(\.\d+)?b")
# A release suffix: ``2507`` (YYMM) or ``0528`` (MMDD). A line uses one format.
_DATE = re.compile(r"(?<![0-9.])(2[0-9](?:0[1-9]|1[0-2])|(?:0[1-9]|1[0-2])[0-3][0-9])(?![0-9])")
_YYMM = re.compile(r"2[0-9](0[1-9]|1[0-2])")
# A preview or an experimental release: never a target.
_PREVIEW = re.compile(r"(^|-)(preview|exp)(-|$)")
_THINKING = re.compile(r"thinking|reasoning")
# Billions per unit of a size token (``b``, ``m``, ``t``).
_LANGUAGE_WORDS = frozenset({"jpn", "japanese", "korean", "hindi", "arabic", "chinese"})
_SIZE_UNIT = dict(zip("bmt", (1.0, 1e-3, 1e3)))


def _version(text: str) -> Tuple[int, ...]:
    """``"4.0"`` and ``"4"`` are one version: trailing zeros are dropped."""
    parts = [int(x) for x in text.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _vsuffix(name: str) -> Optional[Tuple[int, ...]]:
    m = re.search(r"-v(\d+(?:\.\d+)?)(?=-|$)", name)
    return _version(m.group(1)) if m else None


_MISTRAL_LINES = (
    "mistral-small|mistral-medium|mistral-large|mistral-nemo|ministral|magistral-small"
    "|magistral-medium|devstral-small|devstral|mixtral|codestral|pixtral-large|pixtral|mistral"
)


def _parse_line(family: str, n: str) -> Tuple[str, Optional[Tuple[int, ...]]]:
    """(line, version) of a lowercased name of a retained family. The version is
    what the name states, never a guess: ``None`` when it states none the rules
    can read (``gpt-oss-20b``, ``medgemma-4b-it``, ``Nemotron-Labs-Cascade-3``),
    and such a model is neither judged nor a target."""
    if family == "Qwen":
        m = re.match(r"qwen(\d+(?:\.\d+)?)", n)
        return "qwen", _version(m.group(1)) if m else None
    if family == "DeepSeek":
        m = re.match(r"deepseek-(v|r)(\d+(?:\.\d+)?)", n)
        if m:
            return f"deepseek-{m.group(1)}", _version(m.group(2))
        sub = "vl" if re.match(r"deepseek-vl", n) else "coder" if "coder" in n else None
        if sub is None:
            return "deepseek", None
        m = re.match(r"deepseek-(?:vl|coder)-?(\d+)?.*?-v(\d+(?:\.\d+)?)(?=-|$)", n)
        if m:
            return f"deepseek-{sub}", _version(m.group(2))
        m = re.match(r"deepseek-(?:vl|coder)(\d+)(?=-|$)", n)
        return f"deepseek-{sub}", _version(m.group(1)) if m else None
    if family == "GLM":
        if "autoglm" in n:
            return "autoglm", None
        m = re.match(r"glm-z(\d+(?:\.\d+)?)", n)
        if m:
            return "glm-z", _version(m.group(1))
        m = re.search(r"glm-(\d+(?:\.\d+)?)", n)
        return "glm", _version(m.group(1)) if m else None
    if family == "Kimi":
        m = re.match(r"kimi-k(\d+(?:\.\d+)?)", n)
        if m:
            return "kimi-k", _version(m.group(1))
        m = re.match(r"kimi-(linear|vl|dev|audio)", n)
        return (f"kimi-{m.group(1)}" if m else "kimi"), None
    if family == "MiniMax":
        m = re.match(r"minimax-(m|text-|vl-)(\d+(?:\.\d+)?)", n)
        if m:
            return f"minimax-{m.group(1).rstrip('-')}", _version(m.group(2))
        return "minimax", None
    if family == "Mistral":
        m = re.match(rf"({_MISTRAL_LINES})(?=-|$)", n)
        if not m:
            return "mistral", None
        line = m.group(1)
        rest = n[m.end(1) :]
        vm = re.match(r"-(\d+(?:\.\d+)?)(?=-|$)", rest)
        if vm and not _YYMM.fullmatch(vm.group(1)):
            return line, _version(vm.group(1))
        # Mistral-7B-Instruct-v0.3: the size sits where the version would be;
        # a name that states only a date (Devstral-Small-2507) is version 0,
        # ordered by that date; a name that states neither has no version.
        dated = _DATE.search(_EXPERT_SIZE.sub(" ", _SIZE.sub(" ", n)))
        return line, _vsuffix(n) or ((0,) if dated else None)
    if family == "Gemma":
        pm = re.match(r"([a-z0-9]*?)gemma", n)
        line = (pm.group(1) if pm else "") + "gemma"
        m = re.search(r"gemma-?(\d+(?:\.\d+)?)n?(?=-|$)", n)
        if m:
            return line, _version(m.group(1))
        return line, None
    if family == "Llama":
        gm = re.search(r"(llama-?guard|prompt-guard)(?:-(\d+(?:\.\d+)?)(?=-|$))?", n)
        if gm:
            line = "prompt-guard" if gm.group(1) == "prompt-guard" else "llama-guard"
            return line, _version(gm.group(2)) if gm.group(2) else None
        m = re.search(r"llama-?(\d+(?:\.\d+)?)(?=-|$)", n)
        return "llama", _version(m.group(1)) if m else None
    if family == "Amazon Ergo":
        m = re.search(r"ergo-(\d+(?:\.\d+)?)(?=-|$)", n)
        return "ergo", _version(m.group(1)) if m else None
    if family == "Meta Muse":
        m = re.search(r"muse-[a-z]+-(\d+(?:\.\d+)?)(?=-|$)", n)
        return "muse", _version(m.group(1)) if m else None
    if family == "NVIDIA Nemotron":
        # Nemotron-4 (2024: 340B, Mini-Hindi) predates Nemotron 3 and 3.5 (2026):
        # its own line, never compared with them.
        if re.match(r"nemotron-4-", n):
            return "nemotron-4", (4,)
        m = re.search(r"nemotron-(\d+(?:\.\d+)?)(?=-|$)", n)
        if m:
            return "nemotron", _version(m.group(1))
        return "nemotron", _vsuffix(n)
    if family == "IBM Granite":
        m = re.search(r"granite-(?:vision-|guardian-|switch-|speech-)?(\d+(?:\.\d+)?)", n)
        return "granite", _version(m.group(1)) if m else None
    if family == "gpt-oss":
        return "gpt-oss", None
    if family == "Tencent Hy":
        m = re.match(r"hy-?(\d+(?:\.\d+)?)", n)
        return "hy", _version(m.group(1)) if m else None
    if family == "Xiaomi MiMo":
        m = re.match(r"mimo-v(\d+(?:\.\d+)?)", n)
        return "mimo", _version(m.group(1)) if m else None
    return family.lower(), None


@dataclass(frozen=True)
class Lineage:
    """What a repository id says about the model. ``family`` is ``None`` outside
    the retained families (and then every other field is ``None`` too, but
    ``size_b``); ``generation`` is ``None`` when the name states no version
    the rules can read."""

    family: Optional[str]
    line: Optional[str]
    kind: Optional[str]
    version: Optional[Tuple[int, ...]]
    date: Optional[int]
    preview: bool
    size_b: Optional[float]
    # False when the name's size is an active count (``17B-16E``) or a product
    # (``8x7B``): the total parameter count then stands for the size.
    size_is_total: bool
    moe_in_name: bool
    thinking: bool

    @property
    def generation_key(self) -> Optional[Tuple[Any, ...]]:
        """Orderable within one line: version, then date suffix, then a preview
        before the release it previews."""
        if self.family is None or self.version is None:
            return None
        return (self.version, self.date or 0, 0 if self.preview else 1)

    def generation(self) -> Optional[Dict[str, Any]]:
        if self.generation_key is None:
            return None
        return {"version": list(self.version), "date": self.date, "preview": self.preview}


_NO_LINEAGE_FIELDS = dict(
    family=None, line=None, kind=None, version=None, date=None, preview=False, thinking=False
)


def _name_size(n: str) -> Tuple[Optional[float], bool, bool]:
    """(size in billions the name states, whether it is the total count, whether
    the name states experts)."""
    moe = bool(_MOE_IN_NAME.search(n))
    xm = _EXPERT_SIZE.search(n)
    if xm:
        return float(xm.group(1)) * float(xm.group(2)), False, True
    sm = _SIZE.search(n)
    if not sm:
        return None, True, moe
    size = float(sm.group(2)) * _SIZE_UNIT[sm.group(3)]
    # ``17b-16e``: the size before an expert count is the active one.
    active_only = bool(re.match(r"-\d+e(-|$)", n[sm.end() :]))
    return size, not active_only, moe


def _normalized(name: str) -> str:
    return re.sub(r"(?<=\d)_(?=\d)", ".", name.lower()).replace("_", "-")


def _kind(n: str) -> str:
    return next((k for k, rx in KINDS if re.search(rx, n)), KIND_GENERAL)


def names_a_chat_model(repo: str) -> bool:
    """Whether ``repo`` is named as a model one talks to: of a chat kind and, from the
    publisher of a retained family, of that family (NVIDIA's Cosmos are world models)."""
    org, _, name = repo.partition("/")
    n = _normalized(name)
    family = _FAMILY_BY_ORG.get(org)
    return _kind(n) in _CHAT_KINDS and (family is None or bool(re.search(family[1], n)))


@lru_cache(maxsize=8192)
def derive_lineage(repo: str) -> Lineage:
    """The name facts of ``repo`` (``org/name``)."""
    org, _, name = (repo or "").partition("/")
    # ``v1_5`` and ``3_3`` are versions: an underscore between digits is a dot.
    n = _normalized(name)
    size_b, size_is_total, moe_in_name = _name_size(n)
    rule = _FAMILY_BY_ORG.get(org)
    if not name or rule is None or not re.search(rule[1], n):
        return Lineage(
            size_b=size_b,
            size_is_total=size_is_total,
            moe_in_name=moe_in_name,
            **_NO_LINEAGE_FIELDS,
        )
    family = rule[0]
    kind = _kind(n)
    line, version = _parse_line(family, n)
    # A language variant (gemma-2-2b-jpn-it) is a line of its own: never
    # "updated" to the general model of the family.
    language = next((w for w in re.split(r"[-.]", n) if w in _LANGUAGE_WORDS), None)
    if language:
        line = f"{line}-{language}"
    unsized = _EXPERT_SIZE.sub(" ", _SIZE.sub(" ", n))
    dm = _DATE.search(unsized)
    return Lineage(
        family=family,
        line=line,
        kind=kind,
        version=version,
        date=int(dm.group(1)) if dm else None,
        preview=bool(_PREVIEW.search(n)),
        size_b=size_b,
        size_is_total=size_is_total,
        moe_in_name=moe_in_name,
        thinking=bool(_THINKING.search(n))
        or line in ("deepseek-r", "glm-z")
        or line.startswith("magistral"),
    )


# ============ Hub facts ============

# config.json keys that count experts; a value above 1 is a mixture of experts.
_EXPERT_KEYS: Tuple[str, ...] = (
    "num_experts",
    "n_routed_experts",
    "num_local_experts",
    "moe_num_experts",
    "num_experts_per_tok",
)
_CONFIG_CONTAINERS: Tuple[str, ...] = ("text_config", "language_config", "llm_config")


def moe_from_config(config: Optional[Mapping[str, Any]]) -> Optional[bool]:
    """Whether a ``config.json`` describes a mixture of experts; ``None`` without
    a config. A config whose expert keys are absent, 0 or 1 is dense."""
    if not isinstance(config, Mapping):
        return None
    blocks = [config] + [
        config[k] for k in _CONFIG_CONTAINERS if isinstance(config.get(k), Mapping)
    ]
    for block in blocks:
        for key in _EXPERT_KEYS:
            value = block.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 1:
                return True
    return False


def lineup_key(lineage: Lineage, moe: Optional[bool]) -> Optional[str]:
    """``line:kind:architecture``: what an Update never leaves."""
    if lineage.family is None or moe is None:
        return None
    return f"{lineage.line}:{lineage.kind}:{'moe' if moe else 'dense'}"


def build_catalog_facts(
    base_repo: str,
    *,
    params_total: Optional[int],
    config: Optional[Mapping[str, Any]],
    pipeline_tag: Optional[str],
    release_date: Optional[str],
    downloads: Optional[int],
    likes: Optional[int],
) -> Dict[str, Any]:
    """The ``catalog_facts`` of a base catalog row.

    ``params_total`` is the base's ``safetensors.total`` (a count, not
    billions); ``config`` its ``config.json`` (or the quant's, when the base is
    gated). Without a config the architecture is a mixture of experts only when
    the name says so (``-a3b``, ``-16e``, ``8x7b``), and unknown otherwise.
    """
    lineage = derive_lineage(base_repo)
    total_b = params_total / 1e9 if params_total else None
    if total_b and lineage.size_b and total_b < lineage.size_b / 10:
        # The Hub counted something else (0.001 B for a 9B model): missing.
        total_b = None
    moe = moe_from_config(config)
    if moe is None and lineage.moe_in_name:
        moe = True
    return {
        "base_repo": base_repo,
        "family": lineage.family,
        "line": lineage.line,
        "kind": lineage.kind,
        "generation": lineage.generation(),
        "size_b": lineage.size_b,
        "params_total_b": round(total_b, 3) if total_b else None,
        "moe": moe,
        "multimodal": pipeline_tag in VISION_PIPELINES if pipeline_tag else None,
        "thinking": lineage.thinking if lineage.family else None,
        "lineup": lineup_key(lineage, moe),
        "release_date": release_date,
        "downloads": downloads,
        "likes": likes,
    }


# ============ Update ============

STATE_AVAILABLE = "available"
STATE_UP_TO_DATE = "up_to_date"
STATE_NO_FIT = "no_fit"
STATE_NONE = "none"

# A newer model's size must lie within this window of the installed model's:
# measured on the hand-checked cases (x0.5 gave three wrong Updates, a 4B
# "updated" to a 2B among them).
SIZE_WINDOW = (0.75, 2.0)
# Two sizes within this log ratio (about 15 %) are the same size class: 8B and
# 9B tie, and the larger wins.
_SAME_SIZE_LOG = 0.14


@dataclass(frozen=True)
class Candidate:
    """A catalog row, or an installed model, as the Update rule sees it."""

    base_repo: str
    moe: Optional[bool]
    params_total_b: Optional[float] = None
    param_size: Optional[float] = None
    artifact_size_bytes: Optional[int] = None
    multimodal: Optional[bool] = None
    downloads: Optional[int] = None
    llm_id: Optional[int] = None
    name: Optional[str] = None
    release_date: Optional[str] = None

    @property
    def lineage(self) -> Lineage:
        return derive_lineage(self.base_repo)

    def compare_size(self) -> Optional[float]:
        """The size the window compares: the name's when it is the total count,
        else the total parameter count (``17B-16E``, ``8x7B``, a name with no
        size), else whatever is known."""
        lineage = self.lineage
        if lineage.size_b and lineage.size_is_total:
            return lineage.size_b
        return self.params_total_b or lineage.size_b or self.param_size

    def effective_params_b(self) -> Optional[float]:
        """What fitting this model costs, in billions of 4-bit parameters: the
        measured artifact converted back, else the total count (the Models
        page's ``fitForCatalogModel``, so both judge one number)."""
        if self.artifact_size_bytes:
            return self.artifact_size_bytes / 1e9 / GB_PER_BILLION_PARAMS_Q4
        return self.params_total_b or self.param_size


# The 4-bit footprint per billion parameters, as the hardware window computes it
# (``src.domains.hardware.services._GB_PER_BILLION_PARAMS_Q4``).
GB_PER_BILLION_PARAMS_Q4 = 0.6
# No quant the engines load stores a weight in fewer than about 1.2 bits: a
# download lighter than this per billion parameters measured an adapter, a
# draft or a patch, and the catalog build leaves such a row out.
MIN_GB_PER_BILLION_PARAMS = 0.15
# The ideal / good boundary of the frontend's fit tiers (``fitForModel`` in
# ``frontend/src/utils/hardwareFit.js``): "fits this computer" is either tier.
FIT_GRACE = 1.12


def fits_window(candidate: Candidate, recommended_max_b: float) -> bool:
    """Whether ``candidate`` fits a computer whose recommended window tops at
    ``recommended_max_b`` (billions): the ideal or good tier. An unknown size
    never fits."""
    params = candidate.effective_params_b()
    return params is not None and params <= recommended_max_b * FIT_GRACE


@dataclass(frozen=True)
class UpdateVerdict:
    state: str
    target: Optional[Candidate] = None


def _size_key(ratio: float, size: float) -> Tuple[float, float]:
    distance = abs(math.log(ratio))
    return (round(distance, 2) if distance > _SAME_SIZE_LOG else 0.0, -size)


def is_newer(candidate: Candidate, installed: Candidate) -> bool:
    """Whether ``candidate`` is a later release than ``installed`` of one line.

    Never when it was created before the installed model, whatever the names
    say. Else a higher version is newer. Within one version, two checkpoints
    with the same release suffix are one release (``-Instruct-2507`` and
    ``-Thinking-2507``), except that the final release follows its preview;
    otherwise the creation dates decide when both are known (an ``MMDD``
    suffix carries no year), else the suffixes do.
    """
    mine, theirs = _created(installed), _created(candidate)
    if mine and theirs and theirs < mine:
        return False
    a, b = candidate.lineage, installed.lineage
    if a.version != b.version:
        return a.version > b.version
    if (a.date or 0) == (b.date or 0):
        return b.preview and not a.preview
    if mine and theirs and mine != theirs:
        return theirs > mine
    return (a.date or 0) > (b.date or 0)


def _created(c: Candidate) -> Optional[datetime]:
    """The creation time in UTC (a naive time is UTC: the Hub's), or None."""
    if not c.release_date:
        return None
    try:
        moment = datetime.fromisoformat(c.release_date.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _release_order(c: Candidate) -> Tuple[Any, ...]:
    f = c.lineage
    created = _created(c)
    return (f.version, created.timestamp() if created else 0.0, f.date or 0, 0 if f.preview else 1)


def update_target(
    installed: Candidate,
    catalog: Iterable[Candidate],
    fits: Callable[[Candidate], bool],
    prefer_thinking: Optional[bool] = None,
) -> UpdateVerdict:
    """The Update state of ``installed`` against the catalog rows.

    A target is a newer release (``is_newer``) of the same family, line, kind
    and architecture (a dense model never moves to a mixture of experts, nor
    the reverse); a vision model may also move to a general model that is
    itself multimodal. Never a preview. Its size lies within ``SIZE_WINDOW`` of
    the installed model's, it keeps image input when the installed model has
    it, and it fits the computer (``fits``). The newest
    release that has one wins; within it the closest size, the larger on a
    tie; then the checkpoint matching ``prefer_thinking`` (``None``: no
    preference), then the most downloaded.

    States: ``available`` (with the target); ``up_to_date`` (the catalog lists
    the model's line, and no newer release of its family, line and kind,
    whatever the architecture); ``no_fit`` (newer releases exist, but none of
    the same architecture and a close size fits); ``none`` (outside the
    retained families, a generation the name does not state, a line the
    catalog does not list, or newer releases exist and the installed
    architecture is unknown). A row whose architecture is unknown counts as a
    newer release, never as a target.
    """
    me = installed.lineage
    if me.family is None or me.generation_key is None:
        return UpdateVerdict(STATE_NONE)
    kinds = {me.kind} | ({KIND_GENERAL} if me.kind == KIND_VISION else set())
    line_listed = False
    any_newer = False
    newer: Dict[Tuple[Any, ...], List[Candidate]] = {}
    for c in catalog:
        f = c.lineage
        if f.family != me.family or f.line != me.line or f.generation_key is None:
            continue
        line_listed = True
        if c.base_repo == installed.base_repo or f.preview or f.kind not in kinds:
            continue
        if f.kind != me.kind and not c.multimodal:  # vision -> general: multimodal only
            continue
        if not is_newer(c, installed):
            continue
        any_newer = True
        # A target keeps the architecture and never loses image input.
        keeps_images = c.multimodal or not installed.multimodal
        if installed.moe is not None and c.moe == installed.moe and keeps_images:
            newer.setdefault(f.generation_key, []).append(c)
    if not line_listed:
        # A catalog without this line (or without facts) knows nothing of it.
        return UpdateVerdict(STATE_NONE)
    if not any_newer:
        return UpdateVerdict(STATE_UP_TO_DATE)
    if installed.moe is None:
        return UpdateVerdict(STATE_NONE)
    my_size = installed.compare_size()
    if not my_size:
        # Nothing can be compared with a size nobody knows.
        return UpdateVerdict(STATE_NONE)
    low, high = SIZE_WINDOW
    ordered = sorted(newer.values(), key=lambda g: max(_release_order(c) for c in g), reverse=True)
    for group in ordered:
        ranked = []
        for c in group:
            size = c.compare_size()
            if not size:
                continue
            ratio = size / my_size
            if not low <= ratio <= high or not fits(c):
                continue
            ranked.append((_size_key(ratio, size), c))
        if not ranked:
            continue
        best = min(k for k, _c in ranked)
        tied = [c for k, c in ranked if k == best]
        tied.sort(
            key=lambda c: (
                prefer_thinking is not None and c.lineage.thinking != prefer_thinking,
                -(c.downloads or 0),
                c.base_repo,
            )
        )
        return UpdateVerdict(STATE_AVAILABLE, tied[0])
    return UpdateVerdict(STATE_NO_FIT)


def prefer_thinking_for(reasoning_effort: Optional[str]) -> Optional[bool]:
    """The tie-break the user's default reasoning effort asks for: ``none``
    prefers the checkpoint that does not think, ``high`` and ``xhigh`` the one
    that does; ``low`` and ``medium`` (the default) state no preference."""
    if reasoning_effort == "none":
        return False
    if reasoning_effort in ("high", "xhigh"):
        return True
    return None


def candidate_from_facts(
    facts: Optional[Mapping[str, Any]],
    *,
    base_repo: Optional[str] = None,
    llm_id: Optional[int] = None,
    name: Optional[str] = None,
    param_size: Optional[float] = None,
    artifact_size_bytes: Optional[int] = None,
) -> Optional[Candidate]:
    facts = facts or {}
    repo = facts.get("base_repo") or base_repo
    if not repo:
        return None
    return Candidate(
        base_repo=repo,
        moe=facts.get("moe"),
        params_total_b=facts.get("params_total_b"),
        param_size=param_size,
        artifact_size_bytes=artifact_size_bytes,
        multimodal=facts.get("multimodal"),
        downloads=facts.get("downloads"),
        llm_id=llm_id,
        name=name,
        release_date=facts.get("release_date"),
    )
