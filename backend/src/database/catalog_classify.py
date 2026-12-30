"""Pure, framework-free classification helpers for the HF catalog (#122).

No I/O, no SQLAlchemy, no huggingface_hub — every function takes plain data
(strings, lists, ints) so it is trivially unit-testable in isolation. ``seed.py``
wires these to live ``ModelInfo`` fields during discovery.

Why this exists: the old discovery marked any top ``text-generation`` repo from a
foundation org as a base model and parsed param size from the slug with a 7.0
fallback. That surfaced intermediate artifacts (``-assistant`` distillates,
``-qat-unquantized``), quant-of-quant derivatives, and mislabeled sizes as base
foundation models (#122). These helpers add the missing signals:

  - ``base_model:`` relation tags → derivative detection
  - ``pipeline_tag`` + name → capability CATEGORY (general/code/reasoning/…)
  - ``safetensors.total`` (with a slug sanity-check) → real parameter count
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional

from src.engines.model_resolver import base_key

# ============ Capability categories ============
# Stable string keys persisted on Llm.category and grouped by the frontend.
CAT_GENERAL = "general"
CAT_CODE = "code"
CAT_REASONING = "reasoning"
CAT_MATH = "math"
CAT_VISION = "vision"
CAT_MEDICAL = "medical"
CAT_FUNCTION = "function"
CAT_SAFETY = "safety"

ALL_CATEGORIES = (
    CAT_GENERAL,
    CAT_CODE,
    CAT_REASONING,
    CAT_MATH,
    CAT_VISION,
    CAT_MEDICAL,
    CAT_FUNCTION,
    CAT_SAFETY,
)

# Multimodal pipeline tags whose primary input/output is not plain text.
VISION_PIPELINES = frozenset({"image-text-to-text", "any-to-any", "visual-question-answering"})

# Slug tokens marking a raw (non-chat) pretrain. Kept deliberately small: only
# unambiguous pretrain markers, NOT instruct markers (it/instruct/chat) and NOT
# size/format tokens.
PRETRAIN_MARKERS = frozenset({"base", "pt", "pretrain", "pretrained"})

# Tokens that mark an instruction-tuned / chat release (vs its raw pretrain).
INSTRUCT_MARKERS = frozenset({"it", "instruct", "instruction", "chat", "sft", "rlhf"})

# Non-chat task families, matched as a lowercase SUBSTRING of the slug. Substring
# (not token boundary) is deliberate and validated against 604 real community
# repos (#242): the fused forms dominate — 'embed' must catch 'Qwen3-Embedding'
# and 'embeddinggemma', 'ocr' must catch 'PaddleOCR'/'olmocr'/'GOT-OCR'. Token
# boundary would leak ~60 of them. Tokens are chosen not to collide with real
# chat slugs; the single observed false positive in 604 repos ('Bug-Whisperer'
# via 'whisper') is an acceptable rounding error.
NONCHAT_FAMILIES = frozenset(
    {
        "docling",
        "vibevoice",
        "whisper",
        "clip",
        "reformer",
        "rerank",
        "siglip",
        "t5gemma",
        "biogpt",
        "dialogpt",
        "embed",
        "diffusion",
        "ocr",
        "florence",
    }
)

_REL_RE = re.compile(r"^base_model:(quantized|finetune|merge|adapter):(.+)$")


def relation_targets(tags: Optional[List[str]]) -> Dict[str, List[str]]:
    """Parse ``base_model:<relation>:<target>`` card tags into ``{relation: [targets]}``.

    HuggingFace stamps these on a repo's card to declare its lineage, e.g.
    ``base_model:quantized:google/gemma-3-4b-it`` on an MLX requant. ``relation``
    is one of quantized / finetune / merge / adapter.
    """
    out: Dict[str, List[str]] = {}
    for tag in tags or []:
        m = _REL_RE.match(tag)
        if m:
            out.setdefault(m.group(1), []).append(m.group(2))
    return out


def is_derivative(repo_id: str, tags: Optional[List[str]]) -> bool:
    """True if the card declares ``repo_id`` a quant / merge / adapter of another model.

    A publisher that ships its own release compressed (FP8, MXFP4) declares it a quant of
    what it was trained from: such a release is no derivative when every parent it declares
    is its own source (``_is_own_source``). A quant, a cut or a rebuild of a chat release,
    and anything made from another publisher's model, is one. (``finetune`` is no sign: an
    instruct release is itself a finetune of its pretrain.)
    """
    relations = relation_targets(tags)
    parents = [p for kind in ("quantized", "merge", "adapter") for p in relations.get(kind, [])]
    return not all(_is_own_source(repo_id, parent) for parent in parents)


def _is_own_source(repo_id: str, parent: str) -> bool:
    """Whether ``parent`` is what the publisher of ``repo_id`` made this release from, and
    no chat release of its own: the same model, whose name may only add a format
    (``Ergo-bf16``), or a pretrain, named as one (``-Base``) or as the release without its
    chat marker (``SmolLM2-1.7B``)."""
    if repo_id.partition("/")[0].lower() != parent.partition("/")[0].lower():
        return False
    own, source = base_key(repo_id), base_key(parent)
    if own == source or not is_instruct(source):
        return True
    return without_chat_markers(own) == source


def is_instruct(name: str) -> bool:
    """Whether a model slug looks like a usable chat model (vs a raw pretrain).

    Conservative: only an explicit pretrain marker token (``-base``/``-pt``)
    disqualifies. Modern chat models that drop the ``-instruct`` suffix
    (DeepSeek-V3, GLM-4.5, gpt-oss-20b) stay in; raw pretrain siblings are pruned
    separately by the caller via family dedup (keep ``…-it`` over ``…`` bare).
    """
    toks = re.split(r"[-_.]", name.lower())
    return not any(tok in PRETRAIN_MARKERS for tok in toks)


def has_instruct_suffix(name: str) -> bool:
    """True if the slug carries an explicit instruct/chat marker token."""
    toks = re.split(r"[-_.]", name.lower())
    return any(tok in INSTRUCT_MARKERS for tok in toks)


def is_conversational(tags: Optional[List[str]], name: str) -> bool:
    """Whether a repo is a usable chat model, for the Base catalog + recommendations.

    Primary signal is HuggingFace's ``conversational`` tag, which the foundation
    orgs stamp on every instruct/chat release (Llama-3.2-1B-Instruct, DeepSeek-V3,
    GLM-4.5, gpt-oss-20b, Qwen3-0.6B) and never on a raw pretrain (Llama-3.2-1B,
    Mistral-7B-v0.1) — verified across the foundation orgs (#182). An explicit
    instruct/chat slug suffix is accepted as a backstop for the rare chat release
    that omits the tag, so recall never depends on a single field.
    """
    if "conversational" in (tags or []):
        return True
    return has_instruct_suffix(name)


def without_chat_markers(key: str) -> str:
    """A normalized name without its chat markers: the name its pretrain would carry."""
    return "-".join(t for t in key.split("-") if t not in INSTRUCT_MARKERS)


# The files that carry a conversation's format when no chat template is declared: a template
# kept in a sub-folder (Qwen4), a Python encoder in its place (DeepSeek V3.2 and V4), the
# system prompt of a release whose template is in Mistral's own tokenizer (Magistral, Devstral).
_CHAT_FORMAT_FILE = re.compile(
    r"(^|/)(chat_template\.jinja|encoding(_[a-z0-9]+)?\.py|SYSTEM_PROMPT\.txt)$"
)


def ships_chat_format(config: Optional[Mapping[str, Any]], files: Iterable[str]) -> bool:
    """Whether a repository ships the format of a conversation, from what a Hub listing
    says of it: its ``config`` (which quotes the tokenizer's chat template) and its files."""
    config = config or {}
    if config.get("chat_template_jinja") or (config.get("tokenizer_config") or {}).get(
        "chat_template"
    ):
        return True
    return any(_CHAT_FORMAT_FILE.search(name) for name in files)


def generates_text(config: Optional[Mapping[str, Any]]) -> bool:
    """Whether the config names an architecture that generates text (no encoder, draft or
    speech model); a repository without one says nothing."""
    names = (config or {}).get("architectures") or []
    return any(n.endswith(("ForCausalLM", "ForConditionalGeneration")) for n in names)


def is_nonchat_task(name: str) -> bool:
    """True if a repo is a non-chat task model (ASR / embedding / OCR / media-gen), by
    a NONCHAT_FAMILIES substring in its slug (#242): a publisher lists some under a
    chat pipeline."""
    low = name.lower()
    return any(fam in low for fam in NONCHAT_FAMILIES)


def _has_word(name_low: str, *words: str) -> bool:
    """Token-boundary membership test — avoids 'medium' matching 'med' (#122)."""
    toks = set(re.split(r"[-_.\s]", name_low))
    for w in words:
        if w.startswith("-"):  # explicit substring probe (callers pass '-vl')
            if w[1:] in name_low:
                return True
        elif w in toks:
            return True
    return False


def categorize(
    name: str, tags: Optional[List[str]] = None, pipeline_tag: Optional[str] = None
) -> str:
    """Assign a capability category from the slug, card tags, and pipeline tag.

    Order matters: more specific buckets are tested first so e.g. ``medgemma``
    lands in MEDICAL, not REASONING. Falls back to GENERAL (plain chat).
    """
    low = name.lower()
    tagblob = " ".join(tags or []).lower()

    if pipeline_tag in VISION_PIPELINES or _has_word(
        low, "vl", "-vl", "vision", "multimodal", "omni"
    ):
        return CAT_VISION
    if _has_word(low, "guard", "safeguard", "guardian", "moderation", "shield", "shieldgemma"):
        return CAT_SAFETY
    if _has_word(low, "medgemma", "medical", "clinical", "biomed", "biogpt"):
        return CAT_MEDICAL
    if _has_word(low, "coder", "code", "codegemma", "starcoder", "devstral", "codestral"):
        return CAT_CODE
    if _has_word(low, "math", "prover", "theorem", "mathstral"):
        return CAT_MATH
    if (
        _has_word(low, "reasoning", "think", "thinking", "qwq", "openreasoning", "acereason")
        or "-r1" in low
        or "reasoning" in tagblob
    ):
        return CAT_REASONING
    if _has_word(low, "function", "functiongemma", "-tool", "toolcall"):
        return CAT_FUNCTION
    return CAT_GENERAL


# Some MoE / multimodal repos report a wildly wrong safetensors.total (e.g. a
# "31B" assistant model reporting 0.47B). If the slug states an explicit size and
# it disagrees by more than this factor, trust the slug.
_PARAM_SANITY_RATIO = 2.5


def _slug_param_b(slug: str) -> Optional[float]:
    """Best-effort billions-of-params parsed from a slug (e.g. '7b'→7.0, '270m'→0.27)."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*([bm])\b", slug.lower())
    if not m:
        return None
    val = float(m.group(1))
    return val if m.group(2) == "b" else round(val / 1000.0, 3)


def param_size_billions(safetensors_total: Optional[int], slug: str) -> Optional[float]:
    """Real parameter count in billions, preferring ``safetensors.total``.

    ``safetensors.total`` (from list/model_info ``expand``) is the authoritative
    element count of the full-precision base. Cross-checked against the slug: if
    both exist and disagree beyond ``_PARAM_SANITY_RATIO`` (bogus MoE/VLM totals),
    the slug wins; if only one exists, use it.

    Returns ``None`` when neither source yields a count (#201). A missing size is
    reported as unknown rather than laundered into a plausible constant: a defaulted
    number is indistinguishable from a measured one downstream, so a frontier model
    with no measurable size used to read as a comfortable 7B fit.
    """
    st_b = round(safetensors_total / 1e9, 2) if safetensors_total else None
    slug_b = _slug_param_b(slug)
    if st_b and slug_b:
        hi, lo = max(st_b, slug_b), min(st_b, slug_b)
        if lo > 0 and hi / lo > _PARAM_SANITY_RATIO:
            return slug_b
        return st_b
    if st_b:
        return st_b
    if slug_b:
        return slug_b
    return None
