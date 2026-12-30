"""Which ``.gguf`` file of a repository or a model folder is the model.

One rule for every side that names it: the download's file selection, the size
a catalog row or a search hit shows (which measures that selection), and the
file a llama.cpp engine loads from the downloaded folder. Names are paths
relative to the repository root (or the model folder): a quant can sit in a
sub-folder of its own (``UD-Q4_K_M/<name>-00001-of-00002.gguf``), and the
download keeps that layout.

Not the model, ever:

* a projector: ``mmproj-*.gguf``, or ``<name>-Vision-<precision>.gguf`` beside
  another model file (alone in a repository, such a name is the model:
  ``erudi-fixture-vision-f16.gguf``);
* a draft or helper model shipped beside the weights for speculative decoding
  or quantization: a file or folder named ``mtp``, ``dflash``, ``dspark``,
  ``draft``, or an ``imatrix``. They carry the preferred quant names
  (``dflash-<name>-Q4_K_M.gguf``), so without this rule a 240 MB draft won
  the pick over a 35 GB model;
* a raw byte piece of a GGUF file (``.gguf.part1of5``, ``-chunk-001-of-018``),
  which nothing loads before the pieces are joined.

Among the rest, the quant tiers pick (``QUANT_TIERS``): the 4-bit class first,
whatever prefix or suffix a quanter adds (``UD-Q4_K_M``, ``UD-Q4_K_XL``,
``MXFP4``), then 5-, 6- and 8-bit, then 16-bit, and a 3-, 2- or 1-bit quant
only when nothing heavier is offered; a name no tier reads comes last. Ties go
by name order, so a split quant is named by its first part (llama.cpp opens a
split from part 1).

A vision model's projector is one file too (``pick_mmproj``): F16, else BF16,
else F32, else the first by name. The download fetches that one and the engine
loads that one.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Iterable, List, Optional

# Quant types in order of preference, read from the file name. Within a tier
# the usual llama.cpp default (K-quant "M") comes first; the dynamic "XL" and
# "L" variants of a quanter follow it.
QUANT_TIERS: tuple = (
    # 4-bit class
    "q4_k_m", "q4_k_xl", "q4_k_l", "q4_k_s", "q4_k", "q4_0", "q4_1",
    "iq4_nl", "iq4_xs", "mxfp4",
    # 5-bit
    "q5_k_m", "q5_k_xl", "q5_k_l", "q5_k_s", "q5_k", "q5_0", "q5_1",
    # 6-bit
    "q6_k", "q6_k_xl", "q6_k_l",
    # 8-bit
    "q8_0", "q8_k_xl", "mxfp8",
    # 16-bit
    "f16", "bf16",
    # 3-bit, 2-bit, 1-bit: only when nothing heavier is offered
    "q3_k_m", "q3_k_xl", "q3_k_l", "q3_k_s", "q3_k", "iq3_m", "iq3_s", "iq3_xs", "iq3_xxs",
    "q2_k_xl", "q2_k_l", "q2_k", "q2_k_s", "q2_0", "iq2_m", "iq2_s", "iq2_xs", "iq2_xxs",
    "iq1_m", "iq1_s",
    "f32",
)  # fmt: skip
_TIER_RANK = {quant: rank for rank, quant in enumerate(QUANT_TIERS)}
_QUANT_RE = re.compile(
    r"(?<![a-z0-9])(i?q\d_[a-z0-9]+(?:_[a-z]+)?|mxfp\d|bf16|f16|f32)(?![a-z0-9])"
)
_MMPROJ_PRECISIONS = ("f16", "bf16", "f32")

# GGUF weights cut into raw byte pieces instead of llama.cpp splits:
#   <name>-chunk-001-of-018.gguf   <name>.gguf.part1of2
#   <name>.gguf.a / .b             <name>.gguf-split-a / -b
# Each piece is a byte range of ONE file: only the first carries a GGUF header,
# so llama.cpp cannot load any of them until they are concatenated, and Erudi
# does not concatenate downloads. llama.cpp's own splits
# (<name>-00001-of-00003.gguf) are different: every part is a complete GGUF file
# the loader stitches itself. The one ambiguous shape is a llama.cpp split whose
# name before the part numbers ends in "chunk" (<name>-chunk-00001-of-00003.gguf):
# it is read as raw chunks on purpose. Refusing that rare name costs a clear
# message; accepting it would let five-digit raw chunks through as a split, and
# a download of every piece would only fail once the loader opens them.
_BYTE_SPLIT_GGUF_RE = re.compile(
    r"(?:-chunk-\d+-of-\d+\.gguf|\.gguf\.part\d+of\d+|\.gguf\.[a-z]|\.gguf-split-[a-z])$",
    re.IGNORECASE,
)
# Words naming a draft or helper model, matched on the file's words and on its
# folders' names.
_AUXILIARY_WORDS = frozenset({"mtp", "dflash", "dspark", "draft", "imatrix"})
_PROJECTOR_RE = re.compile(r"-vision-(f32|f16|bf16|q\d\w*)\.gguf$", re.IGNORECASE)


def is_byte_split_gguf(filename: str) -> bool:
    """True when ``filename`` is one raw byte piece of a GGUF file."""
    return _BYTE_SPLIT_GGUF_RE.search(filename) is not None


def is_projector_gguf(path: str) -> bool:
    """True for an ``mmproj-*.gguf`` vision projector."""
    return PurePosixPath(path).name.lower().startswith("mmproj")


def _named_like_a_projector(path: str) -> bool:
    """``<name>-Vision-<precision>.gguf``: a projector beside a model file."""
    return _PROJECTOR_RE.search(PurePosixPath(path).name.lower()) is not None


def is_auxiliary_gguf(path: str) -> bool:
    """True for a draft or helper model (see the module docstring)."""
    parts = PurePosixPath(path.lower()).parts
    words = set(re.split(r"[-_.]", parts[-1])) if parts else set()
    return bool((words | set(parts[:-1])) & _AUXILIARY_WORDS)


def model_gguf_candidates(paths: Iterable[str]) -> List[str]:
    """The ``.gguf`` files that may be the model, in name order."""
    loadable = sorted(
        p
        for p in paths
        if p.lower().endswith(".gguf")
        and not is_projector_gguf(p)
        and not is_auxiliary_gguf(p)
        and not is_byte_split_gguf(p)
    )
    models = [p for p in loadable if not _named_like_a_projector(p)]
    return models or loadable


def quant_rank(path: str) -> int:
    """The tier rank of the quant a file name states (lower is preferred);
    after every tier when the name states none the tiers know."""
    ranks = [
        _TIER_RANK[m]
        for m in _QUANT_RE.findall(PurePosixPath(path).name.lower())
        if m in _TIER_RANK
    ]
    return min(ranks) if ranks else len(QUANT_TIERS)


def pick_model_gguf(paths: Iterable[str]) -> Optional[str]:
    """The model's ``.gguf`` among ``paths`` (see the module docstring);
    ``None`` when no file may be the model."""
    candidates = model_gguf_candidates(paths)
    return min(candidates, key=lambda p: (quant_rank(p), p)) if candidates else None


def pick_mmproj(paths: Iterable[str]) -> Optional[str]:
    """The one ``mmproj-*.gguf`` among ``paths`` a vision model uses: F16, else
    BF16, else F32, else the first by name; ``None`` when there is none."""
    projectors = [
        p
        for p in paths
        if is_projector_gguf(p) and p.lower().endswith(".gguf") and not is_byte_split_gguf(p)
    ]

    def preference(p: str):
        words = set(re.split(r"[-_.]", PurePosixPath(p).name.lower()))
        hits = [i for i, w in enumerate(_MMPROJ_PRECISIONS) if w in words]
        return (min(hits) if hits else len(_MMPROJ_PRECISIONS), p)

    return min(projectors, key=preference) if projectors else None
