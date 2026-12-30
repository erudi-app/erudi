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

Among the rest, the quant priority picks, in name order, so a split quant is
named by its first part (llama.cpp opens a split from part 1).
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Iterable, List, Optional

GGUF_QUANT_PRIORITY = ("q4_k_m", "q4_0", "q5_k_m", "q8_0", "f16")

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


def pick_model_gguf(paths: Iterable[str]) -> Optional[str]:
    """The model's ``.gguf`` among ``paths``: the first by quant priority on the
    file name, else the first by name; ``None`` when no file may be the model."""
    candidates = model_gguf_candidates(paths)
    for quant in GGUF_QUANT_PRIORITY:
        for path in candidates:
            if quant in PurePosixPath(path).name.lower():
                return path
    return candidates[0] if candidates else None
