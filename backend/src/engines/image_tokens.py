"""How many tokens an image costs a model, from the model's own local files.

Every vision model turns an image into a number of tokens its processor
decides, and that number is what the image weighs in the context window. It is
read off the artefact that is loaded, never off the catalog's family name: an
MLX snapshot carries its processor configuration
(``preprocessor_config.json``, ``processor_config.json``, ``config.json``), a
GGUF model its projector (``mmproj-*.gguf``, whose header names the projector
type and its patch size). Four shapes cover the families Erudi runs:

* ``grid`` -- dynamic resolution (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5 and
  later, GLM-4V; on llama.cpp also Gemma 4): the image is resized to a
  multiple of ``factor`` (the patch size times the merge size) inside
  ``[min_pixels, max_pixels]`` keeping its aspect ratio (``smart_resize``), and
  costs one token per ``factor`` x ``factor`` cell. mlx-vlm and transformers
  round half to even (Python's ``round``), llama.cpp half away from zero
  (``std::round``); llama.cpp bounds the Qwen family to 8-4096 tokens
  (``clip.cpp``) where mlx-vlm follows the configuration (up to 16,384);
* ``rows`` -- Pixtral and Mistral Small 3.x: the image is shrunk until its
  longest edge fits, cut into ``factor`` cells, and each row of cells but the
  last ends with a break token (the last with the end token on MLX, which
  this shape counts too);
* ``fixed`` -- one count whatever the image (Gemma 3: 896 x 896, 256 tokens;
  a processor that declares ``image_seq_length`` or ``mm_tokens_per_image``);
* ``unknown`` -- anything else: ``UNKNOWN_FAMILY_TOKENS`` per image, a
  deliberate over-estimate (compaction comes a little early, never late).

The rule's ``family`` names the formula and its parameters: a cost stored for
one family is never read under another (a Gemma 256 under a Qwen that sees
the same image as 2,900 tokens). The formula is the starting point; the
conversation corrects it with what the server reports
(``src.agents.image_costs``).

``image_token_rule_for_mlx`` and ``image_token_rule_for_mmproj`` read the
files; the rest is pure.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

# What an image costs when its model's rule is unknown, or its size is.
UNKNOWN_FAMILY_TOKENS = 2048

GRID = "grid"
ROWS = "rows"
FIXED = "fixed"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class ImageTokenRule:
    """How one model counts an image (see the module docstring)."""

    family: str
    kind: str
    # Pixels per token side (patch size times merge size): ``grid``, ``rows``.
    factor: int = 0
    min_pixels: int = 0
    max_pixels: int = 0
    # ``rows``: the longest edge the image is shrunk to (0: bounded by
    # ``max_pixels`` instead, as llama.cpp does).
    longest_edge: int = 0
    # ``fixed``: the count.
    fixed: int = 0
    # Python's round (mlx-vlm, transformers) or C++'s (llama.cpp).
    half_even: bool = True

    def tokens(self, width: Optional[int], height: Optional[int]) -> int:
        """The tokens an upright ``width`` x ``height`` image costs; the
        unknown fallback when the rule or the size is unknown."""
        if self.kind == FIXED and self.fixed > 0:
            return self.fixed
        if not width or not height or width <= 0 or height <= 0 or self.factor <= 0:
            return UNKNOWN_FAMILY_TOKENS
        if self.kind == GRID:
            w_bar, h_bar = _smart_resize(width, height, self)
            return (w_bar // self.factor) * (h_bar // self.factor)
        if self.kind == ROWS:
            return _rows_tokens(width, height, self)
        return UNKNOWN_FAMILY_TOKENS


UNKNOWN_RULE = ImageTokenRule(family=UNKNOWN, kind=UNKNOWN)


def _round(value: float, half_even: bool) -> int:
    return round(value) if half_even else int(math.floor(value + 0.5))


def _smart_resize(width: int, height: int, rule: ImageTokenRule) -> tuple[int, int]:
    """``(width, height)`` after Qwen's ``smart_resize`` (mlx-vlm
    ``_smart_resize_image``, llama.cpp ``calc_size_preserved_ratio``)."""
    f = rule.factor
    w_bar = max(f, _round(width / f, rule.half_even) * f)
    h_bar = max(f, _round(height / f, rule.half_even) * f)
    if rule.max_pixels > 0 and w_bar * h_bar > rule.max_pixels:
        beta = math.sqrt(width * height / rule.max_pixels)
        w_bar = max(f, math.floor(width / beta / f) * f)
        h_bar = max(f, math.floor(height / beta / f) * f)
    elif rule.min_pixels > 0 and w_bar * h_bar < rule.min_pixels:
        beta = math.sqrt(rule.min_pixels / (width * height))
        w_bar = math.ceil(width * beta / f) * f
        h_bar = math.ceil(height * beta / f) * f
    return w_bar, h_bar


def _rows_tokens(width: int, height: int, rule: ImageTokenRule) -> int:
    """Pixtral's count: ``rows x (cells per row + 1)`` -- one break token per
    row, the last row's being the end token (HF ``PixtralProcessor``); on
    llama.cpp the image is bounded by ``max_pixels`` and the end token is not
    counted (``clip_n_output_tokens``)."""
    f = rule.factor
    if rule.longest_edge > 0:
        ratio = max(width / rule.longest_edge, height / rule.longest_edge)
        if ratio > 1:
            width = max(1, math.floor(width / ratio))
            height = max(1, math.floor(height / ratio))
        cols = (width - 1) // f + 1
        rows = (height - 1) // f + 1
        return rows * (cols + 1)
    w_bar, h_bar = _smart_resize(width, height, rule)
    cols, rows = w_bar // f, h_bar // f
    return rows * cols + rows - 1


# --------------------------------------------------------------------------- MLX


def _positive(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)) and value > 0:
        return int(value)
    return 0


def _side(value: Any) -> int:
    """A patch size: an int, or ``{"height", "width"}`` (Pixtral)."""
    if isinstance(value, Mapping):
        return _positive(value.get("height")) or _positive(value.get("width"))
    return _positive(value)


def rule_from_hf_configs(
    config: Optional[Mapping[str, Any]],
    preprocessor: Optional[Mapping[str, Any]],
    processor: Optional[Mapping[str, Any]],
) -> ImageTokenRule:
    """The rule of an MLX snapshot, from its parsed ``config.json``,
    ``preprocessor_config.json`` and ``processor_config.json`` (each may be
    missing: ``None``). The image processor's settings are read the way
    mlx-vlm reads them: ``processor_config.json``'s ``image_processor`` over
    ``preprocessor_config.json``; ``size.shortest_edge`` /
    ``size.longest_edge`` are the pixel bounds of a dynamic-resolution
    processor, an explicit ``min_pixels`` / ``max_pixels`` wins."""
    config = dict(config or {})
    processor = dict(processor or {})
    image = dict(preprocessor or {})
    nested = processor.get("image_processor")
    if isinstance(nested, Mapping):
        image.update(nested)
    model_type = str(config.get("model_type") or "?")
    size = image.get("size") if isinstance(image.get("size"), Mapping) else {}
    patch = _side(image.get("patch_size"))
    merge = _positive(image.get("merge_size"))

    if patch and merge:
        min_pixels = _positive(image.get("min_pixels")) or _positive(size.get("shortest_edge"))
        max_pixels = _positive(image.get("max_pixels")) or _positive(size.get("longest_edge"))
        if max_pixels:
            factor = patch * merge
            return ImageTokenRule(
                family=f"mlx:{model_type}:grid:{factor}:{min_pixels}:{max_pixels}",
                kind=GRID,
                factor=factor,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )

    longest = _positive(size.get("longest_edge"))
    if patch and longest:
        spatial = _positive(config.get("spatial_merge_size")) or 1
        factor = patch * spatial
        return ImageTokenRule(
            family=f"mlx:{model_type}:rows:{factor}:{longest}",
            kind=ROWS,
            factor=factor,
            longest_edge=longest,
        )

    fixed = (
        _positive(config.get("mm_tokens_per_image"))
        or _positive(processor.get("image_seq_length"))
        or _positive(image.get("image_seq_length"))
        or _positive(processor.get("num_image_tokens"))
    )
    if fixed:
        return ImageTokenRule(family=f"mlx:{model_type}:fixed:{fixed}", kind=FIXED, fixed=fixed)
    return UNKNOWN_RULE


def _read_json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def image_token_rule_for_mlx(model_dir: Path) -> ImageTokenRule:
    """The rule of the MLX snapshot in ``model_dir``. Raises on a file it
    cannot read or parse (the caller degrades)."""
    return rule_from_hf_configs(
        _read_json(model_dir / "config.json"),
        _read_json(model_dir / "preprocessor_config.json"),
        _read_json(model_dir / "processor_config.json"),
    )


# --------------------------------------------------------------------------- GGUF (llama.cpp)

# The token bounds llama.cpp sets per projector type (``clip.cpp``,
# ``set_limit_image_tokens``), with the merge size it assumes when the header
# carries none.
_LLAMA_GRID = {
    "qwen2vl_merger": (2, 8, 4096),
    "qwen2.5vl_merger": (2, 8, 4096),
    "qwen3vl_merger": (2, 8, 4096),
    "gemma4v": (3, 70, 1120),
    "gemma4uv": (3, 70, 1120),
}
_LLAMA_PIXTRAL = ("pixtral", 1, 8, 1024)


def rule_from_mmproj(fields: Mapping[str, Any]) -> ImageTokenRule:
    """The rule of a llama.cpp model, from its projector's GGUF header
    fields (``clip.projector_type`` or, on a mixed-modality projector,
    ``clip.vision.projector_type``; ``clip.vision.patch_size``,
    ``clip.vision.image_size``, the merge size)."""
    projector = fields.get("clip.vision.projector_type") or fields.get("clip.projector_type")
    projector = str(projector or "?")
    patch = _positive(fields.get("clip.vision.patch_size"))
    if not patch:
        return UNKNOWN_RULE
    spatial = _positive(fields.get("clip.vision.spatial_merge_size"))
    scale = _positive(fields.get("clip.vision.projector.scale_factor"))
    if projector in _LLAMA_GRID:
        default_merge, low, high = _LLAMA_GRID[projector]
        merge = (spatial if projector.startswith("qwen") else scale) or default_merge
        factor = patch * merge
        return ImageTokenRule(
            family=f"gguf:{projector}:grid:{factor}:{low}:{high}",
            kind=GRID,
            factor=factor,
            min_pixels=low * factor * factor,
            max_pixels=high * factor * factor,
            half_even=False,
        )
    if projector == _LLAMA_PIXTRAL[0]:
        _name, default_merge, low, high = _LLAMA_PIXTRAL
        factor = patch * (spatial or default_merge)
        return ImageTokenRule(
            family=f"gguf:{projector}:rows:{factor}:{low}:{high}",
            kind=ROWS,
            factor=factor,
            min_pixels=low * factor * factor,
            max_pixels=high * factor * factor,
            half_even=False,
        )
    if projector == "gemma3":
        image_size = _positive(fields.get("clip.vision.image_size"))
        merge = scale or 4
        if image_size:
            fixed = (image_size // patch // merge) ** 2
            return ImageTokenRule(family=f"gguf:{projector}:fixed:{fixed}", kind=FIXED, fixed=fixed)
    return UNKNOWN_RULE


def image_token_rule_for_mmproj(mmproj: Path) -> ImageTokenRule:
    """The rule of the projector at ``mmproj`` (its header, cached by
    ``gguf_header.read_header``). Raises on a header it cannot read."""
    from src.engines.gguf_header import read_header

    return rule_from_mmproj(read_header(mmproj).fields)
