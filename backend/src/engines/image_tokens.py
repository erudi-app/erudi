"""How many tokens an image costs a model, from the model's own local files.

Every vision model turns an image into a number of tokens its processor
decides, and that number is what the image weighs in the context window. It is
read off the artefact that is loaded, never off the catalog's family name: an
MLX snapshot carries its processor configuration
(``preprocessor_config.json``, ``processor_config.json``, ``config.json``), a
GGUF model its projector (``mmproj-*.gguf``, whose header names the projector
type and its patch size). The model -- its ``model_type`` or its projector
type -- picks the formula; the configuration only fills it in (the same key,
``size.longest_edge``, is an area for Qwen and an edge for Pixtral). Four
shapes cover the families Erudi runs:

* ``grid`` -- dynamic resolution (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5 and
  later; on llama.cpp also Gemma 4): the image is resized to a multiple of
  ``factor`` (the patch size times the merge size) inside
  ``[min_pixels, max_pixels]`` keeping its aspect ratio (``smart_resize``), and
  costs one token per ``factor`` x ``factor`` cell. mlx-vlm
  (``qwen3_vl._smart_resize_image``) rounds half to even and may round a side
  to zero before the pixel bounds apply; llama.cpp (``calc_size_preserved_ratio``)
  rounds half away from zero and keeps at least one cell, and bounds the Qwen
  family to 8-4096 tokens (``clip.cpp``) where mlx-vlm follows the
  configuration (up to 16,384). Missing settings take mlx-vlm's defaults:
  merge 2, a 14-pixel patch for Qwen2/2.5 and 16 after, ``min_pixels`` 3136,
  ``max_pixels`` 1,003,520;
* ``rows`` -- Pixtral and Mistral Small 3.x: the image is shrunk until its
  longest edge fits, cut into ``factor`` cells, and each row of cells but the
  last ends with a break token; mlx-vlm also counts the end token, llama.cpp
  (``clip_n_output_tokens``) leaves it to the text around the image;
* ``fixed`` -- one count whatever the image (Gemma 3: 896 x 896, 256 tokens;
  another model that declares ``image_seq_length`` or
  ``mm_tokens_per_image``);
* ``unknown`` -- anything else, GLM-4V included (its transformers processor
  doubles the frame count in ``smart_resize`` and mlx-vlm sizes it its own
  way, neither checked here): ``UNKNOWN_FAMILY_TOKENS`` per image, a
  deliberate over-estimate (compaction comes a little early, never late).

The counts agree with mlx-vlm 0.6.17 (``tests/test_image_token_rules.py``
holds them to its functions on macOS). Two gaps remain, both a token or a
cell at most: llama.cpp computes the resize in float32 where this module
uses float64 (a side exactly on a half cell may round the other way), and
the image's own start and end tokens, which the chat template adds, are
not counted.

Each rule also gives the image's encoder work in PATCHES (``patches``), the
vision tower's own unit, before any merge or pooling: a Qwen token is 2 x 2
patches, a Gemma 3 image 4,096 patches pooled into 256 tokens, a Gemma 4
token 3 x 3 patches. The first-chunk watchdog times the encoder on them
(``src.agents.chat_model``).

The rule's ``family`` names the formula and its parameters: a cost stored for
one family is never read under another (a Gemma 256 under a Qwen that sees
the same image as 2,900 tokens). An unknown rule's family names its model
(``unknown:mlx:phi3_v``, ``unknown:gguf:mlp``), so a cost measured under one
unknown model is never read as measured by another. The formula is the
starting point; the conversation corrects it with what the server reports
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
# Its encoder work then: the patches of a Qwen image of that many tokens
# (2 x 2 patches per token), the heaviest ratio of the formulas above but
# Gemma 3's.
UNKNOWN_FAMILY_PATCHES = 4 * UNKNOWN_FAMILY_TOKENS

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
    # Patches merged per token side: ``grid``, ``rows``.
    merge: int = 1
    min_pixels: int = 0
    max_pixels: int = 0
    # ``rows``: the longest edge the image is shrunk to (0: bounded by
    # ``max_pixels`` instead, as llama.cpp does).
    longest_edge: int = 0
    # ``fixed``: the count, and the encoder's patches behind it (0: unknown).
    fixed: int = 0
    fixed_patches: int = 0
    # mlx-vlm and transformers (True) or llama.cpp (False): see ``_smart_resize``.
    half_even: bool = True

    def _sized(self, width: Optional[int], height: Optional[int]) -> bool:
        return bool(width and height and width > 0 and height > 0 and self.factor > 0)

    def tokens(self, width: Optional[int], height: Optional[int]) -> int:
        """The tokens an upright ``width`` x ``height`` image costs; the
        unknown fallback when the rule or the size is unknown."""
        if self.kind == FIXED and self.fixed > 0:
            return self.fixed
        if not self._sized(width, height):
            return UNKNOWN_FAMILY_TOKENS
        if self.kind == GRID:
            w_bar, h_bar = _smart_resize(width, height, self)
            return (w_bar // self.factor) * (h_bar // self.factor)
        if self.kind == ROWS:
            rows, cols = _rows_cells(width, height, self)
            if self.longest_edge > 0:
                return rows * (cols + 1)
            return rows * cols + rows - 1
        return UNKNOWN_FAMILY_TOKENS

    def patches(self, width: Optional[int], height: Optional[int]) -> int:
        """The patches the vision encoder reads of that image, before any
        merge or pooling; ``UNKNOWN_FAMILY_PATCHES`` when the rule or the
        size is unknown."""
        if self.kind == FIXED and self.fixed > 0:
            return self.fixed_patches or UNKNOWN_FAMILY_PATCHES
        if not self._sized(width, height):
            return UNKNOWN_FAMILY_PATCHES
        if self.kind == GRID:
            return self.tokens(width, height) * self.merge * self.merge
        if self.kind == ROWS:
            rows, cols = _rows_cells(width, height, self)
            return rows * cols * self.merge * self.merge
        return UNKNOWN_FAMILY_PATCHES


# The rule of a model no file was read for (no link, an engine that reads
# none).
UNKNOWN_RULE = ImageTokenRule(family=UNKNOWN, kind=UNKNOWN)


def unknown_rule(origin: str) -> ImageTokenRule:
    """The unknown rule of one model: ``origin`` names it (``mlx:phi3_v``,
    ``gguf:mlp``), so its measured costs stay its own."""
    return ImageTokenRule(family=f"{UNKNOWN}:{origin}", kind=UNKNOWN)


def _round(value: float, half_even: bool) -> int:
    return round(value) if half_even else int(math.floor(value + 0.5))


def _smart_resize(width: int, height: int, rule: ImageTokenRule) -> tuple[int, int]:
    """``(width, height)`` after Qwen's ``smart_resize``: mlx-vlm's
    ``_smart_resize_image`` (half to even, no floor on the first rounding)
    or llama.cpp's ``calc_size_preserved_ratio`` (half away from zero, at
    least one cell)."""
    f = rule.factor
    w_bar = _round(width / f, rule.half_even) * f
    h_bar = _round(height / f, rule.half_even) * f
    if not rule.half_even:
        w_bar, h_bar = max(f, w_bar), max(f, h_bar)
    if rule.max_pixels > 0 and w_bar * h_bar > rule.max_pixels:
        beta = math.sqrt(width * height / rule.max_pixels)
        w_bar = max(f, math.floor(width / beta / f) * f)
        h_bar = max(f, math.floor(height / beta / f) * f)
    elif rule.min_pixels > 0 and w_bar * h_bar < rule.min_pixels:
        beta = math.sqrt(rule.min_pixels / (width * height))
        w_bar = math.ceil(width * beta / f) * f
        h_bar = math.ceil(height * beta / f) * f
    return w_bar, h_bar


def _rows_cells(width: int, height: int, rule: ImageTokenRule) -> tuple[int, int]:
    """``(rows, cells per row)`` of a Pixtral image: shrunk under its
    longest edge (mlx-vlm ``get_resize_output_image_size``), or bounded by
    ``max_pixels`` (llama.cpp)."""
    f = rule.factor
    if rule.longest_edge > 0:
        ratio = max(width / rule.longest_edge, height / rule.longest_edge)
        if ratio > 1:
            width = max(1, math.floor(width / ratio))
            height = max(1, math.floor(height / ratio))
        return (height - 1) // f + 1, (width - 1) // f + 1
    w_bar, h_bar = _smart_resize(width, height, rule)
    return h_bar // f, w_bar // f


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


# mlx-vlm's defaults for a Qwen image processor (``Qwen3VLImageProcessor``).
_QWEN_MERGE = 2
_QWEN_MIN_PIXELS = 56 * 56
_QWEN_MAX_PIXELS = 14 * 14 * 4 * 1280
_QWEN_14_PIXEL_PATCH = ("qwen2_vl", "qwen2_5_vl")
_PIXTRAL_TYPES = ("pixtral", "mistral3")
_GEMMA3_IMAGE_SIZE, _GEMMA3_PATCH, _GEMMA3_TOKENS = 896, 14, 256


def _is_qwen(model_type: str, image: Mapping[str, Any]) -> bool:
    processor_type = str(image.get("image_processor_type") or "")
    return model_type.startswith("qwen") or processor_type.startswith("Qwen2VL")


def _is_pixtral(model_type: str, vision: Mapping[str, Any], image: Mapping[str, Any]) -> bool:
    processor_type = str(image.get("image_processor_type") or "")
    return (
        model_type in _PIXTRAL_TYPES
        or vision.get("model_type") == "pixtral"
        or processor_type.startswith("Pixtral")
    )


def rule_from_hf_configs(
    config: Optional[Mapping[str, Any]],
    preprocessor: Optional[Mapping[str, Any]],
    processor: Optional[Mapping[str, Any]],
) -> ImageTokenRule:
    """The rule of an MLX snapshot, from its parsed ``config.json``,
    ``preprocessor_config.json`` and ``processor_config.json`` (each may be
    missing: ``None``). The model picks the formula (``model_type``, or the
    image processor's class); the image processor's settings are read the
    way mlx-vlm reads them: ``processor_config.json``'s ``image_processor``
    over ``preprocessor_config.json``, a missing one at mlx-vlm's default."""
    config = dict(config or {})
    processor = dict(processor or {})
    image = dict(preprocessor or {})
    nested = processor.get("image_processor")
    if isinstance(nested, Mapping):
        image.update(nested)
    vision = config.get("vision_config") if isinstance(config.get("vision_config"), Mapping) else {}
    model_type = str(config.get("model_type") or "?")
    size = image.get("size") if isinstance(image.get("size"), Mapping) else {}

    if _is_qwen(model_type, image):
        default_patch = 14 if model_type.startswith(_QWEN_14_PIXEL_PATCH) else 16
        patch = _side(image.get("patch_size")) or default_patch
        merge = _positive(image.get("merge_size")) or _QWEN_MERGE
        min_pixels = (
            _positive(image.get("min_pixels"))
            or _positive(size.get("shortest_edge"))
            or _QWEN_MIN_PIXELS
        )
        max_pixels = (
            _positive(image.get("max_pixels"))
            or _positive(size.get("longest_edge"))
            or _QWEN_MAX_PIXELS
        )
        factor = patch * merge
        return ImageTokenRule(
            family=f"mlx:{model_type}:grid:{factor}:{min_pixels}:{max_pixels}",
            kind=GRID,
            factor=factor,
            merge=merge,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

    if _is_pixtral(model_type, vision, image):
        patch = (
            _side(image.get("patch_size"))
            or _side(processor.get("patch_size"))
            or _side(vision.get("patch_size"))
        )
        longest = _positive(size.get("longest_edge")) or _positive(vision.get("image_size"))
        merge = (
            _positive(processor.get("spatial_merge_size"))
            or _positive(config.get("spatial_merge_size"))
            or 1
        )
        if patch and longest:
            factor = patch * merge
            return ImageTokenRule(
                family=f"mlx:{model_type}:rows:{factor}:{longest}",
                kind=ROWS,
                factor=factor,
                merge=merge,
                longest_edge=longest,
            )
        return unknown_rule(f"mlx:{model_type}")

    if model_type == "gemma3":
        fixed = (
            _positive(config.get("mm_tokens_per_image"))
            or _positive(processor.get("image_seq_length"))
            or _GEMMA3_TOKENS
        )
        side = (_positive(vision.get("image_size")) or _GEMMA3_IMAGE_SIZE) // (
            _positive(vision.get("patch_size")) or _GEMMA3_PATCH
        )
        return ImageTokenRule(
            family=f"mlx:{model_type}:fixed:{fixed}",
            kind=FIXED,
            fixed=fixed,
            fixed_patches=side * side,
        )

    # Any other model that declares its count outright.
    fixed = (
        _positive(config.get("mm_tokens_per_image"))
        or _positive(processor.get("image_seq_length"))
        or _positive(image.get("image_seq_length"))
        or _positive(processor.get("num_image_tokens"))
    )
    if fixed:
        return ImageTokenRule(family=f"mlx:{model_type}:fixed:{fixed}", kind=FIXED, fixed=fixed)
    return unknown_rule(f"mlx:{model_type}")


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
        return unknown_rule(f"gguf:{projector}")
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
            merge=merge,
            min_pixels=low * factor * factor,
            max_pixels=high * factor * factor,
            half_even=False,
        )
    if projector == _LLAMA_PIXTRAL[0]:
        _name, default_merge, low, high = _LLAMA_PIXTRAL
        merge = spatial or default_merge
        factor = patch * merge
        return ImageTokenRule(
            family=f"gguf:{projector}:rows:{factor}:{low}:{high}",
            kind=ROWS,
            factor=factor,
            merge=merge,
            min_pixels=low * factor * factor,
            max_pixels=high * factor * factor,
            half_even=False,
        )
    if projector == "gemma3":
        image_size = _positive(fields.get("clip.vision.image_size"))
        merge = scale or 4
        if image_size:
            side = image_size // patch
            fixed = (side // merge) ** 2
            return ImageTokenRule(
                family=f"gguf:{projector}:fixed:{fixed}",
                kind=FIXED,
                fixed=fixed,
                fixed_patches=side * side,
            )
    return unknown_rule(f"gguf:{projector}")


def image_token_rule_for_mmproj(mmproj: Path) -> ImageTokenRule:
    """The rule of the projector at ``mmproj`` (its header, cached by
    ``gguf_header.read_header``). Raises on a header it cannot read."""
    from src.engines.gguf_header import read_header

    return rule_from_mmproj(read_header(mmproj).fields)
