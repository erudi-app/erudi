"""Regression guard for #378: Qwen2.5-VL images on the packaged mac build.

The 2.0.0 macOS build resolved ``mlx==0.32.2`` (transitively, ``mlx`` was not
pinned) next to ``mlx-vlm==0.6.13``. In that mlx the nanobind signature of
``mx.repeat`` is strict (``repeats: int``), and 0.6.13's Qwen2.5-VL vision
tower passed an ``mx.array`` for it::

    mlx_vlm/models/qwen2_5_vl/vision.py:367
        cu_seqlens.append(mx.repeat(seq_len, grid_thw[i, 0]))
    TypeError: repeat(): incompatible function arguments.

Every image sent to any Qwen2.5-VL (and Qwen2-VL, same call) model raised.
The dev venv carried an older mlx where the array form was still accepted, so
no local run showed it. Upstream fixed the call in mlx-vlm 0.6.17
(``int(grid_thw[i, 0])``); the fix pins ``mlx-vlm==0.6.17`` and ``mlx==0.32.2``
in ``requirements/meta/mac-silicon-specs.txt`` so dev and prod converge.

This file pins the fact the fix rests on: the installed mlx-vlm's Qwen2.5-VL /
Qwen2-VL vision towers carry the ``int()`` cast, whatever its version number
says. Imports of ``mlx_vlm`` stay inside the tests so the module collects on
Linux CI (the ``mlx_only`` marker deselects it there).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests._helpers import is_mlx_platform

pytestmark = [
    pytest.mark.mlx_only,
    pytest.mark.skipif(not is_mlx_platform(), reason="mlx-vlm is macOS/Apple-Silicon only"),
]

# The exact form of the upstream fix at qwen2_5_vl/vision.py:367 (and the
# sibling qwen2_vl tower); the 0.6.13 line is `mx.repeat(seq_len, grid_thw[i, 0])`.
_FIXED_CALL = "int(grid_thw[i, 0])"
_BROKEN_CALL = "mx.repeat(seq_len, grid_thw[i, 0])"

_VISION_TOWERS = ("qwen2_5_vl", "qwen2_vl")


def _vision_source(family: str) -> str:
    import mlx_vlm

    path = Path(mlx_vlm.__file__).resolve().parent / "models" / family / "vision.py"
    assert path.is_file(), f"{family} vision tower missing from installed mlx-vlm: {path}"
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("family", _VISION_TOWERS)
def test_vision_tower_casts_repeat_count_to_int(family: str):
    source = _vision_source(family)
    assert _BROKEN_CALL not in source, (
        f"{family}/vision.py still calls {_BROKEN_CALL!r}: images raise TypeError on "
        f"mlx>=0.32.2 (#378)"
    )
    assert _FIXED_CALL in source, (
        f"{family}/vision.py no longer contains {_FIXED_CALL!r}; re-check the upstream "
        f"cu_seqlens computation against the strict mx.repeat signature"
    )
