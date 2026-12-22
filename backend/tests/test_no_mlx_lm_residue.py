"""Guard against mlx_lm.server residue after the mlx-vlm swap.

The MLX engine no longer spawns `mlx_lm.server`: no engine module imports
`mlx_lm` functionally. Comparative comments (e.g. "no mlx_lm.server EOS-flush
drop") are intentional and allowed — this guard only polices real imports.
"""

import ast
import pathlib

import pytest

_ENGINES = pathlib.Path(__file__).resolve().parents[1] / "src" / "engines"


@pytest.mark.unit
def test_no_functional_mlx_lm_imports_in_engines():
    offenders: list[str] = []
    for py in sorted(_ENGINES.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("mlx_lm"):
                offenders.append(f"{py.name}: from {node.module} import ...")
            elif isinstance(node, ast.Import):
                offenders += [
                    f"{py.name}: import {n.name}"
                    for n in node.names
                    if n.name == "mlx_lm" or n.name.startswith("mlx_lm.")
                ]
            elif (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", "") == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and str(node.args[0].value).startswith("mlx_lm")
            ):
                offenders.append(f"{py.name}: import_module({node.args[0].value!r})")
    assert not offenders, offenders
