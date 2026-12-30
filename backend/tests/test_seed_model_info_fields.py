"""The sources read only DECLARED ``ModelInfo`` attributes (#242 fallout).

``huggingface_hub.ModelInfo.__init__`` ends with ``self.__dict__.update(**kwargs)``,
so raw JSON keys ride through as attributes. ``modelId`` was never a declared
attribute — it only exists when a plain ``list_models`` response happens to carry
it. A request with ``expand=[...]`` gets a reduced serialization that has ``id``
but NOT ``modelId``, and reading it raises ``AttributeError``.
"""

import ast
import pathlib

import pytest

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


@pytest.mark.unit
def test_no_source_reads_the_undeclared_model_id_attribute():
    offenders = [
        f"{py.relative_to(_SRC)}:{node.lineno}"
        for py in sorted(_SRC.rglob("*.py"))
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8")))
        if isinstance(node, ast.Attribute) and node.attr == "modelId"
    ]
    assert not offenders, f"use the declared ModelInfo.id instead: {offenders}"
