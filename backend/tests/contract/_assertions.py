"""The assertions the wire-contract suites share: the mock suite
(``test_mock_contract.py``) and the real-server suites
(``test_real_llama_server_contract.py``, ``test_real_mlx_server_contract.py``)
hold their servers to the same reads, the same bodies and the same keys.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import requests

from tests._inference_mock import KEY


def paths(value: Any, prefix: str = "", out: set | None = None) -> set:
    """Every field path of a JSON value, in the contract's notation."""
    out = set() if out is None else out
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key
            out.add(path)
            paths(item, path, out)
    elif isinstance(value, list):
        for item in value:
            paths(item, f"{prefix}[]", out)
    return out


def assert_reads(answer: Any, reads: List[str], who: str) -> None:
    missing = sorted(set(reads) - paths(answer))
    assert not missing, f"{who} answers without {missing}, which the backend reads"


def body(request: Dict[str, Any], model_value: str, ctx: int = 4096) -> Any:
    """A body the contract records, with its placeholders given values."""
    if request["body"] is None:
        return None
    text = json.dumps(request["body"])
    for placeholder in ("<alias>", "<model>"):
        text = text.replace(f'"{placeholder}"', json.dumps(model_value))
    return json.loads(text.replace('"<seed>"', "1").replace('"<ctx>"', str(ctx)))


def send(
    base: str, request: Dict[str, Any], model_value: str, *, timeout: float = 30, **kwargs
) -> requests.Response:
    """The recorded request, with the key."""
    method, path = request["route"].split(" ", 1)
    return requests.request(
        method,
        base + path,
        json=body(request, model_value),
        headers={"Authorization": f"Bearer {KEY}"},
        timeout=timeout,
        **kwargs,
    )


def events(answer: requests.Response) -> List[Any]:
    """The chunks of an SSE answer, which ends with ``[DONE]``."""
    assert answer.status_code == 200, answer.text
    data = [
        line[len("data: ") :]
        for line in answer.iter_lines(decode_unicode=True)
        if line and line.startswith("data: ")
    ]
    assert data and data[-1] == "[DONE]", data[-3:]
    return [json.loads(event) for event in data[:-1]]
