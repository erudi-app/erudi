"""The engine log lines O7 and M2 read, held to the backend's own code: each
template is in the engine's source, and a line rendered from it matches the
check's pattern. A reworded log line turns this red, not a silent O7 or M2."""

from pathlib import Path

import pytest

from tests.quality.engine.checks import (
    CHILD_LOADED,
    CHILD_LOADING,
    CHILD_STOPPING,
    MEMORY_BRAKE_ACTION,
)

ENGINES = Path(__file__).resolve().parents[2] / "src" / "engines"

# (source file, template as written in the f-string, a rendered line, pattern, groups)
LINES = [
    (
        "base_chat_server_engine.py",
        'f"[{cls.__name__}] Stopping {cls._server_name} on port {port}"',
        "[CPU_Engine] Stopping llama-server on port 27201",
        CHILD_STOPPING,
        ("27201",),
    ),
    (
        "base_chat_server_engine.py",
        "f\"[{cls.__name__}] Loading model '{llm_id}' from {llm_local_path} \"",
        "[MLX_Engine] Loading model '18' from /data/models/18 via mlx_vlm.server...",
        CHILD_LOADING,
        ("18",),
    ),
    (
        "base_chat_server_engine.py",
        "f\"[{cls.__name__}] Model loaded on {handle['base_url']} alias={alias}\"",
        "[CPU_Engine] Model loaded on http://127.0.0.1:27202 alias=erudi-7",
        CHILD_LOADED,
        ("27202", "7"),
    ),
    (
        "base_llama_cpp_engine.py",
        'f"[{cls.__name__}] Memory brake: point={point}, level={level}, action={action}, "',
        "[CPU_Engine] Memory brake: point=turn, level=high, action=shrink, window=8192->4096",
        MEMORY_BRAKE_ACTION,
        ("shrink",),
    ),
    (
        "mlx_engine.py",
        'f"[MLX_Engine] Memory brake: point={point}, level={level}, action={action}, "',
        "[MLX_Engine] Memory brake: point=idle, level=critical, action=unload, cap=0",
        MEMORY_BRAKE_ACTION,
        ("unload",),
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize("source,template,rendered,pattern,groups", LINES)
def test_the_log_line_a_check_reads_is_the_engines(source, template, rendered, pattern, groups):
    assert template in (ENGINES / source).read_text(encoding="utf-8"), (source, template)
    match = pattern.search(rendered)
    assert match is not None and match.groups() == groups, rendered
