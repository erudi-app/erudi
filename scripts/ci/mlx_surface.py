"""Whether a pull request touches the MLX surface.

Usage: git diff --name-only <base> <head> | python scripts/ci/mlx_surface.py

Prints ``mlx=true`` or ``mlx=false`` (the line the `paths` job of
`.github/workflows/quality.yml` appends to ``$GITHUB_OUTPUT``). The
`mlx-integration` job runs on a pull request only when this says true: it
takes a macOS runner, and macOS runners are the scarce ones (five for the
whole organisation, shared with the required checks).

The surface is the code the `mlx_only` tests exercise: the MLX engine and its
child, the base classes every engine shares (the MLX child lifecycle lives in
them), the memory brake the MLX engine samples, what the macOS build
installs, the tests and their fixtures, and this job's own tooling.
Patterns are ``fnmatch`` patterns, where ``*`` also matches ``/``. Standard
library only.
"""

from __future__ import annotations

import fnmatch
import sys

MLX_SURFACE = (
    "backend/src/engines/mlx_engine.py",
    "backend/src/engines/_mlx_vlm_server_runner.py",
    "backend/src/engines/mlx_child_log.py",
    "backend/src/engines/metal_oom.py",
    "backend/src/engines/base_engine.py",
    "backend/src/engines/base_chat_server_engine.py",
    "backend/src/engines/memory_brake.py",
    "backend/src/engines/memory_budget.py",
    # Every requirement change regenerates the locks, so a change to what the
    # macOS build installs always shows up in a mac-silicon file.
    "backend/requirements/*mac-silicon*",
    "backend/pytest.ini",
    "backend/tests/conftest.py",
    "backend/tests/_helpers.py",
    "backend/tests/test_mlx_engine_server.py",
    "backend/tests/test_detached_load_mlx.py",
    "backend/tests/test_embedder_child_real.py",
    "backend/tests/test_mlx_vlm_available.py",
    "backend/tests/test_mlx_vlm_repeat_signature.py",
    "backend/tests/test_supports_vision.py",
    "backend/tests/test_tool_capability.py",
    "backend/tests/test_mlx_integration_ci.py",
    "backend/tests/fixtures/junit/*",
    "scripts/ci/check_mlx_junit.py",
    "scripts/ci/mlx_surface.py",
    ".github/workflows/quality.yml",
)


def touches_mlx(paths) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for path in paths for pattern in MLX_SURFACE)


def main(argv: list[str] | None = None) -> int:
    paths = [line.strip() for line in sys.stdin if line.strip()]
    print(f"mlx={'true' if touches_mlx(paths) else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
