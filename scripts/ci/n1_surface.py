"""Whether a pull request touches the engine surface the N1 gate judges.

Usage: git diff --name-only <base> <head> | python scripts/ci/n1_surface.py

Prints ``n1=true`` or ``n1=false``. The `n1` legs of
`.github/workflows/quality.yml` run on a pull request only when this says
true (`scripts/ci/n1_leg.py legs` reads it; the macOS leg needs the MLX
surface of `mlx_surface.py` as well).

N1 drives a whole backend from its sources on small real models: the app's
own download and its capability verdicts, the turns and their stream, the
history gestures, the title, the ingestion and its embedder child, the start
and the stop through the launcher contract. The surface is what those paths
run: the inference binary and how it is built, the requirements, the engines,
the agent layer, the domains N1 drives (conversations, llms, knowledge base,
diagnostics), the ingestion, the launcher, the core, persistence and the
utilities they share; and the gate itself: the quality engine, the session,
the N1 plan, its scenarios, corpus and model matrix, the wire contract the
sentinel starts `llama-server` with, and this workflow's own tooling.

Not on it: the calibration ledger (arming or disarming a gate is a policy
change, read from `main` by every run that is not a pull request), the
quality package's unit tests and the capability contract files that live
beside N1 (backend-ci runs and checks them), the arena, the test seams, the
frontend, the docs and the tools.

Patterns are ``fnmatch`` patterns, where ``*`` also matches ``/``. Standard
library only.
"""

from __future__ import annotations

import fnmatch
import sys

N1_SURFACE = (
    "backend/forks/llama-cpp",
    "backend/requirements/*",
    "backend/run.py",
    "backend/src/main.py",
    "backend/src/agents/*",
    "backend/src/core/*",
    "backend/src/database/*",
    "backend/src/entities/*",
    "backend/src/engines/*",
    "backend/src/ingestion/*",
    "backend/src/launcher/*",
    "backend/src/utils/*",
    "backend/src/domains/conversations/*",
    "backend/src/domains/diagnostics/*",
    "backend/src/domains/knowledge_base/*",
    "backend/src/domains/llms/*",
    "backend/tests/fixtures/wire_contract.json",
    "backend/tests/quality/conftest.py",
    "backend/tests/quality/corpus/*",
    "backend/tests/quality/engine/*",
    "backend/tests/quality/fixtures/hub_listings.json",
    "backend/tests/quality/models.json",
    "backend/tests/quality/n1/*",
    "backend/tests/quality/scenarios/*",
    "backend/tests/quality/session/*",
    "scripts/dev/backend/build-llamacpp-cpu-linux.sh",
    "scripts/dev/backend/build-llamacpp-cpu-win.ps1",
    "scripts/dev/backend/build_e5_gguf.py",
    "scripts/dev/backend/e5-conversion.patch",
    "scripts/ci/fold_calibration.py",
    "scripts/ci/llama_contract_infra.py",
    "scripts/ci/n1_leg.py",
    "scripts/ci/n1_surface.py",
    ".github/workflows/quality.yml",
)

# Matched by nothing above, named so the rule is written down (and its
# test checks the file exists).
NOT_ON_SURFACE = ("backend/tests/quality/calibration.json",)


def touches_n1(paths) -> bool:
    return any(
        fnmatch.fnmatchcase(path, pattern)
        for path in paths
        if path not in NOT_ON_SURFACE
        for pattern in N1_SURFACE
    )


def main(argv: list[str] | None = None) -> int:
    paths = [line.strip() for line in sys.stdin if line.strip()]
    print(f"n1={'true' if touches_n1(paths) else 'false'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
