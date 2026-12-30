"""Whether a pull request touches the engine surface the N1 gate judges.

Usage: git diff --name-only <base> <head> | python scripts/ci/n1_surface.py

Prints ``n1=true`` or ``n1=false``. The `n1` legs of
`.github/workflows/quality.yml` run on a pull request only when this says
true (`scripts/ci/n1_leg.py legs` reads it). A pull request plays the CPU legs
only, so the files that only the MLX engine runs are off the surface
(`NOT_ON_SURFACE`); what both engine families share is on it.

The surface is narrow on purpose. A leg holds a hosted runner for hours, and
the organisation's 20 hosted runners are shared with the required checks and
the merge queue: a wide filter (the whole backend) would run N1 on two pull
requests in three. It holds what decides how a model is served and read:

- the inference binary and how it is built (the llama.cpp submodule, the CPU
  build scripts), the e5 GGUF conversion, and the locks (every requirement
  change regenerates them);
- the engines, the model factory and the chat model that read the stream,
  and the embedder children;
- the wire contract the sentinel starts `llama-server` with;
- the gate itself: the quality engine, the session, the N1 plan, its
  scenarios, its corpus and its model matrix, and this tooling.

Everything else (the agent runner, the domains, the core, persistence, the
launcher, this workflow) runs N1 on demand: a dispatch on the pull request's
branch (`gh workflow run quality.yml --ref <branch> -f purpose=run`). The
calibration ledger is off it too: arming or disarming a gate is a policy
change.

Patterns are ``fnmatch`` patterns, where ``*`` also matches ``/``. Standard
library only.
"""

from __future__ import annotations

import fnmatch
import sys

N1_SURFACE = (
    "backend/forks/llama-cpp",
    "backend/requirements/lock/*",
    "backend/src/engines/*",
    "backend/src/agents/model_factory.py",
    "backend/src/agents/chat_model.py",
    "backend/src/ingestion/embedder_child.py",
    "backend/src/ingestion/llama_embedder.py",
    "backend/tests/fixtures/wire_contract.json",
    "backend/tests/quality/engine/*",
    "backend/tests/quality/session/*",
    "backend/tests/quality/n1/*",
    "backend/tests/quality/scenarios/*",
    "backend/tests/quality/corpus/*",
    "backend/tests/quality/models.json",
    "scripts/dev/backend/build-llamacpp-cpu-*",
    "scripts/dev/backend/build_e5_gguf.py",
    "scripts/dev/backend/e5-conversion.patch",
    "scripts/ci/n1_leg.py",
    "scripts/ci/n1_surface.py",
    "scripts/ci/fold_calibration.py",
)

# Left off whatever the patterns above match, named so the rule is written
# down (and its test checks each file exists): the calibration ledger, and the
# files only the MLX engine runs.
NOT_ON_SURFACE = (
    "backend/tests/quality/calibration.json",
    "backend/src/engines/mlx_engine.py",
    "backend/src/engines/_mlx_vlm_server_runner.py",
    "backend/src/engines/metal_oom.py",
    "backend/src/ingestion/mlx_embedder.py",
    "backend/requirements/lock/mac-silicon-prod.txt",
)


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
