"""The real-server contract's rules on backend-ci's ubuntu leg.

    python scripts/ci/llama_contract_infra.py inputs-changed [--base <sha>] [--tag]
    python scripts/ci/llama_contract_infra.py digest write|verify <binary>

backend-ci's ubuntu leg runs the minimal real-server contract
(``backend/tests/contract/test_real_llama_contract.py``), which needs the
llama.cpp submodule and a compiled ``llama-server``. It matters when llama.cpp
is bumped or when the exchange code changes (``wire_contract.json`` is then
regenerated), so it runs only when a change touches one of ``INPUT_PATHS``,
and on a release tag.

``inputs-changed`` prints ``run=true`` or ``run=false`` for ``$GITHUB_OUTPUT``
(then ``reason=<why>``) and exits 0. ``--tag`` means a release
tag: it runs. Otherwise the paths that differ between ``--base`` and ``HEAD``
decide; the base commit is fetched (``--depth 1``) when the checkout lacks it.
A base that is missing, all zeros (the first push of a branch) or cannot be
read means nothing shows the inputs are untouched: it runs. When it does not
run, a line in ``$GITHUB_STEP_SUMMARY`` says so.

``digest write`` stores the sha256 of the compiled server beside it
(``<binary>.sha256``), cached with it by ``cache-warmer.yml`` on ``main``;
``digest verify`` fails when a restored binary does not match it, or has
none.

Reads ``GITHUB_STEP_SUMMARY``. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

# What the contract depends on: the submodule pin (a gitlink), the recorded
# wire contract and what generates it, the real-server test and its helper, the
# inference mock and its test wrapper (the test runs the mock against the real
# server), the script that compiles the server, this script, the workflow
# whose steps run the contract, and the workflow that compiles the server the
# runs restore.
INPUT_PATHS = (
    "backend/forks/llama-cpp",
    "backend/tests/fixtures/wire_contract.json",
    "backend/tests/contract/test_real_llama_contract.py",
    "backend/tests/contract/_real_llama.py",
    "backend/tests/contract/_wire.py",
    "backend/tests/_inference_mock.py",
    "tools/inference-mock/mock_server.py",
    "scripts/dev/wire_contract.py",
    "scripts/dev/backend/build-llamacpp-cpu-linux.sh",
    "scripts/ci/llama_contract_infra.py",
    ".github/workflows/backend-ci.yml",
    ".github/workflows/cache-warmer.yml",
)

Git = Callable[[Sequence[str]], Tuple[int, str]]


# ------------------------------------------------------------- the decision


def touches_inputs(paths: Sequence[str]) -> bool:
    """Whether one of ``paths`` is an input of the contract, or under one."""
    return any(
        path == known or path.startswith(known + "/") for path in paths for known in INPUT_PATHS
    )


def _git(args: Sequence[str]) -> Tuple[int, str]:
    done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if done.returncode != 0 and done.stderr:
        # The step's log is where a decision taken by doubt is explained.
        print(f"git {args[0]} failed: {done.stderr.strip()}", file=sys.stderr)
    return done.returncode, done.stdout


def changed_paths(base: str, git: Git) -> Optional[List[str]]:
    """The paths that differ between ``base`` and ``HEAD``, or ``None`` when
    that cannot be known (no base, the base cannot be fetched or compared)."""
    if not base or set(base) == {"0"}:
        return None
    if git(["cat-file", "-e", f"{base}^{{commit}}"])[0] != 0:
        if git(["fetch", "--quiet", "--depth", "1", "origin", base])[0] != 0:
            return None
    code, out = git(
        ["diff", "--name-only", "--no-renames", "--ignore-submodules=none", base, "HEAD"]
    )
    if code != 0:
        return None
    return [line for line in out.splitlines() if line]


def decide(base: str, tag: bool, git: Git) -> Tuple[bool, str]:
    """``(run, reason)``: whether the real-server contract runs."""
    if tag:
        return True, "a release tag always runs the real llama-server contract"
    paths = changed_paths(base, git)
    if paths is None:
        return True, "the base commit could not be read, so the inputs may have changed"
    if touches_inputs(paths):
        return True, "the change touches an input of the real llama-server contract"
    return False, (
        "the real llama-server contract was not needed: the change touches none of its "
        "inputs (INPUT_PATHS of scripts/ci/llama_contract_infra.py)"
    )


def _summary(line: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as summary:
            summary.write(line + "\n")


# -------------------------------------------------------------------- digest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(action: str, binary: Path) -> int:
    record = binary.with_name(binary.name + ".sha256")
    if action == "write":
        record.write_text(f"{_sha256(binary)}  {binary.name}\n", encoding="utf-8")
        print(f"Wrote {record}")
        return 0
    try:
        expected = record.read_text(encoding="utf-8").split()[0]
    except (OSError, IndexError) as exc:
        print(f"::error title=llama-server digest::{binary} has no digest beside it: {exc}")
        return 1
    actual = _sha256(binary)
    if actual != expected:
        print(
            f"::error title=llama-server digest::{binary} does not match its digest "
            f"(sha256 {actual}, recorded {expected}): the cached server is not the one "
            f"that was compiled"
        )
        return 1
    print(f"{binary}: sha256 {actual} matches")
    return 0


# ----------------------------------------------------------------------- CLI


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    inputs_parser = commands.add_parser("inputs-changed")
    inputs_parser.add_argument("--base", default="")
    inputs_parser.add_argument("--tag", action="store_true")
    digest_parser = commands.add_parser("digest")
    digest_parser.add_argument("action", choices=("write", "verify"))
    digest_parser.add_argument("binary", type=Path)
    args = parser.parse_args(argv)

    if args.command == "inputs-changed":
        run, reason = decide(args.base, args.tag, _git)
        print(f"run={'true' if run else 'false'}")
        print(f"reason={reason}")
        if not run:
            _summary(reason[0].upper() + reason[1:] + ".")
        return 0
    return _digest(args.action, args.binary)


if __name__ == "__main__":
    sys.exit(main())
