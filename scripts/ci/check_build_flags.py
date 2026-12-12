#!/usr/bin/env python3
"""Check whether a frozen backend is a release build or a smoke (test) build.

Usage:
    python scripts/ci/check_build_flags.py <frozen backend executable> --expect-smoke {true,false}

Two claims, both read off the frozen executable, never off the source tree:

1. Its PYZ table of contents (read with ``PyInstaller.archive.readers``) holds
   ``_erudi_build_flags``, whose compiled ``SMOKE_BUILD`` is the expected one;
   a release also holds no module of a seam package
   (``src.core.build_flags.SEAM_PACKAGES``).
2. ``<executable> --build-flags`` exits 0, prints ``SMOKE_BUILD``,
   ``SEAM_LOCK`` and (for a release) ``SEAM_MODULES`` as expected, and no
   launcher event.

release.yml runs it with ``--expect-smoke false`` on each of its five legs
before anything is packaged or published; app-build-smoke.yml with
``--expect-smoke true`` on its three. Needs PyInstaller, which the build venv
installs from the lock. Exit codes: 0 = as expected, 1 = not.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

_BUILD_FLAGS = Path(__file__).resolve().parents[2] / "backend" / "src" / "core" / "build_flags.py"
# The compiled module assigns its docstring and the constant, nothing else.
_ALLOWED_NAMES = {"__doc__", "SMOKE_BUILD"}
_REPORT_TIMEOUT_SECONDS = 120

MISSING = object()


class CheckFailed(Exception):
    pass


def _runtime_flags():
    # Loaded by path: the checks need its names, not the backend package.
    spec = importlib.util.spec_from_file_location("_erudi_runtime_build_flags", _BUILD_FLAGS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_FLAGS = _runtime_flags()


def flags_value(code) -> object:
    """``SMOKE_BUILD`` of the compiled flags module, or ``MISSING``."""
    unexpected = set(code.co_names) - _ALLOWED_NAMES
    if unexpected:
        raise CheckFailed(
            f"{_FLAGS.FLAGS_MODULE} holds unexpected names {sorted(unexpected)}; "
            "it is not the module the spec writes"
        )
    namespace: dict = {}
    exec(code, namespace)  # our own build output, checked above to assign constants only
    return namespace.get("SMOKE_BUILD", MISSING)


def toc_errors(names, value, expect_smoke: bool, seam_packages) -> list[str]:
    """What is wrong with a PYZ holding ``names``, whose flag is ``value``."""
    errors = []
    if _FLAGS.FLAGS_MODULE not in names:
        errors.append(f"{_FLAGS.FLAGS_MODULE} is not in the PYZ")
    elif value is not expect_smoke:
        shown = "missing" if value is MISSING else repr(value)
        errors.append(f"the PYZ compiles SMOKE_BUILD={shown}, expected {expect_smoke}")
    if not expect_smoke:
        for package in seam_packages:
            for name in sorted(names):
                if name == package or name.startswith(package + "."):
                    errors.append(f"seam module {name} is in the PYZ of a release build")
    return errors


def _read_pyz(exe: Path):
    from PyInstaller.archive.readers import PKG_ITEM_PYZ, CArchiveReader

    pkg = CArchiveReader(str(exe))
    pyz_names = [name for name, entry in pkg.toc.items() if entry[-1] == PKG_ITEM_PYZ]
    if len(pyz_names) != 1:
        raise CheckFailed(f"expected one PYZ in {exe}, found {len(pyz_names)}")
    return pkg.open_embedded_archive(pyz_names[0])


def check_toc(exe: Path, expect_smoke: bool) -> list[str]:
    """Claim 1, on the executable's embedded PYZ."""
    try:
        pyz = _read_pyz(Path(exe))
        names = set(pyz.toc)
        value = MISSING
        if _FLAGS.FLAGS_MODULE in names:
            value = flags_value(pyz.extract(_FLAGS.FLAGS_MODULE))
    except CheckFailed as exc:
        return [str(exc)]
    except Exception as exc:
        # Not a PyInstaller executable, or an unreadable one: a failed check.
        return [f"cannot read the PYZ of {exe}: {exc!r}"]
    print(
        f"PYZ: {len(names)} entries; {_FLAGS.FLAGS_MODULE}.SMOKE_BUILD="
        f"{'missing' if value is MISSING else repr(value)}",
        flush=True,
    )
    return toc_errors(names, value, expect_smoke, _FLAGS.SEAM_PACKAGES)


def report_errors(returncode: int, stdout: str, expect_smoke: bool) -> list[str]:
    """What is wrong with the output of ``backend --build-flags``."""
    errors = []
    if returncode != 0:
        errors.append(f"--build-flags exited {returncode}, expected 0")
    lines = stdout.splitlines()
    if any(line.lstrip().startswith("{") for line in lines):
        errors.append("--build-flags printed a launcher event; the mode must start nothing")
    found = dict(line.split("=", 1) for line in lines if "=" in line)
    expected = {"SMOKE_BUILD": str(expect_smoke), "SEAM_LOCK": "open" if expect_smoke else "closed"}
    if not expect_smoke:
        expected["SEAM_MODULES"] = "absent"
    for key, value in expected.items():
        if found.get(key) != value:
            errors.append(
                f"--build-flags printed {key}={found.get(key, '<nothing>')}, expected {value}"
            )
    return errors


def check_report(cmd: list[str], expect_smoke: bool) -> list[str]:
    """Claim 2: run ``cmd --build-flags`` and check what it prints."""
    try:
        result = subprocess.run(
            [*cmd, "--build-flags"],
            capture_output=True,
            text=True,
            timeout=_REPORT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"cannot run {cmd[-1]} --build-flags: {exc!r}"]
    print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr, flush=True)
    return report_errors(result.returncode, result.stdout, expect_smoke)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exe", type=Path, help="the frozen backend executable")
    parser.add_argument("--expect-smoke", required=True, choices=("true", "false"))
    args = parser.parse_args(argv)
    expect_smoke = args.expect_smoke == "true"
    build = "smoke" if expect_smoke else "release"

    errors = check_toc(args.exe, expect_smoke) + check_report([str(args.exe)], expect_smoke)
    for error in errors:
        print(f"::error::{args.exe} is not a {build} build: {error}", flush=True)
    if errors:
        return 1
    print(f"{args.exe} is a {build} build.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
