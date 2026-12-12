"""The compiled smoke-build flag, read fail-closed.

``smoke_build_enabled()`` is the lock every inference-mock seam checks before
it reads an ``ERUDI_MOCK_*`` variable:

* outside a frozen build (dev, the test suite): open, like a pytest mock;
* in a frozen build: open only when the ``_erudi_build_flags`` module the
  PyInstaller spec compiled into the PYZ says ``SMOKE_BUILD = True``, exactly.
  A frozen build without that module, with one loaded from anywhere but the
  PYZ, or with any other value, keeps the lock closed: a frozen build never
  falls back to the dev answer.

The specs write the module at build time (``backend/pyi_build_flags.py``):
``True`` in the smoke builds of ``app-build-smoke.yml``, ``False`` in every
release. ``src.seams`` is the package reserved for seam code (``SEAM_PACKAGES``),
excluded from the analysis of every release, so a release carries no seam
code at all. ``release.yml`` checks both on each leg's frozen backend before
it publishes (``scripts/ci/check_build_flags.py``, then a canary boot with
every seam variable set).

Stdlib only, and importable by file path: the spec helper loads it without
importing the ``src`` package.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

#: The module the PyInstaller specs generate and compile into the PYZ.
FLAGS_MODULE = "_erudi_build_flags"

#: The packages reserved for seam code: excluded from the analysis of every
#: release build, absent from its PYZ (checked at the tag). Only a call site
#: that has checked ``smoke_build_enabled()`` imports them.
SEAM_PACKAGES: tuple[str, ...] = ("src.seams",)

#: What ``compiled_smoke_build()`` returns when there is no compiled flag.
MISSING = object()

# PyInstaller's loader for the modules of the PYZ (PyInstaller 6,
# PyInstaller/loader/pyimod02_importers.py). Matched by name: the class lives
# in the frozen bootstrap, not in an importable package.
_PYZ_LOADER = "PyiFrozenLoader"


def _frozen() -> bool:
    # `sys.frozen` alone: a build that sets it is frozen, whatever else it has.
    return bool(getattr(sys, "frozen", False))


def _from_the_pyz(module) -> bool:
    loader = getattr(getattr(module, "__spec__", None), "loader", None)
    return type(loader).__name__ == _PYZ_LOADER


def compiled_smoke_build() -> object:
    """``SMOKE_BUILD`` as compiled into this build, or ``MISSING``.

    In a frozen build, a flags module that did not come out of the PYZ (a
    stray ``_erudi_build_flags.py`` on ``sys.path``) counts as missing.
    """
    try:
        flags = importlib.import_module(FLAGS_MODULE)
    except ImportError:
        return MISSING
    if _frozen() and not _from_the_pyz(flags):
        return MISSING
    return getattr(flags, "SMOKE_BUILD", MISSING)


def smoke_build_enabled() -> bool:
    """Whether the seams may read their variables in this process."""
    if not _frozen():
        return True
    return compiled_smoke_build() is True


def present_seam_packages() -> list[str]:
    """The packages of ``SEAM_PACKAGES`` this build can import."""
    present = []
    for name in SEAM_PACKAGES:
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            # A missing parent package raises instead of returning None.
            found = False
        if found:
            present.append(name)
    return present


def build_flags_report() -> list[str]:
    """The lines ``backend --build-flags`` prints."""
    value = compiled_smoke_build()
    present = present_seam_packages()
    return [
        f"SMOKE_BUILD={'missing' if value is MISSING else repr(value)}",
        f"SEAM_LOCK={'open' if smoke_build_enabled() else 'closed'}",
        f"SEAM_MODULES={'present:' + ','.join(present) if present else 'absent'}",
    ]
