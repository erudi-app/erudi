"""The compiled smoke-build flag, read fail-closed.

The packaged E2E replaces the inference children with test doubles through
"seams": points in the engines that read an ``ERUDI_MOCK_*`` variable. A seam
is a test mock, not an option of the app, so it may act only where
``smoke_build_enabled()`` returns True:

* outside a frozen build (dev, the test suite): always, like a pytest mock;
* in a frozen build: only when the ``_erudi_build_flags`` module the
  PyInstaller spec compiled into the PYZ says ``SMOKE_BUILD = True``, exactly.
  A frozen build without that module, or with any other value, keeps the seams
  closed: a frozen build never falls back to the dev answer.

The specs write the module at build time (``backend/pyi_build_flags.py``): the
test builds of ``app-build-smoke.yml`` compile ``True``, every release
``False``. A release also leaves the seam code out entirely: every module of
``SEAM_PACKAGES`` is excluded from its PyInstaller analysis, so a release has
nothing to unlock. ``release.yml`` checks both on the frozen backend of each
leg before it publishes (``scripts/ci/check_build_flags.py``, and a canary
boot with every seam variable set).

Stdlib only, and importable by file path: the spec helper and the CI check
load it without importing the ``src`` package.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

#: The module the PyInstaller specs generate and compile into the PYZ.
FLAGS_MODULE = "_erudi_build_flags"

#: Packages that hold the seam code. Excluded from the analysis of every
#: release build, and absent from its PYZ (checked at the tag). Seam code lives
#: in these packages only, and nothing imports them but a call site that has
#: checked ``smoke_build_enabled()`` first.
SEAM_PACKAGES: tuple[str, ...] = ("src.seams",)

#: What ``compiled_smoke_build()`` returns when there is no compiled flag.
MISSING = object()


def _frozen() -> bool:
    # `sys.frozen` alone: a build that sets it is frozen, whatever else it has.
    return bool(getattr(sys, "frozen", False))


def compiled_smoke_build() -> object:
    """``SMOKE_BUILD`` as compiled into this build, or ``MISSING``."""
    try:
        flags = importlib.import_module(FLAGS_MODULE)
    except ImportError:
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
