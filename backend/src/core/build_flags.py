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

What a release must still carry lives here, outside ``src.seams``: the names
of the seam variables (``SEAM_VARIABLES``) and the start-up check the lifespan
logs (``seam_startup_record``), which reads which variables are set, never
their values.

Stdlib only, and importable by file path: the spec helper loads it without
importing the ``src`` package. The MLX child imports it too, where nothing may
import ``src.core.logging``.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
from typing import Mapping, Optional

#: The module the PyInstaller specs generate and compile into the PYZ.
FLAGS_MODULE = "_erudi_build_flags"

#: The packages reserved for seam code: excluded from the analysis of every
#: release build, absent from its PYZ (checked at the tag). Only a call site
#: that has checked ``smoke_build_enabled()`` imports them.
SEAM_PACKAGES: tuple[str, ...] = ("src.seams",)

#: The backend's seam variables (plan §3.2.3), each read by one call site,
#: behind the lock, through ``src.seams``.
#: ``BaseLlamaCppEngine._spawn_child``: a JSON array replacing ``[llama-server]``.
MOCK_INFERENCE_ARGV = "ERUDI_MOCK_INFERENCE_ARGV"
#: ``_mlx_vlm_server_runner``: the script ``runpy`` runs for a chat argv.
MOCK_MLX_SERVER = "ERUDI_MOCK_MLX_SERVER"
#: ``_mlx_vlm_server_runner``: the script for an argv carrying ``--embedding-model``.
MOCK_MLX_EMBEDDER = "ERUDI_MOCK_MLX_EMBEDDER"
#: ``llama_embedder._server_command``: a JSON array replacing ``[llama-server]``.
MOCK_EMBEDDER_ARGV = "ERUDI_MOCK_EMBEDDER_ARGV"
#: ``catalog_refresh.arm_catalog_seam``: the address the published model catalog is read from.
MOCK_CATALOG_URL = "ERUDI_MOCK_CATALOG_URL"
#: ``secret_store._backend``: the JSON file that replaces the system's credential store.
MOCK_KEYRING = "ERUDI_MOCK_KEYRING"
SEAM_VARIABLES: tuple[str, ...] = (
    MOCK_INFERENCE_ARGV,
    MOCK_MLX_SERVER,
    MOCK_MLX_EMBEDDER,
    MOCK_EMBEDDER_ARGV,
    MOCK_CATALOG_URL,
    MOCK_KEYRING,
)

#: An armed seam needs it: a mock never runs against the user's own data.
SEAM_DATA_ROOT = "ERUDI_DATA_ROOT"

#: The lines the lifespan writes at boot (``seam_startup_record``), each
#: followed by ``: <variable names>``. release.yml's canary forbids the two
#: warnings and requires the INFO line in its backend.log.
SEAM_ACTIVE_WARNING = "inference mock active"
SEAM_INACTIVE_INFO = "seam variable set but seam inactive"
SEAM_REFUSED_WARNING = "inference mock refused"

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


def seam_variables_set(environ: Optional[Mapping[str, str]] = None) -> list[str]:
    """The seam variables set to a non-empty value, in ``SEAM_VARIABLES`` order."""
    env = os.environ if environ is None else environ
    return [name for name in SEAM_VARIABLES if env.get(name)]


def seam_refusal(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Why an armed seam must not run in this environment, or ``None``."""
    env = os.environ if environ is None else environ
    if not env.get(SEAM_DATA_ROOT):
        return f"{SEAM_DATA_ROOT} is not set"
    return None


def seam_startup_record(environ: Optional[Mapping[str, str]] = None) -> Optional[tuple[int, str]]:
    """The ``(level, message)`` the lifespan logs at boot, or ``None``.

    * no seam variable set: ``None``, so an ordinary boot logs nothing;
    * a variable set with the lock closed (a release, the canary): INFO
      ``seam variable set but seam inactive: <names>``;
    * lock open, a variable set, no ``ERUDI_DATA_ROOT``: WARNING ``inference
      mock refused: ...``, and every seam takes the real path;
    * lock open and a variable set: WARNING ``inference mock active: <names>``.

    Names only: a value never reaches the log.
    """
    env = os.environ if environ is None else environ
    names = seam_variables_set(env)
    if not names:
        return None
    listed = ", ".join(names)
    if not smoke_build_enabled():
        return logging.INFO, f"{SEAM_INACTIVE_INFO}: {listed}"
    refusal = seam_refusal(env)
    if refusal is not None:
        return logging.WARNING, f"{SEAM_REFUSED_WARNING}: {refusal}, ignoring {listed}"
    return logging.WARNING, f"{SEAM_ACTIVE_WARNING}: {listed}"
