"""The inference-mock seams: test code, never shipped in a release.

A smoke build (``app-build-smoke.yml``) drives the packaged app end to end
with its inference and embedding children, the published model catalog and the
system's credential store replaced by test doubles, the way a pytest mock
replaces a database. The doubles are tools of the test; a release build carries
none of this package: its spec excludes ``src.seams`` from the analysis
(``backend/pyi_build_flags.py``) and ``release.yml`` checks the PYZ holds no
module of it.

Each call site imports a module of this package only inside ``if
smoke_build_enabled():`` (``src/core/build_flags.py``, the lock compiled into
the PYZ, fail-closed), and every function here checks the lock again before it
reads its variable:

* ``llama.mock_inference_prefix``: ``BaseLlamaCppEngine._spawn_program``;
* ``llama.mock_embedder_command``: ``llama_embedder._server_command``;
* ``mlx.mock_server_main``: ``_mlx_vlm_server_runner._import_mlx_vlm_server_main``;
* ``catalog.arm_catalog_double``: ``catalog_refresh.arm_catalog_seam``;
* ``keyring.mock_keyring``: ``secret_store._backend``.

An armed seam (lock open, its variable set) also needs ``ERUDI_DATA_ROOT``:
without it the seam refuses, says why, and the real path runs.

Nothing in this module imports ``src.core.logging``: the MLX child imports it,
and there the backend's log handlers must not exist.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

from src.core.build_flags import SEAM_REFUSED_WARNING, seam_refusal, smoke_build_enabled


def read_seam(name: str, *, warn: Callable[[str], None]) -> Optional[str]:
    """The value of the seam variable ``name`` when its seam may arm, else ``None``.

    ``None`` when the lock is closed (checked again here, whatever the call
    site did) or the variable is unset or empty. Set but refused (no
    ``ERUDI_DATA_ROOT``): ``warn`` says why, and ``None``.
    """
    if not smoke_build_enabled():
        return None
    value = os.environ.get(name, "")
    if not value:
        return None
    refusal = seam_refusal()
    if refusal is not None:
        warn(f"{SEAM_REFUSED_WARNING}: {refusal}, ignoring {name}")
        return None
    return value
