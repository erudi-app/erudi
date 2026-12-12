"""The MLX seam: what the MLX child runs in place of ``mlx_vlm.server``.

``_mlx_vlm_server_runner.run_mlx_vlm_server`` does everything it does for the
real server (stdio capture, parent watch, buffer-cache bound, runtime
environment, the in-child patches), then asks ``_import_mlx_vlm_server_main``
for the server's ``main``. Under this seam that ``main`` runs a test double
with ``runpy`` instead, in the same child process, so the spawn path (the
``mp.Process``, the frozen build's multiprocessing bootstrap, the argv sent by
pickle with the key off every command line) stays the real one:

* ``ERUDI_MOCK_MLX_SERVER`` for a chat argv;
* ``ERUDI_MOCK_MLX_EMBEDDER`` for an argv carrying ``--embedding-model``
  (``mlx_embedder``).

The double gets the real argv (its ``argv[0]`` is the script's path, the
convention of a script run from a file), then the runner's own parameters as
``--erudi-*`` flags, which the real server never sees: the contract suite
records them and strips them before it compares the argv with the real one.

This runs in the child: it reports through ``child_warning`` alone, into the
child's captured log, and never imports ``src.core.logging``.
"""

from __future__ import annotations

import runpy
import sys
from typing import Any, Callable, List, Mapping, Optional

from src.core.build_flags import MOCK_MLX_EMBEDDER, MOCK_MLX_SERVER, SEAM_ACTIVE_WARNING
from src.engines.mlx_child_log import child_warning
from src.seams import read_seam

#: The flag that makes an MLX argv the embedding child's (``mlx_embedder``).
EMBEDDING_FLAG = "--embedding-model"


def erudi_flags(runner_params: Mapping[str, Any]) -> List[str]:
    """``--erudi-<name> <value>`` for each runner parameter that has a value.

    Names use dashes (``apc_num_blocks`` -> ``--erudi-apc-num-blocks``);
    booleans read ``1`` or ``0``; ``None`` (mlx-vlm's own default) is left out.
    """
    flags: List[str] = []
    for name, value in runner_params.items():
        if value is None:
            continue
        if isinstance(value, bool):
            value = int(value)
        flags += [f"--erudi-{name.replace('_', '-')}", str(value)]
    return flags


def mock_server_main(
    argv: List[str], runner_params: Mapping[str, Any]
) -> Optional[Callable[[], None]]:
    """The ``main`` that runs the double for ``argv``, or ``None`` (the real server)."""
    name = MOCK_MLX_EMBEDDER if EMBEDDING_FLAG in argv else MOCK_MLX_SERVER
    script = read_seam(name, warn=child_warning)
    if script is None:
        return None
    mock_argv = [script, *argv[1:], *erudi_flags(runner_params)]

    def main() -> None:
        # The variable's name only: its value (a path) never reaches the log.
        child_warning(f"{SEAM_ACTIVE_WARNING}: {name} runs in place of mlx_vlm.server")
        sys.argv = mock_argv
        runpy.run_path(script, run_name="__main__")

    return main
