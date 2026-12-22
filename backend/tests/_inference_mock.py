"""Shared helpers for the inference mock's tests (``tools/inference-mock``).

The mock and its fixture builders are test tooling outside the backend
package; the tests load them by path, as the seams and the end-to-end harness
run them.
"""

from __future__ import annotations

import contextlib
import importlib.util
import socket
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Iterator, Tuple

MOCK_DIR = Path(__file__).resolve().parents[2] / "tools" / "inference-mock"
MOCK_SERVER = MOCK_DIR / "mock_server.py"
MAKE_FIXTURE_GGUF = MOCK_DIR / "make_fixture_gguf.py"
MAKE_FIXTURE_MLX = MOCK_DIR / "make_fixture_mlx.py"
HF_MOCK_SERVER = MOCK_DIR / "hf_mock_server.py"

KEY = "cd" * 32


def load(path: Path) -> ModuleType:
    """Import the file at ``path`` under a private name (once per test run)."""
    name = f"erudi_inference_mock_{path.stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def running(args) -> Iterator[Tuple[object, str]]:
    """The mock for ``args`` (an argv, or a parsed ``Config``), served in this
    process on a free port."""
    mock = load(MOCK_SERVER)
    config = mock.parse_argv(args) if isinstance(args, list) else args
    server = mock.make_server(config)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
