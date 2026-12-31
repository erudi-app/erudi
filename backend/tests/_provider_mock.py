"""The provider double (``tools/inference-mock/provider_mock_server.py``), in process."""

import importlib.util
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "tools" / "inference-mock" / "provider_mock_server.py"
_spec = importlib.util.spec_from_file_location("provider_mock_server", _PATH)
mock = importlib.util.module_from_spec(_spec)
sys.modules["provider_mock_server"] = mock
_spec.loader.exec_module(mock)

KEY = mock.KEY


@contextmanager
def running_provider(**kwargs):
    server = mock.Provider_Mock(**kwargs)
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
