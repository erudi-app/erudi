"""The credential-store seam: secrets kept in a file of the test's data root.

``ERUDI_MOCK_KEYRING`` replaces the system's credential store
(``src.core.secret_store``) with a JSON file, so an end-to-end run never touches the
Keychain, the Credential Manager or the Secret Service of the computer it runs on, and a
relaunch on the same data root finds the secrets it left. The value is the file's path, which
must be absolute. It holds the test's secrets in plain text.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from src.core.build_flags import MOCK_KEYRING
from src.core.exceptions import ConfigurationException
from src.core.logging import logger
from src.seams import read_seam


class FileKeyring:
    """The part of ``keyring``'s backend interface the secret store calls."""

    def __init__(self, path: Path):
        self._path = path

    def _read(self) -> dict[str, str]:
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def _write(self, entries: dict[str, str]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(entries, indent=1), encoding="utf-8")

    def get_password(self, service: str, username: str) -> Optional[str]:
        return self._read().get(service)

    def set_password(self, service: str, username: str, password: str) -> None:
        self._write({**self._read(), service: password})

    def delete_password(self, service: str, username: str) -> None:
        entries = self._read()
        del entries[service]
        self._write(entries)


def mock_keyring() -> Optional[FileKeyring]:
    """The file the armed seam keeps the secrets in, or ``None``."""
    value = read_seam(MOCK_KEYRING, warn=logger.warning)
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        raise ConfigurationException(f"{MOCK_KEYRING} must be an absolute path")
    return FileKeyring(path)
