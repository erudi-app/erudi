"""Secrets in a file only the user's account can read: Linux without a Secret Service.

``src.core.secret_store`` is its only caller, on a session that offers no credential store.
The values are in plain text; the file's rights are what protects them:

* it is created ``0600`` under a draft name, written, then renamed over the old one: it never
  exists, whole or in part, with wider rights;
* a symlink, a file that is not a regular one or one of another account is refused, never read
  nor replaced; rights found wider are narrowed before the read.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Optional

_DRAFT_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)


class SecretFile:
    """The part of ``keyring``'s backend interface the secret store calls."""

    def __init__(self, path: Path):
        self._path = path

    def get_password(self, service: str, username: str) -> Optional[str]:
        return self._read().get(service)

    def set_password(self, service: str, username: str, password: str) -> None:
        self._write({**self._read(), service: password})

    def delete_password(self, service: str, username: str) -> None:
        entries = self._read()
        del entries[service]
        self._write(entries)

    def _read(self) -> dict[str, str]:
        try:
            # A symlink fails the open itself (ELOOP).
            descriptor = os.open(self._path, _READ_FLAGS)
        except FileNotFoundError:
            return {}
        with os.fdopen(descriptor, encoding="utf-8") as file:
            found = os.fstat(descriptor)
            if not stat.S_ISREG(found.st_mode) or found.st_uid != os.getuid():
                raise PermissionError("the secrets file is not this account's own file")
            if stat.S_IMODE(found.st_mode) & 0o077:
                os.fchmod(descriptor, 0o600)
            return json.load(file)

    def _write(self, entries: dict[str, str]) -> None:
        if not entries:
            self._path.unlink()
            return
        draft = self._path.with_suffix(".draft")
        # Left by a write a crash interrupted: O_EXCL below wants a new file.
        draft.unlink(missing_ok=True)
        with os.fdopen(os.open(draft, _DRAFT_FLAGS, 0o600), "w", encoding="utf-8") as file:
            json.dump(entries, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(draft, self._path)
