"""The credential store of the system: where API keys and OAuth tokens live.

A small async façade over ``keyring``: macOS Keychain, Windows Credential
Manager, the Secret Service on Linux (GNOME Keyring, KWallet, KeePassXC). The
database, the logs and the command lines never hold a secret; an entity keeps
at most the *name* of one::

    await secret_store.set("mcp/<server uuid>/headers", value)
    value = await secret_store.get("mcp/<server uuid>/headers")   # None: no such secret
    await secret_store.delete("mcp/<server uuid>/headers")

**One backend per system, named here.** ``keyring`` would otherwise pick one
from the packages it finds and from a configuration file of the user, which may
name another one. A store that is locked, refuses or fails is an error, never a
reason to write the secret elsewhere.

**Linux without a Secret Service keeps them in a file** of the data folder only
the user's account can read (``src.core.secret_file``). ``location`` says which
it is. The choice is made when the first secret is written, recorded beside the
names (below) and kept while one secret is left: a Secret Service that appears
later does not take over from the file, whose secrets stay readable, and one
that disappears is an error (:class:`SecretStoreUnavailableException`), not a
second place that would hide what the first one holds. Once the last secret is
deleted, the next write chooses again. macOS and Windows always have their
store.

**Entries belong to a data root.** Every entry carries a digest of the data
folder's path, so two data roots on one session (an installed app, a dev
backend, a test) never read, replace or delete each other's.

**No store lists its entries**, so the names of those written are kept in
``secret_names.json`` in the data folder (names, never values, and where they
are), which ``delete_all`` reads. A name enters the file before its secret is written and
leaves it once the secret is gone: whatever interrupts a write, nothing is left
behind that ``delete_all`` does not know. Should the file be damaged from outside, the
secrets stay readable by their names, and ``delete_all`` fails rather than say it
deleted them all.

**Long secrets are split.** Windows refuses more than 2560 bytes (1280 UTF-16
units) in one credential, and an OAuth token is often longer. A secret is one
head entry, ``<parts>:<generation>:<start of the value>``, and as many part
entries as it needs. The parts are written first under a new generation, and
the head last, so a reader gets the whole old value or the whole new one.

The calls block (and may wait for the user, when the system asks to unlock the
store), so they run on a thread of their own, one at a time: a prompt left open
never takes a thread the requests need.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import os
import re
import secrets
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Protocol

import keyring.errors

from src.core.build_flags import smoke_build_enabled
from src.core.exceptions import SecretStoreException, SecretStoreUnavailableException
from src.core.logging import logger
from src.core.secret_file import SecretFile
from src.launcher.runtime_paths import get_runtime_paths

_USER = "erudi"
_NAMES_FILE = "secret_names.json"
_SECRETS_FILE = "secrets.json"

#: Where the secrets are kept (``location``).
SYSTEM = "system"
FILE = "file"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9/._-]{0,119}")
# Characters per entry: at most 2400 bytes in UTF-16, under Windows' 2560 with the head's prefix.
_PART_CHARS = 600

_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="erudi-secrets")


class _Backend(Protocol):
    def get_password(self, service: str, username: str) -> Optional[str]: ...

    def set_password(self, service: str, username: str, password: str) -> None: ...

    def delete_password(self, service: str, username: str) -> None: ...


async def location() -> str:
    """Where a secret written now is kept, and where the others are: ``SYSTEM``,
    the system's credential store, or ``FILE``, the file of the data folder."""
    return await _run(lambda: _choose()[0])


async def get(name: str) -> Optional[str]:
    """The secret called ``name``, or ``None`` when there is none."""
    return await _run(functools.partial(_get, _checked(name)))


async def set(name: str, value: str) -> None:
    """Store ``value`` under ``name``, replacing the one it had."""
    await _run(functools.partial(_set, _checked(name), value))


async def delete(name: str) -> None:
    """Delete the secret called ``name``; nothing happens when there is none."""
    await _run(functools.partial(_delete, _checked(name)))


async def delete_all() -> None:
    """Delete every secret of this data root, and only those.

    Every entry is tried; when one could not be deleted the error is raised at
    the end, and that entry's name is kept for the next call.
    """
    await _run(_delete_all)


async def _run(call):
    return await asyncio.get_running_loop().run_in_executor(_worker, call)


def _checked(name: str) -> str:
    if _NAME.fullmatch(name) is None:
        raise ValueError(f"not a secret name: {name!r}")
    return name


# ---------------------------------------------------------------- the backend


def _choose() -> tuple[str, _Backend]:
    """Where the secrets are, and what reads and writes them there."""
    if smoke_build_enabled():
        from src.seams.keyring import mock_keyring

        mock = mock_keyring()
        if mock is not None:
            return SYSTEM, mock
    recorded, _names = _read_names()
    if recorded == FILE:
        return FILE, _file_backend()
    try:
        return SYSTEM, _system_backend()
    except SecretStoreUnavailableException:
        if recorded == SYSTEM or sys.platform in ("darwin", "win32"):
            raise
        return FILE, _file_backend()


def _backend() -> _Backend:
    return _choose()[1]


def _file_backend() -> _Backend:
    return SecretFile(get_runtime_paths().data_dir / _SECRETS_FILE)


def _system_backend() -> _Backend:
    """This system's store, or :class:`SecretStoreUnavailableException`."""
    try:
        if sys.platform == "darwin":
            from keyring.backends.macOS import Keyring as Store
        elif sys.platform == "win32":
            from keyring.backends.Windows import WinVaultKeyring as Store
        else:
            from keyring.backends.SecretService import Keyring as Store
        # Raises when the store cannot be used: no Secret Service on the session bus, ...
        Store.priority  # noqa: B018
    except (ImportError, RuntimeError) as exc:
        raise SecretStoreUnavailableException(trace=type(exc).__name__) from exc
    except Exception as exc:
        # The session bus answered with an error: there may be a store, so
        # the secrets are not sent to the file.
        raise SecretStoreException(trace=type(exc).__name__) from exc
    store = Store()
    if sys.platform == "win32":
        # The default roams a credential to the user's other computers of a domain.
        store.persist = "local machine"
    return store


def _call(operation, *args):
    """One call to the store, its failure reported without the store's own text."""
    try:
        return operation(*args)
    except keyring.errors.KeyringLocked:
        raise SecretStoreException(locked=True) from None
    except Exception as exc:
        # Every backend has its own errors (keyring's, the D-Bus library's, a
        # Windows one): only the type is kept, `from None`, so nothing a
        # backend puts in a message or a frame can reach a log.
        raise SecretStoreException(trace=type(exc).__name__) from None


# ---------------------------------------------------------------- the entries


def _service(entry: str) -> str:
    # One service per entry: under a shared one, Windows' backend moves the
    # existing credential to another target every time a second one is written.
    root = str(get_runtime_paths().data_dir.resolve())
    digest = hashlib.sha256(root.encode("utf-8")).hexdigest()[:16]
    return f"Erudi {digest} {entry}"


def _read_entry(store: _Backend, entry: str) -> Optional[str]:
    return _call(store.get_password, _service(entry), _USER)


def _remove_entry(store: _Backend, entry: str) -> None:
    # Asked first: a store refuses to delete what it does not hold.
    if _read_entry(store, entry) is not None:
        _call(store.delete_password, _service(entry), _USER)


def _get(name: str) -> Optional[str]:
    store = _backend()
    head = _read_entry(store, name)
    if head is None:
        return None
    count, generation, value = head.split(":", 2)
    for index in range(1, int(count)):
        part = _read_entry(store, _part(name, generation, index))
        if part is None:
            raise SecretStoreException(trace="a part of the secret is missing")
        value += part
    return value


def _set(name: str, value: str) -> None:
    place, store = _choose()
    chunks = [value[i : i + _PART_CHARS] for i in range(0, len(value), _PART_CHARS)] or [""]
    generation = secrets.token_hex(4)
    parts = {_part(name, generation, i): chunk for i, chunk in enumerate(chunks[1:], start=1)}
    _place, known = _read_names()
    stale = _parts_of(name, known)
    names = list(dict.fromkeys([*known, name, *parts]))
    _write_names(place, names)
    for entry, chunk in parts.items():
        _call(store.set_password, _service(entry), _USER, chunk)
    head = f"{len(chunks)}:{generation}:{chunks[0]}"
    _call(store.set_password, _service(name), _USER, head)
    _remove_entries(place, store, stale, names)


def _delete(name: str) -> None:
    _place, names = _read_names()
    entries = [name, *_parts_of(name, names)]
    if not any(entry in names for entry in entries):
        return
    _remove_entries(*_choose(), entries, names)


def _delete_all() -> None:
    try:
        _place, names = _load_names()
    except _DamagedNames as exc:
        raise SecretStoreException(trace="the names of the secrets are lost") from exc
    if names:
        _remove_entries(*_choose(), names, names)


def _remove_entries(place: str, store: _Backend, entries: list[str], names: list[str]) -> None:
    """Delete ``entries``, then record what is left of ``names``."""
    gone = []
    failure: Optional[SecretStoreException] = None
    for entry in entries:
        try:
            _remove_entry(store, entry)
        except SecretStoreException as exc:
            failure = failure or exc
        else:
            gone.append(entry)
    _write_names(place, [entry for entry in names if entry not in gone])
    if failure is not None:
        raise failure


def _part(name: str, generation: str, index: int) -> str:
    return f"{name}#{generation}#{index}"


def _parts_of(name: str, names: list[str]) -> list[str]:
    return [entry for entry in names if entry.startswith(f"{name}#")]


# ------------------------------------------------------- the names, in a file


def _names_path() -> Path:
    return get_runtime_paths().data_dir / _NAMES_FILE


class _DamagedNames(ValueError):
    pass


def _load_names() -> tuple[Optional[str], list[str]]:
    """Where the secrets are and the names of their entries; ``None`` and no name
    while there is no secret."""
    try:
        recorded = json.loads(_names_path().read_text(encoding="utf-8"))
        return recorded["location"], list(recorded["names"])
    except FileNotFoundError:
        return None, []
    except (ValueError, KeyError, TypeError) as exc:
        raise _DamagedNames() from exc


def _read_names() -> tuple[Optional[str], list[str]]:
    """The same; a damaged file starts anew, where the secrets are."""
    try:
        return _load_names()
    except _DamagedNames:
        logger.warning("The list of the secrets' names is damaged: a new one is started")
        in_file = (get_runtime_paths().data_dir / _SECRETS_FILE).exists()
        return FILE if in_file else None, []


def _write_names(place: str, names: list[str]) -> None:
    path = _names_path()
    if not names:
        path.unlink(missing_ok=True)
        return
    draft = path.with_suffix(".tmp")
    with draft.open("w", encoding="utf-8") as file:
        json.dump({"location": place, "names": sorted(names)}, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(draft, path)
