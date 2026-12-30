"""The keys of the providers, in the system's credential store.

A key is read from the store the first time a request needs it, then kept in
memory until it changes or the app quits: reading it may make the system ask
the user. Nothing reads one at start, and nothing here logs one.
"""

from __future__ import annotations

from typing import Optional

from src.cloud.failures import KEY_UNAVAILABLE
from src.core import secret_store
from src.core.exceptions import (
    CloudCallException,
    SecretStoreException,
    SecretStoreUnavailableException,
)

MAX_LENGTH = 4096
# How much of a key's end a screen shows, and the shortest key it is shown for.
_SHOWN_END = 4
_SHOWN_FROM = 16
# The parts of a key that name its service, the same for every user.
_PUBLIC_PREFIXES = frozenset({"sk", "ant", "or", "proj", "gsk"})

_read: dict[str, str] = {}


def is_valid(key: str) -> bool:
    """Whether ``key`` can go in an HTTP header: printable ASCII, no space."""
    return 0 < len(key) <= MAX_LENGTH and key.isascii() and key.isprintable() and " " not in key


async def read(name: Optional[str]) -> Optional[str]:
    """The key kept under ``name``; None for a provider without one. A key the
    store does not give is a ``CloudCallException`` (``KEY_UNAVAILABLE``)."""
    if name is None:
        return None
    if name not in _read:
        try:
            key = await secret_store.get(name)
        except (SecretStoreException, SecretStoreUnavailableException) as exc:
            raise CloudCallException(KEY_UNAVAILABLE, exc.message) from None
        if key is None:
            raise CloudCallException(
                KEY_UNAVAILABLE, "The credential store of this computer no longer has the key."
            )
        _read[name] = key
    return _read[name]


async def save(name: str, key: str) -> None:
    await secret_store.set(name, key)
    _read[name] = key


async def forget(name: Optional[str]) -> None:
    if name is not None:
        _read.pop(name, None)
        await secret_store.delete(name)


def shown(key: str) -> str:
    """What a screen shows of ``key``: its public prefix and its end
    (``sk-ant-...9c1e``); only dots for a short one."""
    if len(key) < _SHOWN_FROM:
        return "..."
    prefix = "".join(f"{part}-" for part in key.split("-")[:2] if part in _PUBLIC_PREFIXES)
    return f"{prefix}...{key[-_SHOWN_END:]}"
