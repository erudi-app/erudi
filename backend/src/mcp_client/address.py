"""The address of an online MCP server, as the user types it.

``https`` anywhere; ``http`` only to this computer and the local network, so that a key never
crosses the internet in clear. The query string, where some services want their key, is taken
off: it is kept with the secrets.
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.parse
from typing import Optional


class RefusedAddress(ValueError):
    """``reason``: ``invalid``, ``insecure`` or ``credentials``."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def split_address(typed: str) -> tuple[str, Optional[str]]:
    """``(address, query string or None)``, or :class:`RefusedAddress`."""
    try:
        parts = urllib.parse.urlsplit(typed.strip())
        host, _port = parts.hostname, parts.port
    except ValueError as exc:
        raise RefusedAddress("invalid") from exc
    if parts.scheme not in ("http", "https") or not host or any(c.isspace() for c in typed.strip()):
        raise RefusedAddress("invalid")
    if parts.username is not None or parts.password is not None:
        raise RefusedAddress("credentials")
    if parts.scheme == "http" and not _is_nearby(host):
        raise RefusedAddress("insecure")
    address = urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    return address, parts.query or None


def _is_nearby(host: str) -> bool:
    """This computer or the local network, by its address or by a name only a
    local network has."""
    try:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            # The other ways to write an IPv4 address (134744072 is 8.8.8.8).
            address = ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, UnicodeError):
        return "." not in host or host.endswith((".local", ".localhost", ".lan", ".home.arpa"))
    return address.is_private or address.is_loopback or address.is_link_local
