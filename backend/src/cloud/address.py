"""The address of a provider: what is accepted, and what it reaches.

The user types it, so this computer and the local network are allowed (Ollama,
LM Studio, a server at home). What is refused is what would carry the key or
the conversation somewhere else than it reads, or in clear on the internet.
"""

from __future__ import annotations

import ipaddress
import idna
import re
from typing import Optional, Union
from urllib.parse import urlsplit, urlunsplit

from src.entities.Provider import PROTOCOL_ANTHROPIC

MAX_LENGTH = 500

# What an address reaches.
THIS_COMPUTER = "computer"
LOCAL_NETWORK = "network"
INTERNET = "internet"

# Why an address is refused; the interface words each one.
INVALID = "invalid_address"
CREDENTIALS = "address_with_credentials"
CLEAR_TEXT = "http_on_the_internet"
FORBIDDEN = "forbidden_address"

# Names only a local network resolves.
_LOCAL_SUFFIXES = (".local", ".lan", ".internal", ".home.arpa", ".ts.net")
# Tailscale's, whose links are encrypted.
_SHARED_NETWORK = ipaddress.ip_network("100.64.0.0/10")
# Where a cloud machine hands out its credentials, beside the link-local ones.
_METADATA_NAME = "metadata.google.internal"
_METADATA_ADDRESS = ipaddress.ip_address("fd00:ec2::254")
_HOST_NAME = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*")
# A last label of digits is an IPv4 address written another way (127.1).
_NUMERIC_LABEL = re.compile(r"(0x[0-9a-f]*|[0-9]+)")


class AddressRefused(ValueError):
    """An address no provider can have; ``reason`` is one of the above."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def normalized(raw: str, protocol: str) -> str:
    """``raw`` as it is stored, or :class:`AddressRefused`.

    No trailing slash; the ``/v1`` an Anthropic-compatible client adds by
    itself is taken off."""
    text = raw.strip()
    if not text or len(text) > MAX_LENGTH or not text.isprintable() or " " in text:
        raise AddressRefused(INVALID)
    try:
        parts = urlsplit(text)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise AddressRefused(INVALID) from None
    # The HTTP libraries refuse some international names only when they connect.
    if parts.scheme not in ("http", "https") or not host or port == 0 or not _is_encodable(host):
        raise AddressRefused(INVALID)
    if "@" in parts.netloc or parts.query or parts.fragment or "?" in text or "#" in text:
        raise AddressRefused(CREDENTIALS)
    where = _reach_of(host)
    if parts.scheme == "http" and where == INTERNET:
        raise AddressRefused(CLEAR_TEXT)
    shown = f"[{host}]" if ":" in host else host
    path = parts.path.rstrip("/")
    if protocol == PROTOCOL_ANTHROPIC:
        path = path.removesuffix("/v1")
    netloc = shown if port is None else f"{shown}:{port}"
    return urlunsplit((parts.scheme, netloc, path, "", ""))


def _is_encodable(host: str) -> bool:
    if "xn--" not in host:
        return True
    try:
        idna.decode(host)
    except idna.IDNAError:
        return False
    return True


def origin(base_url: str) -> tuple:
    """Scheme, host and port: what a key belongs to."""
    parts = urlsplit(base_url)
    default = 443 if parts.scheme == "https" else 80
    return parts.scheme, parts.hostname, parts.port or default


def reach(base_url: str) -> str:
    """``THIS_COMPUTER``, ``LOCAL_NETWORK`` or ``INTERNET``."""
    return _reach_of(urlsplit(base_url).hostname or "")


def _reach_of(host: str) -> str:
    address = _ip(host)
    if host == _METADATA_NAME or address == _METADATA_ADDRESS:
        raise AddressRefused(FORBIDDEN)
    if address is None:
        if not _HOST_NAME.fullmatch(host) or _NUMERIC_LABEL.fullmatch(host.rsplit(".", 1)[-1]):
            raise AddressRefused(INVALID)
        if host == "localhost" or host.endswith(".localhost"):
            return THIS_COMPUTER
        local = "." not in host or host.endswith(_LOCAL_SUFFIXES)
        return LOCAL_NETWORK if local else INTERNET
    # 169.254.169.254 and its like hand out a cloud machine's credentials.
    if address.is_unspecified or address.is_link_local or address.is_multicast:
        raise AddressRefused(FORBIDDEN)
    if address.is_loopback:
        return THIS_COMPUTER
    shared = address.version == 4 and address in _SHARED_NETWORK
    return LOCAL_NETWORK if address.is_private or shared else INTERNET


def _ip(host: str) -> Optional[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]]:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    return getattr(address, "ipv4_mapped", None) or address
