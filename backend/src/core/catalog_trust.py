"""What makes a published model catalog trustworthy.

The weekly job publishes the catalog to the GitHub release ``catalog``
(docs/dev/catalog-publication.md) as two files:

- ``catalog-manifest.signed``: one line, ``ed25519 <signature in base64>``, then the
  manifest, a small JSON object naming the payload, its size and its sha256. The signature
  and what it signs are one file, so no reader ever gets one without the other;
- ``catalog-<sequence>.json.gz``: the payload, ``{"formats": {"mlx": [...], "gguf": [...]}}``,
  each format's rows as in the bundled ``catalog_snapshot_<format>.json``.

``open_manifest`` and ``open_payload`` are the only way in, in that order. Each refuses with
``CatalogRefused`` and reads nothing it has not authenticated: the size, then the signature,
then the manifest's JSON; the payload's size, then its sha256, then its content.

``sequence`` is the Unix time the catalog was built at. It only grows, so a caller that
passes the highest one it has accepted refuses a replayed older catalog.

``cryptography`` and the standard library only: the publication's scripts import this module
without the rest of the backend.
"""

import base64
import binascii
import hashlib
import json
import re
import zlib
from dataclasses import dataclass, fields
from typing import Any, Dict, List

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

# The public keys trusted, each the base64 of its 32 bytes, as `scripts/dev/catalog_key.py`
# prints it. Two at most: the current key and, during a rotation, the next one. Empty until
# the maintainer creates the key: nothing is trusted then, and nothing is published. Never a
# placeholder value: some (all zeros among them) accept forged signatures.
CATALOG_PUBLIC_KEYS: tuple = ()

# The catalog schema this app reads.
CATALOG_SCHEMA = 1
FORMATS = ("mlx", "gguf")

MANIFEST_NAME = "catalog-manifest.signed"
# Signed in front of the manifest: a signature this key makes for anything else is no
# signature of a manifest.
CONTEXT = b"erudi-catalog-manifest-v1\n"

MAX_MANIFEST_BYTES = 4096
MAX_PAYLOAD_BYTES = 5 * 1024 * 1024
MAX_CATALOG_BYTES = 64 * 1024 * 1024  # the payload, decompressed

_SIGNATURE_LINE = re.compile(rb"ed25519 ([A-Za-z0-9+/]{86}==)")
_GENERATED_AT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class CatalogRefused(Exception):
    """The catalog is not one this app may use. The message says why, in ASCII and without
    quoting the content."""


@dataclass(frozen=True)
class Manifest:
    schema: int  # the schema the payload was written in
    sequence: int
    generated_at: str
    min_app_schema: int  # the oldest schema whose readers can read it
    payload: str
    sha256: str
    size: int


def payload_name(sequence: int) -> str:
    return f"catalog-{sequence}.json.gz"


def signed_manifest(manifest: bytes, signature: bytes) -> bytes:
    """The published file: the signature's line, then the manifest."""
    return b"ed25519 " + base64.b64encode(signature) + b"\n" + manifest


def _trusted_keys() -> List[Ed25519PublicKey]:
    if not CATALOG_PUBLIC_KEYS:
        raise CatalogRefused("no public key is committed: no catalog can be trusted")
    try:
        return [
            Ed25519PublicKey.from_public_bytes(base64.b64decode(key, validate=True))
            for key in CATALOG_PUBLIC_KEYS
        ]
    except (ValueError, binascii.Error) as e:
        raise CatalogRefused("a committed public key is malformed") from e


def _verified(signed: bytes) -> bytes:
    """The manifest's bytes, once one of the trusted keys signed them."""
    keys = _trusted_keys()
    line, _, manifest = signed.partition(b"\n")
    match = _SIGNATURE_LINE.fullmatch(line)
    if match is None:
        raise CatalogRefused("the file carries no Ed25519 signature")
    signature = base64.b64decode(match.group(1))
    for key in keys:
        try:
            key.verify(signature, CONTEXT + manifest)
        except InvalidSignature:
            continue
        return manifest
    raise CatalogRefused("the signature is not one of a trusted key")


def _parse_manifest(raw: bytes) -> Manifest:
    try:
        content = json.loads(raw)
        if not isinstance(content, dict):
            raise ValueError("not an object")
        # Fields a later schema adds are ignored: `min_app_schema` says whether they matter.
        manifest = Manifest(**{f.name: content[f.name] for f in fields(Manifest)})
    except (ValueError, KeyError, RecursionError) as e:
        raise CatalogRefused("the manifest is malformed") from e

    def count(value: Any, highest: int) -> bool:
        return type(value) is int and 1 <= value <= highest

    def text(value: Any, pattern: "re.Pattern[str]") -> bool:
        return isinstance(value, str) and pattern.fullmatch(value) is not None

    well_formed = {
        "schema": count(manifest.schema, 2**31),
        "min_app_schema": count(manifest.min_app_schema, 2**31),
        "sequence": count(manifest.sequence, 2**63 - 1),
        "generated_at": text(manifest.generated_at, _GENERATED_AT),
        "payload": manifest.payload == payload_name(manifest.sequence),
        "sha256": text(manifest.sha256, _SHA256),
        "size": count(manifest.size, MAX_PAYLOAD_BYTES),
    }
    wrong = [name for name, right in well_formed.items() if not right]
    if not wrong and manifest.min_app_schema > manifest.schema:
        wrong = ["min_app_schema"]
    if wrong:
        raise CatalogRefused(f"the manifest is malformed: {', '.join(wrong)}")
    return manifest


def open_manifest(signed: bytes, minimum_sequence: int = 0) -> Manifest:
    """The manifest of a published ``catalog-manifest.signed``, authenticated.

    ``minimum_sequence`` is the highest sequence the caller has accepted: a lower one is a
    replay."""
    if len(signed) > MAX_MANIFEST_BYTES:
        raise CatalogRefused(f"the signed manifest is larger than {MAX_MANIFEST_BYTES} bytes")
    manifest = _parse_manifest(_verified(signed))
    if manifest.min_app_schema > CATALOG_SCHEMA:
        raise CatalogRefused(
            f"the catalog needs an app that reads schema {manifest.min_app_schema}, "
            f"this one reads {CATALOG_SCHEMA}"
        )
    if manifest.sequence < minimum_sequence:
        raise CatalogRefused(
            f"the catalog is older ({manifest.sequence}) than the one in use ({minimum_sequence})"
        )
    return manifest


def _decompress(data: bytes) -> bytes:
    stream = zlib.decompressobj(wbits=31)  # gzip
    try:
        content = stream.decompress(data, MAX_CATALOG_BYTES + 1)
    except zlib.error as e:
        raise CatalogRefused("the payload is not gzip") from e
    if len(content) > MAX_CATALOG_BYTES:
        raise CatalogRefused(f"the payload is larger than {MAX_CATALOG_BYTES} bytes decompressed")
    if not stream.eof or stream.unused_data:
        raise CatalogRefused("the payload is not one whole gzip stream")
    return content


def _is_catalog(rows: Any) -> bool:
    return (
        isinstance(rows, list)
        and bool(rows)
        and all(
            isinstance(row, dict)
            and isinstance(row.get("name"), str)
            and isinstance(row.get("link"), str)
            for row in rows
        )
    )


def open_payload(manifest: Manifest, data: bytes) -> Dict[str, List[Dict[str, Any]]]:
    """The rows of each format, from the payload an authenticated manifest names."""
    if len(data) != manifest.size:
        raise CatalogRefused(f"the payload is {len(data)} bytes, not {manifest.size}")
    if hashlib.sha256(data).hexdigest() != manifest.sha256:
        raise CatalogRefused("the payload's sha256 is not the manifest's")
    try:
        content = json.loads(_decompress(data))
        formats = {name: content["formats"][name] for name in FORMATS}
    except (ValueError, KeyError, TypeError, RecursionError) as e:
        raise CatalogRefused("the payload is not a catalog") from e
    if not all(_is_catalog(rows) for rows in formats.values()):
        raise CatalogRefused("the payload is not a catalog")
    return formats
