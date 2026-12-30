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
passes the highest one it has accepted refuses a replayed older catalog. One far ahead of the
reader's clock is refused: accepted once, it would make every honest catalog after it older.

``cryptography`` and the standard library only: the publication's scripts import this module
without the rest of the backend.
"""

import base64
import binascii
import hashlib
import json
import re
import time
import zlib
from dataclasses import dataclass, fields
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List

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
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MAX_SEQUENCE = 253402300799  # the last second of the year 9999
# How far ahead of the reader's clock a catalog may be: a computer whose clock is late by a
# day or two still refreshes.
MAX_AHEAD_S = 48 * 3600

_SIGNATURE_LINE = re.compile(rb"ed25519 ([A-Za-z0-9+/]{86}==)")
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


def generated_at(sequence: int) -> str:
    # Counted from the epoch: fromtimestamp raises past the year 3001 on Windows.
    return (_EPOCH + timedelta(seconds=sequence)).strftime("%Y-%m-%dT%H:%M:%SZ")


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
        "sequence": count(manifest.sequence, MAX_SEQUENCE),
        "payload": manifest.payload == payload_name(manifest.sequence),
        "sha256": text(manifest.sha256, _SHA256),
        "size": count(manifest.size, MAX_PAYLOAD_BYTES),
    }
    wrong = [name for name, right in well_formed.items() if not right]
    if not wrong and manifest.generated_at != generated_at(manifest.sequence):
        wrong = ["generated_at"]
    if not wrong and manifest.min_app_schema > manifest.schema:
        wrong = ["min_app_schema"]
    if wrong:
        raise CatalogRefused(f"the manifest is malformed: {', '.join(wrong)}")
    return manifest


def open_manifest(
    signed: bytes, minimum_sequence: int = 0, now: Callable[[], float] = time.time
) -> Manifest:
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
    if manifest.sequence > now() + MAX_AHEAD_S:
        raise CatalogRefused(
            f"the catalog comes from the future ({manifest.generated_at}): "
            "it, or this computer's clock, is wrong"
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


_TEXT, _WHOLE, _NUMBER, _FLAG = (str,), (int,), (int, float), (bool,)
_NONE = (type(None),)
# What the app reads of a row (``src.database.catalog_snapshot.dict_to_llm``) and of its facts
# (``src.database.catalog_facts``), by exact type: a flag is not a number here. The fields
# of the first table must be there.
_ROW = {"name": _TEXT, "link": _TEXT, "type": _TEXT, "is_base": _FLAG}
_ROW_OPTIONAL = {
    "quantized": _FLAG,
    "model_metadata": _TEXT + _NONE,
    "param_size": _NUMBER + _NONE,
    "supports_tools": _FLAG + _NONE,
    "conversational": _FLAG + _NONE,
    "category": _TEXT + _NONE,
    "generation_hints": (dict,) + _NONE,
    "artifact_size_bytes": _WHOLE + _NONE,
    "catalog_facts": (dict,) + _NONE,
}
_FACTS = {"base_repo": _TEXT}
_FACTS_OPTIONAL = {
    **dict.fromkeys(("family", "line", "kind", "lineup", "release_date"), _TEXT + _NONE),
    **dict.fromkeys(("size_b", "params_total_b"), _NUMBER + _NONE),
    **dict.fromkeys(("moe", "multimodal", "thinking"), _FLAG + _NONE),
    **dict.fromkeys(("downloads", "likes"), _WHOLE + _NONE),
    **dict.fromkeys(("generation", "benchmarks", "ranking"), (dict,) + _NONE),
}


def _wrong_field(content: Any, required: Dict[str, tuple], optional: Dict[str, tuple]) -> str:
    """The first field that is not what the app reads, or ""."""
    if type(content) is not dict:
        return "not an object"
    for name, types in required.items():
        if type(content.get(name)) not in types or content[name] == "":
            return name
    return next((n for n, t in optional.items() if n in content and type(content[n]) not in t), "")


def _wrong_rows(rows: Any) -> str:
    """Why a format's rows are not a catalog, or ""."""
    if type(rows) is not list or not rows:
        return "no rows"
    links = set()
    for number, row in enumerate(rows):
        wrong = _wrong_field(row, _ROW, _ROW_OPTIONAL)
        if not wrong and row.get("catalog_facts") is not None:
            wrong = _wrong_field(row["catalog_facts"], _FACTS, _FACTS_OPTIONAL)
        if not wrong and row["link"] in links:
            wrong = "a repeated link"
        if wrong:
            return f"row {number}, {wrong}"
        links.add(row["link"])
    return ""


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not a number")


def open_payload(manifest: Manifest, data: bytes) -> Dict[str, List[Dict[str, Any]]]:
    """The rows of each format, from the payload an authenticated manifest names."""
    if len(data) != manifest.size:
        raise CatalogRefused(f"the payload is {len(data)} bytes, not {manifest.size}")
    if hashlib.sha256(data).hexdigest() != manifest.sha256:
        raise CatalogRefused("the payload's sha256 is not the manifest's")
    try:
        content = json.loads(_decompress(data), parse_constant=_no_constant)
        formats = {name: content["formats"][name] for name in FORMATS}
    except (ValueError, KeyError, TypeError, RecursionError) as e:
        raise CatalogRefused("the payload is not a catalog") from e
    for name, rows in formats.items():
        if wrong := _wrong_rows(rows):
            raise CatalogRefused(f"the payload is not a catalog: {name}, {wrong}")
    return formats
