"""The catalog verifier (``src.core.catalog_trust``): what a published catalog must be
before anything in it is read.

Every manifest here is signed with throwaway keys: the committed ones verify nothing but
the real publication.
"""

import base64
import dataclasses
import gzip
import hashlib
import json

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.core import catalog_trust as trust

pytestmark = pytest.mark.unit

ROWS = {
    "mlx": [{"name": "Qwen3 8B", "link": "mlx-community/Qwen3-8B-4bit"}],
    "gguf": [{"name": "Qwen3 8B", "link": "Qwen/Qwen3-8B-GGUF"}],
}


class Signer:
    def __init__(self):
        self._key = Ed25519PrivateKey.generate()
        self.public = base64.b64encode(self._key.public_key().public_bytes_raw()).decode()

    def sign(self, manifest: bytes, context: bytes = trust.CONTEXT) -> bytes:
        return trust.signed_manifest(manifest, self._key.sign(context + manifest))


def payload(rows=ROWS) -> bytes:
    return gzip.compress(json.dumps({"formats": rows}).encode(), mtime=0)


def fields(data: bytes, **changes) -> dict:
    sequence = changes.get("sequence", 1_800_000_000)
    return {
        "schema": 1,
        "sequence": sequence,
        "generated_at": "2027-01-15T08:00:00Z",
        "min_app_schema": 1,
        "payload": f"catalog-{sequence}.json.gz",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        **changes,
    }


def manifest_bytes(data: bytes, **changes) -> bytes:
    return json.dumps(fields(data, **changes)).encode()


@pytest.fixture
def signer(monkeypatch):
    signer = Signer()
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (signer.public,))
    return signer


def refused(match, call, *args, **kwargs):
    with pytest.raises(trust.CatalogRefused, match=match):
        call(*args, **kwargs)


# ---------------------------------------------------------------- the committed keys


def test_the_committed_keys_are_real_ed25519_keys_two_at_most():
    """Empty until the maintainer creates the key. A placeholder of zeros is not harmless:
    it is a point of small order, for which anybody can make signatures that verify."""
    keys = trust.CATALOG_PUBLIC_KEYS
    assert isinstance(keys, tuple) and len(keys) <= 2 and len(set(keys)) == len(keys)
    for key in keys:
        raw = base64.b64decode(key, validate=True)
        assert len(raw) == 32 and len(set(raw)) > 8, "not a generated public key"


def test_without_a_committed_key_nothing_is_trusted(monkeypatch):
    signed = Signer().sign(manifest_bytes(payload()))
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", ())
    refused("no public key", trust.open_manifest, signed)


@pytest.mark.parametrize("key", ["", "AAAA", "not base64!", base64.b64encode(bytes(33)).decode()])
def test_a_malformed_committed_key_trusts_nothing(monkeypatch, key):
    signed = Signer().sign(manifest_bytes(payload()))
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (key,))
    refused("public key", trust.open_manifest, signed)


# ---------------------------------------------------------------- the manifest


def test_a_signed_manifest_and_its_payload_open(signer):
    data = payload()
    manifest = trust.open_manifest(signer.sign(manifest_bytes(data)))
    assert dataclasses.asdict(manifest) == fields(data)
    assert trust.open_payload(manifest, data) == ROWS


def test_two_keys_are_trusted_at_once_during_a_rotation(monkeypatch):
    old, new, other = Signer(), Signer(), Signer()
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (old.public, new.public))
    raw = manifest_bytes(payload())
    assert trust.open_manifest(old.sign(raw)) == trust.open_manifest(new.sign(raw))
    refused("signature", trust.open_manifest, other.sign(raw))


def test_an_altered_manifest_is_refused_before_it_is_parsed(signer, monkeypatch):
    signed = signer.sign(manifest_bytes(payload()))

    def parsed(*_args, **_kwargs):
        raise AssertionError("parsed before its signature was checked")

    monkeypatch.setattr(trust.json, "loads", parsed)
    head, _, body = signed.partition(b"\n")
    signature = base64.b64decode(head.split(b" ")[1])
    flipped = bytes([signature[0] ^ 1]) + signature[1:]
    for altered in (
        signed.replace(b'"schema": 1', b'"schema": 9'),
        signed[:-1],  # truncated
        signed + b" ",
        trust.signed_manifest(body, flipped),
        head + b"\n",
    ):
        assert altered != signed
        refused("signature", trust.open_manifest, altered)


def test_a_signature_made_for_something_else_is_refused(signer):
    refused("signature", trust.open_manifest, signer.sign(manifest_bytes(payload()), context=b""))


def test_the_signature_of_another_manifest_is_refused(signer):
    first = signer.sign(manifest_bytes(payload()))
    second = signer.sign(manifest_bytes(payload(), sequence=1_800_000_001))
    swapped = first.partition(b"\n")[0] + b"\n" + second.partition(b"\n")[2]
    refused("signature", trust.open_manifest, swapped)


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"\n",
        b"<html>Not Found</html>",
        b"ed25519 AAAA\n{}",
        b"ed25519 " + b"A" * 88 + b"\n{}",
        b"rsa " + base64.b64encode(bytes(64)) + b"\n{}",
        b"ed25519 " + base64.b64encode(bytes(64)),
        b"\xff\xfe\n\x00",
    ],
)
def test_a_malformed_file_is_refused(signer, content):
    refused("signature", trust.open_manifest, content)


def test_an_oversized_manifest_is_refused_before_its_signature_is_checked(signer, monkeypatch):
    signed = signer.sign(manifest_bytes(payload(), note="x" * trust.MAX_MANIFEST_BYTES))
    monkeypatch.setattr(trust, "_verified", lambda *_: pytest.fail("verified"))
    refused("larger than", trust.open_manifest, signed)


def test_a_replayed_manifest_is_refused(signer):
    signed = signer.sign(manifest_bytes(payload(), sequence=10))
    assert trust.open_manifest(signed, minimum_sequence=10).sequence == 10
    refused("older", trust.open_manifest, signed, minimum_sequence=11)


def test_a_catalog_written_for_a_newer_app_is_refused(signer):
    data = payload()
    newer = signer.sign(manifest_bytes(data, schema=2, min_app_schema=2))
    refused("schema 2", trust.open_manifest, newer)
    # A newer catalog that says this app can read it is read.
    readable = signer.sign(manifest_bytes(data, schema=2, min_app_schema=1, added="field"))
    assert trust.open_manifest(readable).schema == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"schema": 0},
        {"schema": "1"},
        {"schema": 1, "min_app_schema": 2},  # needs more than it was written in
        {"min_app_schema": 0},
        {"min_app_schema": None},
        {"sequence": 0},
        {"sequence": -5},
        {"sequence": True},
        {"sequence": 1.5},
        {"sequence": 2**63},
        {"generated_at": "yesterday"},
        {"generated_at": None},
        {"payload": "catalog-1.json.gz"},  # another sequence's
        {"payload": "../../secret"},
        {"payload": "https://example.org/x"},
        {"sha256": "abc"},
        {"sha256": "A" * 64},
        {"sha256": None},
        {"size": 0},
        {"size": "12"},
        {"size": trust.MAX_PAYLOAD_BYTES + 1},
    ],
)
def test_a_signed_manifest_with_a_wrong_field_is_refused(signer, changes):
    refused("manifest", trust.open_manifest, signer.sign(manifest_bytes(payload(), **changes)))


@pytest.mark.parametrize("body", [b"[]", b"{}", b"{", b"null", b"\xff", b"[" * 3000])
def test_a_signed_body_that_is_no_manifest_is_refused(signer, body):
    refused("manifest", trust.open_manifest, signer.sign(body))


# ---------------------------------------------------------------- the payload


def opened(signer, data: bytes) -> trust.Manifest:
    return trust.open_manifest(signer.sign(manifest_bytes(data)))


def test_an_altered_payload_is_refused_before_it_is_decompressed(signer, monkeypatch):
    data = payload()
    manifest = opened(signer, data)
    monkeypatch.setattr(trust.zlib, "decompressobj", lambda *_: pytest.fail("decompressed"))
    other = payload({**ROWS, "mlx": [{"name": "x", "link": "evil/x"}]})
    refused("bytes", trust.open_payload, manifest, data[:-1])
    refused("bytes", trust.open_payload, manifest, data + b"\0")
    refused("bytes|sha256", trust.open_payload, manifest, other)
    refused("sha256", trust.open_payload, manifest, bytes([data[0] ^ 1]) + data[1:])


def test_a_payload_that_expands_beyond_the_cap_is_refused(signer, monkeypatch):
    monkeypatch.setattr(trust, "MAX_CATALOG_BYTES", 10_000)
    bomb = gzip.compress(b" " * 5_000_000, mtime=0)
    refused("larger than", trust.open_payload, opened(signer, bomb), bomb)


@pytest.mark.parametrize(
    "data",
    [
        b"plain text",
        gzip.compress(b"{}")[:-4],
        gzip.compress(b"{}") + b"more",
        gzip.compress(b"not json"),
        gzip.compress(b"\xff"),
        gzip.compress(b"[" * 200_000),
        gzip.compress(b"[]"),
        gzip.compress(b"{}"),
        payload({"mlx": ROWS["mlx"]}),  # a format is missing
        payload({**ROWS, "gguf": []}),
        payload({**ROWS, "gguf": {"name": "x"}}),
        payload({**ROWS, "gguf": ["x"]}),
        payload({**ROWS, "gguf": [{"name": "x"}]}),
        payload({**ROWS, "gguf": [{"name": "x", "link": 3}]}),
    ],
)
def test_a_signed_payload_that_is_no_catalog_is_refused(signer, data):
    refused("payload", trust.open_payload, opened(signer, data), data)


def test_a_format_this_app_does_not_know_is_kept_aside(signer):
    data = payload({**ROWS, "onnx": "anything"})
    assert trust.open_payload(opened(signer, data), data) == ROWS
