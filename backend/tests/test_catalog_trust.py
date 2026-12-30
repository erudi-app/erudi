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
import zlib
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from src.core import catalog_trust as trust

pytestmark = pytest.mark.unit

ROWS = {
    fmt: [{"name": "Qwen3 8B", "link": link, "type": "qwen", "is_base": True}]
    for fmt, link in (("mlx", "mlx-community/Qwen3-8B-4bit"), ("gguf", "Qwen/Qwen3-8B-GGUF"))
}
ROW = ROWS["gguf"][0]
T0 = 1_790_000_000


class Signer:
    def __init__(self):
        self._key = Ed25519PrivateKey.generate()
        self.public = base64.b64encode(self._key.public_key().public_bytes_raw()).decode()

    def sign(self, manifest: bytes, context: bytes = trust.CONTEXT) -> bytes:
        return trust.signed_manifest(manifest, self._key.sign(context + manifest))


def payload(rows=ROWS) -> bytes:
    return gzip.compress(json.dumps({"formats": rows}).encode(), mtime=0)


def _time(sequence) -> str:
    try:
        return trust.generated_at(sequence)
    except (TypeError, ValueError, OverflowError, OSError):
        return "2026-09-21T14:13:20Z"


def fields(data: bytes, **changes) -> dict:
    sequence = changes.get("sequence", T0)
    return {
        "schema": 1,
        "sequence": sequence,
        "generated_at": _time(sequence),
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
        assert len(raw) == 32 and _without_sign(raw) not in SMALL_ORDER, "not a generated key"


def _without_sign(raw: bytes) -> bytes:
    return raw[:31] + bytes([raw[31] & 0x7F])


# The encodings of the points of small order, their sign bit aside (the list libsodium
# refuses): anybody signs for these "keys".
SMALL_ORDER = {
    bytes.fromhex(point)
    for point in (
        "00" * 32,
        "01" + "00" * 31,
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
        "ec" + "ff" * 30 + "7f",
        "ed" + "ff" * 30 + "7f",
        "ee" + "ff" * 30 + "7f",
    )
}


def test_the_refused_points_are_the_ones_anybody_can_sign_for():
    forged = bytes([1]) + bytes(63)
    for point in SMALL_ORDER - {b"\xed" + b"\xff" * 30 + b"\x7f", b"\xee" + b"\xff" * 30 + b"\x7f"}:
        key = Ed25519PublicKey.from_public_bytes(point)
        for attempt in range(400):
            try:
                key.verify(forged, b"%d" % attempt)
                break
            except InvalidSignature:
                continue
        else:
            pytest.fail(f"no forgery for {point.hex()}")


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
    second = signer.sign(manifest_bytes(payload(), sequence=T0 + 1))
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


def test_a_catalog_far_in_the_future_would_refuse_every_later_one(signer):
    """Whoever steals the key could otherwise lock an app out of the honest catalogs."""
    signed = signer.sign(manifest_bytes(payload()))
    two_days = 48 * 3600
    assert trust.open_manifest(signed, now=lambda: T0 - two_days).sequence == T0
    refused("future", trust.open_manifest, signed, now=lambda: T0 - two_days - 1)
    last = signer.sign(manifest_bytes(payload(), sequence=trust.MAX_SEQUENCE))
    refused("future", trust.open_manifest, last)  # by the computer's own clock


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
        {"sequence": trust.MAX_SEQUENCE + 1},
        {"generated_at": "yesterday"},
        {"generated_at": None},
        {"generated_at": "9999-99-99T99:99:99Z"},
        {"generated_at": "2026-09-21T14:13:21Z"},  # not the sequence's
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


def test_a_payload_is_never_decompressed_beyond_the_cap(signer, monkeypatch):
    """The bound is asked of zlib: checked afterwards, the memory is already taken."""
    monkeypatch.setattr(trust, "MAX_CATALOG_BYTES", 10_000)
    bomb = gzip.compress(b" " * 5_000_000, mtime=0)
    produced = []
    real = zlib.decompressobj

    class Spy:
        def __init__(self, **kwargs):
            self._stream = real(**kwargs)

        def decompress(self, *args):
            produced.append(self._stream.decompress(*args))
            return produced[-1]

        def __getattr__(self, name):
            return getattr(self._stream, name)

    monkeypatch.setattr(trust.zlib, "decompressobj", Spy)
    refused("larger than 10000 bytes", trust.open_payload, opened(signer, bomb), bomb)
    assert [len(p) for p in produced] == [10_001]


@pytest.mark.parametrize("data", [payload()[:-4], payload() + b"more", payload() + payload()])
def test_a_payload_is_one_whole_gzip_stream(signer, data):
    """Each holds a valid catalog: only the stream is wrong."""
    refused("not one whole gzip stream", trust.open_payload, opened(signer, data), data)


@pytest.mark.parametrize(
    "data",
    [
        b"plain text",
        gzip.compress(b"not json"),
        gzip.compress(b"\xff"),
        gzip.compress(b"[" * 200_000),
        gzip.compress(b"[]"),
        gzip.compress(b"{}"),
        payload({"mlx": ROWS["mlx"]}),  # a format is missing
        payload({**ROWS, "gguf": []}),
        payload({**ROWS, "gguf": {"name": "x"}}),
        payload({**ROWS, "gguf": ["x"]}),
        payload({**ROWS, "gguf": [ROW, ROW]}),  # one repository twice
    ],
)
def test_a_signed_payload_that_is_no_catalog_is_refused(signer, data):
    refused("payload", trust.open_payload, opened(signer, data), data)


@pytest.mark.parametrize(
    "field, wrong",
    [
        ("name", ""),
        ("name", None),
        ("link", 3),
        ("link", ""),
        ("type", None),
        ("is_base", 1),
        ("quantized", "yes"),
        ("model_metadata", {}),
        ("param_size", "8"),
        ("param_size", True),
        ("param_size", float("nan")),
        ("param_size", float("inf")),
        ("category", 1),
        ("generation_hints", []),
        ("artifact_size_bytes", 1.5),
        ("catalog_facts", "x"),
        ("catalog_facts", {}),
        ("catalog_facts", {"base_repo": "a/b", "release_date": 2026}),
        ("catalog_facts", {"base_repo": "a/b", "ranking": [1]}),
        ("catalog_facts", {"base_repo": "a/b", "downloads": "many"}),
        ("catalog_facts", {"base_repo": "a/b", "moe": 1}),
    ],
)
def test_a_field_the_app_reads_has_its_type(signer, field, wrong):
    data = payload({**ROWS, "gguf": [{**ROW, field: wrong}]})
    refused("not a catalog", trust.open_payload, opened(signer, data), data)


def test_the_bundled_catalogs_have_these_types():
    for fmt in trust.FORMATS:
        path = Path(__file__).resolve().parents[1] / f"src/database/catalog_snapshot_{fmt}.json"
        assert trust._wrong_rows(json.loads(path.read_text(encoding="utf-8"))) == ""


def test_a_format_this_app_does_not_know_is_kept_aside(signer):
    data = payload({**ROWS, "onnx": "anything"})
    assert trust.open_payload(opened(signer, data), data) == ROWS
