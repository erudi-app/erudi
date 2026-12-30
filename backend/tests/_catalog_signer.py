"""Signed catalogs for the tests: what the publication puts on the release, under any key.

``TEST_SEED`` makes the key the seam ``ERUDI_MOCK_CATALOG_URL`` trusts
(``src/seams/catalog.py``); ``frontend/e2e/helpers/catalog.js`` signs with the same one.
"""

import base64
import dataclasses
import gzip
import hashlib
import json

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.core import catalog_trust as trust

TEST_SEED = hashlib.sha256(b"erudi test catalog key").digest()


def row(link: str, **fields) -> dict:
    return {
        "name": link.split("/")[-1],
        "link": link,
        "type": "qwen",
        "is_base": True,
        "category": "general",
        **fields,
    }


class Signer:
    def __init__(self, seed: bytes | None = None):
        self._key = (
            Ed25519PrivateKey.from_private_bytes(seed) if seed else Ed25519PrivateKey.generate()
        )
        self.public = base64.b64encode(self._key.public_key().public_bytes_raw()).decode()

    def publish(self, sequence: int, gguf: list, mlx: list | None = None, **changes) -> dict:
        """The release's two files, by name: the signed manifest and its payload."""
        formats = {"gguf": gguf, "mlx": mlx or [row("mlx-community/Other-4bit")]}
        payload = gzip.compress(json.dumps({"formats": formats}).encode("utf-8"), mtime=0)
        manifest = trust.Manifest(
            schema=trust.CATALOG_SCHEMA,
            sequence=sequence,
            generated_at=trust.generated_at(sequence),
            min_app_schema=trust.CATALOG_SCHEMA,
            payload=trust.payload_name(sequence),
            sha256=hashlib.sha256(payload).hexdigest(),
            size=len(payload),
        )
        raw = json.dumps({**dataclasses.asdict(manifest), **changes}).encode("ascii")
        signed = trust.signed_manifest(raw, self._key.sign(trust.CONTEXT + raw))
        return {trust.MANIFEST_NAME: signed, manifest.payload: payload}
