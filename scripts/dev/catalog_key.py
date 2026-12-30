#!/usr/bin/env python3
"""The key pair that signs the published model catalog, for the maintainer.

    backend/venv/bin/python scripts/dev/catalog_key.py generate <private key file>
    backend/venv/bin/python scripts/dev/catalog_key.py public <private key file>

`generate` writes a new Ed25519 private key (PEM) to the path given, readable by its owner
only, and prints the public key to commit. It never overwrites a file, and refuses a path
inside the repository. `public` prints the public key of an existing private key, to check
which one a file holds. The private key itself is never printed.

What to do with both, and how to rotate them: docs/dev/catalog-publication.md.
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

REPO_ROOT = Path(__file__).resolve().parents[2]


def public_key(private: Ed25519PrivateKey) -> str:
    return base64.b64encode(private.public_key().public_bytes_raw()).decode("ascii")


def generate(path: Path) -> str:
    """Write a new private key to `path`; its public key, as the app commits it."""
    if (path.parent.resolve() / path.name).is_relative_to(REPO_ROOT):
        raise ValueError("a private key does not belong in the repository: give a path outside it")
    private = Ed25519PrivateKey.generate()
    pem = private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    # Created here and nowhere else (O_EXCL: neither an existing file nor a link), and
    # private from its first byte.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(pem)
    return public_key(private)


def read_public(path: Path) -> str:
    private = serialization.load_pem_private_key(path.read_bytes(), password=None)
    if not isinstance(private, Ed25519PrivateKey):
        raise ValueError("not an Ed25519 private key")
    return public_key(private)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The published catalog's signing key.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("generate", "create a key pair; the private key goes to FILE"),
        ("public", "print the public key of the private key in FILE"),
    ):
        commands.add_parser(name, help=text).add_argument("file", type=Path, metavar="FILE")
    args = parser.parse_args(argv)
    try:
        key = (generate if args.command == "generate" else read_public)(args.file.expanduser())
    except FileExistsError:
        print(f"{args.file} exists: a private key is never overwritten", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"{args.file}: {exc}", file=sys.stderr)
        return 1
    print(f"Public key, for CATALOG_PUBLIC_KEYS in backend/src/core/catalog_trust.py:\n{key}")
    if args.command == "generate":
        print(f"Private key written to {args.file}. Next: docs/dev/catalog-publication.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
