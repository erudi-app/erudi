"""The maintainer's key tool (``scripts/dev/catalog_key.py``)."""

import base64
import os
import stat
import sys

import pytest

from src.core import catalog_trust as trust
from tests._fake_catalog_release import load_script

catalog_key = load_script("dev/catalog_key.py")

pytestmark = pytest.mark.unit


def test_a_new_key_is_private_to_its_owner_and_never_printed(tmp_path, capsys):
    path = tmp_path / "key.pem"
    assert catalog_key.main(["generate", str(path)]) == 0
    out = capsys.readouterr().out
    pem = path.read_text(encoding="ascii")
    assert pem.startswith("-----BEGIN PRIVATE KEY-----")
    assert pem.splitlines()[1] not in out and "PRIVATE" not in out
    if sys.platform != "win32":  # NTFS keeps no such mode: the profile folder's ACL stands
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    printed = [line for line in out.splitlines() if line.endswith("=") and " " not in line]
    assert len(printed) == 1 and len(base64.b64decode(printed[0], validate=True)) == 32
    assert catalog_key.main(["public", str(path)]) == 0
    assert printed[0] in capsys.readouterr().out


def test_the_printed_key_is_what_the_app_verifies_with(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    path = tmp_path / "key.pem"
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (catalog_key.generate(path),))
    signature = load_pem_private_key(path.read_bytes(), None).sign(trust.CONTEXT + b"{}")
    with pytest.raises(trust.CatalogRefused, match="the manifest is malformed"):
        trust.open_manifest(trust.signed_manifest(b"{}", signature))  # the signature passed


def test_a_file_is_never_overwritten(tmp_path, capsys):
    path = tmp_path / "key.pem"
    path.write_text("the key in use", encoding="ascii")
    assert catalog_key.main(["generate", str(path)]) == 1
    assert path.read_text(encoding="ascii") == "the key in use"
    assert "never overwritten" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="a link needs a privilege on Windows")
def test_a_link_is_not_followed(tmp_path):
    (tmp_path / "key.pem").symlink_to(tmp_path / "elsewhere")
    assert catalog_key.main(["generate", str(tmp_path / "key.pem")]) == 1
    assert not (tmp_path / "elsewhere").exists()


def test_a_private_key_is_not_written_into_the_repository(monkeypatch, capsys):
    path = catalog_key.REPO_ROOT / "backend" / "key.pem"
    assert catalog_key.main(["generate", str(path)]) == 1
    monkeypatch.chdir(catalog_key.REPO_ROOT)
    assert catalog_key.main(["generate", os.path.join("backend", "..", "key.pem")]) == 1
    assert not path.exists() and not (catalog_key.REPO_ROOT / "key.pem").exists()
    assert "does not belong in the repository" in capsys.readouterr().err


def test_a_file_that_is_no_ed25519_key_is_refused(tmp_path, capsys):
    path = tmp_path / "other.pem"
    path.write_text("not a key", encoding="ascii")
    assert catalog_key.main(["public", str(path)]) == 1
    assert capsys.readouterr().out == ""
