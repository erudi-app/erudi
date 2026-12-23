"""The pinned ccache the CUDA compile cache runs through.

``scripts/ci/install_ccache.py`` downloads ccache's own release archive for
the runner's OS, checks it against the sha256 pinned in the script before
anything is extracted, and installs the one executable into a folder off
``PATH`` (only the CUDA compile steps name it, as their CMake compiler
launcher). A digest that differs, a download that keeps failing or an OS
without a pin fails the step: an unverified compiler wrapper never runs in a
release. Nothing here reaches the network: the archives are built here and
handed to the script through a fake fetch.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import re
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "install_ccache.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("erudi_install_ccache", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tar_gz(member: str, body: bytes) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in ((member.rsplit("/", 1)[0] + "/MANUAL.md", b"manual"), (member, body)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _zip(member: str, body: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member.rsplit("/", 1)[0] + "/MANUAL.md", b"manual")
        archive.writestr(member, body)
    return buffer.getvalue()


def _archive(tool, runner_os: str, body: bytes = b"ccache") -> bytes:
    name, _, member = tool.ASSETS[runner_os]
    return (_zip if name.endswith(".zip") else _tar_gz)(member, body)


def _pinned(tool, monkeypatch, runner_os: str, data: bytes) -> None:
    name, _, member = tool.ASSETS[runner_os]
    monkeypatch.setitem(tool.ASSETS, runner_os, (name, hashlib.sha256(data).hexdigest(), member))


class Fetch:
    def __init__(self, data: bytes, failures: int = 0):
        self.data, self.failures, self.urls = data, failures, []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if len(self.urls) <= self.failures:
            raise OSError("connection reset")
        return self.data


def _started(calls):
    def run(argv):
        calls.append(argv)
        return 0, "ccache version 4.14.4"

    return run


def test_the_pins_name_assets_of_the_pinned_release(tool):
    assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", tool.CCACHE_VERSION)
    assert set(tool.ASSETS) == {"Linux", "Windows"}
    for runner_os, (name, digest, member) in tool.ASSETS.items():
        assert name.startswith(f"ccache-{tool.CCACHE_VERSION}-"), runner_os
        assert "x86_64" in name, runner_os
        assert re.fullmatch(r"[0-9a-f]{64}", digest), runner_os
        assert member.startswith(name.removesuffix(".tar.gz").removesuffix(".zip") + "/")
    # A static Linux build: nothing to resolve on the runner.
    assert "musl-static" in tool.ASSETS["Linux"][0]
    assert tool.ASSETS["Windows"][2].endswith("/ccache.exe")
    assert tool.url_of(tool.ASSETS["Linux"][0]) == (
        f"https://github.com/ccache/ccache/releases/download/v{tool.CCACHE_VERSION}/"
        + tool.ASSETS["Linux"][0]
    )


@pytest.mark.parametrize("runner_os", ["Linux", "Windows"])
def test_a_verified_archive_installs_its_one_executable(tool, monkeypatch, tmp_path, runner_os):
    data = _archive(tool, runner_os, b"the ccache binary")
    _pinned(tool, monkeypatch, runner_os, data)
    calls = []
    path = tool.install(runner_os, tmp_path / "ccache", Fetch(data), _started(calls))
    assert path.read_bytes() == b"the ccache binary"
    assert [p.name for p in (tmp_path / "ccache").iterdir()] == [path.name]
    assert path.name == ("ccache.exe" if runner_os == "Windows" else "ccache")
    # Windows filesystems carry no execute bit: it is checked where it exists.
    if runner_os == "Linux" and os.name != "nt":
        assert path.stat().st_mode & 0o111
    # It must start before any compile is handed to it.
    assert calls == [[str(path), "--version"]]


def test_an_archive_unlike_its_pin_is_refused_before_extraction(tool, monkeypatch, tmp_path):
    data = _archive(tool, "Linux")
    _pinned(tool, monkeypatch, "Linux", data)
    with pytest.raises(tool.InstallError, match="sha256"):
        tool.install("Linux", tmp_path / "ccache", Fetch(data + b"x"), _started([]))
    assert not (tmp_path / "ccache").exists()


def test_a_download_is_retried_then_fails(tool, monkeypatch, tmp_path):
    data = _archive(tool, "Linux")
    _pinned(tool, monkeypatch, "Linux", data)
    monkeypatch.setattr(tool, "RETRY_SECONDS", 0)
    fetch = Fetch(data, failures=2)
    tool.install("Linux", tmp_path / "a", fetch, _started([]))
    assert len(fetch.urls) == 3
    always = Fetch(data, failures=99)
    with pytest.raises(tool.InstallError, match="download"):
        tool.install("Linux", tmp_path / "b", always, _started([]))
    assert len(always.urls) == tool.ATTEMPTS


def test_an_os_without_a_pin_is_refused(tool, tmp_path):
    with pytest.raises(tool.InstallError, match="macOS"):
        tool.install("macOS", tmp_path / "ccache", Fetch(b""), _started([]))


def test_an_executable_that_does_not_start_fails(tool, monkeypatch, tmp_path):
    data = _archive(tool, "Linux")
    _pinned(tool, monkeypatch, "Linux", data)
    with pytest.raises(tool.InstallError, match="--version"):
        tool.install("Linux", tmp_path / "ccache", Fetch(data), lambda argv: (126, ""))


def test_the_command_prints_a_forward_slash_path_for_the_step_output(
    tool, monkeypatch, tmp_path, capsys
):
    data = _archive(tool, "Windows")
    _pinned(tool, monkeypatch, "Windows", data)
    monkeypatch.setattr(tool, "_fetch", Fetch(data))
    monkeypatch.setattr(tool, "_run", _started([]))
    monkeypatch.setenv("RUNNER_OS", "Windows")
    assert tool.main(["--dest", str(tmp_path / "ccache")]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out == [f"path={(tmp_path / 'ccache' / 'ccache.exe').as_posix()}"]
    assert "\\" not in out[0]


def test_a_failed_install_fails_the_command_with_an_annotation(tool, monkeypatch, tmp_path, capsys):
    # The step redirects stdout into $GITHUB_OUTPUT: an annotation there
    # would be swallowed (and is no `key=value` line). It goes to stderr.
    monkeypatch.setenv("RUNNER_OS", "macOS")
    assert tool.main(["--dest", str(tmp_path / "ccache")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "::error" in captured.err


def test_a_retried_download_keeps_the_step_output_clean(tool, monkeypatch, tmp_path, capsys):
    # A warning in $GITHUB_OUTPUT is a line the runner rejects: the step
    # would fail although the retry succeeded.
    data = _archive(tool, "Linux")
    _pinned(tool, monkeypatch, "Linux", data)
    monkeypatch.setattr(tool, "RETRY_SECONDS", 0)
    monkeypatch.setattr(tool, "_fetch", Fetch(data, failures=1))
    monkeypatch.setattr(tool, "_run", _started([]))
    monkeypatch.setenv("RUNNER_OS", "Linux")
    assert tool.main(["--dest", str(tmp_path / "ccache")]) == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [f"path={(tmp_path / 'ccache' / 'ccache').as_posix()}"]
    assert "::warning::" in captured.err


def test_the_installer_never_touches_the_path():
    # Only the CUDA compile steps name ccache (their CMake launcher): on PATH,
    # ggml's own CMake would pick it up for every other compile of the job.
    text = SCRIPT.read_text(encoding="utf-8")
    assert "GITHUB_PATH" not in text and "GITHUB_ENV" not in text
