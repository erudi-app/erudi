"""Install the pinned ccache the CUDA compile cache runs through.

    python scripts/ci/install_ccache.py --dest <folder>

Run by the two places that compile the CUDA llama-server through ccache:
``cuda-compile-cache.yml`` (which writes the cache on ``main``) and the CUDA
legs of ``.github/actions/release-build`` (which restore it). It downloads
ccache's own release archive for the runner's OS (``RUNNER_OS``), checks its
sha256 against the pin below before anything is extracted, installs the one
executable into ``<folder>``, checks that it starts (``--version``) and prints
``path=<executable>`` (forward slashes, which CMake and Windows both take) for
``$GITHUB_OUTPUT``: that line alone goes to stdout, every annotation to
stderr (the runner reads workflow commands from both, and a line of
``$GITHUB_OUTPUT`` that is no ``key=value`` fails the step). A digest that differs, a download that fails three times,
an OS without a pin or an executable that does not start exits 1: an
unverified compiler wrapper never runs in a release.

The folder is never put on ``PATH``: the CUDA compile steps name the
executable as CMake's compiler launcher, and ggml's own CMake would otherwise
find ccache on ``PATH`` and wrap every other compile of the job too.

The pin is part of the CUDA compile cache's key (``actions_cache.py``: the
blob of this file), so a new ccache starts a new entry. To move it, take the
release's ``sha256`` digests from GitHub (``gh api
repos/ccache/ccache/releases/tags/v<version>``, field ``digest``) and check
them against the downloaded files.

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import stat
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

CCACHE_VERSION = "4.14.4"
# RUNNER_OS -> (release asset, its sha256, the executable inside it). The
# Linux build is musl-static: nothing to resolve on the runner.
ASSETS = {
    "Linux": (
        f"ccache-{CCACHE_VERSION}-linux-x86_64-musl-static.tar.gz",
        "0bc8e7d2f7f23a9c31d824955d51e6b61eb4ffbe32ae2615696769d87c3a07a2",
        f"ccache-{CCACHE_VERSION}-linux-x86_64-musl-static/ccache",
    ),
    "Windows": (
        f"ccache-{CCACHE_VERSION}-windows-x86_64.zip",
        "e3084bd3660319dd27d561edb95e33a926b11ca1617985ea50ed8a2ec24fe80e",
        f"ccache-{CCACHE_VERSION}-windows-x86_64/ccache.exe",
    ),
}
ATTEMPTS = 3
RETRY_SECONDS = 15

Fetch = Callable[[str], bytes]
Run = Callable[[Sequence[str]], Tuple[int, str]]


class InstallError(Exception):
    """ccache could not be installed (and verified)."""


def url_of(asset: str) -> str:
    return f"https://github.com/ccache/ccache/releases/download/v{CCACHE_VERSION}/{asset}"


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "erudi-ci"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _run(argv: Sequence[str]) -> Tuple[int, str]:
    try:
        done = subprocess.run(list(argv), capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)
    return done.returncode, (done.stdout or done.stderr).strip()


def _download(url: str, fetch: Fetch) -> bytes:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return fetch(url)
        except OSError as exc:  # urllib's URLError and HTTPError are OSErrors
            print(
                f"::warning::downloading {url} failed (attempt {attempt}): {exc}", file=sys.stderr
            )
            if attempt < ATTEMPTS:
                time.sleep(RETRY_SECONDS * attempt)
    raise InstallError(f"the download of {url} failed {ATTEMPTS} times")


def _member(asset: str, data: bytes, member: str) -> bytes:
    buffer = io.BytesIO(data)
    try:
        if asset.endswith(".zip"):
            with zipfile.ZipFile(buffer) as archive:
                return archive.read(member)
        with tarfile.open(fileobj=buffer, mode="r:gz") as archive:
            extracted = archive.extractfile(member)
            if extracted is None:
                raise KeyError(member)
            return extracted.read()
    except (KeyError, zipfile.BadZipFile, tarfile.TarError) as exc:
        raise InstallError(f"{asset} holds no {member}: {exc}") from exc


def install(runner_os: str, dest: Path, fetch: Fetch = _fetch, run: Run = _run) -> Path:
    """Install the pinned ccache of ``runner_os`` into ``dest``: its path."""
    if runner_os not in ASSETS:
        raise InstallError(f"no ccache is pinned for the runner OS {runner_os!r}")
    asset, digest, member = ASSETS[runner_os]
    data = _download(url_of(asset), fetch)
    actual = hashlib.sha256(data).hexdigest()
    if actual != digest:
        raise InstallError(f"{asset} has sha256 {actual}, the pin says {digest}")
    body = _member(asset, data, member)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / member.rsplit("/", 1)[1]
    path.write_bytes(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    code, out = run([str(path), "--version"])
    if code != 0:
        raise InstallError(f"{path} --version exited {code}: {out}")
    print(out.splitlines()[0] if out else f"ccache {CCACHE_VERSION}", file=sys.stderr)
    return path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", required=True, type=Path)
    args = parser.parse_args(argv)
    runner_os = os.environ.get("RUNNER_OS", "")
    try:
        path = install(runner_os, args.dest.absolute(), _fetch, _run)
    except InstallError as exc:
        print(f"::error title=ccache::{exc}", file=sys.stderr)
        return 1
    print(f"path={path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
