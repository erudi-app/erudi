"""The frozen backend of a release, taken from its installers.

    python scripts/ci/fetch_draft_backend.py fetch --repo <owner/name> --tag vX.Y.Z \\
        --leg <leg> --source draft|published --out <dir>
    python scripts/ci/fetch_draft_backend.py extract --leg <leg> --tag vX.Y.Z \\
        --asset-dir <dir> --out <dir> [--github-env <file>] [--github-output <file>]

A release stage of N1 (`.github/workflows/quality.yml`, `frozen_from`) tests
the backend the release froze, inside the installer a user downloads: each leg
has its installer (`ASSETS`, the names electron-builder gives them), and the
backend sits at a known place inside it.

**fetch** finds the release of the tag (`release_api.py`: listed, never by
`releases/tags/`, which ignores drafts), requires it to be of the kind asked
(`--source draft` at a release run, the draft the build legs just published;
`--source published` elsewhere), downloads the leg's installer and checks its
size and, when the API gives one, its sha256 digest. It always writes
`<out>/manifest.json` (schema 1: the leg, the tag, the release, the asset with
the sha256 of the bytes written, and `error`), the installer beside it when the
fetch succeeded. The network is tried three times (a listing, a download, a
transfer cut short); then the error's class is `infra`. A release missing, of
the other kind, or two on one tag, an installer missing (its build leg did not
publish it), or bytes unlike their digest: `defect`. Exit 0, 1 (defect) or 2
(infra, and a usage error).

**extract** reads that folder on the leg's runner: a manifest that records an
error ends here with its class (exit 2 for `infra`, 1 for `defect`); a missing
or unreadable manifest, another leg's or tag's installer, or bytes changed
since the fetch is a defect. Then it unpacks the installer into a fresh
`--out`:

- an AppImage (`ubuntu-cpu`, `cudabundle-linux`) runs `--appimage-extract`,
  which needs no FUSE: `squashfs-root/resources/backend/backend`;
- an NSIS installer (`windows-cpu`, `cudabundle-win`) opens with 7-Zip, and
  its application is a second archive inside (`$PLUGINSDIR/app-64.7z`):
  `resources/backend/backend.exe`;
- the macOS zip (`macos-mlx`) unpacks with `ditto -x -k`, which keeps the
  modes, the symbolic links and the signatures of the app:
  `Erudi.app/Contents/Resources/backend/backend`.

It requires the backend executable and, on every leg but macOS, exactly one
CPU `llama-server` under the backend's `artifacts/llama-cpp/cpu/bin` (the CUDA
installers carry it beside the CUDA one, which a runner without a GPU cannot
start). It writes `N1_BACKEND_EXE` and `ERUDI_QUALITY_LLAMA_SERVER` (the
sentinel's server) to `--github-env`, and `before_session=failure` to
`--github-output` when the fetch failed for the network, `success` otherwise:
the leg's verdict reads INFRA from it, and only from it. When the release holds
no installer for the leg (its build job never got a runner, or failed), it also
writes `not_run=<why>` there, which the calibration record carries: the leg
played nothing, and the fold counts no crash. With `--binding`, it
writes beside the leg's status what that status will have judged: the tag,
the installer and the sha256 of its bytes, the run (`--run-id`, default
`GITHUB_RUN_ID`) and its attempt (`--run-attempt`, default
`GITHUB_RUN_ATTEMPT`); `release_quality.py` holds a status to it. Nothing is
written when the extraction fails.

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCHEMA = 1
TAG_RE = re.compile(r"^v([0-9]+\.[0-9]+\.[0-9]+(?:[.-][0-9A-Za-z.-]+)?)$")
# Each leg's installer, as electron-builder names it on a release, and how
# it is packed.
ASSETS: dict[str, tuple[str, str]] = {
    "ubuntu-cpu": ("Erudi-{version}.AppImage", "appimage"),
    "windows-cpu": ("Erudi-Setup-{version}.exe", "nsis"),
    "macos-mlx": ("Erudi-{version}-arm64-mac.zip", "mac-zip"),
    "cudabundle-linux": ("Erudi-{version}-cuda.AppImage", "appimage"),
    "cudabundle-win": ("Erudi-Setup-{version}-cuda.exe", "nsis"),
}
# Where the frozen backend sits once the installer is unpacked.
BACKEND_IN = {
    "appimage": "squashfs-root/resources/backend/backend",
    "nsis": "resources/backend/backend.exe",
    "mac-zip": "Erudi.app/Contents/Resources/backend/backend",
}
SOURCES = ("draft", "published")
ATTEMPTS = 3
RETRY_SLEEP_S = 15
DONE, DEFECT, INFRA = 0, 1, 2
USAGE = 2


def _say(message: str) -> None:
    print(f"fetch_draft_backend: {message}", file=sys.stderr)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release_api = _load("release_api")


# What the calibration record says of a leg with no installer to test.
NOT_RUN = "the release holds no installer for this leg"


class Failure(Exception):
    def __init__(self, cls: str, detail: str, absent: bool = False):
        super().__init__(detail)
        self.cls = cls
        self.detail = detail
        # The release holds no installer for the leg.
        self.absent = absent


def version_of(tag: str) -> str:
    # fullmatch: `$` alone would accept a tag followed by a newline.
    match = TAG_RE.fullmatch(tag or "")
    if not match:
        raise ValueError(f"{tag!r} is not a release tag (vX.Y.Z)")
    return match.group(1)


def asset_name(leg: str, tag: str) -> str:
    pattern, _ = ASSETS[leg]
    return pattern.format(version=version_of(tag))


def _api(repo: str):
    return release_api.from_environment(repo)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------- fetch


def _retried(action, what: str, sleep):
    """`action()`, the network tried ATTEMPTS times; any other answer is final."""
    last = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return action()
        except release_api.ApiError as exc:
            if not exc.infra:
                raise Failure("defect", f"{what}: {exc.detail}") from exc
            last = exc.detail
        if attempt < ATTEMPTS:
            sleep(RETRY_SLEEP_S * attempt)
    raise Failure("infra", f"{what}: {last} (after {ATTEMPTS} attempts)")


def _download(api, asset: dict, dest: Path, sleep) -> str:
    """The asset into `dest`, its whole size; returns the sha256 of its bytes."""
    last = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            size, sha = api.download_asset(asset["id"], dest)
        except release_api.ApiError as exc:
            if not exc.infra:
                raise Failure("defect", f"download of {asset['name']}: {exc.detail}") from exc
            last = exc.detail
        else:
            if size == asset.get("size"):
                return sha
            last = f"{size} bytes received, {asset.get('size')} expected"
        if attempt < ATTEMPTS:
            sleep(RETRY_SLEEP_S * attempt)
    raise Failure("infra", f"download of {asset['name']}: {last} (after {ATTEMPTS} attempts)")


def fetch(api, tag: str, leg: str, source: str, out: Path, sleep=None) -> dict:
    """Fetch the leg's installer into `out`; the manifest says how it went."""
    sleep = sleep or time.sleep
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": SCHEMA,
        "leg": leg,
        "tag": tag,
        "source": source,
        "release": None,
        "asset": None,
        "error": None,
    }
    dest = None
    try:
        name = asset_name(leg, tag)
        dest = out / name
        try:
            release = _retried(lambda: api.find(tag), "the release listing", sleep)
        except LookupError as exc:
            raise Failure(
                "defect",
                f"no single release for {tag} ({exc}); a draft is listed only to a token"
                " that may write the repository's contents",
            ) from exc
        manifest["release"] = {
            "id": release.get("id"),
            "draft": release.get("draft"),
            "html_url": release.get("html_url"),
        }
        if (source == "draft") != (release.get("draft") is True):
            kind = "a draft" if release.get("draft") is True else "published"
            raise Failure("defect", f"the release {tag} is {kind}; this run reads a {source} one")
        assets = [a for a in release.get("assets") or [] if a.get("name") == name]
        if len(assets) != 1:
            names = sorted(a.get("name", "?") for a in release.get("assets") or [])
            raise Failure(
                "defect",
                f"the release {tag} has no {name} (its build leg did not publish it);"
                f" its assets: {', '.join(names) or 'none'}",
                absent=not assets,
            )
        (asset,) = assets
        digest = asset.get("digest")
        sha = _download(api, asset, dest, sleep)
        if digest:
            algorithm, _, expected = str(digest).partition(":")
            if algorithm != "sha256" or sha != expected:
                raise Failure("defect", f"{name}: sha256 {sha} is unlike its digest {digest}")
        else:
            print(f"::warning title=Frozen backend::{name}: the API gives no digest; size checked")
        manifest["asset"] = {
            "name": name,
            "size": asset.get("size"),
            "sha256": sha,
            "api_digest": digest,
        }
    except Failure as exc:
        manifest["error"] = {"class": exc.cls, "detail": exc.detail, "absent": exc.absent}
        if dest is not None and dest.exists():
            dest.unlink()
    except ValueError as exc:  # a tag that is not a release tag
        manifest["error"] = {"class": "defect", "detail": str(exc)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def cmd_fetch(args) -> int:
    manifest = fetch(_api(args.repo), args.tag, args.leg, args.source, Path(args.out))
    error = manifest["error"]
    if error is None:
        asset = manifest["asset"]
        print(f"{args.leg}: {asset['name']} ({asset['size']} bytes, sha256 {asset['sha256']})")
        return DONE
    title = "Frozen backend (infra)" if error["class"] == "infra" else "Frozen backend"
    print(f"::error title={title}::{args.leg}: {error['detail']}")
    return INFRA if error["class"] == "infra" else DEFECT


# --------------------------------------------------------------- extract


def _run(argv: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(
        argv, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    )
    if result.returncode != 0:
        tail = (result.stderr or "").strip().splitlines()[-5:]
        raise Failure("defect", f"{Path(argv[0]).name} exited {result.returncode}: {tail}")


def _seven_zip() -> str:
    found = shutil.which("7z") or shutil.which("7z.exe")
    if found:
        return found
    default = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "7-Zip" / "7z.exe"
    if default.is_file():
        return str(default)
    raise Failure("defect", "7-Zip (7z) is not on this runner")


def _unpack(kind: str, installer: Path, out: Path) -> Path:
    """Unpack the installer into `out`; returns the folder BACKEND_IN is under."""
    if kind == "appimage":
        installer.chmod(installer.stat().st_mode | 0o111)
        _run([str(installer.resolve()), "--appimage-extract"], cwd=out)
        return out
    if kind == "nsis":
        seven = _seven_zip()
        outer = out / "installer"
        _run([seven, "x", "-y", f"-o{outer}", str(installer)])
        if (outer / BACKEND_IN["nsis"]).is_file():
            return outer
        archives = sorted(outer.rglob("app-*.7z"))
        if len(archives) != 1:
            raise Failure(
                "defect",
                f"{installer.name}: {len(archives)} application archives (app-*.7z), not one",
            )
        app = out / "app"
        _run([seven, "x", "-y", f"-o{app}", str(archives[0])])
        return app
    _run(["ditto", "-x", "-k", str(installer), str(out)])
    return out


def _read_manifest(folder: Path) -> dict:
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Failure("defect", f"no readable manifest in {folder}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise Failure("defect", f"{folder}/manifest.json is not a manifest (schema {SCHEMA})")
    return manifest


def extract(asset_dir: Path, leg: str, tag: str, out: Path) -> dict:
    """The installer of `asset_dir`, verified and unpacked into `out`:
    {"backend": <path>, "llama_server": <path> | None}."""
    manifest = _read_manifest(Path(asset_dir))
    error = manifest.get("error")
    if error:
        cls = error.get("class") if error.get("class") in ("infra", "defect") else "defect"
        raise Failure(
            cls, f"the fetch failed: {error.get('detail')}", absent=error.get("absent") is True
        )
    name = asset_name(leg, tag)
    if manifest.get("leg") != leg or manifest.get("tag") != tag:
        raise Failure(
            "defect",
            f"the installer fetched is {manifest.get('leg')}'s of {manifest.get('tag')},"
            f" not {leg}'s of {tag}",
        )
    asset = manifest.get("asset") or {}
    installer = Path(asset_dir) / name
    if asset.get("name") != name or not installer.is_file():
        raise Failure("defect", f"{name} is not in {asset_dir}")
    if installer.stat().st_size != asset.get("size") or _sha256(installer) != asset.get("sha256"):
        raise Failure("defect", f"{name} changed since it was fetched (size or sha256)")
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    kind = ASSETS[leg][1]
    root = _unpack(kind, installer, out)
    backend = root / BACKEND_IN[kind]
    if not backend.is_file():
        raise Failure("defect", f"{name} holds no {BACKEND_IN[kind]}")
    if os.name != "nt" and kind != "nsis" and not os.access(backend, os.X_OK):
        raise Failure("defect", f"{backend} is not executable")
    server = None
    if kind != "mac-zip":
        servers = sorted(
            p
            for p in backend.parent.rglob("llama-server*")
            if p.name in ("llama-server", "llama-server.exe")
            and p.parent.as_posix().endswith("artifacts/llama-cpp/cpu/bin")
        )
        if len(servers) != 1:
            raise Failure(
                "defect",
                f"{name}: {len(servers)} CPU llama-server under artifacts/llama-cpp/cpu/bin, not one",
            )
        server = servers[0]
    return {
        "backend": backend,
        "llama_server": server,
        "asset": name,
        "sha256": asset.get("sha256"),
    }


def binding(leg: str, tag: str, found: dict, run_id: str, run_attempt: int) -> dict:
    """What a leg's status judged: the release's tag, the installer and its
    sha256, the run and its attempt (`release_quality.py` checks it)."""
    return {
        "schema": SCHEMA,
        "leg": leg,
        "tag": tag,
        "asset": found["asset"],
        "sha256": found["sha256"],
        "run_id": str(run_id),
        "run_attempt": int(run_attempt),
    }


def cmd_extract(args) -> int:
    before = "success"
    not_run = ""
    code = DONE
    try:
        found = extract(Path(args.asset_dir), args.leg, args.tag, Path(args.out))
    except Failure as exc:
        code = INFRA if exc.cls == "infra" else DEFECT
        before = "failure" if exc.cls == "infra" else "success"
        not_run = NOT_RUN if exc.absent else ""
        title = "Frozen backend (infra)" if exc.cls == "infra" else "Frozen backend"
        print(f"::error title={title}::{args.leg}: {exc.detail}")
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as fh:
                fh.write(f"Frozen backend of {args.leg}: {exc.cls}: {exc.detail}\n\n")
    except ValueError as exc:
        print(f"::error title=Frozen backend::{exc}")
        code = DEFECT
    else:
        lines = [f"N1_BACKEND_EXE={found['backend'].resolve().as_posix()}"]
        if found["llama_server"] is not None:
            lines.append(f"ERUDI_QUALITY_LLAMA_SERVER={found['llama_server'].resolve().as_posix()}")
        print("\n".join(lines))
        if args.github_env:
            with open(args.github_env, "a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
        if args.binding:
            record = binding(args.leg, args.tag, found, args.run_id, args.run_attempt)
            Path(args.binding).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as fh:
            fh.write(f"before_session={before}\n")
            if not_run:
                fh.write(f"not_run={not_run}\n")
    return code


# ------------------------------------------------------------------ main


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fetch_draft_backend.py")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch_ = commands.add_parser("fetch", help="a leg's installer from a release")
    fetch_.add_argument("--repo", required=True)
    fetch_.add_argument("--tag", required=True)
    fetch_.add_argument("--leg", required=True, choices=sorted(ASSETS))
    fetch_.add_argument("--source", required=True, choices=SOURCES)
    fetch_.add_argument("--out", required=True)
    fetch_.set_defaults(handler=cmd_fetch)

    extract_ = commands.add_parser("extract", help="the frozen backend out of the installer")
    extract_.add_argument("--leg", required=True, choices=sorted(ASSETS))
    extract_.add_argument("--tag", required=True)
    extract_.add_argument("--asset-dir", required=True)
    extract_.add_argument("--out", required=True)
    extract_.add_argument("--github-env")
    extract_.add_argument("--github-output")
    extract_.add_argument("--binding", help="where to write what the leg's status judges")
    extract_.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", ""))
    extract_.add_argument(
        "--run-attempt", type=int, default=int(os.environ.get("GITHUB_RUN_ATTEMPT") or 1)
    )
    extract_.set_defaults(handler=cmd_extract)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:  # argparse's usage error
        return USAGE if exc.code else DONE
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
