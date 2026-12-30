"""The published model catalog: packed, put on the GitHub release `catalog`, read back.

    python scripts/ci/catalog_release.py ready --event <event> --output <file>
    python scripts/ci/catalog_release.py pack --built <dir> --out <dir>
    python scripts/ci/catalog_release.py publish --repo <owner/name> --run-id <id> \\
        --packed <dir> --signature <base64> [--summary <file>]

`.github/workflows/catalog-publish.yml` runs them in this order, with the signature between
the last two (docs/dev/catalog-publication.md). `ready` tells the workflow whether a key is
committed at all: without one, the weekly run ends there, green, and a dispatch fails. The key is never here: `pack` writes the exact bytes to
sign, `publish` gets the signature and checks it with the public keys of
`backend/src/core/catalog_trust.py`, whose verifier is the app's.

**The assets.** Every publication adds two that never change, `catalog-<sequence>.json.gz`
(the payload) and `catalog-<sequence>.manifest` (its signed manifest), then replaces
`catalog-manifest.signed`, the copy of the latest signed manifest that the app reads. GitHub
has no way to replace an asset: the new copy waits under another name (`NEXT_NAME`), the old
one is deleted and the new one renamed. A reader that comes between the two calls finds no
manifest and keeps its catalog. The release's manifests keep the last `KEEP` publications, so a reader
holding the previous one still finds its payload.

**The sequence** is the time the older of the two formats was built at, which each build leg
writes (`built_at_<format>`), and `publish` refuses one that is not above every sequence on the
release. So it grows without a counter to keep, and a replayed job cannot publish old content
as new: publishing again what a run built carries the sequence it had, and a run where one leg
alone is built again keeps the other's. Running a whole run again is different: it builds
now, with the code and the accepted regressions of then. So `publish` refuses a run created
more than `MAX_RUN_AGE_S` ago, which GitHub keeps through its re-runs.

**An interrupted publication** is finished by running the job again. An asset is read back
after its upload; one that does not hold the bytes sent is deleted, so the release never keeps
a manifest a later run could not read. One already there with the right bytes is kept, and
`catalog-manifest.signed` is written last.

The standard library and `cryptography` (through the verifier).
"""

from __future__ import annotations

import argparse
import base64
import binascii
import dataclasses
import gzip
import hashlib
import http.client
import importlib.util
import json
import re
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from src.core import catalog_trust as trust  # noqa: E402  (needs backend/ on the path)

TAG = "catalog"
MANIFEST_ASSET = re.compile(r"catalog-(\d+)\.manifest")
PAYLOAD_ASSET = re.compile(r"catalog-(\d+)\.json\.gz")
NEXT_NAME = "catalog-manifest.next"
KEEP = 3
MAX_RUN_AGE_S = 24 * 3600
# A build from the future would refuse every later one.
MAX_CLOCK_SKEW_S = 600
ATTEMPTS = 4
RETRY_WAIT_S = 5.0
SITE_URL = "https://github.com"
SETUP = "docs/dev/catalog-publication.md, 'Setting it up'"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release_api = _load("release_api")


class Refused(Exception):
    """Nothing is published, or read. The message says why."""


# ---------------------------------------------------------------- ready


def ready(event: str) -> bool:
    """Whether a public key is committed. Without one, nothing can be trusted, so nothing is
    built: the weekly run says so and ends well, a dispatch is told why it cannot publish."""
    if trust.CATALOG_PUBLIC_KEYS:
        return True
    why = (
        "no public key is committed in backend/src/core/catalog_trust.py: no catalog can be "
        f"verified, so none is published ({SETUP})"
    )
    if event != "schedule":
        raise Refused(why)
    print(f"::notice title=Catalog not published::{why}")
    return False


# ---------------------------------------------------------------- pack


def pack(built: Path, out: Path) -> trust.Manifest:
    """Write `catalog-<sequence>.json.gz`, `manifest.json` and `to-sign` into `out`."""
    formats, times = {}, []
    for name in trust.FORMATS:
        formats[name] = json.loads(
            (built / f"catalog_snapshot_{name}.json").read_text(encoding="utf-8")
        )
        times.append(int((built / f"built_at_{name}").read_text(encoding="ascii")))
    sequence = min(times)
    content = json.dumps({"formats": formats}, ensure_ascii=False, separators=(",", ":"))
    payload = gzip.compress(content.encode("utf-8"), mtime=0)
    manifest = trust.Manifest(
        schema=trust.CATALOG_SCHEMA,
        sequence=sequence,
        generated_at=trust.generated_at(sequence),
        min_app_schema=trust.CATALOG_SCHEMA,
        payload=trust.payload_name(sequence),
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
    )
    # What no reader would accept is not worth a signature.
    trust.open_payload(manifest, payload)
    raw = json.dumps(dataclasses.asdict(manifest), indent=1).encode("ascii") + b"\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / manifest.payload).write_bytes(payload)
    (out / "manifest.json").write_bytes(raw)
    (out / "to-sign").write_bytes(trust.CONTEXT + raw)
    return manifest


# ---------------------------------------------------------------- the release


def catalog_release(api) -> dict:
    """The release `catalog`, checked: published, a prerelease, never the latest one.

    The app's updater reads `releases/latest`: with the catalog there, every update check of
    every installed app would fail."""
    try:
        release = api.find(TAG)
    except LookupError as exc:
        raise Refused(f"{exc}: the maintainer creates it once ({SETUP})") from exc
    if release.get("draft") is not False:
        raise Refused(f"the release {TAG} is a draft: nobody can read it")
    if release.get("prerelease") is not True:
        raise Refused(f"the release {TAG} is not marked as a prerelease ({SETUP})")
    latest = api.latest()
    if latest is not None and latest.get("tag_name") == TAG:
        raise Refused(f"the release {TAG} is the repository's latest one: the app would update")
    return release


def _assets(release: dict) -> dict[str, dict]:
    return {asset["name"]: asset for asset in release.get("assets") or []}


def _whole(release: dict) -> dict[str, dict]:
    """The assets a reader can get: one whose upload was cut stays in another state."""
    return {n: a for n, a in _assets(release).items() if a.get("state") == "uploaded"}


def _download(api, asset: dict, cap: int) -> bytes:
    if not 0 < int(asset.get("size") or 0) <= cap:
        raise Refused(f"{asset['name']} is {asset.get('size')} bytes, not 1 to {cap}")
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / "asset"
        api.download_asset(asset["id"], dest)
        return dest.read_bytes()


def published(api, release: dict, minimum_sequence: int = 0) -> tuple[trust.Manifest, dict] | None:
    """The latest published catalog, verified: its manifest and its formats' rows. None when
    the release holds no manifest at all: nothing was ever published.

    A publication cut between the deletion of `catalog-manifest.signed` and its upload left
    the numbered manifests: the highest is read. A manifest that does not verify raises: it is
    never taken for an absent one, which would turn the ranking guard's reference off."""
    assets = _whole(release)
    name = trust.MANIFEST_NAME
    if name not in assets:
        numbered = [int(m.group(1)) for m in map(MANIFEST_ASSET.fullmatch, assets) if m]
        if not numbered:
            return None
        name = f"catalog-{max(numbered)}.manifest"
    manifest = trust.open_manifest(
        _download(api, assets[name], trust.MAX_MANIFEST_BYTES), minimum_sequence
    )
    if manifest.payload not in assets:
        raise Refused(f"{name} names {manifest.payload}, which the release does not hold")
    payload = _download(api, assets[manifest.payload], trust.MAX_PAYLOAD_BYTES)
    return manifest, trust.open_payload(manifest, payload)


# ---------------------------------------------------------------- publish


def _retry(what: str, step: Callable[[], bool], wait: Callable[[float], None]) -> None:
    """Run `step` until it finds its work done (True), a few times. A step reads the release
    first, so one GitHub did although it answered an error is not done twice."""
    failure = None
    for attempt in range(1, ATTEMPTS + 2):
        try:
            if step():
                return
        except release_api.ApiError as exc:
            # 422 is a name still taken, by an asset GitHub has not finished dropping.
            if attempt > ATTEMPTS or not (exc.infra or exc.status == 422):
                raise
            failure = exc
            print(f"{what}: {exc.detail}; trying again", file=sys.stderr)
            wait(RETRY_WAIT_S * attempt)
    if failure is not None:
        raise failure
    raise Refused(f"{what} does not read back from the release as it was sent")


def _put(api, release_id: int, name: str, data: bytes, wait: Callable[[float], None]) -> None:
    """Leave the asset `name` with exactly `data` on the release, read back from it. What is
    there with other bytes, a cut upload included, is deleted, and never left behind."""
    uploads = 0

    def step() -> bool:
        nonlocal uploads
        release = api.release(release_id)
        asset = _assets(release).get(name)
        if asset is not None:
            if (
                asset.get("state") == "uploaded"
                and asset.get("size") == len(data)
                and _download(api, asset, len(data)) == data
            ):
                return True
            api.delete_asset(asset["id"])
        if uploads < ATTEMPTS:
            uploads += 1
            api.upload_asset(release, name, data, "application/octet-stream")
        return False

    _retry(name, step, wait)


def _point(api, release_id: int, signed: bytes, wait: Callable[[float], None]) -> None:
    """Make `signed` the manifest the apps read."""
    name = trust.MANIFEST_NAME

    def current() -> bool:
        asset = _whole(api.release(release_id)).get(name)
        return (
            asset is not None
            and asset.get("size") == len(signed)
            and _download(api, asset, len(signed)) == signed
        )

    def swap() -> bool:
        if current():
            return True
        assets = _assets(api.release(release_id))
        if name in assets:
            api.delete_asset(assets[name]["id"])
        api.rename_asset(assets[NEXT_NAME]["id"], name)
        return False

    if not current():
        _put(api, release_id, NEXT_NAME, signed, wait)
        _retry(name, swap, wait)


def _fetch_public(url: str, cap: int) -> bytes:
    """A file as an installed app gets it: no token, the public address."""
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read(cap + 1)


def _check_public(
    repo: str, site_url: str, signed: bytes, wait: Callable[[float], None]
) -> trust.Manifest:
    base = f"{site_url}/{repo}/releases/download/{TAG}"
    problem = ""
    for attempt in range(1, ATTEMPTS + 3):
        try:
            served = _fetch_public(f"{base}/{trust.MANIFEST_NAME}", trust.MAX_MANIFEST_BYTES)
            if served == signed:
                manifest = trust.open_manifest(served)
                payload = _fetch_public(f"{base}/{manifest.payload}", trust.MAX_PAYLOAD_BYTES)
                trust.open_payload(manifest, payload)
                return manifest
            problem = "an earlier manifest is still served"
        except (OSError, http.client.HTTPException, trust.CatalogRefused) as exc:
            # No answer, or a transfer cut short.
            problem = str(exc)
        wait(RETRY_WAIT_S * attempt)
    raise Refused(f"{base}/{trust.MANIFEST_NAME} does not serve the new catalog: {problem}")


def _prune(api, release_id: int) -> None:
    """Keep the last `KEEP` publications, the payload of a cut one included in the rest."""
    assets = _assets(api.release(release_id))
    numbered = {
        name: int(m.group(1))
        for name in assets
        if (m := MANIFEST_ASSET.fullmatch(name) or PAYLOAD_ASSET.fullmatch(name))
    }
    complete = {int(m.group(1)) for m in map(MANIFEST_ASSET.fullmatch, assets) if m}
    kept = sorted(complete, reverse=True)[:KEEP]
    for name, sequence in sorted(numbered.items()):
        if sequence not in kept:
            api.delete_asset(assets[name]["id"])
            print(f"pruned {name}")


def _check_run_age(api, run_id: int, now: float) -> None:
    created = datetime.fromisoformat(api.run(run_id)["created_at"]).timestamp()
    if now - created > MAX_RUN_AGE_S:
        raise Refused(
            "this run was first started more than a day ago: run again, it would publish with "
            "the code and the accepted regressions of then; dispatch a new run"
        )


def publish(
    api,
    packed: Path,
    signature: bytes,
    run_id: int,
    *,
    site_url: str = SITE_URL,
    now: Callable[[], float] = time.time,
    wait: Callable[[float], None] = time.sleep,
) -> tuple[trust.Manifest, dict]:
    """Publish what `pack` wrote, signed. Everything is verified before the first write, and
    the release holds those very bytes before `catalog-manifest.signed` names them."""
    _check_run_age(api, run_id, now())
    signed = trust.signed_manifest((packed / "manifest.json").read_bytes(), signature)
    try:
        manifest = trust.open_manifest(signed, now=now)
    except trust.CatalogRefused as exc:
        raise Refused(
            f"{exc}. When it is the signature, the secret CATALOG_SIGNING_KEY and the committed "
            "public keys (backend/src/core/catalog_trust.py) do not go together"
        ) from exc
    payload = (packed / manifest.payload).read_bytes()
    formats = trust.open_payload(manifest, payload)
    if manifest.sequence > now() + MAX_CLOCK_SKEW_S:
        raise Refused(f"the catalog was built in the future ({manifest.generated_at})")

    release = catalog_release(api)
    number = f"catalog-{manifest.sequence}.manifest"
    assets = _whole(release)
    current = published(api, release)
    known = {int(m.group(1)) for m in map(MANIFEST_ASSET.fullmatch, assets) if m}
    if current is not None:
        known.add(current[0].sequence)
    highest = max(known, default=0)
    if manifest.sequence < highest:
        raise Refused(
            f"a newer catalog is published ({highest}) than this one ({manifest.sequence}): "
            "dispatch a new run instead of running this one again"
        )
    if manifest.sequence == highest:
        there = current[0]
        if number in assets:
            there = trust.open_manifest(_download(api, assets[number], trust.MAX_MANIFEST_BYTES))
        if there != manifest:
            raise Refused(
                f"another catalog is published with the sequence {highest}: one format alone "
                "was built again; dispatch a new run"
            )

    release_id = release["id"]
    _put(api, release_id, manifest.payload, payload, wait)
    _put(api, release_id, number, signed, wait)
    # The release may have been edited since the first check.
    catalog_release(api)
    _point(api, release_id, signed, wait)
    _check_public(api.repo, site_url, signed, wait)
    _prune(api, release_id)
    return manifest, formats


# ---------------------------------------------------------------- command line


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pack and publish the model catalog.")
    commands = parser.add_subparsers(dest="command", required=True)
    asking = commands.add_parser("ready", help="whether a public key is committed")
    asking.add_argument("--event", required=True, help="what started the workflow")
    asking.add_argument("--output", type=Path, required=True, metavar="FILE")
    packing = commands.add_parser("pack", help="the payload and the manifest to sign")
    packing.add_argument("--built", type=Path, required=True, metavar="DIR")
    packing.add_argument("--out", type=Path, required=True, metavar="DIR")
    publishing = commands.add_parser("publish", help="put a signed catalog on the release")
    publishing.add_argument("--repo", required=True, metavar="OWNER/NAME")
    publishing.add_argument("--packed", type=Path, required=True, metavar="DIR")
    publishing.add_argument("--signature", required=True, metavar="BASE64")
    publishing.add_argument("--run-id", type=int, required=True, metavar="ID")
    publishing.add_argument("--summary", type=Path, metavar="FILE")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "ready":
            with open(args.output, "a", encoding="utf-8") as f:
                f.write(f"ready={'true' if ready(args.event) else 'false'}\n")
            return 0
        if args.command == "pack":
            manifest = pack(args.built, args.out)
            print(f"packed {manifest.payload}: {manifest.size} bytes, {manifest.generated_at}")
            return 0
        manifest, formats = publish(
            release_api.from_environment(args.repo),
            args.packed,
            base64.b64decode(args.signature, validate=True),
            args.run_id,
        )
    except binascii.Error:
        print("::error title=Catalog not published::the signature is not base64")
        return 1
    except (Refused, trust.CatalogRefused, release_api.ApiError) as exc:
        print(f"::error title=Catalog not published::{exc}")
        if getattr(args, "summary", None):
            with open(args.summary, "a", encoding="utf-8") as f:
                f.write(f"### Catalog not published\n\n{exc}\n")
        return 1
    rows = ", ".join(f"{len(entries)} {name} rows" for name, entries in formats.items())
    line = f"catalog {manifest.sequence} ({manifest.generated_at}): {rows}, {manifest.size} bytes"
    print(f"published {line}")
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(f"### Published\n\n{line}, sha256 `{manifest.sha256}`\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
