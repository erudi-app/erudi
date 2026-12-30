#!/usr/bin/env python3
"""Refresh the bundled catalog snapshots from the published catalog.

    backend/venv/bin/python scripts/dev/pull_catalog.py

Reads the GitHub release `catalog`, verifies it with the committed public keys
(`backend/src/core/catalog_trust.py`) and writes `catalog_snapshot_mlx.json`,
`catalog_snapshot_gguf.json` and `catalog_snapshot_version.json` (the sequence and the date
they are at) into `backend/src/database/`. Nothing is written unless everything verifies, and
a catalog older than the bundled one is refused. The maintainer runs it when preparing a
release and commits the three files (docs/dev/release-qa-checklist.md).

`--if-published` is the weekly workflow's: before the first publication it leaves the
bundled snapshots as they are, which are then what the ranking guard compares with, and
succeeds. Anything else that fails still fails.

The release is public: `GH_TOKEN` is optional, and only raises GitHub's rate limit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))

import catalog_release  # noqa: E402  (needs scripts/ci on the path)
from catalog_release import release_api, trust  # noqa: E402

SNAPSHOTS = REPO_ROOT / "backend" / "src" / "database"
VERSION = "catalog_snapshot_version.json"


def pull(api, folder: Path) -> trust.Manifest | None:
    """Write the published catalog into `folder`; None, and nothing written, when nothing
    was ever published."""
    catalog_release.ready("pull")
    version = folder / VERSION
    bundled = json.loads(version.read_text(encoding="utf-8"))["sequence"] if version.exists() else 0
    found = catalog_release.published(api, catalog_release.catalog_release(api), bundled)
    if found is None:
        return None
    manifest, formats = found
    at = {"sequence": manifest.sequence, "generated_at": manifest.generated_at}
    # The bytes src/database/catalog_snapshot.py writes, so a diff shows the rows moved.
    files = {
        f"catalog_snapshot_{name}.json": json.dumps(rows, ensure_ascii=False, indent=1)
        for name, rows in formats.items()
    }
    files[VERSION] = json.dumps(at, indent=1) + "\n"
    # Everything is encoded, then everything is on the disk, then the files take their names:
    # what fails leaves the three files as they were.
    encoded = {name: text.encode("utf-8") for name, text in files.items()}
    with tempfile.TemporaryDirectory(dir=folder, prefix=".pull-") as waiting:
        for name, data in encoded.items():
            (Path(waiting) / name).write_bytes(data)
        for name in encoded:
            os.replace(Path(waiting) / name, folder / name)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh the bundled catalog snapshots.")
    parser.add_argument("--repo", default="erudi-app/erudi", metavar="OWNER/NAME")
    parser.add_argument(
        "--if-published",
        action="store_true",
        help="keep the bundled snapshots and succeed when nothing was ever published",
    )
    args = parser.parse_args(argv)
    try:
        manifest = pull(release_api.from_environment(args.repo), SNAPSHOTS)
    except (
        catalog_release.Refused,
        trust.CatalogRefused,
        release_api.ApiError,
        UnicodeError,
    ) as exc:
        print(f"::error title=Published catalog::{exc}")
        return 1
    if manifest is None:
        print("Nothing is published yet: the bundled snapshots are left as they are.")
        return 0 if args.if_published else 1
    print(f"Bundled snapshots at catalog {manifest.sequence}, built {manifest.generated_at}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
