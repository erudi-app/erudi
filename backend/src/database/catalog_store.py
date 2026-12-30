"""Which model catalog the app uses: the one it ships with, or the last one it fetched.

The app ships one snapshot per engine format (``src.database.catalog_snapshot``) and the
sequence they are at (``catalog_snapshot_version.json``, written by
``scripts/dev/pull_catalog.py``; without it, older than any published catalog). The background
refresh (``src.database.catalog_refresh``) saves the last catalog it accepted in
``<data>/catalog/``, as published: the signed manifest and its payload, under their own names.

The newest of the two is the one in use, so an app update that ships a newer catalog wins over
the saved one. A saved one older than the newest ever applied (``StartupVariables``) is refused.
The bundled one has no such floor: an older app installed over a newer one starts on it, being all
it has, and the next check of the refresh brings the published one back. The saved one is verified again each time it is read
(``src.core.catalog_trust``); one that does not verify is deleted, with one WARNING, and the
catalog the app ships with takes its place.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

from src.core import catalog_trust as trust
from src.core import config
from src.core.logging import logger

BUNDLED_VERSION = "catalog_snapshot_version.json"


class Catalog(NamedTuple):
    rows: List[Dict[str, Any]]
    sequence: int


def cache_dir() -> Path:
    return config.DATA_ROOT / "catalog"


def bundled_sequence() -> int:
    """The sequence of the catalog the app ships with, 0 when it names none."""
    path = config.ROOT_DIR / "src" / "database" / BUNDLED_VERSION
    try:
        return int(json.loads(path.read_text(encoding="utf-8"))["sequence"])
    except FileNotFoundError:
        return 0  # snapshots the maintainer never took from a publication
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning(f"The version of the bundled model catalog cannot be read: {e}")
        return 0


def rows_of(formats: Dict[str, List[Dict[str, Any]]], format_tag: str) -> List[Dict[str, Any]]:
    """The rows of one engine format, refused when none is a base model: applied, they would
    empty the Models page."""
    rows = formats[format_tag]
    if not any(row["is_base"] for row in rows):
        raise trust.CatalogRefused(f"the catalog lists no base model for {format_tag}")
    return rows


def _read_saved(format_tag: str, floor: int) -> Optional[Catalog]:
    try:
        signed = (cache_dir() / trust.MANIFEST_NAME).read_bytes()
    except FileNotFoundError:
        return None
    # Its date was checked against the clock when it was accepted: a clock set back since then
    # does not take it away.
    manifest = trust.open_manifest(signed, now=lambda: trust.MAX_SEQUENCE)
    if manifest.sequence <= bundled_sequence():
        return None  # an app update shipped a newer one
    if manifest.sequence < floor:
        raise trust.CatalogRefused(f"it is older ({manifest.sequence}) than the last one ({floor})")
    try:
        payload = (cache_dir() / manifest.payload).read_bytes()
    except FileNotFoundError as e:
        raise trust.CatalogRefused("its payload is missing") from e
    return Catalog(rows_of(trust.open_payload(manifest, payload), format_tag), manifest.sequence)


def cached_catalog(format_tag: str, floor: int = 0) -> Optional[Catalog]:
    """The saved catalog, when it is newer than the one the app ships with. ``floor`` is the
    highest sequence ever applied."""
    if not trust.CATALOG_PUBLIC_KEYS:
        return None
    try:
        return _read_saved(format_tag, floor)
    except trust.CatalogRefused as e:
        logger.warning(f"The saved model catalog is not used and is deleted: {e}")
        discard()
    except OSError as e:
        logger.warning(f"The saved model catalog is not used, it cannot be read: {e}")
    return None


def sequence_in_use(format_tag: str, floor: int = 0) -> int:
    cached = cached_catalog(format_tag, floor)
    return cached.sequence if cached is not None else bundled_sequence()


def _write(name: str, data: bytes) -> None:
    """The file takes its name once its bytes are on the disk; a full disk gets them back."""
    part = cache_dir() / f".{name}.part"
    try:
        with open(part, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, cache_dir() / name)
    except OSError:
        part.unlink(missing_ok=True)
        raise


def save(signed: bytes, payload_name: str, payload: bytes) -> None:
    """Make a verified publication the saved catalog. The payload's name is new and the manifest
    that names it is written last, so a write cut anywhere leaves the previous catalog whole."""
    cache_dir().mkdir(parents=True, exist_ok=True)
    _write(payload_name, payload)
    _write(trust.MANIFEST_NAME, signed)
    _remove_others({payload_name, trust.MANIFEST_NAME})


def discard() -> None:
    _remove_others(set())


def _remove_others(kept: set) -> None:
    try:
        for path in cache_dir().iterdir():
            if path.name not in kept:
                path.unlink()
    except FileNotFoundError:
        pass  # there is no saved catalog
    except OSError as e:
        logger.warning(f"An old file of the saved model catalog was left in place: {e}")
