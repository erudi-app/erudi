"""Pinned provisioning: the gate's weights, exactly the bytes calibrated.

Each file is downloaded from `<hub>/<repo>/resolve/<revision>/<name>` at a
pinned commit and checked against its sha256 before it is kept, into
`<root>/pinned/<key>/`: OUTSIDE the backend's models folder
(`<root>/data/models`), which the backend empties at each start of every
folder that is not the id of a ready row (`_cleanup_orphaned_models`). A
catalog row is then switched to ready on that folder (`PUT /erudi/llms/<id>`
`{name, local: 1, link}`; the row must exist, the PUT never creates one), so
the backend loads the pinned file as it loads any downloaded model.

Failures are classified by the code, for the leg's status:
- `InfraError`: the network, or the hub answering 429 or 5xx, or a transfer
  cut short, after the retries;
- `PinnedWeightsInvalid`: a sha256 or a size that does not match, or a file
  the hub does not have at that revision (a wrong pin is a defect);
- `CatalogRowMissing`: no catalog row to switch.

Never with a token: the gate's models are public, and the run is anonymous.
"""

from __future__ import annotations

import hashlib
import http.client
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..engine.scenario import MODEL_CAPABILITIES
from .api import BackendApi

HUB_URL = "https://huggingface.co"
CHUNK = 1 << 20
_KEY = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVISION = re.compile(r"^[0-9a-f]{7,40}$")
_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_ENTRY_KEYS = {"key", "repo", "revision", "files", "params_b", "capabilities", "catalog_link"}
_FILE_KEYS = {"name", "sha256", "size"}


class ProvisionError(Exception):
    pass


class InfraError(ProvisionError):
    """The network or the hub failed: not the code's fault (INFRA)."""


class PinnedWeightsInvalid(ProvisionError):
    """The pinned bytes are not what the pin says (a defect)."""


class CatalogRowMissing(ProvisionError):
    """No catalog row to switch to ready (a defect)."""


class ModelSpecError(ValueError):
    """A model entry that does not follow the schema."""


@dataclass(frozen=True)
class FileSpec:
    name: str
    sha256: str
    size: int | None = None


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    revision: str
    files: tuple[FileSpec, ...]
    params_b: float
    capabilities: frozenset[str]
    catalog_link: str | None = None


def _file_spec(raw: Any, key: str) -> FileSpec:
    if not isinstance(raw, dict) or set(raw) - _FILE_KEYS:
        raise ModelSpecError(f"{key}: a file is an object with {sorted(_FILE_KEYS)}: unknown keys")
    name = raw.get("name")
    parts = PurePosixPath(name).parts if isinstance(name, str) else ()
    if not parts or name.startswith("/") or "\\" in name or any(p in ("..", ".") for p in parts):
        raise ModelSpecError(f"{key}: file name {name!r} must be a relative path inside the repo")
    sha = raw.get("sha256")
    if not isinstance(sha, str) or not _SHA256.match(sha):
        raise ModelSpecError(f"{key}: {name}: sha256 must be 64 lowercase hex digits")
    size = raw.get("size")
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 0):
        raise ModelSpecError(f"{key}: {name}: size must be a number of bytes")
    return FileSpec(name, sha, size)


def _model_spec(raw: Any) -> ModelSpec:
    if not isinstance(raw, dict):
        raise ModelSpecError("a model entry is an object")
    key = raw.get("key")
    if not isinstance(key, str) or not _KEY.match(key):
        raise ModelSpecError(f"key {key!r} must be a lowercase name")
    unknown = set(raw) - _ENTRY_KEYS
    if unknown:
        raise ModelSpecError(f"{key}: unknown keys {sorted(unknown)}")
    repo = raw.get("repo")
    if not isinstance(repo, str) or not _REPO.match(repo):
        raise ModelSpecError(f"{key}: repo {repo!r} must be <owner>/<name>")
    revision = raw.get("revision")
    if not isinstance(revision, str) or not _REVISION.match(revision):
        raise ModelSpecError(f"{key}: revision {revision!r} must be a commit hash, never a branch")
    files = raw.get("files")
    if not isinstance(files, list) or not files:
        raise ModelSpecError(f"{key}: files must be a non-empty list")
    specs = tuple(_file_spec(entry, key) for entry in files)
    if len({spec.name for spec in specs}) != len(specs):
        raise ModelSpecError(f"{key}: a file name is listed twice")
    params = raw.get("params_b")
    if isinstance(params, bool) or not isinstance(params, (int, float)) or params <= 0:
        raise ModelSpecError(f"{key}: params_b must be a positive number of billions")
    capabilities = raw.get("capabilities", [])
    if not isinstance(capabilities, list) or set(capabilities) - MODEL_CAPABILITIES:
        raise ModelSpecError(
            f"{key}: capabilities must be a list among {sorted(MODEL_CAPABILITIES)}"
        )
    link = raw.get("catalog_link")
    if link is not None and not isinstance(link, str):
        raise ModelSpecError(f"{key}: catalog_link must be a repository id")
    return ModelSpec(key, repo, revision, specs, float(params), frozenset(capabilities), link)


def load_model_specs(data: Any) -> dict[str, ModelSpec]:
    """`{"schema": 1, "models": [<entry>, ...]}` -> the entries by key."""
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise ModelSpecError('a models file is {"schema": 1, "models": [...]}')
    entries = data.get("models")
    if not isinstance(entries, list):
        raise ModelSpecError("models must be a list")
    specs: dict[str, ModelSpec] = {}
    for entry in entries:
        spec = _model_spec(entry)
        if spec.key in specs:
            raise ModelSpecError(f"{spec.key}: listed twice")
        specs[spec.key] = spec
    return specs


def pinned_dir(root: Path, key: str) -> Path:
    """Where a model's pinned files live: never under `<root>/data/models`."""
    return Path(root) / "pinned" / key


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _Transient(Exception):
    """A failure worth another try."""


def _download_once(url: str, part: Path, timeout: float) -> str:
    """Write the body to `part`; return its sha256."""
    request = urllib.request.Request(url, headers={"User-Agent": "erudi-quality-session"})
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 429 or exc.code >= 500:
            raise _Transient(f"HTTP {exc.code} from {url}") from exc
        raise PinnedWeightsInvalid(f"HTTP {exc.code} from {url}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise _Transient(f"{url}: {exc}") from exc
    digest = hashlib.sha256()
    received = 0
    try:
        expected = response.headers.get("Content-Length")
        with part.open("wb") as handle:
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                received += len(chunk)
    except (http.client.HTTPException, OSError) as exc:
        raise _Transient(f"{url}: transfer cut after {received} bytes: {exc}") from exc
    finally:
        response.close()
    if expected is not None and expected.isdigit() and received != int(expected):
        raise _Transient(f"{url}: {received} of {expected} bytes received")
    return digest.hexdigest()


def _fetch_file(
    spec: ModelSpec,
    file: FileSpec,
    folder: Path,
    hub_url: str,
    retries: int,
    sleep: Callable[[float], None],
    timeout: float,
) -> None:
    target = folder / file.name
    if target.is_file():
        if _sha256_of(target) == file.sha256:
            return  # already the pinned bytes: never downloaded twice
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    quoted = urllib.parse.quote(file.name)
    url = f"{hub_url.rstrip('/')}/{spec.repo}/resolve/{spec.revision}/{quoted}"
    attempt = 0
    try:
        while True:
            try:
                digest = _download_once(url, part, timeout)
                break
            except _Transient as exc:
                if attempt >= retries:
                    raise InfraError(f"{spec.key}: {exc} (after {attempt + 1} tries)") from exc
                attempt += 1
                sleep(5.0 * attempt)
        size = part.stat().st_size
        if file.size is not None and size != file.size:
            raise PinnedWeightsInvalid(
                f"{spec.key}: {file.name}: {size} bytes, the pin says {file.size}"
            )
        if digest != file.sha256:
            raise PinnedWeightsInvalid(
                f"{spec.key}: {file.name}: sha256 {digest}, the pin says {file.sha256}"
            )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def fetch_pinned(
    spec: ModelSpec,
    root: Path,
    hub_url: str = HUB_URL,
    *,
    retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
    timeout: float = 60.0,
) -> Path:
    """Every file of the model, checked, in `pinned_dir(root, key)`; returns it."""
    folder = pinned_dir(root, spec.key)
    models = Path(root) / "data" / "models"
    if models == folder or models in folder.parents:
        raise ProvisionError(f"{folder} is inside the backend's models folder")
    folder.mkdir(parents=True, exist_ok=True)
    for file in spec.files:
        _fetch_file(spec, file, folder, hub_url, retries, sleep, timeout)
    return folder


def flip_catalog_row(api: BackendApi, spec: ModelSpec, folder: Path) -> dict[str, Any]:
    """Switch a catalog row to ready on `folder` and return it.

    The row is the catalog row of `spec.catalog_link` when the entry names
    one (its sampling facts and size are that model's), else the catalog row
    with the lowest id. A row already ready on the folder (a provisioning run
    again) is returned as it is.
    """
    link = str(folder)
    rows = api.get_json("/erudi/llms/")
    for row in rows:
        if row.get("local") == 1 and row.get("link") == link:
            return row
    candidates = [r for r in rows if r.get("local") == 0 and not r.get("is_attached_to_kb")]
    if spec.catalog_link is not None:
        candidates = [r for r in candidates if r.get("link") == spec.catalog_link]
        if not candidates:
            raise CatalogRowMissing(f"{spec.key}: no catalog row links {spec.catalog_link}")
    if not candidates:
        raise CatalogRowMissing(f"{spec.key}: the catalog has no row to switch to ready")
    row = min(candidates, key=lambda r: r["id"])
    return api.put_json(f"/erudi/llms/{row['id']}", {"name": spec.key, "local": 1, "link": link})
