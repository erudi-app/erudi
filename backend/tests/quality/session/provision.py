"""Provisioning: the gate's weights, exactly the bytes calibrated, on a row in
a real user's state.

Two modes, `--mode download` (the default) and `--mode pin`:

- download: the app downloads the model the way a user does, as the entry
  says (`via`): its catalog row (`POST /erudi/llms/<id>/download`) or a
  search hit by its repository (`POST /erudi/llms/download/huggingface`).
  The app creates the row, finalizes it and computes its capabilities
  (`supports_tools`, `supports_tools_wire`, `supports_vision`): a user's
  state. The downloaded files are then held to the pins. A file unlike the
  pin is compared with what the Hub serves now: unlike it too, the app's
  download is wrong (D1, a defect); like it, the repository moved on since the
  pin (D1b, an upstream drift, the pinned file also counting as drifted when
  the Hub no longer serves it, serves it from the other store, or the listing
  changed): the model is not played, since its row was finalized on bytes the
  gate never calibrated. A network failure the app reports is asked again,
  twice; then the session probes the Hub the app uses (huggingface.co): a
  Hub that answers makes it a defect, otherwise it is INFRA. The app under
  test never decides INFRA by itself;
- pin: the files are fetched as below and a catalog row is switched to ready
  on them by a PUT. The PUT computes no capability: `supports_tools` stays
  NULL (only a download's finalization computes it) and `supports_tools_wire`
  too until a later start's backfill, so the row routes every knowledge-base
  turn systematic and gets no web search. The session then counts the model
  without `tools` (`SessionState.model_info`). It is the local way, on weights
  already on the disk, never a gate's.

The pinned fetch: each file is downloaded from
`<hub>/<repo>/resolve/<revision>/<name>` at a pinned commit and checked against
its pin (sha256, or git blob id for a small file kept in git) before it is
kept, into
`<root>/pinned/<key>/`: OUTSIDE the backend's models folder
(`<root>/data/models`), which the backend empties at each start of every
folder that is not the id of a ready row (`_cleanup_orphaned_models`). A
catalog row is then switched to ready on that folder (`PUT /erudi/llms/<id>`
`{name, local: 1, link}`; the row of the entry's `catalog_link`, which must
exist: the PUT never creates one), so
the backend loads the pinned file as it loads any downloaded model.

Failures are classified by the code, for the leg's status:
- `InfraError`: the network, or the hub answering 429 or 5xx, or a transfer
  cut short, after the retries;
- `PinnedWeightsInvalid`: a sha256 or a size that does not match, or a file
  the hub does not have at that revision (a wrong pin is a defect);
- `CatalogRowMissing`: no catalog row to switch;
- `AppDownloadFailed`: the app's download failed for another cause than the
  network, reported a network failure the Hub contradicts, never ended, or
  brought bytes unlike what the Hub serves (a defect).

Never with a token: the gate's models are public, and the run is anonymous.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..engine.scenario import LEGS, MODEL_CAPABILITIES, PROFILES
from .api import BackendApi

HUB_URL = "https://huggingface.co"
# The Hub the app downloads from (its HF_ENDPOINT is cleared): what the session
# compares the app's download with and probes, whatever `--hub-url` the pinned
# fetch reads (it may be a mirror).
APP_HUB_URL = "https://huggingface.co"
CHUNK = 1 << 20
_KEY = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_GIT_BLOB = re.compile(r"^[0-9a-f]{40}$")
_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
_ENTRY_KEYS = {
    "key",
    "repo",
    "revision",
    "files",
    "params_b",
    "capabilities",
    "catalog_link",
    "family",
    "legs",
    "profiles",
    "leg_profiles",
    "via",
    "scenarios",
}
_FILE_KEYS = {"name", "sha256", "git_blob", "size"}


class ProvisionError(Exception):
    pass


class InfraError(ProvisionError):
    """The network or the hub failed: not the code's fault (INFRA)."""


class PinnedWeightsInvalid(ProvisionError):
    """The pinned bytes are not what the pin says (a defect)."""


class CatalogRowMissing(ProvisionError):
    """No catalog row to switch to ready (a defect)."""


class AppDownloadFailed(ProvisionError):
    """The app's own download failed for a cause that is not the network, or
    never ended (a defect)."""


class ModelSpecError(ValueError):
    """A model entry that does not follow the schema."""


@dataclass(frozen=True)
class FileSpec:
    """A pinned file: by its sha256 (a file the Hub keeps in LFS, the weights
    always), or by its git blob id (a small file kept in git, a config); the
    Hub's metadata gives one or the other."""

    name: str
    sha256: str | None
    size: int | None = None
    git_blob: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    revision: str
    files: tuple[FileSpec, ...]
    params_b: float
    capabilities: frozenset[str]
    catalog_link: str
    family: str | None = None
    legs: frozenset[str] = LEGS
    profiles: tuple[str, ...] = ("default",)
    via: str = "catalog"  # how the app downloads it: its catalog row, or a search hit
    # The scenario id prefixes it plays (None: every scenario that applies):
    # a model kept for one family (the vision models) costs no other run.
    scenarios: tuple[str, ...] | None = None
    # The legs that start fewer of its profiles than `profiles` declares:
    # (leg, profiles) pairs, each a subset of `profiles` holding `default`
    # (the CUDA installers' legs play their release subset under `default`).
    leg_profiles: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def profiles_on(self, leg: str | None) -> tuple[str, ...]:
        """The profiles the model plays under on `leg` (None: every one it
        declares)."""
        return dict(self.leg_profiles).get(leg, self.profiles)


def _file_spec(raw: Any, key: str) -> FileSpec:
    if not isinstance(raw, dict) or set(raw) - _FILE_KEYS:
        raise ModelSpecError(f"{key}: a file is an object with {sorted(_FILE_KEYS)}: unknown keys")
    name = raw.get("name")
    parts = PurePosixPath(name).parts if isinstance(name, str) else ()
    if not parts or name.startswith("/") or "\\" in name or any(p in ("..", ".") for p in parts):
        raise ModelSpecError(f"{key}: file name {name!r} must be a relative path inside the repo")
    sha, blob = raw.get("sha256"), raw.get("git_blob")
    if (sha is None) == (blob is None):
        raise ModelSpecError(f"{key}: {name}: pin it by its sha256 or git_blob, exactly one")
    if sha is not None and (not isinstance(sha, str) or not _SHA256.match(sha)):
        raise ModelSpecError(f"{key}: {name}: sha256 must be 64 lowercase hex digits")
    if blob is not None and (not isinstance(blob, str) or not _GIT_BLOB.match(blob)):
        raise ModelSpecError(f"{key}: {name}: git_blob must be 40 lowercase hex digits")
    size = raw.get("size")
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 0):
        raise ModelSpecError(f"{key}: {name}: size must be a number of bytes")
    return FileSpec(name, sha, size, blob)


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
        raise ModelSpecError(
            f"{key}: revision {revision!r} must be a full commit hash (40 hex), never a branch"
        )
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
    if not isinstance(link, str) or not _REPO.match(link):
        raise ModelSpecError(
            f"{key}: catalog_link must name the catalog row's repository (<owner>/<name>)"
        )
    family = raw.get("family")
    if family is not None and not (isinstance(family, str) and family.strip()):
        raise ModelSpecError(f"{key}: family must name the model's family")
    legs = raw.get("legs", sorted(LEGS))
    if not isinstance(legs, list) or not legs or set(legs) - LEGS:
        raise ModelSpecError(f"{key}: legs must be a non-empty list among {sorted(LEGS)}")
    profiles = raw.get("profiles", ["default"])
    if (
        not isinstance(profiles, list)
        or not profiles
        or set(profiles) - PROFILES
        or len(set(profiles)) != len(profiles)
    ):
        raise ModelSpecError(f"{key}: profiles must be a list among {sorted(PROFILES)}")
    leg_profiles = raw.get("leg_profiles", {})
    if not isinstance(leg_profiles, dict):
        raise ModelSpecError(f"{key}: leg_profiles must map a leg to its profiles")
    for leg, subset in leg_profiles.items():
        if leg not in legs:
            raise ModelSpecError(f"{key}: leg_profiles names {leg!r}, not one of its legs")
        if (
            not isinstance(subset, list)
            or "default" not in subset
            or set(subset) - set(profiles)
            or len(set(subset)) != len(subset)
        ):
            raise ModelSpecError(
                f"{key}: leg_profiles[{leg!r}] must list `default` and others of its profiles"
            )
    via = raw.get("via", "catalog")
    if via not in ("catalog", "link"):
        raise ModelSpecError(f"{key}: via must be 'catalog' or 'link'")
    only = raw.get("scenarios")
    if only is not None and (
        not isinstance(only, list) or not only or not all(isinstance(p, str) and p for p in only)
    ):
        raise ModelSpecError(f"{key}: scenarios must list scenario id prefixes")
    return ModelSpec(
        key,
        repo,
        revision,
        specs,
        float(params),
        frozenset(capabilities),
        link,
        family,
        frozenset(legs),
        tuple(profiles),
        via,
        tuple(only) if only is not None else None,
        tuple((leg, tuple(subset)) for leg, subset in sorted(leg_profiles.items())),
    )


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


def _digests(path: Path, file: FileSpec) -> str:
    """The file's digest in the kind its pin uses: sha256, or git blob id."""
    if file.sha256 is not None:
        digest = hashlib.sha256()
    else:
        digest = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pin(file: FileSpec) -> str:
    return file.sha256 if file.sha256 is not None else str(file.git_blob)


def matches_pin(path: Path, file: FileSpec) -> bool:
    """Whether the file at `path` is the pinned one (size first: cheap)."""
    if not path.is_file():
        return False
    if file.size is not None and path.stat().st_size != file.size:
        return False
    return _digests(path, file) == _pin(file)


class _Transient(Exception):
    """A failure worth another try."""


def _download_once(url: str, part: Path, timeout: float) -> None:
    """Write the body to `part`."""
    request = urllib.request.Request(url, headers={"User-Agent": "erudi-quality-session"})
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 429 or exc.code >= 500:
            raise _Transient(f"HTTP {exc.code} from {url}") from exc
        raise PinnedWeightsInvalid(f"HTTP {exc.code} from {url}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise _Transient(f"{url}: {exc}") from exc
    received = 0
    try:
        expected = response.headers.get("Content-Length")
        with part.open("wb") as handle:
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                handle.write(chunk)
                received += len(chunk)
    except (http.client.HTTPException, OSError) as exc:
        raise _Transient(f"{url}: transfer cut after {received} bytes: {exc}") from exc
    finally:
        response.close()
    if expected is not None and expected.isdigit() and received != int(expected):
        raise _Transient(f"{url}: {received} of {expected} bytes received")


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
        if matches_pin(target, file):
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
                _download_once(url, part, timeout)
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
        digest = _digests(part, file)
        if digest != _pin(file):
            kind = "sha256" if file.sha256 is not None else "git blob"
            raise PinnedWeightsInvalid(
                f"{spec.key}: {file.name}: {kind} {digest}, the pin says {_pin(file)}"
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

    The row is the catalog row of `spec.catalog_link`, whose sampling facts
    and size are that model's; never another row in its place. A row already
    ready on the folder (a provisioning run again) is returned as it is.
    """
    link = str(folder)
    rows = api.get_json("/erudi/llms/")
    for row in rows:
        if row.get("local") == 1 and row.get("link") == link:
            return row
    row = _catalog_row(rows, spec)
    return api.put_json(f"/erudi/llms/{row['id']}", {"name": spec.key, "local": 1, "link": link})


# ---- the app's own download path ---------------------------------------------

# A download is polled every few seconds, for as long as the gate's largest
# model takes on a slow runner; the capabilities come right after it ends
# (the finalization commits the job, then detects them).
DOWNLOAD_POLL_S = 2.0
DOWNLOAD_LIMIT_S = 1800.0
CAPABILITY_LIMIT_S = 180.0
# The failures the app classifies as the network's (download_errors.py).
NETWORK_ERROR_CODES = frozenset({"offline", "rate_limited", "hub_unavailable"})
_CAPABILITY_COLUMNS = ("supports_tools", "supports_tools_wire")


@dataclass(frozen=True)
class DownloadOutcome:
    row: dict[str, Any]
    folder: Path
    drift: list[str]  # the pinned files the app's download did not reproduce


def _catalog_row(rows: list[dict[str, Any]], spec: ModelSpec) -> dict[str, Any]:
    candidates = [
        r
        for r in rows
        if r.get("local") == 0
        and not r.get("is_attached_to_kb")
        and r.get("link") == spec.catalog_link
    ]
    if not candidates:
        raise CatalogRowMissing(f"{spec.key}: no catalog row links {spec.catalog_link}")
    return min(candidates, key=lambda r: r["id"])


def _search_hit(api: BackendApi, spec: ModelSpec) -> dict[str, Any]:
    """The repository as the app's own search shows it to a user."""
    query = urllib.parse.urlencode({"q": spec.repo, "limit": 30})
    for hit in api.get_json(f"/erudi/llms/search/huggingface?{query}"):
        if hit.get("link") == spec.repo:
            return hit
    raise AppDownloadFailed(f"{spec.key}: the app's search does not find {spec.repo}")


def _start_download(api: BackendApi, spec: ModelSpec) -> Any:
    """Start the app's download the way a user does: the catalog row's
    download, or a search hit's by its repository (`via: link`), with the
    hit's fields as the interface sends them (its type reaches the title
    prompt)."""
    if spec.via == "link":
        hit = _search_hit(api, spec)
        body = {
            "link": hit["link"],
            "name": hit.get("name"),
            "type": hit.get("type"),
            "param_size": hit.get("param_size"),
            "quantized": hit.get("quantized", True),
            "category": hit.get("category") or "general",
            "published_at": hit.get("published_at"),
        }
        job = api.post_json("/erudi/llms/download/huggingface", body, expect=(200,))
    else:
        row = _catalog_row(api.get_json("/erudi/llms/"), spec)
        job = api.post_json(f"/erudi/llms/{row['id']}/download", None, expect=(200,))
    return job.get("id", job.get("job_id"))


def _app_job(api: BackendApi, spec: ModelSpec, job_id: Any, sleep, clock) -> dict[str, Any]:
    """The job's final state; AppDownloadFailed when it never ends."""
    started = clock()
    while True:
        job = api.get_json(f"/erudi/llms/downloads/{job_id}/status")
        if job.get("status") in ("completed", "failed", "cancelled"):
            return job
        if clock() - started >= DOWNLOAD_LIMIT_S:
            raise AppDownloadFailed(
                f"{spec.key}: the app's download did not end within {DOWNLOAD_LIMIT_S:g} s"
            )
        sleep(DOWNLOAD_POLL_S)


def probe_hub(spec: ModelSpec, hub_url: str = APP_HUB_URL, timeout: float = 30.0) -> bool:
    """The session's own probe of the Hub the app downloads from: its model
    API (`api/models/<repo>`), then one byte of the first pinned file at its
    revision, the redirect to the CDN followed as a download follows it.
    False when either does not answer (no answer, a 5xx or a 429)."""
    quoted = urllib.parse.quote(spec.files[0].name)
    base = hub_url.rstrip("/")
    requests = [
        urllib.request.Request(f"{base}/api/models/{spec.repo}"),
        urllib.request.Request(
            f"{base}/{spec.repo}/resolve/{spec.revision}/{quoted}", headers={"Range": "bytes=0-0"}
        ),
    ]
    for request in requests:
        request.add_header("User-Agent", "erudi-quality-session")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                response.read(1)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                return False
        except (urllib.error.URLError, OSError):
            return False
    return True


def _hub_head(spec: ModelSpec, hub_url: str, retries: int, sleep, timeout: float) -> dict:
    """What the Hub serves now on the repository's main branch: file name ->
    its digest in the kind of its pin (LFS sha256, or git blob id)."""
    url = f"{hub_url.rstrip('/')}/api/models/{spec.repo}/revision/main?blobs=true"
    request = urllib.request.Request(url, headers={"User-Agent": "erudi-quality-session"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                info = json.loads(response.read())
            break
        except urllib.error.HTTPError as exc:
            if not (exc.code == 429 or exc.code >= 500) or attempt == retries:
                raise InfraError(f"{spec.key}: the Hub's metadata: HTTP {exc.code}") from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if attempt == retries:
                raise InfraError(f"{spec.key}: the Hub's metadata: {exc}") from exc
        sleep(5.0 * (attempt + 1))
    head = {}
    for sibling in info.get("siblings") or []:
        lfs = sibling.get("lfs") or {}
        head[sibling.get("rfilename")] = {
            "sha256": lfs.get("sha256"),
            "git_blob": sibling.get("blobId"),
        }
    return head


def download_through_app(
    api: BackendApi,
    spec: ModelSpec,
    root: Path,
    hub_url: str = HUB_URL,
    *,
    retries: int = 2,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    timeout: float = 60.0,
    listing: list[str] | None = None,
    app_hub: str = APP_HUB_URL,
    probe: Callable[[ModelSpec, str], bool] = probe_hub,
) -> DownloadOutcome:
    """Download the model the way a user does, then hold its files to the pins
    (module docstring). `drift` lists the pinned files the Hub now serves
    otherwise (D1b): the caller keeps such a model out of the run. `listing`
    is the repository's recorded file listing (fixtures/hub_listings.json)."""
    for attempt in range(retries + 1):
        job = _app_job(api, spec, _start_download(api, spec), sleep, clock)
        if job.get("status") == "completed":
            break
        code = job.get("error_code")
        detail = (
            f"{spec.key}: the app's download {job.get('status')} ({code}): "
            f"{job.get('error_message')}"
        )
        if code not in NETWORK_ERROR_CODES:
            raise AppDownloadFailed(detail)
        if attempt < retries:
            sleep(5.0 * (attempt + 1))
            continue
        # The app under test never decides INFRA by itself: after its retries,
        # the session asks the Hub the app uses; one that answers makes the
        # app's report a defect.
        if probe(spec, app_hub):
            raise AppDownloadFailed(f"{detail}; the Hub answers the session")
        raise InfraError(f"{detail} (after {attempt + 1} tries; the Hub does not answer)")
    row_id = job["local_model_id"]
    waited = clock()
    while True:
        downloaded = api.get_json(f"/erudi/llms/{row_id}")
        computed = all(downloaded.get(c) is not None for c in _CAPABILITY_COLUMNS)
        if computed or clock() - waited >= CAPABILITY_LIMIT_S:
            break
        sleep(DOWNLOAD_POLL_S)
    folder = Path(downloaded["link"])
    off_pin = [f for f in spec.files if not matches_pin(folder / f.name, f)]
    if not off_pin:
        return DownloadOutcome(downloaded, folder, [])
    head = _hub_head(spec, app_hub, retries, sleep, timeout)
    listing_changed = listing is not None and sorted(head) != sorted(listing)
    drift, unlike_hub = [], []
    for file in off_pin:
        served = head.get(file.name) or {}
        kind = "sha256" if file.sha256 is not None else "git_blob"
        path = folder / file.name
        if served.get(kind) is None:
            drift.append(file.name)  # gone from the Hub, or moved between git and LFS
        elif not path.is_file():
            # The app picks from the listing: a new listing, another pick (D1b);
            # the same listing, the app's download lost a file (D1).
            (drift if listing_changed else unlike_hub).append(file.name)
        elif _digests(path, file) == served[kind]:
            drift.append(file.name)
        else:
            unlike_hub.append(file.name)
    if unlike_hub:
        raise AppDownloadFailed(
            f"{spec.key}: the app downloaded {unlike_hub} unlike what the Hub serves (D1)"
        )
    return DownloadOutcome(downloaded, folder, drift)


def capability_problems(spec: ModelSpec, row: dict[str, Any]) -> list[str]:
    """The capabilities the matrix declares that the app did not grant the row.

    `tools` is the app's gate for a tool turn (`supports_tools` and a verified
    `supports_tools_wire`), `vision` its `supports_vision`. A capability the
    app grants and the matrix does not declare is no fault: the model is not
    given the scenarios that need it."""
    problems = []
    if "tools" in spec.capabilities and not (
        row.get("supports_tools") is True and row.get("supports_tools_wire") is True
    ):
        problems.append(
            f"{spec.key}: tools declared, the app says supports_tools="
            f"{row.get('supports_tools')}, supports_tools_wire={row.get('supports_tools_wire')}"
        )
    if "vision" in spec.capabilities and row.get("supports_vision") is not True:
        problems.append(
            f"{spec.key}: vision declared, the app says supports_vision={row.get('supports_vision')}"
        )
    return problems


def granted_capabilities(row: dict[str, Any] | None) -> dict[str, Any]:
    """The capability columns of a row, as the session records them."""
    row = row or {}
    return {c: row.get(c) for c in ("supports_tools", "supports_tools_wire", "supports_vision")}
