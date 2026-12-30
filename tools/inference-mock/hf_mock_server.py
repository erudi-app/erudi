"""The Hugging Face mock: the Hub surface Erudi downloads from, served from fixtures.

The end-to-end suites provision their models through the app's real download
path (plan #739 §3.4): the backend runs with ``HF_ENDPOINT`` pointed at this
server, and ``huggingface_hub`` (which reads the variable at import, for
``HfApi`` and ``HfFileSystem``) sends every Hub request here. Nothing reaches
the internet, and the download, the cancel, the finalization and the
capability probes run for real against generated fixture models.

The repositories are built at start into ``--fixtures-dir`` from the fixture
builders of this folder (``make_fixture_gguf.py``, ``make_fixture_mlx.py``)
plus a fake e5 snapshot for the macOS embedding gate (``README.md`` lists
them). Each has a 40-hex commit id derived from its content, stable across
runs and OSes.

The routes are the ones ``huggingface_hub`` calls for Erudi, answered in the
Hub's own shapes (held to the real Hub by
``backend/tests/contract/test_hf_mock_contract.py``, a ``network`` test):

* ``GET /api/models`` (the search, ``Link``-paginated), ``GET
  /api/models/<repo>[/revision/<rev>]`` (``blobs``, ``expand``), ``GET
  /api/models/<repo>/tree/<rev>[/<path>]`` (``Link``-paginated), ``POST
  /api/models/<repo>/paths-info/<rev>``, ``GET /api/agent-harnesses``;
* ``GET``/``HEAD /<repo>/resolve/<rev>/<path>``: a redirect, as the Hub
  answers, with ``X-Repo-Commit``, ``X-Linked-Etag`` and ``X-Linked-Size``
  (an LFS file to this server's CDN route, ``/cdn/<repo>/<sha256>``, any
  other file to the resolve cache, ``/api/resolve-cache/...``); both serve
  the bytes with ``ETag``, ``Content-Length`` and ``Range``.

One route is not the Hub's: ``GET /catalog/<file>``, the published model
catalog (``ERUDI_MOCK_CATALOG_URL``), a file a test wrote into ``catalog/``
of the control directory, or a 404 while nothing is published.

Two repositories of each format (GGUF for the llama.cpp engines, MLX for the
MLX engine) script a behaviour: the rate-limited one answers 429 to the
first ``--rate-limited-requests`` GETs of its weights, then serves them; the
slow one (weights padded to 12 MiB, so a download counts its progress in
blocks) holds the first range of a transfer of its weights that
does not start at byte 0 (and that range's retries) on the token ``hf-slow``,
through the control directory the inference mock uses (``held-<token>``
written, ``release-<token>`` consumed). While held, the answer's headers are
sent and one byte of the range goes out every ``TRICKLE_INTERVAL_S``, so the
client's read timeout never fires; the rest follows the release.

An unknown route answers 404 and is journaled as ``unknown_route``: a request
the mock does not know is a gap the end-to-end run must show. With
``ERUDI_MOCK_CONTROL_DIR`` set, every request is one NDJSON record of
``journal-hf-<pid>.ndjson``. Of the request headers only ``Range`` is
recorded; a query value named like a credential is redacted, in the journal
and in the request lines the server prints.

Standard library only. Usage:

    python hf_mock_server.py --fixtures-dir DIR [--port N] [--port-file F]
        [--page-size N] [--rate-limited-requests N] [--hold-timeout-s S]

``--port 0`` (the default) binds a free port; ``--port-file`` receives it,
written whole once the server listens. An unknown flag exits 2.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import select
import shutil
import socket
import socketserver
import struct
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

_HERE = Path(__file__).resolve().parent

#: The variable naming the control directory (holds and journal), the
#: inference mock's own.
CONTROL_DIR_ENV = "ERUDI_MOCK_CONTROL_DIR"
#: The names of the files of the GitHub release ``catalog`` (docs/dev/catalog-publication.md).
CATALOG_FILE = re.compile(r"catalog-(manifest\.signed|\d+\.json\.gz)")

ORG = "erudi-e2e"
#: The reference model of the suite: the template GGUF (tools and wire tools
#: on, no vision). The provisioning helper downloads it.
REFERENCE_REPO = f"{ORG}/Erudi-Fixture-Template-GGUF"
NO_TEMPLATE_REPO = f"{ORG}/Erudi-Fixture-NoTemplate-GGUF"
MISTRAL_REPO = f"{ORG}/Erudi-Fixture-Mistral-GGUF"
VISION_REPO = f"{ORG}/Erudi-Fixture-Vision-GGUF"
#: The template model padded with zeros to ``SLOW_SIZE``; its transfer holds.
SLOW_REPO = f"{ORG}/Erudi-Fixture-Slow-GGUF"
#: The template model whose weights answer 429 first.
RATE_LIMITED_REPO = f"{ORG}/Erudi-Fixture-RateLimited-GGUF"
#: The MLX snapshots: the same roles for the MLX engine (macOS).
MLX_REPO = f"{ORG}/Erudi-Fixture-MLX"
MLX_MISTRAL_REPO = f"{ORG}/Erudi-Fixture-Mistral-MLX"
#: The MLX snapshot declared a Qwen2-VL: vision on, several images per request.
MLX_VISION_REPO = f"{ORG}/Erudi-Fixture-Vision-MLX"
MLX_SLOW_REPO = f"{ORG}/Erudi-Fixture-Slow-MLX"
MLX_RATE_LIMITED_REPO = f"{ORG}/Erudi-Fixture-RateLimited-MLX"
#: The MLX snapshot declared a LLaVA 1.6: vision on, one image per request.
MLX_ONE_IMAGE_REPO = f"{ORG}/Erudi-Fixture-OneImage-MLX"
#: The snapshot the macOS embedding gate downloads
#: (``backend/src/ingestion/embedding_model.py``: ``EMBEDDING_MODEL_ID``).
E5_REPO = "intfloat/multilingual-e5-small"
#: ``embedding_model.REQUIRED_FILES``: what the gate checks and fetches.
E5_FILES = (
    "config.json",
    "model.safetensors",
    "1_Pooling/config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
)

SLOW_HOLD_TOKEN = "hf-slow"
#: Three of fsspec's 4 MiB reads: the download's callback counts the first
#: blocks before the second range request, which holds.
SLOW_SIZE = 12 * 1024 * 1024
DEFAULT_PAGE_SIZE = 50
#: How long an unreleased hold waits before it cuts the connection.
HOLD_TIMEOUT_S = 90.0
#: While a transfer is held, one byte of its range goes out this often, so a
#: client's read timeout (huggingface_hub's: 10 s) never fires during a hold.
TRICKLE_INTERVAL_S = 2.0
#: The wait a 429 announces (``Retry-After`` and the ``RateLimit`` reset).
RATE_LIMIT_RESET_S = 1

#: Files the Hub stores in LFS (served from the CDN route).
LFS_SUFFIXES = (".gguf", ".safetensors", ".bin", ".model")
CREATED_AT = "2026-01-15T09:00:00.000Z"
LAST_MODIFIED = "2026-01-15T09:30:00.000Z"
UNKNOWN_REPO_MESSAGE = "Invalid username or password."
#: Query parameters whose value never reaches the journal.
_SECRET_QUERY = re.compile(r"token|key|secret|signature|auth|password", re.IGNORECASE)
_CHUNK = 64 * 1024

GITATTRIBUTES = (
    "*.gguf filter=lfs diff=lfs merge=lfs -text\n"
    "*.safetensors filter=lfs diff=lfs merge=lfs -text\n"
    "*.model filter=lfs diff=lfs merge=lfs -text\n"
)


def _sibling(name: str):
    """A module of this folder, by path (it is not a package)."""
    key = f"erudi_hf_mock_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, _HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


# --------------------------------------------------------------------------
# Repositories
# --------------------------------------------------------------------------


def _git_blob_oid(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@dataclass
class RepoFile:
    """One file of a repository, read from disk on demand."""

    path: str
    local_path: Path
    size: int
    sha256: str
    lfs: bool
    #: The git blob id: the file's own for a text file, its LFS pointer's
    #: for an LFS one (the Hub's ``blobId`` / tree ``oid``).
    git_oid: str
    pointer_size: Optional[int] = None

    def data(self) -> bytes:
        return self.local_path.read_bytes()

    def read(self, start: int, end: int) -> bytes:
        """Bytes ``start`` to ``end`` inclusive."""
        with open(self.local_path, "rb") as handle:
            handle.seek(start)
            return handle.read(end - start + 1)


@dataclass
class Repo:
    id: str
    files: Dict[str, RepoFile]
    tags: List[str]
    pipeline_tag: Optional[str]
    library_name: Optional[str]
    downloads: int
    likes: int
    card_data: Dict[str, Any]
    gguf: Optional[Dict[str, Any]] = None
    safetensors: Optional[Dict[str, Any]] = None
    #: 429 on the first GETs of its LFS files (``--rate-limited-requests``).
    rate_limited: bool = False
    #: Holds every range of its LFS files that does not start at 0.
    hold_token: Optional[str] = None
    sha: str = ""
    object_id: str = ""

    def __post_init__(self) -> None:
        digest = hashlib.sha1(self.id.encode("utf-8"))
        for path in sorted(self.files):
            digest.update(f"\0{path}\0{self.files[path].sha256}".encode("utf-8"))
        self.sha = digest.hexdigest()
        self.object_id = hashlib.sha1(f"object:{self.id}".encode("utf-8")).hexdigest()[:24]

    def directories(self) -> List[str]:
        dirs = set()
        for path in self.files:
            parts = path.split("/")[:-1]
            for depth in range(1, len(parts) + 1):
                dirs.add("/".join(parts[:depth]))
        return sorted(dirs)


def _repo_file(path: str, local_path: Path) -> RepoFile:
    data = local_path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    lfs = path.endswith(LFS_SUFFIXES)
    if not lfs:
        return RepoFile(path, local_path, len(data), sha256, False, _git_blob_oid(data))
    pointer = (
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha256}\nsize {len(data)}\n"
    ).encode("ascii")
    return RepoFile(path, local_path, len(data), sha256, True, _git_blob_oid(pointer), len(pointer))


def _write(folder: Path, name: str, data: bytes) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _card(title: str, tags: List[str], pipeline_tag: Optional[str], library: Optional[str]) -> str:
    lines = ["---", "license: apache-2.0"]
    if library:
        lines.append(f"library_name: {library}")
    if pipeline_tag:
        lines.append(f"pipeline_tag: {pipeline_tag}")
    lines += ["tags:", *[f"- {t}" for t in tags], "---", "", f"# {title}", ""]
    lines.append("A generated test model for Erudi's end-to-end suites. Its weights are zeros.")
    return "\n".join(lines) + "\n"


def _gguf_facts(gguf_module, variant: str, weights: Path, size: int) -> Dict[str, Any]:
    """The ``gguf`` property the Hub derives from a repository's GGUF."""
    fields = _sibling("mock_server").read_gguf_metadata(weights)
    arch = fields.get("general.architecture")
    total = 0
    for _name, shape in gguf_module.model_tensors(variant):
        count = 1
        for dim in shape:
            count *= dim
        total += count
    facts = {
        "total": total,
        "architecture": arch,
        "context_length": fields.get(f"{arch}.context_length"),
    }
    if "tokenizer.chat_template" in fields:
        facts["chat_template"] = fields["tokenizer.chat_template"]
    facts["totalFileSize"] = size
    return facts


_GGUF_TAGS = ["gguf", "qwen2", "conversational", "license:apache-2.0", "endpoints_compatible"]


def _gguf_repo(
    gguf, root: Path, repo_id: str, variant: str, *, downloads: int, **behaviour
) -> Repo:
    """A GGUF repository holding the ``variant`` fixture (and its projector)."""
    built = gguf.build(variant, root / "gguf")
    folder = root / "repos" / repo_id.replace("/", "--")
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    files: Dict[str, RepoFile] = {}
    pad_to = behaviour.pop("pad_to", None)
    rename = behaviour.pop("weights_name", None)
    weights_size = 0
    weights_path = None
    for local in sorted(built.iterdir()):
        data = local.read_bytes()
        name = local.name
        if not name.startswith("mmproj-"):
            if rename:
                name = rename
            if pad_to:
                data = data + bytes(pad_to - len(data))
            weights_size, weights_path = len(data), folder / name
        files[name] = _repo_file(name, _write(folder, name, data))
    tags = [*_GGUF_TAGS, "text-generation"]
    title = f"Erudi fixture ({variant})"
    for name, text in (
        ("README.md", _card(title, tags, "text-generation", None)),
        (".gitattributes", GITATTRIBUTES),
    ):
        files[name] = _repo_file(name, _write(folder, name, text.encode("utf-8")))
    return Repo(
        id=repo_id,
        files=files,
        tags=tags,
        pipeline_tag="text-generation",
        library_name=None,
        downloads=downloads,
        likes=downloads // 100,
        card_data={"license": "apache-2.0", "pipeline_tag": "text-generation", "tags": tags},
        gguf=_gguf_facts(gguf, variant, weights_path, weights_size),
        **behaviour,
    )


def _mlx_repo(
    mlx, root: Path, repo_id: str, variant: str, downloads: int, *, size=None, **behaviour
) -> Repo:
    """An MLX repository holding the ``variant`` snapshot (its weights exactly
    ``size`` bytes when given)."""
    folder = root / "repos" / repo_id.replace("/", "--")
    if folder.exists():
        shutil.rmtree(folder)
    mlx.build(folder, variant, size)
    _write(folder, ".gitattributes", GITATTRIBUTES.encode("utf-8"))
    files = {p.name: _repo_file(p.name, p) for p in sorted(folder.iterdir()) if p.is_file()}
    model_type = mlx.config(variant)["model_type"]
    vision = "vision_config" in mlx.config(variant)
    pipeline = "image-text-to-text" if vision else "text-generation"
    tags = [
        "mlx",
        "safetensors",
        model_type,
        pipeline,
        "conversational",
        "license:apache-2.0",
    ]
    parameters = mlx.HIDDEN_SIZE * len(mlx.vocabulary(variant))
    return Repo(
        id=repo_id,
        files=files,
        tags=tags,
        pipeline_tag=pipeline,
        library_name="mlx",
        downloads=downloads,
        likes=downloads // 100,
        card_data={"library_name": "mlx", "license": "apache-2.0", "tags": ["mlx"]},
        safetensors={"parameters": {"F16": parameters}, "total": parameters},
        **behaviour,
    )


def _safetensors_without_tensors() -> bytes:
    header = json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header


def _e5_repo(root: Path) -> Repo:
    """A fake ``intfloat/multilingual-e5-small``: the seven files the gate
    checks, small and recognisably fake. Only the embedding mock reads them
    (it needs the folder), never a real model loader."""
    folder = root / "repos" / E5_REPO.replace("/", "--")
    if folder.exists():
        shutil.rmtree(folder)

    def js(payload: Any) -> bytes:
        return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")

    contents = {
        "config.json": js(
            {"architectures": ["XLMRobertaModel"], "hidden_size": 384, "model_type": "xlm-roberta"}
        ),
        "model.safetensors": _safetensors_without_tensors(),
        "1_Pooling/config.json": js(
            {"pooling_mode_mean_tokens": True, "word_embedding_dimension": 384}
        ),
        "tokenizer.json": js({"version": "1.0", "model": {"type": "Unigram", "vocab": []}}),
        "tokenizer_config.json": js(
            {"model_max_length": 512, "tokenizer_class": "XLMRobertaTokenizer"}
        ),
        "special_tokens_map.json": js(
            {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}
        ),
        "sentencepiece.bpe.model": b"erudi fake sentencepiece model\n",
        ".gitattributes": GITATTRIBUTES.encode("utf-8"),
    }
    tags = [
        "sentence-transformers",
        "safetensors",
        "xlm-roberta",
        "feature-extraction",
        "multilingual",
    ]
    contents["README.md"] = _card(
        "Fake e5 (Erudi fixture)", tags, "sentence-similarity", "sentence-transformers"
    ).encode("utf-8")
    files = {name: _repo_file(name, _write(folder, name, data)) for name, data in contents.items()}
    return Repo(
        id=E5_REPO,
        files=files,
        tags=tags,
        pipeline_tag="sentence-similarity",
        library_name="sentence-transformers",
        downloads=2_000_000,
        likes=200,
        card_data={"library_name": "sentence-transformers", "license": "mit", "tags": tags},
    )


def build_repos(fixtures_dir) -> Dict[str, Repo]:
    """Build every repository under ``fixtures_dir`` (deterministic)."""
    root = Path(fixtures_dir)
    root.mkdir(parents=True, exist_ok=True)
    gguf, mlx = _sibling("make_fixture_gguf"), _sibling("make_fixture_mlx")
    repos = [
        _gguf_repo(gguf, root, REFERENCE_REPO, "template", downloads=5000),
        _gguf_repo(gguf, root, VISION_REPO, "vision", downloads=4000),
        _gguf_repo(
            gguf,
            root,
            RATE_LIMITED_REPO,
            "template",
            downloads=3000,
            weights_name="erudi-fixture-ratelimited-f16.gguf",
            rate_limited=True,
        ),
        _gguf_repo(
            gguf,
            root,
            SLOW_REPO,
            "template",
            downloads=2000,
            weights_name="erudi-fixture-slow-f16.gguf",
            pad_to=SLOW_SIZE,
            hold_token=SLOW_HOLD_TOKEN,
        ),
        _gguf_repo(gguf, root, NO_TEMPLATE_REPO, "no-template", downloads=1500),
        _gguf_repo(gguf, root, MISTRAL_REPO, "mistral", downloads=1200),
        _mlx_repo(mlx, root, MLX_REPO, "text", downloads=900),
        _mlx_repo(mlx, root, MLX_VISION_REPO, "vision", downloads=850),
        _mlx_repo(mlx, root, MLX_ONE_IMAGE_REPO, "one-image", downloads=800),
        _mlx_repo(mlx, root, MLX_RATE_LIMITED_REPO, "text", downloads=750, rate_limited=True),
        _mlx_repo(
            mlx,
            root,
            MLX_SLOW_REPO,
            "text",
            downloads=700,
            size=SLOW_SIZE,
            hold_token=SLOW_HOLD_TOKEN,
        ),
        _mlx_repo(mlx, root, MLX_MISTRAL_REPO, "mistral", downloads=650),
        _e5_repo(root),
    ]
    return {repo.id: repo for repo in repos}


# --------------------------------------------------------------------------
# Hub payloads
# --------------------------------------------------------------------------


def _sibling_entry(f: RepoFile, blobs: bool) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"rfilename": f.path}
    if blobs:
        entry["blobId"] = f.git_oid
        entry["size"] = f.size
        if f.lfs:
            entry["lfs"] = {"sha256": f.sha256, "size": f.size, "pointerSize": f.pointer_size}
    return entry


def _properties(repo: Repo, blobs: bool) -> Dict[str, Any]:
    """Every property of a repository, as ``/api/models/<repo>`` names them
    (``None`` values are dropped, as the Hub omits them)."""
    namespace = repo.id.split("/")[0]
    props = {
        "_id": repo.object_id,
        "id": repo.id,
        "private": False,
        "pipeline_tag": repo.pipeline_tag,
        "library_name": repo.library_name,
        "tags": list(repo.tags),
        "downloads": repo.downloads,
        "likes": repo.likes,
        "modelId": repo.id,
        "author": namespace,
        "sha": repo.sha,
        "lastModified": LAST_MODIFIED,
        "gated": False,
        "disabled": False,
        "cardData": repo.card_data,
        "gguf": repo.gguf,
        "safetensors": repo.safetensors,
        "siblings": [_sibling_entry(repo.files[p], blobs) for p in sorted(repo.files)],
        "spaces": [],
        "createdAt": CREATED_AT,
        "usedStorage": sum(f.size for f in repo.files.values()),
    }
    return {key: value for key, value in props.items() if value is not None}


#: What ``GET /api/models`` returns for a hit without ``expand``.
_LIST_DEFAULT = (
    "_id",
    "id",
    "likes",
    "private",
    "downloads",
    "tags",
    "pipeline_tag",
    "library_name",
    "createdAt",
    "modelId",
)


def info_payload(repo: Repo, *, blobs: bool, expand: List[str]) -> Dict[str, Any]:
    props = _properties(repo, blobs)
    if not expand:
        return props
    return {k: v for k, v in props.items() if k in ("_id", "id") or k in expand}


def search_item(repo: Repo, expand: List[str]) -> Dict[str, Any]:
    props = _properties(repo, blobs=False)
    keep = ("_id", "id", *expand) if expand else _LIST_DEFAULT
    return {k: v for k, v in props.items() if k in keep}


def tree_entry(repo: Repo, path: str) -> Dict[str, Any]:
    f = repo.files.get(path)
    if f is None:
        oid = hashlib.sha1(f"tree:{repo.id}:{path}".encode("utf-8")).hexdigest()
        return {"type": "directory", "oid": oid, "size": 0, "path": path}
    entry: Dict[str, Any] = {"type": "file", "oid": f.git_oid, "size": f.size}
    if f.lfs:
        entry["lfs"] = {"oid": f.sha256, "size": f.size, "pointerSize": f.pointer_size}
    entry["path"] = f.path
    return entry


def parse_range(header: Optional[str], size: int):
    """``(start, end)`` inclusive for a single ``bytes=`` range, ``None``
    without one (or for a form this mock does not serve: the whole file), or
    ``"unsatisfiable"``."""
    if not header:
        return None
    match = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", header)
    if not match or (not match.group(1) and not match.group(2)):
        return None
    first, last = match.group(1), match.group(2)
    if not first:  # a suffix: the last N bytes
        length = int(last)
        if length == 0:
            return "unsatisfiable"
        return max(0, size - length), size - 1
    start = int(first)
    end = int(last) if last else size - 1
    if start >= size or end < start:
        return "unsatisfiable"
    return start, min(end, size - 1)


def redact_query(query: str) -> str:
    """The query string, with any value named like a credential replaced."""
    pairs = parse_qs(query, keep_blank_values=True)
    out = []
    for key, values in pairs.items():
        for value in values:
            out.append((key, "<redacted>" if _SECRET_QUERY.search(key) else value))
    return urlencode(out)


# --------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------


@dataclass
class Config:
    fixtures_dir: Path
    port: int = 0
    page_size: int = DEFAULT_PAGE_SIZE
    rate_limited_requests: int = 1
    hold_timeout_s: float = HOLD_TIMEOUT_S
    #: Holds and journal; ``None``: ``ERUDI_MOCK_CONTROL_DIR`` if set.
    control_dir: Optional[Path] = None


class Journal:
    """``journal-hf-<pid>.ndjson`` in the control directory (none without
    one): one record per write, each carrying ``mock: "hf"``."""

    def __init__(self, directory: Optional[Path]):
        self.path = Path(directory) / f"journal-hf-{os.getpid()}.ndjson" if directory else None
        self._lock = threading.Lock()

    def write(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        record = {"t": round(time.time(), 3), "mock": "hf", "event": event, **fields}
        line = (json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "ab", buffering=0) as handle:
                    handle.write(line)
            except OSError as exc:
                # The journal is a diagnostic: losing it must not fail a download.
                print(f"hf mock: journal not written ({exc})", file=sys.stderr, flush=True)


class HfMockServer(ThreadingHTTPServer):
    """One thread per connection: a held transfer blocks nothing else."""

    daemon_threads = True

    def server_bind(self):
        # No reverse DNS lookup (HTTPServer names itself with socket.getfqdn,
        # about 30 s on GitHub's hosted macOS runners): the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def __init__(self, config: Config):
        self.config = config
        directory = config.control_dir
        if directory is None and os.environ.get(CONTROL_DIR_ENV):
            directory = Path(os.environ[CONTROL_DIR_ENV])
        self.control_dir: Optional[Path] = Path(directory) if directory else None
        self.journal = Journal(self.control_dir)
        self.repos = build_repos(config.fixtures_dir)
        self._rate_lock = threading.Lock()
        self._rate_counts: Dict[Tuple[str, str], int] = {}
        # Per held file: the start of the range a transfer holds, and whether
        # that hold was released (``should_hold``).
        self._transfer_lock = threading.Lock()
        self._transfers: Dict[Tuple[str, str], Dict[str, Any]] = {}
        # How the last hold of each token ended (``Handler._hold``).
        self.last_hold_outcome: Dict[str, str] = {}
        super().__init__(("127.0.0.1", config.port), Handler)
        self.base_url = f"http://127.0.0.1:{self.server_address[1]}"

    def take_rate_limit(self, repo: Repo, f: RepoFile) -> bool:
        """True while this file still owes a 429 (counted per file)."""
        with self._rate_lock:
            key = (repo.id, f.path)
            served = self._rate_counts.get(key, 0)
            if served >= self.config.rate_limited_requests:
                return False
            self._rate_counts[key] = served + 1
            return True

    def should_hold(self, repo: Repo, f: RepoFile, start: int) -> bool:
        """Whether the range starting at ``start`` holds: the first range past
        byte 0 of a transfer (a range from 0 starts a new one), and its
        retries, until that hold is released. Any other range of the transfer
        is served at once."""
        with self._transfer_lock:
            key = (repo.id, f.path)
            if start == 0:
                self._transfers[key] = {"held_start": None, "released": False}
                return False
            state = self._transfers.setdefault(key, {"held_start": None, "released": False})
            if state["released"]:
                return False
            if state["held_start"] is None:
                state["held_start"] = start
            return state["held_start"] == start

    def transfer_released(self, repo: Repo, f: RepoFile) -> None:
        with self._transfer_lock:
            self._transfers.setdefault((repo.id, f.path), {"held_start": None})["released"] = True

    def handle_error(self, request, client_address):  # noqa: D401 - socketserver contract
        mock = _sibling("mock_server")
        exc = sys.exc_info()[1]
        cause = f"{type(exc).__name__}: {exc}"
        if exc is not None and mock.is_disconnect(exc):
            # The client went away mid-answer (a cancelled transfer).
            self.journal.write("client_disconnected", cause=cause)
            return
        self.journal.write("handler_error", cause=cause)
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: HfMockServer

    # ---- plumbing -------------------------------------------------------

    def log_message(self, fmt, *args):  # noqa: D401 - http.server contract
        # The request line carries the query: its credential-like values are
        # redacted here as in the journal.
        line = fmt % args
        parts = urlsplit(self.path)
        if parts.query:
            line = line.replace(self.path, f"{parts.path}?{redact_query(parts.query)}")
        print(f"hf mock: {line}", file=sys.stderr, flush=True)

    def _split(self) -> Tuple[str, str]:
        parts = urlsplit(self.path)
        return parts.path, parts.query

    def _record(self, status: int) -> None:
        path, query = self._split()
        fields: Dict[str, Any] = {"method": self.command, "path": path, "status": status}
        if query:
            fields["query"] = redact_query(query)
        if self.headers.get("Range"):
            fields["range"] = self.headers["Range"]
        self.server.journal.write("request", **fields)

    def _send(
        self, status: int, headers: Dict[str, str], body: bytes = b"", length: Optional[int] = None
    ) -> None:
        self._record(status)
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body) if length is None else length))
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def _json(self, status: int, payload: Any, headers: Optional[Dict[str, str]] = None) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(
            status, {"Content-Type": "application/json; charset=utf-8", **(headers or {})}, data
        )

    def _text(self, status: int, text: str, headers: Optional[Dict[str, str]] = None) -> None:
        self._send(
            status, {"Content-Type": "text/plain; charset=utf-8", **(headers or {})}, text.encode()
        )

    def _host(self) -> str:
        return self.headers.get("Host") or f"127.0.0.1:{self.server.server_address[1]}"

    def _unknown_route(self) -> None:
        path, _ = self._split()
        self.server.journal.write("unknown_route", method=self.command, path=path)
        self._json(404, {"error": "This route is not served by the Hugging Face mock"})

    def _unknown_repo(self, api: bool) -> None:
        # The Hub answers 401 without an error code, and huggingface_hub maps
        # it to RepositoryNotFoundError by matching the request's https URL;
        # this server is plain http, so the code says it instead.
        headers = {"X-Error-Code": "RepoNotFound", "X-Error-Message": UNKNOWN_REPO_MESSAGE}
        if api:
            self._json(401, {"error": UNKNOWN_REPO_MESSAGE}, headers)
        else:
            self._text(401, UNKNOWN_REPO_MESSAGE, headers)

    def _unknown_revision(self, revision: str, api: bool) -> None:
        message = f"Invalid rev id: {revision}"
        headers = {"X-Error-Code": "RevisionNotFound", "X-Error-Message": message}
        if api:
            self._json(404, {"error": message}, headers)
        else:
            self._text(404, message, headers)

    def _repo(self, repo_id: str, revision: Optional[str], api: bool) -> Optional[Repo]:
        """The repository, or None once the Hub's error was sent."""
        repo = self.server.repos.get(repo_id)
        if repo is None:
            self._unknown_repo(api)
            return None
        if revision is not None and revision not in ("main", repo.sha):
            self._unknown_revision(revision, api)
            return None
        return repo

    def _page(self, items: List[Any], limit: Optional[int]) -> None:
        """``items`` one page at a time, the next page named by ``Link``."""
        path, query = self._split()
        params = parse_qs(query, keep_blank_values=True)
        try:
            offset = int((params.get("cursor") or ["0"])[0])
        except ValueError:
            offset = 0
        size = self.server.config.page_size
        if limit:
            size = min(size, limit)
        page = items[offset : offset + size]
        headers = {}
        if offset + size < len(items):
            params["cursor"] = [str(offset + size)]
            next_query = urlencode([(k, v) for k, vs in params.items() for v in vs])
            headers["Link"] = f'<http://{self._host()}{path}?{next_query}>; rel="next"'
        self._json(200, page, headers)

    def client_closed(self) -> bool:
        """Whether the client closed its end (EOF, or a reset)."""
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    # ---- verbs ----------------------------------------------------------

    def do_GET(self) -> None:
        self._route()

    def do_HEAD(self) -> None:
        self._route()

    def do_POST(self) -> None:
        self._route()

    def do_PUT(self) -> None:
        self._drain()
        self._unknown_route()

    do_DELETE = do_PATCH = do_PUT

    def _drain(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    # ---- routing --------------------------------------------------------

    def _route(self) -> None:
        path, query = self._split()
        segments = [unquote(s) for s in path.strip("/").split("/")] if path.strip("/") else []
        params = parse_qs(query, keep_blank_values=True)
        body = self._drain() if self.command == "POST" else b""
        method = self.command
        if method == "GET" and segments == ["api", "agent-harnesses"]:
            return self._json(200, {"standardEnvVars": [], "harnesses": {}})
        if method == "GET" and segments == ["api", "models"]:
            return self._search(params)
        if len(segments) >= 4 and segments[:2] == ["api", "models"]:
            repo_id, rest = "/".join(segments[2:4]), segments[4:]
            if method == "GET" and not rest:
                return self._info(repo_id, None, params)
            if method == "GET" and len(rest) == 2 and rest[0] == "revision":
                return self._info(repo_id, rest[1], params)
            if method == "GET" and len(rest) >= 2 and rest[0] == "tree":
                return self._tree(repo_id, rest[1], "/".join(rest[2:]), params)
            if method == "POST" and len(rest) == 2 and rest[0] == "paths-info":
                return self._paths_info(repo_id, rest[1], body)
        if method in ("GET", "HEAD"):
            if len(segments) >= 6 and segments[:3] == ["api", "resolve-cache", "models"]:
                return self._resolve_cache(
                    "/".join(segments[3:5]), segments[5], "/".join(segments[6:])
                )
            if len(segments) == 2 and segments[0] == "catalog":
                return self._catalog(segments[1])
            if len(segments) == 4 and segments[0] == "cdn":
                return self._cdn("/".join(segments[1:3]), segments[3])
            if len(segments) >= 5 and segments[2] == "resolve":
                return self._resolve("/".join(segments[:2]), segments[3], "/".join(segments[4:]))
        return self._unknown_route()

    # ---- the published model catalog ------------------------------------

    def _catalog(self, name: str) -> None:
        """A file of the GitHub release `catalog`, which the backend reads here under
        ``ERUDI_MOCK_CATALOG_URL``: the one a test put in ``<control dir>/catalog/``, a 404
        (nothing published) otherwise."""
        folder = self.server.control_dir
        if folder is not None and CATALOG_FILE.fullmatch(name):
            try:
                data = (folder / "catalog" / name).read_bytes()
            except FileNotFoundError:
                pass
            else:
                return self._send(200, {"Content-Type": "application/octet-stream"}, data)
        return self._text(404, "Not Found")

    # ---- the API --------------------------------------------------------

    def _search(self, params: Dict[str, List[str]]) -> None:
        terms = " ".join(params.get("search", [])).lower().split()
        filters = params.get("filter", [])
        expand = params.get("expand", [])
        hits = [
            repo
            for repo in self.server.repos.values()
            if all(f in repo.tags or f == repo.library_name for f in filters)
            and all(term in repo.id.lower() for term in terms)
        ]
        sort = (params.get("sort") or [""])[0]
        if sort in ("downloads", "likes"):
            hits.sort(key=lambda r: getattr(r, sort), reverse=True)
        limit = None
        if params.get("limit"):
            try:
                limit = int(params["limit"][0])
            except ValueError:
                limit = None
        self._page([search_item(repo, expand) for repo in hits], limit)

    def _info(self, repo_id: str, revision: Optional[str], params) -> None:
        repo = self._repo(repo_id, revision, api=True)
        if repo is None:
            return
        blobs = (params.get("blobs") or ["false"])[0].lower() == "true"
        self._json(200, info_payload(repo, blobs=blobs, expand=params.get("expand", [])))

    def _tree(self, repo_id: str, revision: str, base: str, params) -> None:
        repo = self._repo(repo_id, revision, api=True)
        if repo is None:
            return
        recursive = (params.get("recursive") or ["false"])[0].lower() == "true"
        paths = sorted(set(repo.files) | set(repo.directories()))
        if base:
            if base not in paths:
                return self._json(
                    404,
                    {"error": "Entry not found"},
                    {"X-Error-Code": "EntryNotFound", "X-Error-Message": "Entry not found"},
                )
            paths = [p for p in paths if p.startswith(base + "/")]
        prefix = base + "/" if base else ""
        if not recursive:
            paths = [p for p in paths if "/" not in p[len(prefix) :]]
        self._page([tree_entry(repo, p) for p in paths], None)

    def _paths_info(self, repo_id: str, revision: str, body: bytes) -> None:
        repo = self._repo(repo_id, revision, api=True)
        if repo is None:
            return
        form = parse_qs(body.decode("utf-8"), keep_blank_values=True)
        known = set(repo.files) | set(repo.directories())
        self._json(200, [tree_entry(repo, p) for p in form.get("paths", []) if p in known])

    # ---- files ----------------------------------------------------------

    def _resolve(self, repo_id: str, revision: str, path: str) -> None:
        repo = self._repo(repo_id, revision, api=False)
        if repo is None:
            return
        f = repo.files.get(path)
        if f is None:
            return self._text(
                404,
                "Entry not found",
                {
                    "X-Repo-Commit": repo.sha,
                    "X-Error-Code": "EntryNotFound",
                    "X-Error-Message": "Entry not found",
                },
            )
        if repo.rate_limited and f.lfs and self.command == "GET":
            if self.server.take_rate_limit(repo, f):
                reset = RATE_LIMIT_RESET_S
                return self._text(
                    429,
                    "Too Many Requests",
                    {
                        "Retry-After": str(reset),
                        "RateLimit": f'"resolvers";r=0;t={reset}',
                        "RateLimit-Policy": '"fixed window";"resolvers";q=3000;w=300',
                        "X-Error-Message": "You have been rate-limited (Hugging Face mock).",
                    },
                )
        headers = {
            "X-Repo-Commit": repo.sha,
            "Accept-Ranges": "bytes",
            "X-Linked-Size": str(f.size),
        }
        if f.lfs:
            location = f"http://{self._host()}/cdn/{repo.id}/{f.sha256}"
            headers["X-Linked-Etag"] = f'"{f.sha256}"'
            status = 302
        else:
            etag = f'"{f.git_oid}"'
            location = (
                f"/api/resolve-cache/models/{repo.id}/{repo.sha}/{quote(f.path)}?"
                + urlencode({"etag": etag})
            )
            headers["X-Linked-Etag"] = etag
            status = 307
        headers["Location"] = location
        self._text(status, f"Found. Redirecting to {location}", headers)

    def _resolve_cache(self, repo_id: str, sha: str, path: str) -> None:
        repo = self._repo(repo_id, sha, api=False)
        if repo is None:
            return
        f = repo.files.get(path)
        if f is None:
            return self._text(
                404, "Entry not found", {"X-Error-Code": "EntryNotFound", "X-Repo-Commit": repo.sha}
            )
        self._serve(
            f,
            {
                "Content-Type": "text/plain; charset=utf-8",
                "ETag": f'"{f.git_oid}"',
                "X-Repo-Commit": repo.sha,
                "X-Linked-Size": str(f.size),
            },
        )

    def _cdn(self, repo_id: str, sha256: str) -> None:
        repo = self.server.repos.get(repo_id)
        f = next((f for f in repo.files.values() if f.sha256 == sha256), None) if repo else None
        if f is None:
            return self._unknown_route()
        span = parse_range(self.headers.get("Range"), f.size)
        # The Hub's CDN is another host, where huggingface_hub's HEAD stops and
        # reads the 302's headers; this one is the mock's own host, so the
        # HEAD follows the redirect here and reads the same headers here.
        headers = {
            "Content-Type": "application/octet-stream",
            "ETag": f'"{f.sha256}"',
            "X-Repo-Commit": repo.sha,
            "X-Linked-Etag": f'"{f.sha256}"',
            "X-Linked-Size": str(f.size),
        }
        if (
            repo.hold_token
            and self.command == "GET"
            and isinstance(span, tuple)
            and self.server.should_hold(repo, f, span[0])
        ):
            return self._serve_held(repo, f, headers, span)
        self._serve(f, headers)

    def _serve_held(self, repo: Repo, f: RepoFile, headers, span) -> None:
        """A range answered while its transfer is held: the headers at once,
        one byte every ``TRICKLE_INTERVAL_S`` while held, the rest once
        released. A hold that ends otherwise leaves the body short."""
        if self.server.control_dir is None:
            return self._json(500, {"error": f"a hold needs {CONTROL_DIR_ENV}"})
        start, end = span
        headers = {
            **headers,
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{f.size}",
        }
        self._send(206, headers, b"", length=end - start + 1)
        position = start

        def trickle() -> None:
            nonlocal position
            if position < end:  # the last byte waits for the release
                self.wfile.write(f.read(position, position))
                self.wfile.flush()
                position += 1

        if self._hold(repo.hold_token, trickle) != "released":
            self.close_connection = True
            return
        self.server.transfer_released(repo, f)
        with open(f.local_path, "rb") as handle:
            handle.seek(position)
            left = end - position + 1
            while left:
                data = handle.read(min(_CHUNK, left))
                if not data:
                    break
                self.wfile.write(data)
                left -= len(data)

    def _serve(self, f: RepoFile, headers: Dict[str, str]) -> None:
        span = parse_range(self.headers.get("Range"), f.size)
        headers = {**headers, "Accept-Ranges": "bytes"}
        if span == "unsatisfiable":
            return self._text(416, "Range Not Satisfiable", {"Content-Range": f"bytes */{f.size}"})
        if span is None:
            start, end, status = 0, f.size - 1, 200
        else:
            (start, end), status = span, 206
            headers["Content-Range"] = f"bytes {start}-{end}/{f.size}"
        length = end - start + 1 if f.size else 0
        self._send(status, headers, b"", length=length)
        if self.command == "HEAD" or not length:
            return
        with open(f.local_path, "rb") as handle:
            handle.seek(start)
            left = length
            while left:
                data = handle.read(min(_CHUNK, left))
                if not data:
                    break
                self.wfile.write(data)
                left -= len(data)

    # ---- holds ----------------------------------------------------------

    def _hold(self, token: str, tick) -> str:
        """Hold the transfer on ``token`` (``held-<token>`` written, then
        ``release-<token>`` consumed), calling ``tick`` every
        ``TRICKLE_INTERVAL_S``: ``released``, ``closed`` (the client went
        away) or ``timeout`` (``--hold-timeout-s``)."""
        mock = _sibling("mock_server")
        directory = self.server.control_dir
        directory.mkdir(parents=True, exist_ok=True)
        held, release = directory / f"held-{token}", directory / f"release-{token}"
        # A release left from an earlier hold of this token never frees this
        # one, unless that hold ended because its client left: this is then
        # the client's retry of the same range, and a release written in
        # between was meant for it.
        if self.server.last_hold_outcome.get(token) != "closed":
            mock._unlink(release)
        request = uuid.uuid4().hex
        partial = directory / f".held-{token}.{os.getpid()}.{threading.get_ident()}"
        partial.write_text(
            json.dumps({"pid": os.getpid(), "token": token, "request": request}), encoding="utf-8"
        )
        mock._replace(partial, held)
        journal = self.server.journal
        journal.write("hold", token=token, state="held", request=request)
        deadline = time.monotonic() + self.server.config.hold_timeout_s
        next_tick = time.monotonic() + TRICKLE_INTERVAL_S
        outcome = "timeout"
        while time.monotonic() < deadline:
            if mock._unlink(release):
                outcome = "released"
                break
            if self.client_closed():
                outcome = "closed"
                break
            if time.monotonic() >= next_tick:
                next_tick += TRICKLE_INTERVAL_S
                try:
                    tick()
                except OSError as exc:
                    if not mock.is_disconnect(exc):
                        raise
                    outcome = "closed"
                    break
            time.sleep(0.05)
        self.server.last_hold_outcome[token] = outcome
        # Only this hold's file: a later hold of the token may have replaced it.
        try:
            if json.loads(held.read_text(encoding="utf-8")).get("request") == request:
                mock._unlink(held)
        except (OSError, ValueError):
            pass  # Already gone, or being replaced by the next hold.
        journal.write("hold", token=token, state=outcome, request=request)
        return outcome


def make_server(config: Config) -> HfMockServer:
    """Build the repositories and bind the server (port 0: a free port)."""
    server = HfMockServer(config)
    server.journal.write(
        "start",
        pid=os.getpid(),
        port=server.server_address[1],
        repos={repo.id: repo.sha for repo in server.repos.values()},
    )
    return server


def _write_port(path: Path, port: int) -> None:
    partial = path.with_name(f".{path.name}.{os.getpid()}")
    partial.write_text(str(port), encoding="ascii")
    os.replace(partial, path)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="hf_mock_server.py", description=__doc__.split("\n")[0])
    parser.add_argument("--fixtures-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--port-file", type=Path)
    parser.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    parser.add_argument("--rate-limited-requests", type=int, default=1)
    parser.add_argument("--hold-timeout-s", type=float, default=HOLD_TIMEOUT_S)
    args = parser.parse_args(argv)
    server = make_server(
        Config(
            fixtures_dir=args.fixtures_dir,
            port=args.port,
            page_size=args.page_size,
            rate_limited_requests=args.rate_limited_requests,
            hold_timeout_s=args.hold_timeout_s,
        )
    )
    if args.port_file:
        _write_port(args.port_file, server.server_address[1])
    print(f"hf mock listening on {server.base_url}", file=sys.stderr, flush=True)
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass  # Ctrl-C on a local run: exit cleanly.
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
