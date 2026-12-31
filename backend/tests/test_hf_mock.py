"""The Hugging Face mock (``tools/inference-mock/hf_mock_server.py``, plan #739 §3.3).

The end-to-end suites download models through the app's real download path,
against this server instead of the Hub. These tests hold it to the surface
``huggingface_hub`` and Erudi use, through ``huggingface_hub``'s own client
wherever the app goes through it:

* the fixture repositories: generated from the fixture builders, 40-hex
  commits, the LFS split, the e5 snapshot's seven files;
* the routes: ``model_info``/``repo_info`` (``blobs``, ``expand``), the tree
  listing paginated with ``Link``, ``paths-info``, the search, ``/resolve``
  with its redirects, ``X-Repo-Commit``, ``ETag``, ``Content-Length`` and
  ``Range``;
* the errors the Hub answers (unknown repository, file, revision) and the
  mock's own strictness (an unknown route is a 404 and a journal line);
* a configurable 429 then success, and the hold on a transfer;
* the NDJSON journal, which never holds a credential.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tests._inference_mock import (
    HF_MOCK_SERVER,
    MAKE_FIXTURE_GGUF,
    MAKE_FIXTURE_MLX,
    MOCK_DIR,
    load,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def hf():
    return load(HF_MOCK_SERVER)


@pytest.fixture(scope="module")
def control(tmp_path_factory):
    return tmp_path_factory.mktemp("hf-control")


@pytest.fixture(scope="module")
def server(hf, control, tmp_path_factory):
    """One mock for the module, with a page of 2 so every listing paginates."""
    fixtures = tmp_path_factory.mktemp("hf-fixtures")
    config = hf.Config(fixtures_dir=fixtures, page_size=2, hold_timeout_s=20, control_dir=control)
    mock = hf.make_server(config)
    thread = threading.Thread(
        target=mock.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    yield mock
    mock.shutdown()
    mock.server_close()
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def api(server):
    from huggingface_hub import HfApi

    return HfApi(endpoint=server.base_url, token=False)


def _get(url, headers=None, method="GET", data=None):
    """(status, headers, body) without following redirects."""

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    request = urllib.request.Request(url, headers=headers or {}, method=method, data=data)
    try:
        with opener.open(request, timeout=30) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


def _journal(control):
    records = []
    for path in sorted(Path(control).glob("journal-hf-*.ndjson")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def test_the_published_catalog_is_what_the_test_put_in_the_control_directory(server, control):
    # ERUDI_MOCK_CATALOG_URL points here in an end-to-end run: nothing is
    # published until a spec writes the release's files.
    url = f"{server.base_url}/catalog"
    assert _get(f"{url}/catalog-manifest.signed")[0] == 404
    (control / "catalog").mkdir()
    (control / "catalog" / "catalog-manifest.signed").write_bytes(b"ed25519 x")
    assert _get(f"{url}/catalog-manifest.signed")[::2] == (200, b"ed25519 x")
    assert _get(f"{url}/..%2Fjournal")[0] == 404
    asked = [r for r in _journal(control) if r.get("path", "").startswith("/catalog/")]
    assert [r["event"] for r in asked] == ["request"] * 3


# ── The fixture repositories ───────────────────────────────────────────────


def test_every_repository_has_a_commit_of_40_hex_digits(server, hf):
    for repo in server.repos.values():
        assert len(repo.sha) == 40 and int(repo.sha, 16) >= 0, repo.id


def test_the_gguf_repositories_serve_the_fixture_builders_bytes(server, hf, tmp_path):
    gguf = load(MAKE_FIXTURE_GGUF)
    for repo_id, variant in (
        (hf.REFERENCE_REPO, "template"),
        (hf.NO_TEMPLATE_REPO, "no-template"),
        (hf.MISTRAL_REPO, "mistral"),
        (hf.VISION_REPO, "vision"),
    ):
        built = gguf.build(variant, tmp_path)
        served = server.repos[repo_id].files
        for local in built.iterdir():
            assert served[local.name].data() == local.read_bytes(), (repo_id, local.name)


def test_the_slow_repository_is_the_template_model_padded_past_two_blocks(server, hf):
    from src.engines.gguf_header import parse_header

    repo = server.repos[hf.SLOW_REPO]
    (weights,) = [f for f in repo.files.values() if f.path.endswith(".gguf")]
    assert weights.size == hf.SLOW_SIZE
    reference = next(
        f for f in server.repos[hf.REFERENCE_REPO].files.values() if f.path.endswith(".gguf")
    )
    data = weights.data()
    assert data.startswith(reference.data())
    assert set(data[reference.size :]) == {0}
    # The app's own reader takes the padded file for the template model.
    padded, plain = parse_header(weights.local_path), parse_header(reference.local_path)
    assert padded.fields["tokenizer.chat_template"] == plain.fields["tokenizer.chat_template"]
    assert padded.tensors == plain.tensors


def test_the_mlx_repositories_serve_the_fixture_builders_snapshots(server, hf, tmp_path):
    # The MLX engine (the macOS suite) installs the same roles from MLX
    # snapshots: the reference, the strict Mistral template, a vision model
    # reading several images, one reading one, the slow and the rate-limited.
    mlx = load(MAKE_FIXTURE_MLX)
    for repo_id, variant in (
        (hf.MLX_REPO, "text"),
        (hf.MLX_MISTRAL_REPO, "mistral"),
        (hf.MLX_VISION_REPO, "vision"),
        (hf.MLX_ONE_IMAGE_REPO, "one-image"),
        (hf.MLX_RATE_LIMITED_REPO, "text"),
    ):
        built = mlx.build(tmp_path / variant, variant)
        repo = server.repos[repo_id]
        for local in built.iterdir():
            assert repo.files[local.name].data() == local.read_bytes(), (repo_id, local.name)
        assert repo.library_name == "mlx" and "mlx" in repo.tags, repo_id
        vision = "vision_config" in mlx.config(variant)
        assert repo.pipeline_tag == ("image-text-to-text" if vision else "text-generation")
    assert server.repos[hf.MLX_RATE_LIMITED_REPO].rate_limited is True


def test_the_slow_mlx_repository_holds_like_the_slow_gguf_one(server, hf):
    slow, gguf = server.repos[hf.MLX_SLOW_REPO], server.repos[hf.SLOW_REPO]
    assert slow.hold_token == gguf.hold_token == hf.SLOW_HOLD_TOKEN
    weights = slow.files["model.safetensors"]
    assert weights.lfs and weights.size == hf.SLOW_SIZE


def test_the_e5_snapshot_holds_exactly_the_files_the_gate_checks(server, hf):
    from src.ingestion.embedding_model import EMBEDDING_MODEL_ID, REQUIRED_FILES

    assert hf.E5_REPO == EMBEDDING_MODEL_ID
    served = set(server.repos[hf.E5_REPO].files) - {".gitattributes", "README.md"}
    assert served == set(REQUIRED_FILES)


def test_weights_are_lfs_files_and_text_files_are_not(server, hf):
    files = server.repos[hf.VISION_REPO].files
    assert all(f.lfs for name, f in files.items() if name.endswith(".gguf"))
    assert not files["README.md"].lfs and not files[".gitattributes"].lfs


# ── Repository metadata ────────────────────────────────────────────────────


def test_model_info_with_blobs_reports_each_file_size_and_lfs(api, server, hf):
    info = api.model_info(hf.VISION_REPO, files_metadata=True)
    repo = server.repos[hf.VISION_REPO]
    assert info.sha == repo.sha
    assert "gguf" in info.tags and info.pipeline_tag == "text-generation"
    sizes = {s.rfilename: s.size for s in info.siblings}
    assert sizes == {name: f.size for name, f in repo.files.items()}
    weights = next(s for s in info.siblings if s.rfilename.endswith("vision-f16.gguf"))
    assert weights.lfs.sha256 == repo.files[weights.rfilename].sha256
    assert weights.blob_id and len(weights.blob_id) == 40


def test_model_info_by_revision_accepts_main_and_the_commit_only(api, server, hf):
    from huggingface_hub.errors import RevisionNotFoundError

    sha = server.repos[hf.REFERENCE_REPO].sha
    assert api.model_info(hf.REFERENCE_REPO, revision="main").sha == sha
    assert api.model_info(hf.REFERENCE_REPO, revision=sha).sha == sha
    with pytest.raises(RevisionNotFoundError):
        api.model_info(hf.REFERENCE_REPO, revision="0" * 40)


def test_model_info_with_expand_returns_only_the_expanded_properties(server, hf):
    status, _, body = _get(f"{server.base_url}/api/models/{hf.REFERENCE_REPO}?expand=siblings")
    assert status == 200
    payload = json.loads(body)
    assert set(payload) == {"_id", "id", "siblings"}
    assert all(set(s) == {"rfilename"} for s in payload["siblings"])
    status, _, body = _get(f"{server.base_url}/api/models/{hf.REFERENCE_REPO}?expand=gguf")
    gguf = json.loads(body)["gguf"]
    assert gguf["architecture"] == "qwen2" and gguf["context_length"] == 4096
    assert "chat_template" in gguf


def test_a_repository_without_a_chat_template_reports_none_in_gguf(api, hf):
    info = api.model_info(hf.NO_TEMPLATE_REPO, expand=["gguf"])
    assert info.gguf["architecture"] == "qwen2"
    assert "chat_template" not in info.gguf


def test_list_repo_files_follows_the_link_pagination(api, server, hf):
    files = api.list_repo_files(hf.VISION_REPO)
    assert sorted(files) == sorted(server.repos[hf.VISION_REPO].files)
    status, headers, body = _get(
        f"{server.base_url}/api/models/{hf.VISION_REPO}/tree/main?recursive=true&expand=false"
    )
    assert status == 200 and len(json.loads(body)) == 2  # the page size
    assert 'rel="next"' in headers["Link"] and "cursor=" in headers["Link"]


def test_the_recursive_tree_lists_directories_and_nested_files(api, hf):
    entries = list(api.list_repo_tree(hf.E5_REPO, recursive=True))
    kinds = {e.path: type(e).__name__ for e in entries}
    assert kinds["1_Pooling"] == "RepoFolder"
    assert kinds["1_Pooling/config.json"] == "RepoFile"


def test_paths_info_answers_the_existing_paths_only(api, server, hf):
    repo = server.repos[hf.REFERENCE_REPO]
    weights = next(name for name in repo.files if name.endswith(".gguf"))
    infos = api.get_paths_info(hf.REFERENCE_REPO, [weights, "README.md", "nope.bin"])
    assert {i.path for i in infos} == {weights, "README.md"}
    by_path = {i.path: i for i in infos}
    assert by_path[weights].size == repo.files[weights].size
    assert by_path[weights].lfs.sha256 == repo.files[weights].sha256


def test_hf_file_system_info_and_a_missing_file(server, hf):
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(endpoint=server.base_url, token=False)
    repo = server.repos[hf.REFERENCE_REPO]
    weights = next(name for name in repo.files if name.endswith(".gguf"))
    assert fs.info(f"{hf.REFERENCE_REPO}/{weights}")["size"] == repo.files[weights].size
    with pytest.raises(FileNotFoundError):
        fs.info(f"{hf.REFERENCE_REPO}/missing.gguf")


# ── The search ─────────────────────────────────────────────────────────────


def test_the_search_finds_the_runnable_fixtures_of_the_requested_format(api, hf):
    expand = ["safetensors", "tags", "pipeline_tag", "gated", "downloads", "likes", "createdAt"]
    gguf = [m.id for m in api.list_models(filter="gguf", search="erudi fixture", expand=expand)]
    assert hf.REFERENCE_REPO in gguf and hf.SLOW_REPO in gguf and hf.VISION_REPO in gguf
    assert hf.MLX_REPO not in gguf and hf.E5_REPO not in gguf
    mlx = [m.id for m in api.list_models(filter="mlx", search="fixture", expand=expand)]
    assert sorted(mlx) == sorted(
        [
            hf.MLX_REPO,
            hf.MLX_VISION_REPO,
            hf.MLX_ONE_IMAGE_REPO,
            hf.MLX_RATE_LIMITED_REPO,
            hf.MLX_SLOW_REPO,
            hf.MLX_MISTRAL_REPO,
        ]
    )
    assert hf.REFERENCE_REPO not in mlx
    assert [m.id for m in api.list_models(filter="gguf", search="no such words")] == []


def test_the_search_hits_carry_what_the_app_keeps(api, hf):
    expand = ["safetensors", "tags", "pipeline_tag", "gated", "downloads", "likes", "createdAt"]
    (hit,) = [
        m
        for m in api.list_models(filter="gguf", search="fixture template", expand=expand)
        if m.id == hf.REFERENCE_REPO
    ]
    # backend/src/domains/llms/hf_search.py keeps a hit with >= 10 downloads
    # and a text-generation pipeline.
    assert hit.downloads >= 10 and hit.pipeline_tag == "text-generation"
    assert hit.gated is False and hit.created_at is not None and "gguf" in hit.tags


def test_the_search_paginates_with_a_link(server):
    status, headers, body = _get(f"{server.base_url}/api/models?filter=gguf&search=fixture")
    assert status == 200 and len(json.loads(body)) == 2
    assert 'rel="next"' in headers["Link"]


def test_the_search_hits_are_sorted_by_downloads(api, hf):
    hits = list(
        api.list_models(filter="gguf", search="fixture", sort="downloads", expand=["downloads"])
    )
    downloads = [h.downloads for h in hits]
    assert downloads == sorted(downloads, reverse=True)


# ── Resolve and transfer ───────────────────────────────────────────────────


def test_resolve_of_an_lfs_file_redirects_with_the_linked_headers(server, hf):
    repo = server.repos[hf.REFERENCE_REPO]
    weights = next(f for f in repo.files.values() if f.lfs)
    status, headers, _ = _get(
        f"{server.base_url}/{repo.id}/resolve/main/{weights.path}", method="HEAD"
    )
    assert status == 302
    assert headers["X-Repo-Commit"] == repo.sha
    assert headers["X-Linked-Etag"] == f'"{weights.sha256}"'
    assert headers["X-Linked-Size"] == str(weights.size)
    assert headers["Location"].startswith(server.base_url + "/")


def test_resolve_of_a_text_file_redirects_relatively_to_the_resolve_cache(server, hf):
    repo = server.repos[hf.REFERENCE_REPO]
    readme = repo.files["README.md"]
    status, headers, _ = _get(f"{server.base_url}/{repo.id}/resolve/main/README.md", method="HEAD")
    assert status == 307 and headers["Location"].startswith("/api/resolve-cache/models/")
    assert headers["X-Linked-Etag"] == f'"{readme.git_oid}"'
    status, headers, body = _get(server.base_url + headers["Location"])
    assert status == 200 and body == readme.data()
    assert headers["ETag"] == f'"{readme.git_oid}"' and headers["X-Repo-Commit"] == repo.sha
    assert headers["Content-Length"] == str(readme.size)


def test_a_range_request_answers_206_with_the_content_range(server, hf):
    repo = server.repos[hf.REFERENCE_REPO]
    weights = next(f for f in repo.files.values() if f.lfs)
    _, headers, _ = _get(f"{server.base_url}/{repo.id}/resolve/main/{weights.path}", method="HEAD")
    status, headers, body = _get(headers["Location"], headers={"Range": "bytes=4-11"})
    assert status == 206
    assert headers["Content-Range"] == f"bytes 4-11/{weights.size}"
    assert headers["Content-Length"] == "8" and body == weights.data()[4:12]
    assert headers["Accept-Ranges"] == "bytes"


def test_suffix_and_unsatisfiable_ranges(server, hf):
    repo = server.repos[hf.REFERENCE_REPO]
    weights = next(f for f in repo.files.values() if f.lfs)
    _, headers, _ = _get(f"{server.base_url}/{repo.id}/resolve/main/{weights.path}", method="HEAD")
    location = headers["Location"]
    status, headers, body = _get(location, headers={"Range": "bytes=-4"})
    assert status == 206 and body == weights.data()[-4:]
    status, headers, _ = _get(location, headers={"Range": f"bytes={10**9}-"})
    assert status == 416 and headers["Content-Range"] == f"bytes */{weights.size}"
    status, headers, body = _get(location)
    assert status == 200 and body == weights.data()
    assert headers["ETag"] == f'"{weights.sha256}"'


def test_hf_hub_download_fetches_the_fixture_bytes(server, hf, tmp_path):
    from huggingface_hub import hf_hub_download

    repo = server.repos[hf.REFERENCE_REPO]
    weights = next(f for f in repo.files.values() if f.lfs)
    path = hf_hub_download(
        repo.id, weights.path, cache_dir=tmp_path, endpoint=server.base_url, token=False
    )
    assert Path(path).read_bytes() == weights.data()
    assert repo.sha in path  # the snapshot folder is the commit


def test_hf_file_system_get_file_reads_by_ranges(server, hf, tmp_path):
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(endpoint=server.base_url, token=False)
    repo = server.repos[hf.VISION_REPO]
    for f in repo.files.values():
        target = tmp_path / f.path
        fs.get_file(f"{repo.id}/{f.path}", str(target))
        assert target.read_bytes() == f.data()


def test_the_e5_snapshot_download_fetches_the_seven_files(server, hf, tmp_path):
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    from src.ingestion.embedding_model import REQUIRED_FILES

    snapshot_download(
        hf.E5_REPO,
        cache_dir=tmp_path,
        allow_patterns=list(REQUIRED_FILES),
        endpoint=server.base_url,
        token=False,
    )
    for name in REQUIRED_FILES:
        assert isinstance(try_to_load_from_cache(hf.E5_REPO, name, cache_dir=tmp_path), str), name


# ── Errors ─────────────────────────────────────────────────────────────────


def test_an_unknown_repository_answers_like_the_hub(api, server):
    from huggingface_hub.errors import RepositoryNotFoundError

    status, headers, body = _get(f"{server.base_url}/api/models/nobody/nothing")
    assert status == 401
    assert headers["X-Error-Message"] == "Invalid username or password."
    assert json.loads(body) == {"error": "Invalid username or password."}
    with pytest.raises(RepositoryNotFoundError):
        api.model_info("nobody/nothing")
    status, _, _ = _get(f"{server.base_url}/nobody/nothing/resolve/main/config.json")
    assert status == 401


def test_a_missing_file_is_entry_not_found(api, server, hf):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    status, headers, _ = _get(
        f"{server.base_url}/{hf.REFERENCE_REPO}/resolve/main/generation_config.json",
        method="HEAD",
    )
    assert status == 404 and headers["X-Error-Code"] == "EntryNotFound"
    assert headers["X-Repo-Commit"] == server.repos[hf.REFERENCE_REPO].sha
    with pytest.raises(EntryNotFoundError):
        hf_hub_download(
            hf.REFERENCE_REPO, "generation_config.json", endpoint=server.base_url, token=False
        )


def test_an_unknown_route_is_a_404_and_a_journal_line(server, control):
    status, _, _ = _get(f"{server.base_url}/api/spaces/whatever")
    assert status == 404
    status, _, _ = _get(f"{server.base_url}/api/models/{'a/b'}", method="PUT", data=b"{}")
    assert status == 404
    unknown = [r for r in _journal(control) if r["event"] == "unknown_route"]
    assert {"method": "GET", "path": "/api/spaces/whatever"}.items() <= unknown[-2].items()
    assert unknown[-1]["method"] == "PUT"


def test_the_agent_harness_registry_is_served_empty(server):
    status, _, body = _get(f"{server.base_url}/api/agent-harnesses")
    assert status == 200 and json.loads(body) == {"standardEnvVars": [], "harnesses": {}}


# ── 429, hold, journal ─────────────────────────────────────────────────────


def test_the_rate_limited_repository_answers_429_then_serves(server, hf, control):
    repo = server.repos[hf.RATE_LIMITED_REPO]
    weights = next(f for f in repo.files.values() if f.lfs)
    url = f"{server.base_url}/{repo.id}/resolve/main/{weights.path}"
    status, headers, _ = _get(url)
    assert status == 429
    assert headers["Retry-After"] == "1" and "r=0" in headers["RateLimit"]
    status, _, _ = _get(url)
    assert status == 302
    limited = [r for r in _journal(control) if r["event"] == "request" and r["status"] == 429]
    assert limited and limited[-1]["path"].endswith(weights.path)


def test_the_download_path_recovers_from_the_429(hf, tmp_path, control):
    # The model download reads by ranges through HfFileSystem (GET /resolve):
    # huggingface_hub's backoff waits out the announced reset and retries.
    from huggingface_hub import HfFileSystem

    config = hf.Config(fixtures_dir=tmp_path / "f", rate_limited_requests=2, control_dir=control)
    mock = hf.make_server(config)
    threading.Thread(target=mock.serve_forever, daemon=True).start()
    try:
        repo = mock.repos[hf.RATE_LIMITED_REPO]
        weights = next(f for f in repo.files.values() if f.lfs)
        fs = HfFileSystem(endpoint=mock.base_url, token=False)
        started = time.monotonic()
        fs.get_file(f"{repo.id}/{weights.path}", str(tmp_path / "w.gguf"))
        assert (tmp_path / "w.gguf").read_bytes() == weights.data()
        # Two 429s, each announcing a reset of 1 s, which the client waits
        # out (plus its own second).
        assert time.monotonic() - started >= 2 * hf.RATE_LIMIT_RESET_S
    finally:
        mock.shutdown()
        mock.server_close()


def test_a_slow_transfer_holds_its_second_range_until_released(server, hf, control):
    repo = server.repos[hf.SLOW_REPO]
    weights = next(f for f in repo.files.values() if f.lfs)
    _, headers, _ = _get(f"{server.base_url}/{repo.id}/resolve/main/{weights.path}", method="HEAD")
    location = headers["Location"]
    # The first range is served at once: a transfer starts.
    status, _, body = _get(location, headers={"Range": "bytes=0-1023"})
    assert status == 206 and len(body) == 1024
    held = Path(control) / f"held-{hf.SLOW_HOLD_TOKEN}"
    answer = {}
    thread = threading.Thread(
        target=lambda: answer.update(
            zip(("status", "headers", "body"), _get(location, headers={"Range": "bytes=1024-2047"}))
        )
    )
    thread.start()
    deadline = time.monotonic() + 10
    while not held.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    hold = json.loads(held.read_text())
    assert hold["token"] == hf.SLOW_HOLD_TOKEN and len(hold["request"]) == 32
    assert not answer  # held
    (Path(control) / f"release-{hf.SLOW_HOLD_TOKEN}").write_text("go")
    thread.join(timeout=10)
    assert answer["status"] == 206 and answer["body"] == weights.data()[1024:2048]
    assert not held.exists() and not (Path(control) / f"release-{hf.SLOW_HOLD_TOKEN}").exists()
    states = [
        r["state"]
        for r in _journal(control)
        if r["event"] == "hold" and r["request"] == hold["request"]
    ]
    assert states == ["held", "released"]


def test_a_held_transfer_whose_client_leaves_is_closed(server, hf, control):
    import socket

    repo = server.repos[hf.SLOW_REPO]
    weights = next(f for f in repo.files.values() if f.lfs)
    _, headers, _ = _get(f"{server.base_url}/{repo.id}/resolve/main/{weights.path}", method="HEAD")
    path = headers["Location"][len(server.base_url) :]
    held = Path(control) / f"held-{hf.SLOW_HOLD_TOKEN}"
    _get(headers["Location"], headers={"Range": "bytes=0-99"})  # a transfer starts
    with socket.create_connection(("127.0.0.1", server.server_address[1])) as sock:
        sock.sendall(
            f"GET {path} HTTP/1.1\r\nHost: x\r\nRange: bytes=100-200\r\n\r\n".encode("ascii")
        )
        deadline = time.monotonic() + 10
        while not held.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        request = json.loads(held.read_text())["request"]
    deadline = time.monotonic() + 10
    while held.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not held.exists()
    states = [r["state"] for r in _journal(control) if r.get("request") == request]
    assert states == ["held", "closed"]


def _slow_location(server, hf):
    repo = server.repos[hf.SLOW_REPO]
    weights = next(f for f in repo.files.values() if f.lfs)
    _, headers, _ = _get(f"{server.base_url}/{repo.id}/resolve/main/{weights.path}", method="HEAD")
    return headers["Location"], weights


def _wait_for(predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def test_a_hold_longer_than_the_clients_read_timeout_completes_after_release(server, hf, control):
    # huggingface_hub reads with a 10 s timeout: a hold that sent nothing for
    # that long would make it give up and retry. While held, the mock trickles
    # the range's bytes, so a client with a 3 s read timeout held for 10 s
    # still gets the whole range once released.
    import httpx2

    location, weights = _slow_location(server, hf)
    _get(location, headers={"Range": "bytes=0-1023"})  # a transfer starts
    held = Path(control) / f"held-{hf.SLOW_HOLD_TOKEN}"
    release = Path(control) / f"release-{hf.SLOW_HOLD_TOKEN}"
    answer = {}

    def fetch():
        with httpx2.Client(timeout=httpx2.Timeout(3.0)) as client:
            response = client.get(location, headers={"Range": "bytes=1024-9999"})
            answer.update(status=response.status_code, body=response.content)

    thread = threading.Thread(target=fetch)
    thread.start()
    _wait_for(held.exists)
    time.sleep(10)
    assert not answer  # still held, and the client has not timed out
    release.write_text("go")
    thread.join(timeout=15)
    assert answer["status"] == 206 and answer["body"] == weights.data()[1024:10000]


def test_a_release_written_between_a_closed_hold_and_its_retry_is_honoured(server, hf, control):
    import socket

    location, weights = _slow_location(server, hf)
    path = location[len(server.base_url) :]
    _get(location, headers={"Range": "bytes=0-99"})
    held = Path(control) / f"held-{hf.SLOW_HOLD_TOKEN}"
    with socket.create_connection(("127.0.0.1", server.server_address[1])) as sock:
        sock.sendall(
            f"GET {path} HTTP/1.1\r\nHost: x\r\nRange: bytes=100-199\r\n\r\n".encode("ascii")
        )
        _wait_for(held.exists)
        request = json.loads(held.read_text())["request"]
    _wait_for(lambda: not held.exists())
    _wait_for(
        lambda: [r["state"] for r in _journal(control) if r.get("request") == request]
        == ["held", "closed"]
    )
    # The test released the transfer while the client was reconnecting: the
    # retry of the same range takes that release instead of erasing it.
    (Path(control) / f"release-{hf.SLOW_HOLD_TOKEN}").write_text("go")
    started = time.monotonic()
    status, _, body = _get(location, headers={"Range": "bytes=100-199"})
    assert status == 206 and body == weights.data()[100:200]
    assert time.monotonic() - started < 5


def test_only_the_first_range_past_zero_of_a_transfer_holds(server, hf, control):
    location, weights = _slow_location(server, hf)
    _get(location, headers={"Range": "bytes=0-99"})
    held = Path(control) / f"held-{hf.SLOW_HOLD_TOKEN}"
    answer = {}
    thread = threading.Thread(
        target=lambda: answer.update(
            zip(("status", "headers", "body"), _get(location, headers={"Range": "bytes=100-199"}))
        )
    )
    thread.start()
    _wait_for(held.exists)
    # Another range of the same transfer (a third read) is served at once.
    status, _, body = _get(location, headers={"Range": "bytes=5000-5099"})
    assert status == 206 and body == weights.data()[5000:5100]
    (Path(control) / f"release-{hf.SLOW_HOLD_TOKEN}").write_text("go")
    thread.join(timeout=15)
    assert answer["status"] == 206
    # Once released, the transfer holds nothing more.
    status, _, _ = _get(location, headers={"Range": "bytes=100-199"})
    assert status == 206


def test_the_journal_is_ndjson_of_the_hf_mock_and_holds_no_credential(server, hf, control):
    secret = "hf_" + "s3cr3t" * 6
    _get(
        f"{server.base_url}/api/models/{hf.REFERENCE_REPO}",
        headers={"Authorization": f"Bearer {secret}"},
    )
    records = _journal(control)
    assert records[0]["event"] == "start" and records[0]["port"] == server.server_address[1]
    assert all(r["mock"] == "hf" and isinstance(r["t"], float) for r in records)
    requests = [r for r in records if r["event"] == "request"]
    assert {"method", "path", "status"} <= set(requests[-1])
    for path in Path(control).glob("journal-hf-*.ndjson"):
        assert secret not in path.read_text(encoding="utf-8")


# ── The process ────────────────────────────────────────────────────────────


def test_the_command_line_writes_its_port_and_serves(tmp_path):
    port_file = tmp_path / "port"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(HF_MOCK_SERVER),
            "--port",
            "0",
            "--port-file",
            str(port_file),
            "--fixtures-dir",
            str(tmp_path / "fixtures"),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 60
        while not port_file.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, proc.stderr.read()
            time.sleep(0.1)
        port = int(port_file.read_text())
        status, _, body = _get(f"http://127.0.0.1:{port}/api/agent-harnesses")
        assert status == 200 and json.loads(body)["harnesses"] == {}
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_an_unknown_command_line_flag_exits_2(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(HF_MOCK_SERVER), "--fixtures-dir", str(tmp_path), "--nope"],
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 2


def test_the_mock_uses_the_standard_library_only():
    import ast

    stdlib = set(sys.stdlib_module_names)
    tree = ast.parse(HF_MOCK_SERVER.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module]
        else:
            continue
        for name in names:
            assert name.split(".")[0] in stdlib | {"__future__"}, name


def test_the_e2e_helper_names_the_repositories_the_mock_serves(hf):
    # frontend/e2e/helpers/hfFixtures.js names the repositories the specs
    # download, with what Erudi must read from each: held to the mock here.
    text = (MOCK_DIR.parents[1] / "frontend" / "e2e" / "helpers" / "hfFixtures.js").read_text(
        encoding="utf-8"
    )
    for name in (
        "REFERENCE_REPO",
        "MISTRAL_REPO",
        "VISION_REPO",
        "SLOW_REPO",
        "RATE_LIMITED_REPO",
        "MLX_REPO",
        "MLX_MISTRAL_REPO",
        "MLX_VISION_REPO",
        "MLX_SLOW_REPO",
        "MLX_RATE_LIMITED_REPO",
        "MLX_ONE_IMAGE_REPO",
    ):
        assert f'link: "{getattr(hf, name)}"' in text, name
    assert f'"{hf.SLOW_HOLD_TOKEN}"' in text
    assert f"{hf.SLOW_SIZE}" in text


def test_the_journal_never_records_a_query_value_named_like_a_token(server, control):
    _get(f"{server.base_url}/api/models?search=fixture&token=abc123secret")
    for path in Path(control).glob("journal-hf-*.ndjson"):
        assert "abc123secret" not in path.read_text(encoding="utf-8")


def test_the_commit_ids_are_stable_across_builds(hf, tmp_path):
    first = {r.id: r.sha for r in hf.build_repos(tmp_path / "a").values()}
    second = {r.id: r.sha for r in hf.build_repos(tmp_path / "b").values()}
    assert first == second
    assert hashlib.sha1(b"").hexdigest() not in first.values()


def test_the_printed_request_line_redacts_credentials(server, capsys):
    _get(f"{server.base_url}/api/models?search=fixture&token=abc123secret")
    err = capsys.readouterr().err
    assert "search=fixture" in err and "abc123secret" not in err
