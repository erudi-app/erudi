"""The pinned provisioning of a gate model: each file downloaded at its pinned
revision and checked against its sha256, the weights kept OUTSIDE the
backend's models folder (`<root>/data/models`, which the backend empties of
every folder that is not a ready row's id at each start), then a catalog row
switched to ready on that folder.

- a sha256 that does not match is a defect (GATE_RED), never retried;
- the network or a 5xx / 429 of the hub, after the retries, is INFRA;
- a body cut short is INFRA too (a transfer cut, not a wrong file);
- weights already in place with the right sha256 are not downloaded again.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler

import pytest

from tests.quality._fake_hub import FakeHub, sha256
from tests.quality.session.api import BackendApi
from tests.quality.session.provision import (
    CatalogRowMissing,
    InfraError,
    ModelSpecError,
    PinnedWeightsInvalid,
    fetch_pinned,
    flip_catalog_row,
    load_model_specs,
    pinned_dir,
)
from tests._helpers import LoopbackThreadingHTTPServer

REPO = "Qwen/Qwen3-0.6B-GGUF"
REVISION = "23749fefcc72300e3a2ad315e1317431b06b590a"
WEIGHTS = b"GGUF" + bytes(range(256)) * 8
MMPROJ = b"GGUF-mmproj" + bytes(64)


def _spec(files=None, **changes):
    entry = {
        "key": "qwen3-0.6b",
        "repo": REPO,
        "revision": REVISION,
        "files": files
        or [
            {"name": "Qwen3-0.6B-Q8_0.gguf", "sha256": sha256(WEIGHTS), "size": len(WEIGHTS)},
            {"name": "mmproj-Qwen3-0.6B-f16.gguf", "sha256": sha256(MMPROJ)},
        ],
        "params_b": 0.6,
        "capabilities": ["thinking"],
        "catalog_link": REPO,
    }
    entry.update(changes)
    return load_model_specs({"schema": 1, "models": [entry]})["qwen3-0.6b"]


def _hub():
    return FakeHub(
        {
            f"{REPO}/resolve/{REVISION}/Qwen3-0.6B-Q8_0.gguf": WEIGHTS,
            f"{REPO}/resolve/{REVISION}/mmproj-Qwen3-0.6B-f16.gguf": MMPROJ,
        }
    )


def _no_sleep(_seconds):
    pass


@pytest.mark.unit
def test_the_weights_land_outside_the_backend_models_folder(tmp_path):
    root = tmp_path / "root"
    with _hub() as hub:
        folder = fetch_pinned(_spec(), root, hub.url, sleep=_no_sleep)
    assert folder == pinned_dir(root, "qwen3-0.6b")
    assert (folder / "Qwen3-0.6B-Q8_0.gguf").read_bytes() == WEIGHTS
    assert (folder / "mmproj-Qwen3-0.6B-f16.gguf").read_bytes() == MMPROJ
    models = root / "data" / "models"
    assert models not in folder.parents and folder != models
    assert sorted(p.name for p in folder.iterdir()) == [
        "Qwen3-0.6B-Q8_0.gguf",
        "mmproj-Qwen3-0.6B-f16.gguf",
    ]


@pytest.mark.unit
def test_a_wrong_sha256_is_a_defect_and_leaves_no_file(tmp_path):
    root = tmp_path / "root"
    files = [{"name": "Qwen3-0.6B-Q8_0.gguf", "sha256": "0" * 64}]
    with _hub() as hub, pytest.raises(PinnedWeightsInvalid) as caught:
        fetch_pinned(_spec(files=files), root, hub.url, sleep=_no_sleep)
    assert "Qwen3-0.6B-Q8_0.gguf" in str(caught.value)
    folder = pinned_dir(root, "qwen3-0.6b")
    assert not folder.exists() or not any(folder.rglob("*"))


@pytest.mark.unit
def test_a_wrong_sha256_is_not_retried(tmp_path):
    files = [{"name": "Qwen3-0.6B-Q8_0.gguf", "sha256": "0" * 64}]
    with _hub() as hub:
        with pytest.raises(PinnedWeightsInvalid):
            fetch_pinned(_spec(files=files), tmp_path / "root", hub.url, sleep=_no_sleep)
        assert len(hub.requests) == 1


@pytest.mark.unit
def test_a_size_that_does_not_match_is_a_defect(tmp_path):
    files = [{"name": "Qwen3-0.6B-Q8_0.gguf", "sha256": sha256(WEIGHTS), "size": 3}]
    with _hub() as hub, pytest.raises(PinnedWeightsInvalid):
        fetch_pinned(_spec(files=files), tmp_path / "root", hub.url, sleep=_no_sleep)


@pytest.mark.unit
@pytest.mark.parametrize("status", [503, 429])
def test_a_hub_that_keeps_failing_is_infra(tmp_path, status):
    with _hub() as hub:
        hub.failures, hub.status = 100, status
        with pytest.raises(InfraError) as caught:
            fetch_pinned(_spec(), tmp_path / "root", hub.url, retries=2, sleep=_no_sleep)
        assert len(hub.requests) == 3  # the first try and two retries
    assert str(status) in str(caught.value)


@pytest.mark.unit
def test_a_transient_failure_is_retried(tmp_path):
    with _hub() as hub:
        hub.failures = 1
        folder = fetch_pinned(_spec(), tmp_path / "root", hub.url, retries=2, sleep=_no_sleep)
    assert (folder / "Qwen3-0.6B-Q8_0.gguf").read_bytes() == WEIGHTS


@pytest.mark.unit
def test_a_body_cut_short_is_infra(tmp_path):
    with _hub() as hub:
        hub.truncate = True
        with pytest.raises(InfraError):
            fetch_pinned(_spec(), tmp_path / "root", hub.url, retries=1, sleep=_no_sleep)


@pytest.mark.unit
def test_a_missing_file_on_the_hub_is_a_defect(tmp_path):
    files = [{"name": "absent.gguf", "sha256": "0" * 64}]
    with _hub() as hub, pytest.raises(PinnedWeightsInvalid):
        fetch_pinned(_spec(files=files), tmp_path / "root", hub.url, sleep=_no_sleep)


@pytest.mark.unit
def test_an_unreachable_hub_is_infra(tmp_path):
    with _hub() as hub:
        url = hub.url
    with pytest.raises(InfraError):
        fetch_pinned(_spec(), tmp_path / "root", url, retries=0, sleep=_no_sleep)


@pytest.mark.unit
def test_weights_already_in_place_are_not_downloaded_again(tmp_path):
    root = tmp_path / "root"
    with _hub() as hub:
        fetch_pinned(_spec(), root, hub.url, sleep=_no_sleep)
        first = len(hub.requests)
        fetch_pinned(_spec(), root, hub.url, sleep=_no_sleep)
        assert len(hub.requests) == first


@pytest.mark.unit
def test_a_corrupted_local_copy_is_downloaded_again(tmp_path):
    root = tmp_path / "root"
    with _hub() as hub:
        folder = fetch_pinned(_spec(), root, hub.url, sleep=_no_sleep)
        (folder / "Qwen3-0.6B-Q8_0.gguf").write_bytes(b"GGUF corrupted")
        fetch_pinned(_spec(), root, hub.url, sleep=_no_sleep)
    assert (folder / "Qwen3-0.6B-Q8_0.gguf").read_bytes() == WEIGHTS


@pytest.mark.unit
@pytest.mark.parametrize(
    "changes, fault",
    [
        ({"revision": "main"}, "revision"),
        ({"revision": "23749fefcc72"}, "revision"),  # a short hash is not a pin
        ({"catalog_link": None}, "catalog_link"),
        ({"files": [{"name": "../escape.gguf", "sha256": "0" * 64}]}, "name"),
        ({"files": [{"name": "w.gguf", "sha256": "abc"}]}, "sha256"),
        ({"capabilities": ["telepathy"]}, "capabilities"),
        ({"params_b": 0}, "params_b"),
        ({"key": "Not A Key"}, "key"),
        ({"extra": 1}, "unknown"),
    ],
)
def test_a_malformed_model_entry_is_refused(changes, fault):
    entry = {
        "key": "qwen3-0.6b",
        "repo": REPO,
        "revision": REVISION,
        "files": [{"name": "w.gguf", "sha256": "0" * 64}],
        "params_b": 0.6,
        "capabilities": [],
        "catalog_link": REPO,
    }
    entry.update(changes)
    entry = {k: v for k, v in entry.items() if v is not None}
    with pytest.raises(ModelSpecError) as caught:
        load_model_specs({"schema": 1, "models": [entry]})
    assert fault in str(caught.value)


class _FakeApi:
    """GET /erudi/llms/, GET and PUT /erudi/llms/<id>, over a list of rows."""

    def __init__(self, rows):
        self.rows = rows
        self.puts = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/erudi/llms/":
                    return self._send(200, api.rows)
                row_id = self.path.rsplit("/", 1)[-1]
                for row in api.rows:
                    if str(row["id"]) == row_id:
                        return self._send(200, row)
                return self._send(404, {"detail": "not found"})

            def do_PUT(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                row_id = int(self.path.rsplit("/", 1)[-1])
                api.puts.append((row_id, body))
                for row in api.rows:
                    if row["id"] == row_id:
                        row.update(body)
                        return self._send(200, row)
                return self._send(404, {"detail": "not found"})

        self._server = LoopbackThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self):
        self._server.shutdown()
        self._server.server_close()


def _rows():
    return [
        {"id": 7, "name": "Assistant", "local": 0, "link": "x", "is_attached_to_kb": True},
        {
            "id": 9,
            "name": "Other",
            "local": 0,
            "link": "org/Other-GGUF",
            "is_attached_to_kb": False,
        },
        {"id": 12, "name": "Qwen", "local": 0, "link": REPO, "is_attached_to_kb": False},
        {"id": 4, "name": "Mine", "local": 1, "link": "/somewhere", "is_attached_to_kb": False},
    ]


@pytest.mark.unit
def test_the_catalog_row_of_the_named_repository_is_switched_to_ready(tmp_path):
    api = _FakeApi(_rows())
    try:
        row = flip_catalog_row(BackendApi(api.url), _spec(), tmp_path / "w")
    finally:
        api.close()
    assert row["id"] == 12
    assert api.puts == [(12, {"name": "qwen3-0.6b", "local": 1, "link": str(tmp_path / "w")})]


@pytest.mark.unit
def test_the_lowest_catalog_row_is_never_taken_in_place_of_the_named_one(tmp_path):
    rows = [row for row in _rows() if row["link"] != REPO]
    api = _FakeApi(rows)
    try:
        with pytest.raises(CatalogRowMissing):
            flip_catalog_row(BackendApi(api.url), _spec(), tmp_path / "w")
    finally:
        api.close()
    assert api.puts == []


@pytest.mark.unit
def test_a_row_already_on_the_folder_is_reused(tmp_path):
    rows = _rows()
    rows[2].update(local=1, link=str(tmp_path / "w"))
    api = _FakeApi(rows)
    try:
        row = flip_catalog_row(BackendApi(api.url), _spec(), tmp_path / "w")
    finally:
        api.close()
    assert row["id"] == 12
    assert api.puts == []


@pytest.mark.unit
def test_a_named_repository_absent_from_the_catalog_is_refused(tmp_path):
    api = _FakeApi(_rows())
    try:
        with pytest.raises(CatalogRowMissing):
            flip_catalog_row(BackendApi(api.url), _spec(catalog_link="org/Absent"), tmp_path / "w")
    finally:
        api.close()
    assert api.puts == []
