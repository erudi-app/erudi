"""Provisioning through the app's own download path (`--via download`).

The catalog row is downloaded the way a user downloads it (`POST
/erudi/llms/<id>/download`, then the job polled): the app creates the row,
finalizes it and computes its capabilities (`supports_tools`,
`supports_tools_wire`, `supports_vision`), which no other path does (the PUT
of the pinned path computes none, and the startup backfill only the wire
column). The bytes it downloaded are then checked against the pins:

- the same bytes: the row stays as the app made it, a user's state exactly;
- other bytes (the repository moved on since the pin): the drift is recorded,
  the pinned files are fetched and the row is pointed at them, keeping the
  capabilities the app computed;
- a failed download is INFRA for the network classes the app reports
  (`offline`, `rate_limited`, `hub_unavailable`), a defect otherwise.
"""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.quality._fake_hub import FakeHub, sha256
from tests.quality.session.api import BackendApi
from tests.quality.session.provision import (
    AppDownloadFailed,
    CatalogRowMissing,
    InfraError,
    capability_problems,
    download_through_app,
    load_model_specs,
    pinned_dir,
)

REPO = "Qwen/Qwen3-1.7B-GGUF"
REVISION = "90862c4b9d2787eaed51d12237eafdfe7c5f6077"
WEIGHTS = b"GGUF" + bytes(range(256)) * 4
CONFIG = b'{"model_type": "qwen3"}\n'


def git_blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def spec(**changes):
    entry = {
        "key": "qwen3-1.7b",
        "repo": REPO,
        "revision": REVISION,
        "files": [
            {"name": "Qwen3-1.7B-Q8_0.gguf", "sha256": sha256(WEIGHTS), "size": len(WEIGHTS)},
            {"name": "config.json", "git_blob": git_blob(CONFIG), "size": len(CONFIG)},
        ],
        "params_b": 1.7,
        "capabilities": ["thinking", "tools"],
        "catalog_link": REPO,
        "family": "qwen3",
        "legs": ["ubuntu-cpu"],
        "profiles": ["default"],
    }
    entry.update(changes)
    return load_model_specs({"schema": 1, "models": [entry]})[entry["key"]]


class FakeApp:
    """The llms routes of the download path, over a list of rows."""

    def __init__(self, root: Path, *, files=None, fail=None, polls=2, capability_polls=1):
        self.root = root
        self.files = {"Qwen3-1.7B-Q8_0.gguf": WEIGHTS, "config.json": CONFIG}
        self.files.update(files or {})
        self.fail = fail  # an error_code: the job fails with it
        self.polls_left = polls
        self.capability_polls = capability_polls
        self.rows = [
            {"id": 3, "name": "Qwen3 1.7B", "local": 0, "link": REPO, "is_attached_to_kb": False},
            {"id": 4, "name": "Other", "local": 0, "link": "org/x", "is_attached_to_kb": False},
        ]
        self.requests = []
        app = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _row(self, row_id):
                return next((r for r in app.rows if r["id"] == row_id), None)

            def do_GET(self):
                app.requests.append(("GET", self.path))
                if self.path == "/erudi/llms/":
                    return self._send(200, app.rows)
                if self.path == "/erudi/llms/downloads/77/status":
                    if app.polls_left > 0:
                        app.polls_left -= 1
                        return self._send(200, {"id": 77, "status": "running"})
                    if app.fail:
                        return self._send(
                            200,
                            {
                                "id": 77,
                                "status": "failed",
                                "error_code": app.fail,
                                "error_message": "it failed",
                            },
                        )
                    app.finish()
                    return self._send(200, {"id": 77, "status": "completed", "local_model_id": 20})
                row = self._row(int(self.path.rsplit("/", 1)[-1]))
                if row is None:
                    return self._send(404, {"detail": "not found"})
                if row["id"] == 20 and app.capability_polls > 0:
                    app.capability_polls -= 1
                    return self._send(
                        200, {**row, "supports_tools": None, "supports_tools_wire": None}
                    )
                return self._send(200, row)

            def do_POST(self):
                app.requests.append(("POST", self.path))
                if self.path == "/erudi/llms/3/download":
                    return self._send(200, {"id": 77, "status": "pending", "local_model_id": 20})
                return self._send(404, {"detail": "not found"})

            def do_PUT(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                app.requests.append(("PUT", self.path, body))
                row = self._row(int(self.path.rsplit("/", 1)[-1]))
                row.update(body)
                return self._send(200, row)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.api = BackendApi(f"http://127.0.0.1:{self._server.server_address[1]}")

    def finish(self):
        folder = self.root / "data" / "models" / "20"
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in self.files.items():
            (folder / name).write_bytes(data)
        self.rows.append(
            {
                "id": 20,
                "name": "Qwen3 1.7B",
                "local": 1,
                "link": str(folder),
                "is_attached_to_kb": False,
                "supports_tools": True,
                "supports_tools_wire": True,
                "supports_vision": False,
            }
        )

    def close(self):
        self._server.shutdown()
        self._server.server_close()


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def run(app, root, hub_url="http://127.0.0.1:9", **kw):
    clock = Clock()
    return download_through_app(
        app.api, spec(**kw), root, hub_url, sleep=clock.sleep, clock=clock, retries=0
    )


@pytest.fixture
def root(tmp_path):
    return tmp_path / "root"


@pytest.mark.unit
def test_the_app_downloads_the_catalog_row_and_the_bytes_are_the_pinned_ones(root):
    app = FakeApp(root)
    try:
        outcome = run(app, root)
    finally:
        app.close()
    assert ("POST", "/erudi/llms/3/download") in app.requests
    assert outcome.row["id"] == 20
    assert outcome.folder == root / "data" / "models" / "20"
    assert outcome.drift == []
    assert not any(r[0] == "PUT" for r in app.requests), "a user's row is left as the app made it"
    assert not pinned_dir(root, "qwen3-1.7b").exists()


@pytest.mark.unit
def test_the_capabilities_are_read_once_the_app_has_computed_them(root):
    app = FakeApp(root, capability_polls=3)
    try:
        outcome = run(app, root)
    finally:
        app.close()
    assert outcome.row["supports_tools"] is True
    assert outcome.row["supports_tools_wire"] is True


@pytest.mark.unit
def test_bytes_that_moved_on_are_replaced_by_the_pinned_ones(root):
    newer = b"GGUF newer upload"
    app = FakeApp(root, files={"Qwen3-1.7B-Q8_0.gguf": newer})
    hub = FakeHub(
        {
            f"{REPO}/resolve/{REVISION}/Qwen3-1.7B-Q8_0.gguf": WEIGHTS,
            f"{REPO}/resolve/{REVISION}/config.json": CONFIG,
        }
    )
    try:
        with hub:
            outcome = run(app, root, hub.url)
    finally:
        app.close()
    assert outcome.drift == ["Qwen3-1.7B-Q8_0.gguf"]
    folder = pinned_dir(root, "qwen3-1.7b")
    assert outcome.folder == folder
    assert (folder / "Qwen3-1.7B-Q8_0.gguf").read_bytes() == WEIGHTS
    (put,) = [r for r in app.requests if r[0] == "PUT"]
    assert put[1] == "/erudi/llms/20"
    assert put[2] == {"name": "Qwen3 1.7B", "local": 1, "link": str(folder)}
    assert outcome.row["supports_tools_wire"] is True, "the app's verdicts are kept"


@pytest.mark.unit
@pytest.mark.parametrize("code", ["offline", "rate_limited", "hub_unavailable"])
def test_a_download_the_network_failed_is_infra(root, code):
    app = FakeApp(root, fail=code)
    try:
        with pytest.raises(InfraError, match=code):
            run(app, root)
    finally:
        app.close()


@pytest.mark.unit
@pytest.mark.parametrize("code", ["not_found", "disk_full", None])
def test_any_other_failed_download_is_a_defect(root, code):
    app = FakeApp(root, fail=code or "unknown")
    try:
        with pytest.raises(AppDownloadFailed):
            run(app, root)
    finally:
        app.close()


@pytest.mark.unit
def test_a_download_that_never_ends_is_a_defect(root):
    app = FakeApp(root, polls=10**6)
    try:
        with pytest.raises(AppDownloadFailed, match="did not end"):
            run(app, root)
    finally:
        app.close()


@pytest.mark.unit
def test_a_repository_absent_from_the_catalog_is_refused(root):
    app = FakeApp(root)
    try:
        with pytest.raises(CatalogRowMissing):
            run(app, root, catalog_link="org/Absent-GGUF", repo="org/Absent-GGUF")
    finally:
        app.close()
    assert not any(r[0] == "POST" for r in app.requests)


@pytest.mark.unit
def test_a_declared_capability_the_app_does_not_grant_is_named():
    tools = spec()
    granted = {"supports_tools": True, "supports_tools_wire": True, "supports_vision": False}
    assert capability_problems(tools, granted) == []
    assert "tools" in capability_problems(tools, {**granted, "supports_tools_wire": None})[0]
    assert "tools" in capability_problems(tools, {**granted, "supports_tools": False})[0]
    vision = spec(capabilities=["vision"])
    assert "vision" in capability_problems(vision, granted)[0]
    # A capability the app grants and the matrix does not declare is no fault:
    # the model is simply not given the scenarios that need it.
    plain = spec(capabilities=[])
    assert capability_problems(plain, {**granted, "supports_vision": True}) == []


@pytest.mark.unit
def test_a_non_lfs_file_is_pinned_by_its_git_blob(tmp_path):
    from tests.quality.session.provision import fetch_pinned

    hub = FakeHub(
        {
            f"{REPO}/resolve/{REVISION}/Qwen3-1.7B-Q8_0.gguf": WEIGHTS,
            f"{REPO}/resolve/{REVISION}/config.json": CONFIG,
        }
    )
    with hub:
        folder = fetch_pinned(spec(), tmp_path / "root", hub.url, sleep=lambda s: None)
    assert (folder / "config.json").read_bytes() == CONFIG
    wrong = spec(
        files=[{"name": "config.json", "git_blob": "0" * 40, "size": len(CONFIG)}],
    )
    from tests.quality.session.provision import PinnedWeightsInvalid

    with FakeHub({f"{REPO}/resolve/{REVISION}/config.json": CONFIG}) as hub:
        with pytest.raises(PinnedWeightsInvalid, match="git blob"):
            fetch_pinned(wrong, tmp_path / "other", hub.url, sleep=lambda s: None)


@pytest.mark.unit
@pytest.mark.parametrize(
    "file, fault",
    [
        ({"name": "c.json", "size": 3}, "sha256 or git_blob"),
        ({"name": "c.json", "sha256": "0" * 64, "git_blob": "0" * 40}, "sha256 or git_blob"),
        ({"name": "c.json", "git_blob": "abc"}, "git_blob"),
    ],
)
def test_a_file_names_exactly_one_content_pin(file, fault):
    from tests.quality.session.provision import ModelSpecError

    with pytest.raises(ModelSpecError, match=fault):
        spec(files=[file])


@pytest.mark.unit
@pytest.mark.parametrize(
    "changes, fault",
    [
        ({"legs": ["linux-cuda"]}, "legs"),
        ({"legs": []}, "legs"),
        ({"profiles": ["fast"]}, "profiles"),
        ({"family": ""}, "family"),
    ],
)
def test_the_matrix_keys_are_validated(changes, fault):
    from tests.quality.session.provision import ModelSpecError

    with pytest.raises(ModelSpecError, match=fault):
        spec(**changes)
