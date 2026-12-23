"""Provisioning through the app's own download path (`--via download`).

The catalog row is downloaded the way a user downloads it (`POST
/erudi/llms/<id>/download`, then the job polled): the app creates the row,
finalizes it and computes its capabilities (`supports_tools`,
`supports_tools_wire`, `supports_vision`), which no other path does (the PUT
of the pinned path computes none, and the startup backfill only the wire
column). A by-link entry (`"via": "link"`) is downloaded the way a user downloads a
search hit (`POST /erudi/llms/download/huggingface`). The bytes it downloaded
are then checked against the pins:

- the pinned bytes: the row stays as the app made it, a user's state exactly;
- other bytes that are what the Hub serves now (the repository moved on since
  the pin): an upstream drift, recorded; the model is not played, since its row
  was finalized on bytes the gate never calibrated (no row mixes the app's
  verdicts on some bytes with other bytes);
- other bytes that are not what the Hub serves: the app's download is wrong,
  a defect;
- a failed download the app reports as the network's (`offline`,
  `rate_limited`, `hub_unavailable`) is asked again, twice; then INFRA only
  when the session's own probe of the Hub (huggingface.co, which the app uses)
  fails too: the app under test never decides INFRA by itself. Any other
  failure is a defect.
"""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler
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
from tests._helpers import LoopbackThreadingHTTPServer

REPO = "Qwen/Qwen3-1.7B-GGUF"
REVISION = "90862c4b9d2787eaed51d12237eafdfe7c5f6077"
WEIGHTS = b"GGUF" + bytes(range(256)) * 4
CONFIG = b'{"model_type": "qwen3"}\n'


def git_blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def hub_metadata(files, lfs=None):
    """`api/models/<repo>/revision/main?blobs=true`: what the Hub serves now.
    `lfs`: the names kept in LFS (default: all but the JSON files)."""
    siblings = []
    for name, data in files.items():
        in_lfs = (not name.endswith(".json")) if lfs is None else name in lfs
        if not in_lfs:
            siblings.append({"rfilename": name, "blobId": git_blob(data), "size": len(data)})
        else:
            siblings.append({"rfilename": name, "size": len(data), "lfs": {"sha256": sha256(data)}})
    return json.dumps({"sha": "f" * 40, "siblings": siblings}).encode()


def hub(*, head=None, reachable=True, lfs=None):
    """A Hub serving the pinned files, and `head` as what its main branch holds."""
    files = {
        f"{REPO}/resolve/{REVISION}/Qwen3-1.7B-Q8_0.gguf": WEIGHTS,
        f"{REPO}/resolve/{REVISION}/config.json": CONFIG,
        f"api/models/{REPO}": b'{"id": "x"}',
        f"api/models/{REPO}/revision/main?blobs=true": hub_metadata(
            head or {"Qwen3-1.7B-Q8_0.gguf": WEIGHTS, "config.json": CONFIG}, lfs
        ),
    }
    fake = FakeHub(files)
    if not reachable:
        fake.failures, fake.status = 10**6, 503
    return fake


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
        "via": "catalog",
    }
    entry.update(changes)
    return load_model_specs({"schema": 1, "models": [entry]})[entry["key"]]


class FakeApp:
    """The llms routes of the download path, over a list of rows."""

    def __init__(
        self, root: Path, *, files=None, fail=None, fail_times=10**6, polls=2, capability_polls=1
    ):
        self.root = root
        self.files = {"Qwen3-1.7B-Q8_0.gguf": WEIGHTS, "config.json": CONFIG}
        self.files.update(files or {})
        self.files = {k: v for k, v in self.files.items() if v is not None}
        self.fail = fail  # an error_code: the job fails with it ...
        self.fail_times = fail_times  # ... this many times, then it succeeds
        self.polls_left = polls
        self.polls = polls
        self.downloads = 0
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
                if self.path.startswith("/erudi/llms/search/huggingface?"):
                    hit = {
                        "link": REPO,
                        "name": "Qwen3 1.7B GGUF",
                        "type": "qwen3",
                        "param_size": 1.7,
                        "category": "general",
                        "quantized": True,
                        "published_at": "2025-04-28",
                        "downloads": 10,
                    }
                    return self._send(200, [{**hit, "link": "org/other"}, hit])
                if self.path == "/erudi/llms/downloads/77/status":
                    if app.polls_left > 0:
                        app.polls_left -= 1
                        return self._send(200, {"id": 77, "status": "running"})
                    if app.fail and app.downloads <= app.fail_times:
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
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                app.requests.append(("POST", self.path, body))
                app.polls_left = app.polls if app.downloads else app.polls_left
                app.downloads += 1
                if self.path in ("/erudi/llms/3/download", "/erudi/llms/download/huggingface"):
                    return self._send(200, {"id": 77, "status": "pending", "local_model_id": 20})
                return self._send(404, {"detail": "not found"})

            def do_PUT(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                app.requests.append(("PUT", self.path, body))
                row = self._row(int(self.path.rsplit("/", 1)[-1]))
                row.update(body)
                return self._send(200, row)

        self._server = LoopbackThreadingHTTPServer(("127.0.0.1", 0), Handler)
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


LISTING = ["Qwen3-1.7B-Q8_0.gguf", "config.json"]


def run(app, root, app_hub="http://127.0.0.1:9", *, probe=None, listing=LISTING, **kw):
    """`app_hub` stands for huggingface.co (the app's Hub: its metadata, and
    what the probe asks); `probe` replaces the probe (None: never called)."""
    clock = Clock()

    def no_probe(spec, hub_url):
        raise AssertionError("the Hub was probed")

    return download_through_app(
        app.api,
        spec(**kw),
        root,
        "http://127.0.0.1:9",
        sleep=clock.sleep,
        clock=clock,
        retries=2,
        listing=listing,
        app_hub=app_hub,
        probe=probe or no_probe,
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
    assert ("POST", "/erudi/llms/3/download", None) in app.requests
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
def test_bytes_the_hub_serves_now_but_not_the_pinned_ones_are_an_upstream_drift(root):
    newer = b"GGUF newer upload"
    app = FakeApp(root, files={"Qwen3-1.7B-Q8_0.gguf": newer})
    try:
        with hub(head={"Qwen3-1.7B-Q8_0.gguf": newer, "config.json": CONFIG}) as fake:
            outcome = run(app, root, fake.url)
    finally:
        app.close()
    assert outcome.drift == ["Qwen3-1.7B-Q8_0.gguf"]
    assert not any(r[0] == "PUT" for r in app.requests), "never a row on bytes it was not made on"
    assert not pinned_dir(root, "qwen3-1.7b").exists(), "the drifted model is not played"


@pytest.mark.unit
def test_a_pinned_file_gone_with_a_new_listing_is_an_upstream_drift(root):
    """The repository's listing changed (a new preferred quant, the pinned file
    removed): the app picks another file, the pinned one is absent. D1b."""
    app = FakeApp(root, files={"Qwen3-1.7B-Q8_0.gguf": None, "Qwen3-1.7B-Q4_K_M.gguf": WEIGHTS})
    head = {"Qwen3-1.7B-Q4_K_M.gguf": WEIGHTS, "config.json": CONFIG}
    try:
        with hub(head=head) as fake:
            outcome = run(app, root, fake.url)
    finally:
        app.close()
    assert outcome.drift == ["Qwen3-1.7B-Q8_0.gguf"]


@pytest.mark.unit
def test_a_pinned_file_absent_with_the_same_listing_is_the_apps_defect(root):
    app = FakeApp(root, files={"Qwen3-1.7B-Q8_0.gguf": None})
    try:
        with hub() as fake, pytest.raises(AppDownloadFailed, match="D1"):
            run(app, root, fake.url)
    finally:
        app.close()


@pytest.mark.unit
def test_a_file_moved_between_git_and_lfs_is_an_upstream_drift(root):
    """The pin says LFS (sha256); the Hub now keeps the file in git: the pin
    is stale, not the app's download."""
    newer = b"GGUF moved to git"
    app = FakeApp(root, files={"Qwen3-1.7B-Q8_0.gguf": newer})
    head = {"Qwen3-1.7B-Q8_0.gguf": newer, "config.json": CONFIG}
    try:
        with hub(head=head, lfs=set()) as fake:
            outcome = run(app, root, fake.url)
    finally:
        app.close()
    assert outcome.drift == ["Qwen3-1.7B-Q8_0.gguf"]


@pytest.mark.unit
def test_bytes_the_hub_does_not_serve_are_the_apps_defect(root):
    app = FakeApp(root, files={"Qwen3-1.7B-Q8_0.gguf": b"GGUF corrupted by the app"})
    try:
        with hub() as fake, pytest.raises(AppDownloadFailed, match="the Hub serves"):
            run(app, root, fake.url)
    finally:
        app.close()


@pytest.mark.unit
def test_a_hub_unreachable_for_its_metadata_is_infra(root):
    app = FakeApp(root, files={"Qwen3-1.7B-Q8_0.gguf": b"GGUF newer upload"})
    try:
        with pytest.raises(InfraError):
            run(app, root, "http://127.0.0.1:9")
    finally:
        app.close()


@pytest.mark.unit
def test_a_network_failure_is_asked_again_before_anything_is_concluded(root):
    app = FakeApp(root, fail="offline", fail_times=1)
    try:
        outcome = run(app, root)
    finally:
        app.close()
    assert len([r for r in app.requests if r[0] == "POST"]) == 2
    assert outcome.row["id"] == 20


@pytest.mark.unit
@pytest.mark.parametrize("code", ["offline", "rate_limited", "hub_unavailable"])
def test_a_network_failure_the_session_confirms_is_infra_after_two_retries(root, code):
    app = FakeApp(root, fail=code)
    probed = []
    try:
        with pytest.raises(InfraError, match=code):
            run(app, root, probe=lambda spec, hub_url: probed.append(hub_url) or False)
    finally:
        app.close()
    assert len([r for r in app.requests if r[0] == "POST"]) == 3, "the first try and two retries"
    assert len(probed) == 1, "the Hub is probed once the retries are spent"


@pytest.mark.unit
def test_a_network_failure_the_hub_contradicts_is_the_apps_defect(root):
    app = FakeApp(root, fail="offline")
    try:
        with pytest.raises(AppDownloadFailed, match="the Hub answers"):
            run(app, root, probe=lambda spec, hub_url: True)
    finally:
        app.close()
    assert len([r for r in app.requests if r[0] == "POST"]) == 3


@pytest.mark.unit
def test_the_probe_asks_the_hub_the_app_uses():
    from tests.quality.session.provision import APP_HUB_URL, probe_hub

    assert APP_HUB_URL == "https://huggingface.co"
    with hub() as fake:
        assert probe_hub(spec(), fake.url) is True
        paths = list(fake.requests)
    assert f"api/models/{REPO}" in paths
    assert f"{REPO}/resolve/{REVISION}/Qwen3-1.7B-Q8_0.gguf" in paths
    with hub(reachable=False) as fake:
        assert probe_hub(spec(), fake.url) is False
    assert probe_hub(spec(), "http://127.0.0.1:9") is False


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
def test_a_link_entry_is_downloaded_as_its_search_hit(root):
    """By link, the way a user downloads a search hit: the app's own search
    finds the repository, and its hit's fields go with the download (the
    model's type reaches the title prompt)."""
    app = FakeApp(root)
    try:
        outcome = run(app, root, via="link", catalog_link="org/Some-Base-GGUF")
    finally:
        app.close()
    assert any(
        r[0] == "GET" and r[1].startswith("/erudi/llms/search/huggingface?") for r in app.requests
    )
    (post,) = [r for r in app.requests if r[0] == "POST"]
    assert post[1] == "/erudi/llms/download/huggingface"
    assert post[2] == {
        "link": REPO,
        "name": "Qwen3 1.7B GGUF",
        "type": "qwen3",
        "param_size": 1.7,
        "quantized": True,
        "category": "general",
        "published_at": "2025-04-28",
    }
    assert outcome.row["id"] == 20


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
        ({"via": "search"}, "via"),
        ({"leg_profiles": ["default"]}, "leg_profiles"),
        ({"leg_profiles": {"windows-cpu": ["default"]}}, "not one of its legs"),
        (
            {"profiles": ["default", "ctx4096"], "leg_profiles": {"ubuntu-cpu": ["ctx4096"]}},
            "leg_profiles",
        ),
        ({"leg_profiles": {"ubuntu-cpu": ["default", "ctx4096"]}}, "leg_profiles"),
    ],
)
def test_the_matrix_keys_are_validated(changes, fault):
    from tests.quality.session.provision import ModelSpecError

    with pytest.raises(ModelSpecError, match=fault):
        spec(**changes)


@pytest.mark.unit
def test_a_leg_may_start_fewer_of_a_models_profiles():
    profiles = ["default", "ctx4096"]
    model = spec(
        legs=["ubuntu-cpu", "cudabundle-linux"],
        profiles=profiles,
        leg_profiles={"cudabundle-linux": ["default"]},
    )
    assert model.profiles_on("cudabundle-linux") == ("default",)
    assert model.profiles_on("ubuntu-cpu") == ("default", "ctx4096")
    assert model.profiles_on(None) == ("default", "ctx4096")
