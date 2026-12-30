"""The session against the real launcher (`backend/run.py` from sources, its
own embedded PostgreSQL on a throwaway root), with no model: provisioning
switches a catalog row of the real seeded catalog to ready on pinned files
(served by a local stand-in of the hub), then a profile restarts the backend
on the same root.

The real backend empties `<root>/data/models` of every folder that is not the
id of a ready row at each start (`_cleanup_orphaned_models`). The pinned
weights live outside it and must survive the restart, with their row still
ready on them; a folder put inside it before the restart (the positive
control) must be gone, which proves the start did run its cleanup. The stop
must be the clean one: stdin closed, the backend and its postgres ended, no
process left naming the root.

Loading the model is the hosted run's part: this machine has no model.
"""

import json
from pathlib import Path

import pytest

from tests.quality._fake_hub import FakeHub, sha256
from tests.quality.session.cli import main
from tests.quality.session.launcher import list_processes
from tests.quality.session.state import SessionState

REPO = "org/Fixture-GGUF"
REVISION = "0123456789abcdef0123456789abcdef01234567"
WEIGHTS = b"GGUF" + bytes(4096)


@pytest.mark.integration
@pytest.mark.timeout(900)
def test_the_pinned_model_survives_a_restart_of_the_real_backend(tmp_path):
    folder = tmp_path / "session"
    models = tmp_path / "models.json"
    hub = FakeHub({f"{REPO}/resolve/{REVISION}/fixture-Q4_K_M.gguf": WEIGHTS})
    try:
        with hub:
            assert main(["start", "--dir", str(folder), "--leg", "ubuntu-cpu"]) == 0
            # The seeded catalog depends on the engine (gguf or mlx): name a row of it.
            session = SessionState.load(folder)
            rows = session.api(session.current_run()["url"]).get_json("/erudi/llms/")
            catalog = sorted(
                (r for r in rows if r["local"] == 0 and not r.get("is_attached_to_kb")),
                key=lambda r: r["id"],
            )
            assert catalog, "the seeded catalog is empty"
            # No publication replaces that catalog while the session runs.
            settings = session.api(session.current_run()["url"]).get_json("/erudi/user_settings/")
            assert settings["catalog_refresh_enabled"] is False
            entry = {
                "key": "fixture",
                "repo": REPO,
                "revision": REVISION,
                "files": [{"name": "fixture-Q4_K_M.gguf", "sha256": sha256(WEIGHTS)}],
                "params_b": 0.1,
                "capabilities": [],
                "catalog_link": catalog[-1]["link"],
            }
            models.write_text(json.dumps({"schema": 1, "models": [entry]}), encoding="utf-8")
            provision = [
                "provision",
                "--dir",
                str(folder),
                "--models",
                str(models),
                "--mode",
                "pin",
            ]
            assert main(provision + ["--model", "fixture", "--hub-url", hub.url]) == 0
        state = SessionState.load(folder)
        model = state.data["models"]["fixture"]
        weights = Path(model["link"]) / "fixture-Q4_K_M.gguf"
        control = state.root / "data" / "models" / "pinned-control"
        control.mkdir(parents=True)
        (control / "fixture-Q4_K_M.gguf").write_bytes(WEIGHTS)

        assert main(["profile", "--dir", str(folder), "kb_systematic"]) == 0

        state = SessionState.load(folder)
        assert state.data["defects"] == []
        assert state.data["runs"][0]["stop"]["how"] == "graceful"
        assert state.data["runs"][0]["stop"]["shutdown_event"] is True
        assert weights.read_bytes() == WEIGHTS
        assert not control.exists(), "the real start no longer empties the models folder"
        row = state.api(state.current_run()["url"]).get_json(f"/erudi/llms/{model['row_id']}")
        assert (row["local"], row["link"], row["name"]) == (1, model["link"], "fixture")
        assert row["id"] == catalog[-1]["id"]
    finally:
        assert main(["stop", "--dir", str(folder)]) == 0
    stop = SessionState.load(folder).current_run()["stop"]
    assert stop["how"] == "graceful" and stop["orphans"] == []
    assert [p for p in list_processes() if str(folder / "root") in p.command] == []
