"""The session command line against a stand-in backend (fixtures/fake_backend.py):
it starts the backend through the launcher's JSON events, provisions a model
outside the backend's models folder, restarts on the same root under a
profile, stops the backend the way Electron does (its stdin closed, then a
bounded wait, then the hard kill) and leaves no process behind.

The stand-in speaks the launcher contract and empties `<root>/data/models` of
every folder that is not a ready row's id at each start, as the real backend
does: a restart that lost the weights would show here.
"""

import json
import sys
import time
import zlib
from pathlib import Path

import pytest

from tests.quality._fake_hub import FakeHub, sha256
from tests.quality.engine.scenario import PROFILE_ENV, PROFILES
from tests.quality.session.cli import (
    FAILED_START_GRACE_S,
    HEALTH_TIMEOUT_S,
    backend_env,
    launch_budget,
    main,
)
from tests.quality.session.launcher import (
    _kill,
    list_processes,
    stop_budget,
    stop_grace_seconds,
)
from tests.quality.session.state import SessionState, SessionTokenMissing, read_json
from tests.quality.session.status import GATE_RED, PASS, read_status

FAKE = Path(__file__).resolve().parent / "fixtures" / "fake_backend.py"
REPO = "Qwen/Qwen3-0.6B-GGUF"
REVISION = "23749fefcc72300e3a2ad315e1317431b06b590a"
WEIGHTS = b"GGUF" + bytes(range(256)) * 16
BUDGET = Path(__file__).resolve().parents[1] / "fixtures" / "shutdown_budget.json"


def _start(folder, *extra):
    return main(
        ["start", "--dir", str(folder), "--leg", "ubuntu-cpu", "--ready-timeout", "60"]
        + ["--backend-argv", json.dumps([sys.executable, str(FAKE)])]
        + list(extra)
    )


def _alive_with(text):
    return [p for p in list_processes() if text in p.command]


DESCENDANT = "a descendant of the backend"


def _assert_orphans_ended(folder, marker, why):
    """The leaked process, named by `marker`, is among the recorded orphans;
    every recorded orphan is of the expected kind (a descendant: one the
    supervisor's snapshots saw, nothing outside them) and is gone.

    On POSIX one leak is one process. On Windows it shows as several: a
    venv's `python.exe` is a redirector that starts the base interpreter (both
    carry the marker), and a console program gets its `conhost.exe`; a
    process caught while it starts or ends can list without a command line
    (Win32_Process.CommandLine is null then), and is still a descendant the
    snapshots saw."""
    state = SessionState.load(folder)
    run = state.current_run()
    orphans = run["stop"]["orphans"]
    assert any(marker in o["command"] for o in orphans), orphans
    assert all(o["why"] == why for o in orphans), orphans
    if why == DESCENDANT:
        report = read_json(folder / f"run-{run['index']}.json")
        assert {o["pid"] for o in orphans} <= {p["pid"] for p in report["watched"]}
    if sys.platform == "win32":
        for orphan in orphans:
            command = orphan["command"].lower()
            assert marker.lower() in command or "conhost.exe" in command or not command, orphan
    else:
        assert len(orphans) == 1, orphans
    alive = {(p.pid, p.command[:500]) for p in list_processes()}
    assert [o for o in orphans if (o["pid"], o["command"]) in alive] == []


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.delenv("FAKE_BACKEND_MODE", raising=False)
    folder = tmp_path / "session"
    yield folder
    # Whatever a test left running ends here, a failed test's leftovers included.
    if (folder / "session.json").exists():
        main(["stop", "--dir", str(folder), "--grace", "2"])
        root = SessionState.load(folder).root
        leak = f"leaked-child-{zlib.crc32(str(root).encode())}"
        for proc in list_processes():
            if str(root) in proc.command or leak in proc.command:
                _kill(proc)


# The leg's matrix the status reads: one model, every leg, the default profile.
MATRIX = Path(__file__).resolve().parent / "fixtures" / "one_model_matrix.json"


def _models_file(tmp_path, **changes):
    entry = {
        "key": "qwen3-0.6b",
        "repo": REPO,
        "revision": REVISION,
        "files": [{"name": "Qwen3-0.6B-Q8_0.gguf", "sha256": sha256(WEIGHTS)}],
        "params_b": 0.6,
        "capabilities": ["thinking"],
        "catalog_link": REPO,
    }
    entry.update(changes)
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"schema": 1, "models": [entry]}), encoding="utf-8")
    return path


def _hub():
    return FakeHub({f"{REPO}/resolve/{REVISION}/Qwen3-0.6B-Q8_0.gguf": WEIGHTS})


@pytest.mark.integration
def test_start_reads_ready_and_stop_ends_the_backend_cleanly(folder):
    assert _start(folder) == 0
    state = SessionState.load(folder)
    run = state.current_run()
    assert run["state"] == "ready"
    assert run["url"] == f"http://127.0.0.1:{run['port']}"
    root = state.root
    assert root == folder.resolve() / "root"
    boot = json.loads((root / "fake-boots.json").read_text(encoding="utf-8"))[-1]
    assert boot["ERUDI_WATCH_STDIN"] == "1"
    assert boot["ERUDI_NO_PARENT_WATCHDOG"] == "1"

    assert main(["stop", "--dir", str(folder)]) == 0
    stop = SessionState.load(folder).current_run()["stop"]
    assert stop["how"] == "graceful"
    assert stop["shutdown_event"] is True
    assert stop["orphans"] == []
    assert _alive_with(str(root)) == []


@pytest.mark.integration
def test_every_start_turns_the_catalog_refresh_off(folder):
    # A run is judged on the catalog of its own code: a weekly publication that
    # drops a pinned row would otherwise turn a gate red with no change here.
    assert _start(folder) == 0
    settings = folder / "root" / "data" / "fake-settings.json"
    assert json.loads(settings.read_text(encoding="utf-8")) == {"catalog_refresh_enabled": False}
    settings.unlink()
    assert main(["profile", "--dir", str(folder), "kb_systematic"]) == 0
    assert json.loads(settings.read_text(encoding="utf-8")) == {"catalog_refresh_enabled": False}


@pytest.mark.integration
def test_a_release_without_the_refresh_starts_as_before(folder, monkeypatch):
    # The rehearsal plays the published releases, some older than the setting.
    monkeypatch.setenv("FAKE_BACKEND_MODE", "no_catalog_refresh")
    assert _start(folder) == 0
    assert SessionState.load(folder).current_run()["state"] == "ready"


@pytest.mark.integration
def test_the_backend_never_receives_the_hub_token(folder, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_not_a_real_token")
    assert _start(folder) == 0
    boot = json.loads((folder / "root" / "fake-boots.json").read_text(encoding="utf-8"))[-1]
    assert boot["HF_TOKEN"] is None


@pytest.mark.integration
def test_a_startup_error_fails_the_start_and_is_recorded(folder, monkeypatch):
    monkeypatch.setenv("FAKE_BACKEND_MODE", "startup_error")
    assert _start(folder) != 0
    state = SessionState.load(folder)
    assert state.data["defects"][0]["kind"] == "startup_error"
    assert state.data["defects"][0]["code"] == "DATA_PREP_ERROR"
    assert state.current_run()["state"] == "failed"
    assert _alive_with(str(state.root)) == []
    out = folder / "n1-status-ubuntu-cpu.json"
    assert (
        main(
            [
                "status",
                "--models",
                str(MATRIX),
                "--dir",
                str(folder),
                "--out",
                str(out),
                "--no-ledger",
            ]
        )
        == 1
    )
    assert read_status(out, leg="ubuntu-cpu")["status"] == GATE_RED


@pytest.mark.integration
def test_a_backend_that_exits_before_ready_fails_the_start(folder, monkeypatch):
    monkeypatch.setenv("FAKE_BACKEND_MODE", "exit_early")
    assert _start(folder) != 0
    defect = SessionState.load(folder).data["defects"][0]
    assert defect["kind"] == "exited_before_ready"
    assert "3" in defect["detail"]


@pytest.mark.integration
def test_a_backend_that_ignores_its_stdin_is_killed_after_the_grace(folder, monkeypatch):
    monkeypatch.setenv("FAKE_BACKEND_MODE", "ignore_stdin")
    assert _start(folder) == 0
    started = time.monotonic()
    assert main(["stop", "--dir", str(folder), "--grace", "1"]) == 1
    assert time.monotonic() - started < 30
    state = SessionState.load(folder)
    assert state.current_run()["stop"]["how"] == "forced"
    assert _alive_with(str(state.root)) == []


@pytest.mark.integration
def test_a_process_left_behind_is_found_ended_and_recorded(folder, monkeypatch):
    monkeypatch.setenv("FAKE_BACKEND_MODE", "orphan")
    assert _start(folder) == 0
    marker = str(SessionState.load(folder).root / "orphan-marker")
    deadline = time.monotonic() + 10
    while not _alive_with(marker) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _alive_with(marker), "the stand-in did not start its orphan"
    assert main(["stop", "--dir", str(folder)]) == 1
    stop = SessionState.load(folder).current_run()["stop"]
    assert stop["how"] == "graceful"
    _assert_orphans_ended(folder, marker, DESCENDANT)
    assert _alive_with(marker) == []


@pytest.mark.integration
def test_a_backend_that_dies_on_its_own_is_recorded(folder, monkeypatch):
    monkeypatch.setenv("FAKE_BACKEND_MODE", "die")
    assert _start(folder) == 0
    # The supervisor records the exit itself; wait for that, not for a delay.
    deadline = time.monotonic() + 60
    while (read_json(folder / "run-0.json") or {}).get("state") != "stopped":
        assert time.monotonic() < deadline, "the supervisor never recorded the exit"
        time.sleep(0.1)
    assert main(["stop", "--dir", str(folder)]) == 1
    stop = SessionState.load(folder).current_run()["stop"]
    assert stop["unrequested_exit"] is True
    assert stop["returncode"] == 4


@pytest.mark.integration
def test_a_second_start_on_a_live_session_is_refused(folder):
    assert _start(folder) == 0
    assert _start(folder) != 0
    assert len(SessionState.load(folder).data["runs"]) == 1


@pytest.mark.integration
def test_a_restart_on_the_same_root_keeps_the_pinned_weights(folder, tmp_path):
    """B1: weights provisioned outside `<root>/data/models` survive the start
    that empties it; a folder put inside it (the positive control) does not."""
    models = _models_file(tmp_path)
    with _hub() as hub:
        assert _start(folder) == 0
        provision = ["provision", "--dir", str(folder), "--models", str(models), "--mode", "pin"]
        assert main(provision + ["--model", "qwen3-0.6b", "--hub-url", hub.url]) == 0
        downloads = len(hub.requests)
        state = SessionState.load(folder)
        model = state.data["models"]["qwen3-0.6b"]
        weights = Path(model["link"]) / "Qwen3-0.6B-Q8_0.gguf"
        assert model["row_id"] == 2  # the catalog row of the named repository
        control = state.root / "data" / "models" / "pinned-control"
        control.mkdir(parents=True)
        (control / "weights.gguf").write_bytes(WEIGHTS)

        assert main(["profile", "--dir", str(folder), "ctx4096"]) == 0
        assert len(hub.requests) == downloads  # no download on a restart

    state = SessionState.load(folder)
    assert [run["profile"] for run in state.data["runs"]] == ["default", "ctx4096"]
    assert state.data["runs"][0]["stop"]["how"] == "graceful"
    assert state.current_run()["state"] == "ready"
    assert state.root == folder.resolve() / "root"
    boots = json.loads((state.root / "fake-boots.json").read_text(encoding="utf-8"))
    assert [boot["ERUDI_CTX"] for boot in boots] == [None, "4096"]
    assert weights.read_bytes() == WEIGHTS
    assert not control.exists(), "the stand-in no longer empties the models folder"
    assert state.data["defects"] == []
    rows = json.loads((state.root / "data" / "fake-db.json").read_text(encoding="utf-8"))
    (row,) = [row for row in rows if row["id"] == 2]
    assert (row["local"], row["link"]) == (1, model["link"])


@pytest.mark.integration
def test_a_model_lost_across_a_restart_is_a_defect(folder, tmp_path):
    models = _models_file(tmp_path)
    with _hub() as hub:
        assert _start(folder) == 0
        provision = ["provision", "--dir", str(folder), "--models", str(models), "--mode", "pin"]
        assert main(provision + ["--model", "qwen3-0.6b", "--hub-url", hub.url]) == 0
    link = Path(SessionState.load(folder).data["models"]["qwen3-0.6b"]["link"])
    (link / "Qwen3-0.6B-Q8_0.gguf").unlink()
    assert main(["profile", "--dir", str(folder), "default"]) == 1
    defect = SessionState.load(folder).data["defects"][0]
    assert defect["kind"] == "model_lost_on_restart"
    assert "qwen3-0.6b" in defect["detail"]


@pytest.mark.integration
def test_a_wrong_sha256_fails_the_provisioning_as_a_defect(folder, tmp_path):
    models = _models_file(tmp_path, files=[{"name": "Qwen3-0.6B-Q8_0.gguf", "sha256": "0" * 64}])
    with _hub() as hub:
        assert _start(folder) == 0
        provision = ["provision", "--dir", str(folder), "--models", str(models), "--mode", "pin"]
        assert main(provision + ["--model", "qwen3-0.6b", "--hub-url", hub.url]) == 1
    state = SessionState.load(folder)
    assert state.data["defects"][0]["kind"] == "pinned_weights_invalid"
    assert state.data["infra"] == []
    assert "qwen3-0.6b" not in state.data["models"]


@pytest.mark.integration
def test_a_hub_down_fails_the_provisioning_as_infra(folder, tmp_path):
    models = _models_file(tmp_path)
    with _hub() as hub:
        hub.failures = 100
        assert _start(folder) == 0
        provision = ["provision", "--dir", str(folder), "--models", str(models), "--mode", "pin"]
        provision += ["--retries", "0"]
        assert main(provision + ["--model", "qwen3-0.6b", "--hub-url", hub.url]) == 2
    state = SessionState.load(folder)
    assert state.data["infra"][0]["model"] == "qwen3-0.6b"
    assert state.data["defects"] == []


@pytest.mark.integration
def test_the_status_of_a_full_session(folder, tmp_path):
    """Provisioned, one run recorded, stopped cleanly: PASS; then a profile
    started that no run covered: GATE_RED."""
    models = _models_file(tmp_path)
    with _hub() as hub:
        assert _start(folder) == 0
        provision = ["provision", "--dir", str(folder), "--models", str(models), "--mode", "pin"]
        assert main(provision + ["--model", "qwen3-0.6b", "--hub-url", hub.url]) == 0
    state = SessionState.load(folder)
    verdict = {"step": "s0", "check": "R2", "class": "sigma", "status": "pass", "detail": ""}
    result = {
        "schema": 1,
        "leg": "ubuntu-cpu",
        "profile": "default",
        "model": {"id": "qwen3-0.6b"},
        "scenarios": [{"id": "n1.x", "source": "x.json", "verdicts": [verdict]}],
        "summary": {"pass": 1, "fail": 0, "not_measured": 0, "nothing_ran": False},
    }
    first = state.record_started("default", "qwen3-0.6b")
    state.record_result("default", "qwen3-0.6b", first, result)
    second = state.record_started("default", "qwen3-0.6b")
    assert second != first
    state.record_result("default", "qwen3-0.6b", second, result)
    assert [run["run_id"] for run in state.collect_runs()] == sorted([first, second])
    assert main(["stop", "--dir", str(folder)]) == 0
    out = folder / "n1-status-ubuntu-cpu.json"
    ledger = tmp_path / "calibration.json"
    ledger.write_text(json.dumps({"schema": 1, "triplets": []}), encoding="utf-8")
    status = ["status", "--models", str(MATRIX), "--dir", str(folder), "--out", str(out)]
    assert main(status + ["--ledger", str(ledger)]) == 0
    assert read_status(out, leg="ubuntu-cpu")["status"] == PASS
    assert read_status(out, leg="ubuntu-cpu")["ledger"] == {"applied": True, "armed": 0}
    assert main(status + ["--no-ledger"]) == 0
    assert read_status(out, leg="ubuntu-cpu")["ledger"] == {"applied": False, "armed": 0}


@pytest.mark.unit
def test_the_status_needs_a_ledger_or_says_it_has_none(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "status",
                "--models",
                str(MATRIX),
                "--dir",
                str(tmp_path),
                "--out",
                str(tmp_path / "s.json"),
            ]
        )


@pytest.mark.unit
def test_profiles_are_the_scenario_declaration():
    assert PROFILES == frozenset(PROFILE_ENV)
    assert PROFILE_ENV["default"] == {}
    assert PROFILE_ENV["ctx4096"] == {"ERUDI_CTX": "4096"}
    assert PROFILE_ENV["kb_systematic"] == {"ERUDI_KB_AGENTIC": "0"}


@pytest.mark.unit
def test_an_unknown_profile_or_leg_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["profile", "--dir", str(tmp_path), "turbo"])
    with pytest.raises(SystemExit):
        main(["start", "--dir", str(tmp_path), "--leg", "solaris"])


@pytest.mark.unit
def test_the_stop_waits_as_long_as_electron_does():
    budget = json.loads(BUDGET.read_text(encoding="utf-8"))
    assert stop_grace_seconds() == budget["electron"]["backend_shutdown_grace_ms"] / 1000


@pytest.mark.unit
def test_the_session_folder_defaults_to_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("ERUDI_QUALITY_SESSION", str(tmp_path / "from-env"))
    out = tmp_path / "status.json"
    assert (
        main(["status", "--models", str(MATRIX), "--out", str(out), "--no-ledger"]) == 1
    )  # no session: nothing ran
    assert read_status(out, leg=None)["status"] == GATE_RED


@pytest.mark.unit
def test_stop_without_a_session_is_harmless(tmp_path):
    assert main(["stop", "--dir", str(tmp_path / "never-started")]) == 0
    assert not (tmp_path / "never-started").exists()


@pytest.mark.unit
@pytest.mark.parametrize("ledger", ["{not json", json.dumps({"triplets": [{"gate": True}]})])
def test_an_unreadable_ledger_is_gate_red(tmp_path, ledger):
    path = tmp_path / "calibration.json"
    path.write_text(ledger, encoding="utf-8")
    out = tmp_path / "status.json"
    assert (
        main(
            [
                "status",
                "--models",
                str(MATRIX),
                "--dir",
                str(tmp_path),
                "--out",
                str(out),
                "--ledger",
                str(path),
            ]
        )
        == 1
    )
    assert any("ledger" in reason for reason in read_status(out, leg=None)["reasons"])


@pytest.mark.integration
def test_an_invalid_models_file_fails_the_provisioning_as_a_defect(folder, tmp_path):
    models = _models_file(tmp_path, revision="main")
    assert _start(folder) == 0
    provision = ["provision", "--dir", str(folder), "--models", str(models), "--mode", "pin"]
    assert main(provision + ["--model", "qwen3-0.6b"]) == 1
    assert SessionState.load(folder).data["defects"][0]["kind"] == "models_file_invalid"


@pytest.mark.integration
def test_a_backend_that_exits_right_after_ready_fails_the_start(folder, monkeypatch):
    monkeypatch.setenv("FAKE_BACKEND_MODE", "exit_after_ready")
    assert _start(folder) != 0
    state = SessionState.load(folder)
    assert state.data["defects"][0]["kind"] == "exited_after_ready"


@pytest.mark.integration
def test_a_restart_waits_out_a_data_folder_still_held(folder, monkeypatch):
    """Like Electron, a restart whose backend finds the data folder still
    locked by the previous one (DATA_DIR_IN_USE) starts it again, for 30 s."""
    assert _start(folder) == 0
    monkeypatch.setenv("FAKE_BACKEND_MODE", "dir_in_use_once")
    assert main(["profile", "--dir", str(folder), "default"]) == 0
    state = SessionState.load(folder)
    assert state.data["defects"] == []
    assert state.current_run()["state"] == "ready"
    log = (folder / "backend-1.log").read_text(encoding="utf-8")
    assert log.count("DATA_DIR_IN_USE") == 1 and '"ready"' in log


@pytest.mark.integration
@pytest.mark.parametrize(
    "error, record",
    [(RuntimeError("unexpected"), "defects"), (ConnectionResetError("reset"), "infra")],
)
def test_every_provisioning_failure_is_recorded(folder, tmp_path, monkeypatch, error, record):
    from tests.quality.session import cli

    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(cli, "fetch_pinned", broken)
    models = _models_file(tmp_path)
    assert _start(folder) == 0
    provision = ["provision", "--dir", str(folder), "--models", str(models), "--mode", "pin"]
    assert main(provision + ["--model", "qwen3-0.6b"]) == (1 if record == "defects" else 2)
    (entry,) = SessionState.load(folder).data[record]
    assert entry["model"] == "qwen3-0.6b" and str(error) in entry["detail"]


@pytest.mark.unit
def test_the_backend_environment_carries_no_stray_variable(monkeypatch, tmp_path):
    for name, value in {
        "ERUDI_MOCK_INFERENCE_ARGV": "[]",
        "ERUDI_MOCK_MLX_SERVER": "x",
        "HF_TOKEN": "hf_x",
        "HUGGING_FACE_HUB_TOKEN": "hf_x",
        "HF_HUB_OFFLINE": "1",  # the app would report every download offline
        "HF_ENDPOINT": "http://127.0.0.1:9",  # nor download from anywhere but the Hub
        "http_proxy": "http://p",
        "https_proxy": "http://p",
        "no_proxy": "*",
        "ALL_PROXY": "socks://p",
        "all_proxy": "socks://p",
        "ERUDI_FORCE_MEMORY_PRESSURE": "critical",
        "ERUDI_MEMORY_PRIOR_SCALE": "0.01",
        "ERUDI_VRAM_OVERRIDE_GB": "1",
        "ERUDI_FORCE_CPU": "1",
        "ERUDI_MAX_TOKENS": "5",
        "ERUDI_CTX": "512",
        "ERUDI_LOG_LEVEL": "CRITICAL",  # would hide the cut-short ERROR lines
        "PATH_KEPT_FOR_THE_TEST": "yes",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("ERUDI_SESSION_TOKEN", "inherited-" + "x" * 40)
    env = backend_env(tmp_path, "default", "s" * 43)
    upper = {name.upper() for name in env}
    for gone in (
        "ERUDI_MOCK_INFERENCE_ARGV",
        "ERUDI_MOCK_MLX_SERVER",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_HUB_OFFLINE",
        "HF_ENDPOINT",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "ERUDI_FORCE_MEMORY_PRESSURE",
        "ERUDI_MEMORY_PRIOR_SCALE",
        "ERUDI_VRAM_OVERRIDE_GB",
        "ERUDI_FORCE_CPU",
        "ERUDI_MAX_TOKENS",
        "ERUDI_CTX",
        "ERUDI_LOG_LEVEL",
    ):
        assert gone not in upper, gone
    assert env["PATH_KEPT_FOR_THE_TEST"] == "yes"
    assert env["ERUDI_DATA_ROOT"] == str(tmp_path)
    # The session's own token, never the runner's (#89).
    assert env["ERUDI_SESSION_TOKEN"] == "s" * 43
    assert backend_env(tmp_path, "ctx4096", "s" * 43)["ERUDI_CTX"] == "4096"
    offline = backend_env(tmp_path, "web_offline", "s" * 43)
    assert offline["HTTPS_PROXY"] == "http://127.0.0.1:9"
    assert "https_proxy" not in offline


@pytest.mark.unit
def test_the_start_waits_long_enough_for_a_failed_start_to_be_cleaned_up():
    assert launch_budget(360, 30) >= (
        360 + 30 + HEALTH_TIMEOUT_S + stop_budget(FAILED_START_GRACE_S)
    )


@pytest.mark.unit
def test_the_supervisor_runs_in_utc():
    from tests.quality.session.cli import supervisor_env

    assert supervisor_env()["TZ"] == "UTC"


@pytest.mark.unit
def test_a_session_at_the_top_of_the_disk_is_refused(tmp_path):
    top = Path(tmp_path.anchor)
    assert main(["start", "--dir", str(top), "--leg", "ubuntu-cpu"]) == 1
    assert not (top / "session.json").exists()


@pytest.mark.integration
def test_a_descendant_without_the_root_that_survives_the_stop_is_ended(folder, monkeypatch):
    """The MLX inference child's command line does not name the root: the
    supervisor's snapshots of the backend's descendants catch it."""
    monkeypatch.setenv("FAKE_BACKEND_MODE", "leak_child")
    assert _start(folder) == 0
    assert main(["stop", "--dir", str(folder)]) == 1
    marker = f"leaked-child-{zlib.crc32(str(SessionState.load(folder).root).encode())}"
    _assert_orphans_ended(folder, marker, DESCENDANT)
    assert _alive_with(marker) == []


@pytest.mark.integration
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="the stand-in's orphan is a venv redirector there: its base interpreter keeps a "
    "living parent until the sweep, so rule 2 sees only the redirector",
)
def test_a_process_started_at_exit_and_naming_the_root_is_ended(folder, monkeypatch):
    """Started after the last snapshot, reparented, naming the root at a path
    boundary: what a postmaster pg_ctl detached looks like."""
    monkeypatch.setenv("FAKE_BACKEND_MODE", "orphan_at_exit")
    assert _start(folder) == 0
    marker = str(SessionState.load(folder).root / "orphan-at-exit")
    assert main(["stop", "--dir", str(folder)]) == 1
    _assert_orphans_ended(folder, marker, "reparented, names the data root")
    assert _alive_with(marker) == []


@pytest.mark.integration
@pytest.mark.parametrize(
    "granted, defects",
    [
        ({"supports_tools": True, "supports_tools_wire": True, "supports_vision": False}, []),
        (
            {"supports_tools": True, "supports_tools_wire": None, "supports_vision": False},
            ["capability_mismatch"],
        ),
    ],
)
def test_the_download_path_records_the_row_the_app_made(
    folder, tmp_path, monkeypatch, granted, defects
):
    """`--mode download` (the default) keeps the row the app's download made
    and its capabilities; a capability the matrix declares and the app did not
    grant is a defect (D2)."""
    from tests.quality.session import cli
    from tests.quality.session.provision import DownloadOutcome

    weights = tmp_path / "data-models-20"
    weights.mkdir()
    (weights / "Qwen3-0.6B-Q8_0.gguf").write_bytes(WEIGHTS)
    row = {"id": 20, "name": "Qwen3", "local": 1, "link": str(weights), **granted}

    def downloaded(api, spec, root, hub_url, **kwargs):
        return DownloadOutcome(row, weights, [])

    monkeypatch.setattr(cli, "download_through_app", downloaded)
    models = _models_file(tmp_path, capabilities=["thinking", "tools"])
    assert _start(folder) == 0
    code = main(
        ["provision", "--dir", str(folder), "--models", str(models), "--model", "qwen3-0.6b"]
    )
    state = SessionState.load(folder)
    assert [d["kind"] for d in state.data["defects"]] == defects
    assert code == (1 if defects else 0)
    model = state.data["models"]["qwen3-0.6b"]
    assert (model["mode"], model["row_id"], model["link"]) == ("download", 20, str(weights))
    assert model["row_capabilities"] == granted  # what model_info grants from


@pytest.mark.integration
def test_an_upstream_drift_keeps_the_model_out_and_is_red(folder, tmp_path, monkeypatch):
    """The Hub serves other bytes than the pin: the model is not played (its
    row was finalized on bytes the gate never calibrated), the drift is
    recorded for the status (D1b), and the command exits 1: running again
    changes nothing, the pin must be refreshed."""
    from tests.quality.session import cli
    from tests.quality.session.provision import DownloadOutcome

    weights = tmp_path / "data-models-20"
    weights.mkdir()
    row = {"id": 20, "name": "Qwen3", "local": 1, "link": str(weights)}

    def downloaded(api, spec, root, hub_url, **kwargs):
        return DownloadOutcome(row, weights, ["Qwen3-0.6B-Q8_0.gguf"])

    monkeypatch.setattr(cli, "download_through_app", downloaded)
    models = _models_file(tmp_path)
    assert _start(folder) == 0
    provision = ["provision", "--dir", str(folder), "--models", str(models)]
    assert main(provision + ["--model", "qwen3-0.6b"]) == 1
    state = SessionState.load(folder)
    assert "qwen3-0.6b" not in state.data["models"]
    (drift,) = state.data["drift"]
    assert drift["model"] == "qwen3-0.6b" and drift["files"] == ["Qwen3-0.6B-Q8_0.gguf"]
    assert state.data["defects"] == []


@pytest.mark.unit
def test_the_status_needs_the_legs_matrix(tmp_path):
    with pytest.raises(SystemExit):
        main(["status", "--dir", str(tmp_path), "--out", str(tmp_path / "s.json"), "--no-ledger"])


@pytest.mark.unit
def test_an_unreadable_matrix_is_gate_red(tmp_path):
    broken = tmp_path / "models.json"
    broken.write_text("{", encoding="utf-8")
    out = tmp_path / "status.json"
    status = ["status", "--models", str(broken), "--dir", str(tmp_path), "--out", str(out)]
    assert main(status + ["--no-ledger"]) == 1
    assert any("models" in reason for reason in read_status(out, leg=None)["reasons"])


@pytest.mark.integration
def test_a_model_off_the_sessions_leg_is_refused_at_provisioning(folder, tmp_path):
    models = _models_file(tmp_path, legs=["macos-mlx"])
    assert _start(folder) == 0
    provision = ["provision", "--dir", str(folder), "--models", str(models), "--mode", "pin"]
    assert main(provision + ["--model", "qwen3-0.6b"]) == 1
    (defect,) = SessionState.load(folder).data["defects"]
    assert defect["kind"] == "model_not_on_leg"
    assert "macos-mlx" in defect["detail"]


@pytest.mark.integration
def test_a_restricted_status_exits_neither_pass_nor_infra(folder, tmp_path):
    """`status --model` covers part of the leg's matrix (a local run): its best
    is PASS_RESTRICTED, exit 3, which no gate takes for a pass."""
    models = _models_file(tmp_path)
    with _hub() as hub:
        assert _start(folder) == 0
        provision = ["provision", "--dir", str(folder), "--models", str(models), "--mode", "pin"]
        assert main(provision + ["--model", "qwen3-0.6b", "--hub-url", hub.url]) == 0
    state = SessionState.load(folder)
    verdict = {"step": "s0", "check": "R2", "class": "sigma", "status": "pass", "detail": ""}
    result = {
        "schema": 1,
        "scenarios": [{"id": "n1.x", "source": "x.json", "verdicts": [verdict]}],
        "summary": {"pass": 1, "fail": 0, "not_measured": 0, "nothing_ran": False},
    }
    run_id = state.record_started("default", "qwen3-0.6b")
    state.record_result("default", "qwen3-0.6b", run_id, result)
    assert main(["stop", "--dir", str(folder)]) == 0
    out = folder / "status.json"
    status = ["status", "--models", str(MATRIX), "--dir", str(folder), "--out", str(out)]
    assert main(status + ["--model", "qwen3-0.6b", "--no-ledger"]) == 3
    assert read_status(out, leg="ubuntu-cpu")["status"] == "PASS_RESTRICTED"


@pytest.mark.unit
def test_a_session_mints_its_own_token_readable_by_its_owner_only(tmp_path):
    # Its backends get it in their environment and every client of the
    # session presents it (#89). It lives beside session.json, not in it:
    # the workflow uploads the session's JSON files.
    state = SessionState.create(tmp_path / "session", leg="ubuntu-cpu", backend_argv=["x"])
    token = state.session_token
    assert len(token) >= 43
    assert token not in SessionState.path(state.folder).read_text(encoding="utf-8")
    assert SessionState.load(state.folder).session_token == token
    assert state.api("http://127.0.0.1:9").session_token == token
    if sys.platform != "win32":
        assert (state.folder / "session-token").stat().st_mode & 0o777 == 0o600
    other = SessionState.create(tmp_path / "other", leg="ubuntu-cpu", backend_argv=["x"])
    assert other.session_token != token


@pytest.mark.unit
def test_a_session_from_before_the_token_says_so(tmp_path):
    # Created before its backends required a token (#89): it can still be
    # loaded and stopped, but nothing can start or reach a backend for it.
    state = SessionState.create(tmp_path / "session", leg="ubuntu-cpu", backend_argv=["x"])
    SessionState.token_path(state.folder).unlink()
    old = SessionState.load(state.folder)
    with pytest.raises(SessionTokenMissing) as caught:
        old.session_token
    assert not isinstance(caught.value, FileNotFoundError)
    assert "before the session token" in str(caught.value)
    assert "stop" in str(caught.value) and "start" in str(caught.value)
