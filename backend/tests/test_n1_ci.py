"""The N1 legs of `.github/workflows/quality.yml`, and their tooling.

- ``scripts/ci/n1_surface.py``: the paths that run the CPU legs on a pull
  request (the engine surface).
- ``scripts/ci/n1_leg.py``: which legs a run plays (``legs``), the calibration
  ledger a leg applies (``ledger``: a pull request's own tree, else
  ``origin/main``), and the leg's verdict read from its status (``verdict``:
  the job summary, the annotation, the exit code).
- The workflow: the triggers, the jobs and the order of a leg's steps, what
  always runs, the artifacts, the caches it only reads. The shell of the steps
  is run here against stand-ins wherever it can run off a runner.
"""

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml  # langchain-core's dependency, in every lock (and meta/dev.txt)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND = REPO_ROOT / "backend"
QUALITY = BACKEND / "tests" / "quality"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "quality.yml"

needs_bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs the step under bash"
)


def _load(relative):
    spec = importlib.util.spec_from_file_location(Path(relative).stem, REPO_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


surface = _load("scripts/ci/n1_surface.py")
leg_tool = _load("scripts/ci/n1_leg.py")


# ---------------- the engine surface (pull request path filter) ----------------


@pytest.mark.parametrize(
    "path",
    [
        "backend/forks/llama-cpp",
        "backend/requirements/lock/linux-cpu-prod.txt",
        "backend/requirements/lock/win-cpu-prod.txt",
        "backend/src/engines/cpu_engine.py",
        "backend/src/engines/mlx_engine.py",
        "backend/src/agents/model_factory.py",
        "backend/src/agents/chat_model.py",
        "backend/src/ingestion/embedder_child.py",
        "backend/src/ingestion/llama_embedder.py",
        "backend/src/ingestion/mlx_embedder.py",
        "backend/tests/quality/scenarios/history.json",
        "backend/tests/quality/engine/checks.py",
        "backend/tests/quality/session/provision.py",
        "backend/tests/quality/n1/plan.py",
        "backend/tests/quality/corpus/nimbus-contract.md",
        "backend/tests/quality/models.json",
        "backend/tests/fixtures/wire_contract.json",
        "scripts/dev/backend/build-llamacpp-cpu-linux.sh",
        "scripts/dev/backend/build-llamacpp-cpu-win.ps1",
        "scripts/dev/backend/build_e5_gguf.py",
        "scripts/dev/backend/e5-conversion.patch",
        "scripts/ci/n1_leg.py",
        "scripts/ci/n1_surface.py",
        "scripts/ci/fold_calibration.py",
    ],
)
def test_the_engine_surface_holds(path):
    assert surface.touches_n1([path])


# The surface is narrow on purpose: N1 holds hosted runners for hours, and
# the free organisation shares 20 of them with the required checks. A change
# off it is validated on demand by a dispatch on its branch.
@pytest.mark.parametrize(
    "path",
    [
        "backend/requirements/meta/base.txt",  # a requirement change regenerates a lock
        "backend/run.py",
        "backend/src/agents/runner.py",
        "backend/src/core/hf_http.py",
        "backend/src/database/core.py",
        "backend/src/domains/conversations/endpoints.py",
        "backend/src/domains/llms/services.py",
        "backend/src/launcher/postgres_runtime.py",
        "backend/src/ingestion/chunking.py",
        "backend/tests/quality/conftest.py",
        ".github/workflows/quality.yml",
    ],
)
def test_the_rest_of_the_backend_runs_n1_on_demand_only(path):
    assert not surface.touches_n1([path])


@pytest.mark.parametrize(
    "path",
    [
        # Arming or disarming a gate must not run the legs it changes the
        # policy of: the run would read the pull request's new ledger anyway.
        "backend/tests/quality/calibration.json",
        # The quality package's unit tests run in backend-ci.
        "backend/tests/quality/test_engine_checks.py",
        "backend/tests/quality/test_session_status.py",
        # The capability registry's contract files live beside N1, not in it.
        "backend/tests/quality/api_surface.json",
        "backend/tests/quality/coverage.json",
        "backend/src/domains/arena/services.py",
        "backend/src/seams/__init__.py",
        "backend/tests/test_engines.py",
        "scripts/dev/backend/build-llamacpp-cuda-linux.sh",
        "frontend/src/App.jsx",
        "docs/dev/quality-gates.md",
        "tools/inference-mock/mock_server.py",
    ],
)
def test_paths_off_the_engine_surface_do_not_run_the_legs(path):
    assert not surface.touches_n1([path])


def test_no_changed_file_means_no_leg():
    assert not surface.touches_n1([])


def test_every_literal_surface_path_exists():
    for pattern in surface.N1_SURFACE + surface.NOT_ON_SURFACE:
        if not any(ch in pattern for ch in "*?["):
            assert (REPO_ROOT / pattern).exists(), pattern


def test_the_surface_script_reads_changed_paths_on_stdin(capsys, monkeypatch):
    import io

    monkeypatch.setattr(
        "sys.stdin", io.StringIO("docs/usage.md\nbackend/src/engines/cpu_engine.py\n")
    )
    assert surface.main([]) == 0
    assert capsys.readouterr().out.strip() == "n1=true"
    monkeypatch.setattr("sys.stdin", io.StringIO("docs/usage.md\n"))
    assert surface.main([]) == 0
    assert capsys.readouterr().out.strip() == "n1=false"


# ---------------- which legs a run plays ----------------


def _legs(capsys, *argv):
    assert leg_tool.main(["legs", *argv]) == 0
    lines = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert set(lines) == {"n1_legs", "calibration"}
    return [entry["leg"] for entry in json.loads(lines["n1_legs"])], lines["calibration"]


def _changed(tmp_path, *paths):
    changed = tmp_path / "changed.txt"
    changed.write_text("".join(f"{p}\n" for p in paths), encoding="utf-8")
    return str(changed)


def test_the_leg_table_is_the_engine_legs():
    from tests.quality.engine.checks import LEG_ENGINES

    assert set(leg_tool.LEGS) == set(LEG_ENGINES)
    for name, leg in leg_tool.LEGS.items():
        assert leg["leg"] == name
        assert leg["cpu"] is (LEG_ENGINES[name] == "CPU_Engine")
        lock = BACKEND / "requirements" / "lock" / leg["lock"]
        assert lock.is_file(), lock
        assert (BACKEND / "requirements" / "entrypoints" / "dev" / leg["reqs"]).is_file()
        assert leg["lock"] == leg["reqs"].replace(".txt", "-prod.txt")
        assert leg["venv_bin"] == ("Scripts" if leg["os"].startswith("windows") else "bin")


def test_a_pull_request_on_the_cpu_engine_runs_the_cpu_legs(tmp_path, capsys):
    changed = _changed(tmp_path, "backend/src/engines/cpu_engine.py", "docs/usage.md")
    assert _legs(capsys, "--event", "pull_request", "--changed", changed) == (
        ["ubuntu-cpu", "windows-cpu"],
        "",
    )


def test_a_pull_request_on_the_mlx_engine_runs_the_macos_leg_too(tmp_path, capsys):
    changed = _changed(tmp_path, "backend/src/engines/mlx_engine.py")
    legs, calibration = _legs(capsys, "--event", "pull_request", "--changed", changed)
    assert legs == ["ubuntu-cpu", "windows-cpu", "macos-mlx"]
    assert calibration == ""


def test_an_mlx_test_alone_runs_no_leg(tmp_path, capsys):
    # On the MLX surface (mlx-integration runs it), off the engine surface:
    # no macOS runner is taken for a gate the change cannot move.
    changed = _changed(tmp_path, "backend/tests/test_mlx_engine_server.py")
    assert _legs(capsys, "--event", "pull_request", "--changed", changed) == ([], "")


@pytest.mark.parametrize(
    "paths",
    [["docs/usage.md"], ["backend/tests/quality/calibration.json"], []],
)
def test_a_pull_request_off_the_surface_runs_no_leg(tmp_path, capsys, paths):
    changed = _changed(tmp_path, *paths)
    assert _legs(capsys, "--event", "pull_request", "--changed", changed) == ([], "")


def test_a_dispatch_runs_every_leg(capsys):
    every = ["ubuntu-cpu", "windows-cpu", "macos-mlx"]
    assert _legs(capsys, "--event", "workflow_dispatch", "--purpose", "run") == (every, "")
    assert _legs(capsys, "--event", "workflow_dispatch", "--purpose", "calibrate") == (
        every,
        "calibrate",
    )


def test_a_tag_push_runs_no_source_leg(capsys):
    # The tag's N1 is the release stage on the frozen backend (workflow_call).
    assert _legs(capsys, "--event", "push") == ([], "")


EVERY_STAGE_LEG = {
    "n1": ["ubuntu-cpu", "windows-cpu", "macos-mlx"],
    "cudabundle": ["cudabundle-win", "cudabundle-linux"],
}


def test_a_release_stage_plays_its_legs_and_records_them_as_a_tag_run(capsys):
    # The stages follow a release run (release-quality.yml, `workflow_run`)
    # and call the workflow once per stage: the n1 stage on the frozen backend
    # of every OS, the cudabundle stage on the CUDA installers' backend, both
    # recorded for the calibration as tag runs.
    for stage, legs in EVERY_STAGE_LEG.items():
        assert _legs(capsys, "--event", "workflow_run", "--stage", stage) == (legs, "tag")


def test_a_stage_is_asked_by_a_release_run_or_a_dispatch_only(capsys):
    # A tag push calls no stage: a stage asked of one is a usage error, never
    # an unrecorded run.
    assert leg_tool.main(["legs", "--event", "push", "--stage", "n1"]) == 2
    assert leg_tool.main(["legs", "--event", "workflow_run"]) == 2


def test_a_frozen_dispatch_or_rehearsal_records_only_a_calibration(capsys):
    n1, cuda = EVERY_STAGE_LEG["n1"], EVERY_STAGE_LEG["cudabundle"]
    # The rehearsal calls the workflow from a dispatch: no purpose, no record.
    assert _legs(capsys, "--event", "workflow_dispatch", "--stage", "n1") == (n1, "")
    dispatch = ("--event", "workflow_dispatch", "--purpose")
    assert _legs(capsys, *dispatch, "run", "--stage", "cudabundle") == (cuda, "")
    assert _legs(capsys, *dispatch, "calibrate", "--stage", "n1") == (n1, "calibrate")


def test_the_cuda_bundles_never_run_from_the_sources(tmp_path, capsys):
    # Their legs test what the CUDA installers froze: a source run has none.
    changed = _changed(tmp_path, "backend/src/engines/mlx_engine.py")
    for argv in (
        ("--event", "pull_request", "--changed", changed),
        ("--event", "workflow_dispatch", "--purpose", "run"),
        ("--event", "workflow_dispatch", "--purpose", "calibrate"),
    ):
        legs, _ = _legs(capsys, *argv)
        assert not [leg for leg in legs if leg.startswith("cudabundle")], argv


def test_a_stage_is_never_asked_of_a_pull_request_and_is_one_of_two(tmp_path):
    assert leg_tool.main(["legs", "--event", "workflow_call"]) == 2
    assert leg_tool.main(["legs", "--event", "workflow_run", "--stage", "nightly"]) == 2
    changed = _changed(tmp_path, "docs/usage.md")
    argv = ["legs", "--event", "pull_request", "--changed", changed, "--stage", "n1"]
    assert leg_tool.main(argv) == 2


def test_the_stages_cover_every_leg_once():
    legs = [leg for stage in leg_tool.STAGES.values() for leg in stage]
    assert sorted(legs) == sorted(leg_tool.LEGS)
    assert {k: list(v) for k, v in leg_tool.STAGES.items()} == EVERY_STAGE_LEG
    for leg in leg_tool.STAGES["cudabundle"]:
        assert leg_tool.LEGS[leg]["cpu"] is True  # no GPU on the runner: the CPU engine


def test_the_calibration_fold_reads_every_leg():
    fold = _load("scripts/ci/fold_calibration.py")
    assert set(fold.LEGS) == set(leg_tool.LEGS)


def test_a_pull_request_without_its_changed_files_is_a_usage_error(tmp_path):
    assert leg_tool.main(["legs", "--event", "pull_request"]) == 2
    missing = tmp_path / "absent.txt"
    assert leg_tool.main(["legs", "--event", "pull_request", "--changed", str(missing)]) == 2
    assert leg_tool.main(["legs", "--event", "workflow_dispatch", "--purpose", "nightly"]) == 2


# ---------------- the ledger a leg applies ----------------

LEDGER_A = {"schema": 1, "triplets": []}
LEDGER_B = {
    "schema": 1,
    "triplets": [
        {
            "leg": "ubuntu-cpu",
            "model": "qwen3-0.6b",
            "scenario": "n1.format.plain",
            "step": "answer",
            "check": "R2",
            "gate": True,
        }
    ],
}


def _ledgers(tmp_path, tree=LEDGER_A, main=LEDGER_B):
    paths = {}
    for name, ledger in (("tree", tree), ("main", main)):
        path = tmp_path / name / "calibration.json"
        path.parent.mkdir()
        if ledger is not None:
            path.write_text(
                ledger if isinstance(ledger, str) else json.dumps(ledger), encoding="utf-8"
            )
        paths[name] = path
    return paths


def _ledger(tmp_path, event, paths):
    out = tmp_path / "out"
    code = leg_tool.main(
        [
            "ledger",
            "--event",
            event,
            "--tree",
            str(paths["tree"]),
            "--tree-commit",
            "a" * 40,
            "--main",
            str(paths["main"]),
            "--main-commit",
            "b" * 40,
            "--out",
            str(out),
        ]
    )
    return code, out


def test_a_pull_request_applies_its_own_ledger(tmp_path):
    code, out = _ledger(tmp_path, "pull_request", _ledgers(tmp_path))
    assert code == 0
    assert json.loads((out / "calibration.json").read_text(encoding="utf-8")) == LEDGER_A
    source = json.loads((out / "ledger-source.json").read_text(encoding="utf-8"))
    assert source["source"] == "pull request"
    assert source["commit"] == "a" * 40
    assert source["armed"] == 0


@pytest.mark.parametrize("event", ["push", "workflow_dispatch", "workflow_call"])
def test_every_other_run_applies_mains_ledger(tmp_path, event):
    code, out = _ledger(tmp_path, event, _ledgers(tmp_path))
    assert code == 0
    assert json.loads((out / "calibration.json").read_text(encoding="utf-8")) == LEDGER_B
    source = json.loads((out / "ledger-source.json").read_text(encoding="utf-8"))
    assert source == {"source": "main", "commit": "b" * 40, "armed": 1}


@pytest.mark.parametrize(
    "main",
    [None, "{not json", json.dumps({"schema": 2, "triplets": []}), json.dumps({"schema": 1})],
)
def test_a_ledger_that_cannot_be_read_is_not_handed_on(tmp_path, main):
    # No calibration.json in the output: the leg's status then reads a ledger
    # that is not there, which is GATE_RED (fail closed), never "nothing armed".
    code, out = _ledger(tmp_path, "workflow_dispatch", _ledgers(tmp_path, main=main))
    assert code == 1
    assert not (out / "calibration.json").exists()


# ---------------- the leg's verdict, read from its status ----------------


def _status(tmp_path, leg="ubuntu-cpu", **fields):
    status = {
        "schema": 1,
        "leg": leg,
        "status": "PASS",
        "reasons": [],
        "gates_red": [],
        "probation_red": [],
        "infra": [],
        "alerts": [],
        "ledger": {"applied": True, "armed": 0},
        "matrix": {"pairs": [["qwen3-0.6b", "default"]], "restricted": False},
        "runs": [
            {
                "profile": "default",
                "model": "qwen3-0.6b",
                "run_id": "r1",
                "pass": 12,
                "fail": 0,
                "not_measured": 1,
                "nothing_ran": False,
            }
        ],
    }
    status.update(fields)
    path = tmp_path / f"n1-status-{leg}.json"
    path.write_text(json.dumps(status), encoding="utf-8")
    return path


def _verdict(tmp_path, monkeypatch, capsys, status_path, *extra, leg="ubuntu-cpu"):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = leg_tool.main(["verdict", "--status", str(status_path), "--leg", leg, *extra])
    return code, capsys.readouterr().out, summary.read_text(encoding="utf-8")


def test_a_pass_is_green_and_summarized(tmp_path, monkeypatch, capsys):
    source = tmp_path / "ledger-source.json"
    source.write_text(json.dumps({"source": "main", "commit": "b" * 40, "armed": 0}))
    timings = tmp_path / "timings.txt"
    timings.write_text("provision 312\ntests-default 2710\n", encoding="utf-8")
    code, out, summary = _verdict(
        tmp_path,
        monkeypatch,
        capsys,
        _status(tmp_path),
        "--ledger-source",
        str(source),
        "--timings",
        str(timings),
    )
    assert code == 0
    assert "::error" not in out and "::warning" not in out
    assert "n1 (ubuntu-cpu): PASS" in summary
    assert "main @ " + "b" * 12 in summary
    assert "qwen3-0.6b" in summary and "| 12 |" in summary
    assert "provision" in summary and "312" in summary


def test_a_red_status_fails_with_its_reasons(tmp_path, monkeypatch, capsys):
    status = _status(
        tmp_path,
        status="GATE_RED",
        reasons=["provision: defect app_download_failed: qwen3-0.6b: bytes differ"],
        gates_red=[
            {
                "model": "qwen3-0.6b",
                "scenario": "n1.format.plain",
                "step": "answer",
                "check": "R2",
                "why": "fail",
            }
        ],
    )
    code, out, summary = _verdict(tmp_path, monkeypatch, capsys, status)
    assert code == 1
    assert "::error title=N1 ubuntu-cpu::GATE_RED" in out
    assert "app_download_failed" in out
    assert "app_download_failed" in summary
    assert "n1.format.plain" in summary and "R2" in summary


def test_on_a_pull_request_the_red_is_a_warning_and_still_fails_the_job(
    tmp_path, monkeypatch, capsys
):
    status = _status(tmp_path, status="GATE_RED", reasons=["no run was recorded"])
    code, out, _ = _verdict(tmp_path, monkeypatch, capsys, status, "--advisory")
    assert code == 1
    assert "::warning title=N1 ubuntu-cpu (advisory)::GATE_RED" in out
    assert "::error" not in out


def test_infra_fails_naming_its_causes(tmp_path, monkeypatch, capsys):
    status = _status(
        tmp_path,
        status="INFRA",
        infra=[{"stage": "provision", "detail": "HTTP 503 from the hub", "model": "gemma3-1b"}],
    )
    code, out, summary = _verdict(tmp_path, monkeypatch, capsys, status)
    assert code == 1
    assert "INFRA" in out and "HTTP 503 from the hub" in out
    assert "gemma3-1b" in summary


def test_an_upstream_drift_is_an_alert(tmp_path, monkeypatch, capsys):
    status = _status(
        tmp_path,
        status="GATE_RED",
        reasons=["D1b upstream drift: refresh the pin for gemma3-1b"],
        alerts=[{"check": "D1b", "model": "gemma3-1b", "detail": "moved", "action": "refresh"}],
    )
    code, out, summary = _verdict(tmp_path, monkeypatch, capsys, status)
    assert code == 1
    assert "::warning title=N1 ubuntu-cpu alert::D1b gemma3-1b" in out
    assert "D1b" in summary


@pytest.mark.parametrize("content", [None, "{broken", json.dumps({"schema": 1, "status": "MAYBE"})])
def test_a_missing_or_unreadable_status_is_red(tmp_path, monkeypatch, capsys, content):
    path = tmp_path / "n1-status-ubuntu-cpu.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    code, out, summary = _verdict(tmp_path, monkeypatch, capsys, path)
    assert code == 1
    assert "GATE_RED" in out and "GATE_RED" in summary


def test_another_legs_status_is_red(tmp_path, monkeypatch, capsys):
    code, _, summary = _verdict(
        tmp_path, monkeypatch, capsys, _status(tmp_path, leg="windows-cpu"), leg="ubuntu-cpu"
    )
    assert code == 1
    assert "not ubuntu-cpu" in summary


def test_a_restricted_pass_is_not_a_pass(tmp_path, monkeypatch, capsys):
    status = _status(tmp_path, status="PASS_RESTRICTED")
    code, _, _ = _verdict(tmp_path, monkeypatch, capsys, status)
    assert code == 1


def test_annotations_escape_what_would_end_them(tmp_path, monkeypatch, capsys):
    status = _status(tmp_path, status="GATE_RED", reasons=["100% broken\nsecond line"])
    _, out, _ = _verdict(tmp_path, monkeypatch, capsys, status)
    (line,) = [line for line in out.splitlines() if line.startswith("::error")]
    assert "100%25 broken%0Asecond line" in line


def test_the_verdict_reads_the_status_the_way_the_session_does():
    # One reader of a status: a missing file is GATE_RED, never dispensable.
    status_py = (QUALITY / "session" / "status.py").resolve()
    assert Path(leg_tool.STATUS_MODULE).resolve() == status_py


# ---------------- the workflow ----------------


def _workflow():
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return data, data.get("on", data.get(True))


def _job(name):
    return _workflow()[0]["jobs"][name]


def _step(job, name):
    (step,) = [s for s in job["steps"] if s.get("name") == name]
    return step


def _index(job, name):
    return [s.get("name") for s in job["steps"]].index(name)


def test_the_release_stages_call_the_workflow_with_a_frozen_source():
    _, triggers = _workflow()
    inputs = triggers["workflow_call"]["inputs"]
    assert inputs["frozen_from"] == {
        "description": inputs["frozen_from"]["description"],
        "type": "string",
        "required": True,
    }
    assert inputs["stage"]["type"] == "string" and inputs["stage"]["required"] is True


def test_the_paths_job_decides_the_legs_with_the_scripts():
    job = _job("paths")
    assert job["outputs"]["n1_legs"] == "${{ steps.surface.outputs.n1_legs }}"
    assert job["outputs"]["calibration"] == "${{ steps.surface.outputs.calibration }}"
    run = _step(job, "Decide which jobs run")["run"]
    assert "scripts/ci/n1_leg.py legs" in run
    assert "--changed changed.txt" in run


@needs_bash
@pytest.mark.parametrize(
    "event, purpose, stage, frozen, expected_legs, expected_mlx, calibration",
    [
        ("workflow_dispatch", "run", "n1", "", 3, "true", ""),
        ("workflow_dispatch", "calibrate", "n1", "", 3, "false", "calibrate"),
        ("push", "", "", "", 0, "true", ""),
        # The release stages and a frozen dispatch: the frozen backend only,
        # never the source suite (the tag push runs it on its own).
        ("workflow_run", "", "n1", "release:v1.5.0", 3, "false", "tag"),
        ("workflow_run", "", "cudabundle", "release:v1.5.0", 2, "false", "tag"),
        ("workflow_dispatch", "", "cudabundle", "release:v1.4.2", 2, "false", ""),
        ("workflow_dispatch", "run", "n1", "release:v1.4.2", 3, "false", ""),
    ],
)
def test_the_decision_step_runs_off_a_pull_request(
    tmp_path, event, purpose, stage, frozen, expected_legs, expected_mlx, calibration
):
    step = _step(_job("paths"), "Decide which jobs run")
    output = tmp_path / "output"
    result = subprocess.run(
        ["bash", "-c", step["run"]],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "EVENT": event,
            "PURPOSE": purpose,
            "STAGE": stage,
            "FROZEN_FROM": frozen,
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    lines = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert lines["mlx"] == expected_mlx
    assert len(json.loads(lines["n1_legs"])) == expected_legs
    assert lines["calibration"] == calibration
    assert lines["frozen_tag"] == frozen.removeprefix("release:")


def test_the_decision_step_reads_the_stage_and_the_frozen_source():
    job = _job("paths")
    step = _step(job, "Decide which jobs run")
    assert step["env"]["STAGE"] == "${{ inputs.stage }}"
    assert step["env"]["FROZEN_FROM"] == "${{ inputs.frozen_from }}"
    assert '--stage "$STAGE"' in step["run"]
    assert job["outputs"]["frozen_tag"] == "${{ steps.surface.outputs.frozen_tag }}"


def test_the_ledger_job_reads_main_and_hands_the_ledger_on():
    job = _job("ledger")
    assert job["needs"] == "paths"
    assert job["permissions"] == {"contents": "read"}
    checkouts = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")]
    (main,) = [s for s in checkouts if s.get("with", {}).get("ref") == "main"]
    assert main["with"]["persist-credentials"] is False
    assert "backend/tests/quality/calibration.json" in main["with"]["sparse-checkout"]
    runs = "\n".join(s.get("run", "") for s in job["steps"])
    assert "scripts/ci/n1_leg.py ledger" in runs
    (upload,) = [
        s for s in job["steps"] if s.get("uses", "").startswith("actions/upload-artifact@")
    ]
    assert upload["with"]["name"] == LEDGER_ARTIFACT
    # The legs download the very name the job uploads.
    assert _step(_job("n1"), "Download the ledger")["with"]["name"] == LEDGER_ARTIFACT


# Two stages of one release run upload their ledger into the same run: each
# under its own name, so a stage's legs never read one the other replaces.
LEDGER_ARTIFACT = "n1-ledger${{ inputs.frozen_from && format('-{0}', inputs.stage) || '' }}"


def test_the_legs_are_one_matrix_job_from_the_decision():
    job = _job("n1")
    assert job["needs"] == ["paths", "ledger", "fetch"]
    assert "needs.paths.outputs.n1_legs != '[]'" in job["if"]
    assert "!cancelled()" in job["if"]
    assert job["strategy"]["fail-fast"] is False
    assert job["strategy"]["matrix"] == {"include": "${{ fromJSON(needs.paths.outputs.n1_legs) }}"}
    assert job["runs-on"] == "${{ matrix.os }}"
    assert job["permissions"] == {"contents": "read"}
    # Advisory on a pull request: a red leg is read, never a blocked merge.
    assert job["continue-on-error"] == "${{ github.event_name == 'pull_request' }}"
    assert job["timeout-minutes"] <= 360


STAGE_SUFFIX = "inputs.stage && format('-{0}', inputs.stage) || ''"


def test_on_pull_requests_each_leg_runs_once_at_a_time_across_all_of_them():
    # At most one running and one pending job per leg across every pull
    # request: the legs never hold more than three of the organisation's
    # hosted runners for pull requests, whatever the number of pull requests.
    group = _job("n1")["concurrency"]["group"]
    assert "github.event_name == 'pull_request'" in group
    assert "format('quality-n1-{0}', matrix.leg)" in group
    assert _job("n1")["concurrency"]["cancel-in-progress"] is False


def test_the_macos_leg_shares_the_macos_group_with_mlx_integration():
    group = _job("n1")["concurrency"]["group"]
    assert "matrix.leg == 'macos-mlx'" in group
    assert "'quality-macos'" in group
    assert "'quality-macos'" in _job("mlx-integration")["concurrency"]["group"]


def test_a_run_that_is_not_a_pull_request_gets_groups_of_its_own_per_stage():
    # Two release stages called from one release run share its run id: the
    # stage keeps their groups apart.
    data, _ = _workflow()
    assert STAGE_SUFFIX in data["concurrency"]["group"]
    for job in ("n1", "mlx-integration"):
        group = _job(job)["concurrency"]["group"]
        assert "github.run_id" in group and STAGE_SUFFIX in group, job
    n1 = _job("n1")["concurrency"]["group"]
    assert "format('quality-macos-{0}{1}', github.run_id, " + STAGE_SUFFIX + ")" in n1
    assert "format('quality-n1-{0}-{1}{2}', matrix.leg, github.run_id, " + STAGE_SUFFIX + ")" in n1


SESSION_STEPS = (
    "Start the session",
    "Provision the leg's models",
    "Run the N1 scenarios",
    "Stop the session",
    "Write the leg's status",
    "Verdict",
)


def test_a_leg_runs_start_provision_tests_stop_status_in_order():
    job = _job("n1")
    order = [_index(job, name) for name in SESSION_STEPS]
    assert order == sorted(order)
    start = _step(job, "Start the session")["run"]
    assert "-m tests.quality.session start" in start and '--leg "$N1_LEG"' in start
    provision = _step(job, "Provision the leg's models")["run"]
    assert "-m tests.quality.session provision" in provision
    assert "--mode download" in provision
    assert "--models tests/quality/models.json" in provision
    tests = _step(job, "Run the N1 scenarios")["run"]
    assert "-m pytest tests/quality/n1 --confcutdir=tests/quality -m quality" in tests
    assert "-m tests.quality.session profile" in tests
    status = _step(job, "Write the leg's status")["run"]
    assert "-m tests.quality.session status" in status
    assert "--models tests/quality/models.json" in status
    assert "--ledger" in status and "--no-ledger" not in status
    assert "--model " not in status  # a gate never restricts its status
    assert "n1-status-$N1_LEG.json" in status


def test_stop_status_verdict_and_uploads_always_run():
    job = _job("n1")
    for name in ("Stop the session", "Write the leg's status", "Verdict"):
        assert _step(job, name)["if"] == "always()", name
    for step in job["steps"]:
        if step.get("uses", "").startswith("actions/upload-artifact@"):
            assert step["if"].startswith("always()"), step["name"]


def test_the_session_steps_never_end_the_job_before_the_verdict():
    # A failing provision or pytest is recorded in the session and judged by
    # the status; only the verdict decides the leg. The steps after a failed
    # start are skipped, and the status of a session that never started is red.
    job = _job("n1")
    for name in ("Start the session", "Provision the leg's models", "Run the N1 scenarios"):
        assert _step(job, name)["continue-on-error"] is True, name
    for name in ("Provision the leg's models", "Run the N1 scenarios"):
        assert "steps.start.outcome == 'success'" in _step(job, name)["if"], name
    assert _step(job, "Write the leg's status")["continue-on-error"] is True
    verdict = _step(job, "Verdict")
    assert "continue-on-error" not in verdict
    assert "scripts/ci/n1_leg.py verdict" in verdict["run"]
    assert verdict["env"]["ADVISORY"] == "${{ github.event_name == 'pull_request' }}"


def test_the_stop_and_the_status_need_no_venv():
    # The session is standard library only: the runner's Python stops the
    # backend and writes the status even when the venv was never created.
    job = _job("n1")
    for name in ("Stop the session", "Write the leg's status"):
        run = _step(job, name)["run"]
        assert "venv/" not in run, name
        assert run.lstrip().startswith("cd backend"), name


def test_the_artifacts_are_named_per_leg():
    job = _job("n1")
    names = {
        s["with"]["name"]: s
        for s in job["steps"]
        if s.get("uses", "").startswith("actions/upload-artifact@")
    }
    assert set(names) == {
        "n1-status-${{ matrix.leg }}",
        "n1-session-${{ matrix.leg }}",
        "n1-calibration-${{ matrix.leg }}",
    }
    for step in names.values():
        assert step["with"]["overwrite"] is True  # a re-run attempt replaces it
    # A frozen leg's status travels with what it judged (the release's tag,
    # the installer's sha256, the run and its attempt), side by side.
    status_paths = names["n1-status-${{ matrix.leg }}"]["with"]["path"].splitlines()
    assert status_paths == [
        "${{ runner.temp }}/n1-session/n1-status-${{ matrix.leg }}.json",
        "${{ runner.temp }}/n1-session/n1-binding-${{ matrix.leg }}.json",
    ]
    calibration = names["n1-calibration-${{ matrix.leg }}"]
    assert "needs.paths.outputs.calibration != ''" in calibration["if"]
    assert calibration["with"]["retention-days"] == 90


def test_the_session_artifact_never_carries_the_weights():
    job = _job("n1")
    (upload,) = [
        s for s in job["steps"] if s.get("with", {}).get("name") == "n1-session-${{ matrix.leg }}"
    ]
    paths = [line.strip() for line in upload["with"]["path"].splitlines() if line.strip()]
    for path in paths:
        assert not path.startswith("!"), path  # a list of what goes, not of what does not
        assert "root/data" not in path and "root/pinned" not in path, path
        assert path != "${{ runner.temp }}/n1-session", path
    assert "${{ runner.temp }}/n1-session/root/logs/" in paths
    assert "${{ runner.temp }}/n1-session/results/" in paths


def test_a_calibration_run_records_its_results():
    job = _job("n1")
    record = _step(job, "Record the calibration run")
    assert "needs.paths.outputs.calibration != ''" in record["if"]
    assert "always()" in record["if"]
    assert "scripts/ci/fold_calibration.py record" in record["run"]
    assert _index(job, "Write the leg's status") < _index(job, "Record the calibration run")
    # A frozen leg whose installer is not on the release is recorded as not
    # run, so the fold does not count it as a crash.
    assert record["env"]["NOT_RUN"] == "${{ steps.frozen.outputs.not_run }}"
    assert '--not-run "$NOT_RUN"' in record["run"]


def test_the_legs_only_restore_caches():
    for name in ("n1", "ledger", "calibration"):
        for step in _job(name)["steps"]:
            uses = step.get("uses", "")
            assert not uses.startswith(("actions/cache@", "actions/cache/save@")), step
            assert "cache" not in step.get("with", {}), step.get("name")


def test_the_cpu_legs_restore_the_contracts_llama_server_and_verify_it():
    backend_ci = yaml.safe_load((WORKFLOWS / "backend-ci.yml").read_text(encoding="utf-8"))
    # The non-macOS job: its matrix holds the Linux and Windows legs.
    ci_job = backend_ci["jobs"]["backend-ci"]
    ci_restore = _step(ci_job, "Restore the contract's llama-server (cache)")
    job = _job("n1")
    restore = _step(job, "Restore the contract's llama-server (cache)")
    assert restore["uses"].startswith("actions/cache/restore@")
    assert restore["with"] == ci_restore["with"]
    assert "matrix.cpu" in restore["if"] and "runner.os == 'Linux'" in restore["if"]
    verify = _step(job, "Verify the restored llama-server against its digest")
    assert "llama_contract_infra.py digest verify" in verify["run"]
    assert "steps.llama-cache.outputs.cache-hit == 'true'" in verify["if"]
    compile_ = _step(job, "Compile llama-server (cache miss)")
    assert "steps.llama-cache.outputs.cache-hit != 'true'" in compile_["if"]


def test_the_cpu_legs_restore_the_e5_gguf_the_smoke_gate_restores():
    smoke = yaml.safe_load((WORKFLOWS / "app-build-smoke.yml").read_text(encoding="utf-8"))
    # The non-macOS job: its matrix holds the Linux and Windows legs.
    smoke_job = smoke["jobs"]["app-smoke"]
    smoke_key = _step(smoke_job, "Restore the KB embedding GGUF (cache)")["with"]["key"]
    restore = _step(_job("n1"), "Restore the KB embedding GGUF (cache)")
    assert restore["uses"].startswith("actions/cache/restore@")
    assert restore["with"]["key"] == smoke_key
    assert "matrix.cpu" in restore["if"]


def test_the_pip_cache_is_mains_entry_of_the_runner():
    # Written by cache-warmer.yml; the prefix falls back to main's previous
    # entry when the requirements moved (test_ci_cache_budget.py).
    restore = _step(_job("n1"), "Restore the pip cache")
    assert restore["uses"].startswith("actions/cache/restore@")
    assert restore["with"]["key"] == "${{ steps.cache-keys.outputs.pip }}"
    assert restore["with"]["restore-keys"] == "${{ steps.cache-keys.outputs.pip_prefix }}"


def test_the_calibration_job_folds_the_runs_against_mains_ledger():
    job = _job("calibration")
    assert job["needs"] == ["paths", "n1"]
    # A calibration dispatch folds; a tag run records, and the next
    # calibration dispatch folds its records.
    assert "needs.paths.outputs.calibration == 'calibrate'" in job["if"]
    assert "!cancelled()" in job["if"]
    # Reading the artifacts of earlier runs needs the Actions API.
    assert job["permissions"] == {"contents": "read", "actions": "read"}
    checkouts = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")]
    (main,) = [s for s in checkouts if s.get("with", {}).get("ref") == "main"]
    sparse = main["with"]["sparse-checkout"]
    for path in (
        "backend/tests/quality/calibration.json",
        "backend/tests/quality/models.json",
        "backend/tests/quality/scenarios",
    ):
        assert path in sparse
    runs = "\n".join(s.get("run", "") for s in job["steps"])
    # Every record, this run's included, comes through the runs the Actions
    # API lists: a record is judged by its run, never by what it says of itself.
    assert "scripts/ci/fold_calibration.py fetch" in runs
    assert '--repository-id "$GITHUB_REPOSITORY_ID"' in runs
    for leg in leg_tool.LEGS:
        assert f"--leg {leg}" in runs, leg
    assert "--exclude-run" not in runs
    assert "scripts/ci/fold_calibration.py fold" in runs
    assert not [s for s in job["steps"] if "download-artifact@" in s.get("uses", "")]
    (upload,) = [
        s for s in job["steps"] if s.get("uses", "").startswith("actions/upload-artifact@")
    ]
    assert upload["with"]["name"] == "n1-fold"


# ---------------- bounds ----------------

POST_TESTS = (
    "Stop the session",
    "Write the leg's status",
    "Verdict",
    "Report the free disk",
    "Record the calibration run",
    "Upload the status",
    "Upload the calibration record",
    "Upload the session",
)


def test_every_step_of_a_leg_is_bounded():
    for step in _job("n1")["steps"]:
        assert "timeout-minutes" in step, step.get("name")


def test_the_always_steps_keep_their_time_before_the_job_bound():
    """The tests step's bound is the time the job has left, minus a reserve
    that covers every step after it: whatever the steps before took, the
    stop, the status, the verdict and the uploads run before the job ends."""
    job = _job("n1")
    names = [s.get("name") for s in job["steps"]]
    tests_at = names.index("Run the N1 scenarios")
    after = [s for s in job["steps"][tests_at + 1 :]]
    assert [s["name"] for s in after] == list(POST_TESTS)
    post = sum(int(s["timeout-minutes"]) for s in after)
    env = job["env"]
    assert job["timeout-minutes"] == 240 == int(env["N1_JOB_MINUTES"])
    reserve = int(env["N1_RESERVE_MINUTES"])
    # The job's own setup before the first step, and the gaps between steps.
    assert post + 2 <= reserve <= post + 10
    cap = int(env["N1_TESTS_MAX_MINUTES"])
    assert cap == 170
    # With the tests at their cap, the steps before them still have this long.
    assert 240 - cap - reserve >= 30
    tests = _step(job, "Run the N1 scenarios")
    assert tests["timeout-minutes"] == "${{ fromJSON(steps.budget.outputs.minutes || '1') }}"
    assert "steps.budget.outputs.minutes != '0'" in tests["if"]
    budget = _step(job, "Budget the tests")
    assert _index(job, "Budget the tests") == tests_at - 1
    assert "scripts/ci/n1_leg.py budget" in budget["run"]
    clock = job["steps"][0]
    assert clock["name"] == "Start the clock" and "N1_JOB_START" in clock["run"]


def test_the_budget_is_what_is_left_before_the_reserve_capped(capsys):
    def budget(elapsed_min):
        assert (
            leg_tool.main(
                [
                    "budget",
                    "--started",
                    "1000",
                    "--now",
                    str(1000 + elapsed_min * 60),
                    "--job-minutes",
                    "240",
                    "--reserve-minutes",
                    "35",
                    "--max-minutes",
                    "170",
                ]
            )
            == 0
        )
        out = capsys.readouterr().out.strip().splitlines()
        return int(dict(line.split("=", 1) for line in out)["minutes"])

    assert budget(10) == 170  # capped
    assert budget(50) == 155  # 240 - 50 - 35
    # Under the minimum a scenario needs, the tests do not start at all:
    # their run is then missing and the status says so.
    assert budget(196) == 0
    assert budget(300) == 0


# ---------------- infra before the session, disk ----------------


def test_a_failure_of_the_network_or_toolchain_before_the_session_is_infra(
    tmp_path, monkeypatch, capsys
):
    # No session was started; the status step wrote "no session" (GATE_RED,
    # no leg). The verdict knows a step before the session failed: INFRA.
    status = tmp_path / "n1-status-ubuntu-cpu.json"
    status.write_text(
        json.dumps(
            {
                "schema": 1,
                "leg": None,
                "status": "GATE_RED",
                "reasons": ["no quality session was started"],
                "gates_red": [],
                "probation_red": [],
                "infra": [],
                "alerts": [],
                "ledger": {"applied": False, "armed": 0},
                "runs": [],
            }
        ),
        encoding="utf-8",
    )
    session = tmp_path / "session"
    session.mkdir()
    code, out, summary = _verdict(
        tmp_path,
        monkeypatch,
        capsys,
        status,
        "--session",
        str(session),
        "--before-session",
        "install=success",
        "--before-session",
        "submodule=failure",
        "--before-session",
        "compile=skipped",
    )
    assert code == 1
    assert "::error title=N1 ubuntu-cpu::INFRA" in out
    written = json.loads(status.read_text(encoding="utf-8"))
    assert written["status"] == "INFRA" and written["leg"] == "ubuntu-cpu"
    assert "submodule" in written["infra"][0]["detail"]
    assert "INFRA" in summary


def test_a_failure_before_the_session_is_not_infra_once_a_session_ran(
    tmp_path, monkeypatch, capsys
):
    session = tmp_path / "session"
    session.mkdir()
    (session / "session.json").write_text("{}", encoding="utf-8")
    status = _status(tmp_path, status="GATE_RED", reasons=["a defect"])
    code, out, _ = _verdict(
        tmp_path,
        monkeypatch,
        capsys,
        status,
        "--session",
        str(session),
        "--before-session",
        "compile=failure",
    )
    assert code == 1 and "GATE_RED" in out
    assert json.loads(status.read_text(encoding="utf-8"))["status"] == "GATE_RED"


def test_no_failure_before_the_session_leaves_no_session_red(tmp_path, monkeypatch, capsys):
    status = tmp_path / "n1-status-ubuntu-cpu.json"  # never written
    code, out, _ = _verdict(
        tmp_path,
        monkeypatch,
        capsys,
        status,
        "--session",
        str(tmp_path / "none"),
        "--before-session",
        "install=success",
    )
    assert code == 1 and "GATE_RED" in out


def test_the_verdict_is_told_the_outcome_of_every_step_before_the_session():
    job = _job("n1")
    verdict = _step(job, "Verdict")
    for step_id in ("install", "submodule", "compile", "e5"):
        assert any(s.get("id") == step_id for s in job["steps"]), step_id
        assert f"steps.{step_id}.outcome" in str(verdict["env"]), step_id
    assert "--before-session" in verdict["run"]
    # The frozen backend's fetch says itself whether the network failed: an
    # installer missing from the release, or unlike its digest, is red.
    assert (
        "fetch=${{ steps.frozen.outputs.before_session || 'skipped' }}"
        in verdict["env"]["BEFORE_SESSION"]
    )


# ---------------- the frozen backend (a release stage, a frozen dispatch) ----------------

FROZEN = "inputs.frozen_from != ''"
SOURCE = "inputs.frozen_from == ''"


def test_a_frozen_leg_starts_the_backend_unpacked_from_the_release():
    job = _job("n1")
    assert job["env"]["N1_FROZEN_FROM"] == "${{ inputs.frozen_from }}"
    download = _step(job, "Download the frozen backend's installer")
    assert download["uses"].startswith("actions/download-artifact@")
    assert download["with"]["name"] == "n1-frozen-${{ matrix.leg }}"
    assert download["if"] == FROZEN
    extract = _step(job, "Extract the frozen backend")
    assert extract["id"] == "frozen" and extract["if"] == FROZEN
    run = extract["run"]
    assert "scripts/ci/fetch_draft_backend.py extract" in run
    assert '--github-env "$GITHUB_ENV"' in run and '--github-output "$GITHUB_OUTPUT"' in run
    assert '--binding "$ERUDI_QUALITY_SESSION/n1-binding-$N1_LEG.json"' in run
    assert extract["env"]["TAG"] == "${{ needs.paths.outputs.frozen_tag }}"
    order = [
        _index(job, name)
        for name in (
            "Download the frozen backend's installer",
            "Extract the frozen backend",
            "Start the session",
        )
    ]
    assert order == sorted(order)
    start = _step(job, "Start the session")["run"]
    assert '--backend-exe "$N1_BACKEND_EXE"' in start


@needs_bash
def test_a_frozen_leg_without_its_backend_never_starts_the_sources(tmp_path):
    # The extraction names the backend; a frozen leg that has none fails its
    # start rather than fall back to run.py from the checkout.
    frozen = {"N1_PROFILES": "default", "N1_FROZEN_FROM": "release:v1.5.0", "N1_BACKEND_EXE": ""}
    result, calls, _ = _run_step(tmp_path, "Start the session", frozen)
    assert result.returncode != 0 and calls == []
    assert "N1_BACKEND_EXE" in result.stdout
    source = {"N1_PROFILES": "default", "N1_FROZEN_FROM": "", "N1_BACKEND_EXE": ""}
    result, calls, _ = _run_step(tmp_path / "source", "Start the session", source)
    assert result.returncode == 0, result.stderr
    assert calls == ["-m tests.quality.session start --leg ubuntu-cpu --profile default"]


def test_a_frozen_leg_builds_nothing_and_restores_no_cache():
    # The frozen bench runs what the release froze: no compile, no
    # conversion, no cache read.
    job = _job("n1")
    for name in (
        "Cache keys",
        "Find the pip cache folder",
        "Restore the pip cache",
        "Restore the contract's llama-server (cache)",
        "Restore the KB embedding GGUF (cache)",
        "Fetch the llama.cpp submodule",
        "Compile llama-server (cache miss)",
        "Produce the KB embedding GGUF (cache miss)",
    ):
        assert SOURCE in _step(job, name)["if"], name


def test_a_frozen_leg_installs_the_test_tools_alone_at_the_dev_pins():
    run = _step(_job("n1"), "Create venv & install requirements")["run"]
    assert '[ -n "$N1_FROZEN_FROM" ]' in run
    assert "backend/requirements/meta/dev.txt" in run
    assert "pytest|pytest-asyncio|pytest-timeout" in run
    dev = (BACKEND / "requirements" / "meta" / "dev.txt").read_text(encoding="utf-8")
    pins = [
        line.split("#")[0].strip()
        for line in dev.splitlines()
        if line.split("==")[0] in ("pytest", "pytest-asyncio", "pytest-timeout")
    ]
    assert len(pins) == 3 and all("==" in pin for pin in pins)


def test_the_llama_server_check_starts_the_frozen_server_when_there_is_one():
    step = _step(_job("n1"), "Check llama-server starts")
    assert step["if"] == "matrix.cpu"
    default = "backend/artifacts/llama-cpp/cpu/bin/llama-server"
    assert "${ERUDI_QUALITY_LLAMA_SERVER:-" + default + "}" in step["run"]


def test_a_dispatch_fetches_a_published_release_itself():
    # A release run's draft is fetched by release-quality.yml (a draft needs a
    # token that may write); any other frozen run reads a published release.
    job = _job("fetch")
    assert job["needs"] == "paths"
    assert job["permissions"] == {"contents": "read"}
    assert FROZEN in job["if"] and "github.event_name != 'workflow_run'" in job["if"]
    run = "\n".join(s.get("run", "") for s in job["steps"])
    assert "fetch_draft_backend.py fetch" in run and "--source published" in run


def test_the_ubuntu_leg_frees_disk_and_every_leg_reports_it():
    job = _job("n1")
    free = _step(job, "Free disk space (ubuntu)")
    assert free["if"] == "runner.os == 'Linux'"
    assert "/usr/share/dotnet" in free["run"] and "df -h" in free["run"]
    assert _index(job, "Free disk space (ubuntu)") < _index(
        job, "Create venv & install requirements"
    )
    report = _step(job, "Report the free disk")
    assert report["if"] == "always()"
    assert "df -h" in report["run"] and "GITHUB_STEP_SUMMARY" in report["run"]


def test_no_hub_token_reaches_the_quality_workflow():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "HF_TOKEN" not in text
    assert "secrets." not in text


# ---------------- the shell of the leg's steps, against stand-ins ----------------


def _stub_python(folder: Path, log: Path, fail_on: str = "") -> Path:
    """A python that logs its arguments, one call per line, and fails when its
    arguments contain `fail_on`."""
    stub = folder / "python"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{log}"\n'
        f'if [ -n "{fail_on}" ] && [[ "$*" == *"{fail_on}"* ]]; then exit 1; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return stub


def _run_step(tmp_path, name, env, fail_on=""):
    """Run a leg step's shell in a stand-in checkout whose venv python logs
    its calls."""
    checkout = tmp_path / "checkout"
    bin_dir = checkout / "backend" / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    log = tmp_path / "calls.log"
    _stub_python(bin_dir, log, fail_on)
    session = tmp_path / "session"
    session.mkdir()
    result = subprocess.run(
        ["bash", "-e", "-c", _step(_job("n1"), name)["run"]],
        cwd=checkout,
        env={
            **os.environ,
            "VENV_BIN": "bin",
            "N1_LEG": "ubuntu-cpu",
            "ERUDI_QUALITY_SESSION": str(session),
            **env,
        },
        capture_output=True,
        text=True,
    )
    calls = log.read_text().splitlines() if log.exists() else []
    timings = (
        (session / "timings.txt").read_text().splitlines()
        if (session / "timings.txt").exists()
        else []
    )
    return result, calls, timings


@needs_bash
def test_the_provision_step_downloads_every_model_of_the_leg(tmp_path):
    result, calls, timings = _run_step(
        tmp_path, "Provision the leg's models", {"N1_MODELS": "qwen3-0.6b gemma3-1b"}
    )
    assert result.returncode == 0, result.stderr
    (call,) = calls
    assert call == (
        "-m tests.quality.session provision --models tests/quality/models.json"
        " --mode download --model qwen3-0.6b --model gemma3-1b"
    )
    assert timings[0].startswith("provision ")


@needs_bash
def test_the_tests_step_plays_every_profile_restarting_between_them(tmp_path):
    result, calls, timings = _run_step(
        tmp_path, "Run the N1 scenarios", {"N1_PROFILES": "default ctx4096"}
    )
    assert result.returncode == 0, result.stderr
    assert len(calls) == 3
    assert calls[0].startswith("-m pytest tests/quality/n1 --confcutdir=tests/quality -m quality")
    assert "junit-default.xml" in calls[0]
    assert calls[1] == "-m tests.quality.session profile ctx4096"
    assert "junit-ctx4096.xml" in calls[2]
    assert [t.split()[0] for t in timings] == ["tests-default", "tests-ctx4096"]


@needs_bash
def test_a_failed_profile_restart_stops_the_loop_and_fails_the_step(tmp_path):
    result, calls, _ = _run_step(
        tmp_path,
        "Run the N1 scenarios",
        {"N1_PROFILES": "default ctx4096 kb_systematic"},
        fail_on="profile ctx4096",
    )
    assert result.returncode != 0
    assert len(calls) == 2  # pytest under default, then the failed restart
    assert "restart" in result.stdout


@needs_bash
def test_a_failing_pytest_fails_the_step_but_plays_the_next_profile(tmp_path):
    result, calls, _ = _run_step(
        tmp_path,
        "Run the N1 scenarios",
        {"N1_PROFILES": "default ctx4096"},
        fail_on="junit-default",
    )
    assert result.returncode != 0
    assert len(calls) == 3
