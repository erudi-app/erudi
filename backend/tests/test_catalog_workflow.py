"""The weekly publication of the catalog (``.github/workflows/catalog-publish.yml``), read as
data, and its signing step run for real with the machine's openssl.

- both formats are built on Linux: no job waits for a macOS runner;
- it runs from ``main`` only, once a week or on dispatch;
- the private key reaches one step of one job, which runs no code of the repository, of a
  package or of an artifact;
- one job may write to the repository, and it holds no key;
- the bot's snapshot pull request is gone, with its permissions.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.core import catalog_trust as trust
from src.database import catalog_snapshot
from tests._fake_catalog_release import Key, load_script

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
PUBLISH = WORKFLOWS / "catalog-publish.yml"
TEXT = PUBLISH.read_text(encoding="utf-8")
WORKFLOW = yaml.safe_load(TEXT)
JOBS = WORKFLOW["jobs"]
MAIN_ONLY = "Refuse a dispatch from another ref than main"

needs_bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs the step's own bash"
)


def _steps(job: str) -> dict:
    return {step.get("name") or step["uses"]: step for step in JOBS[job]["steps"]}


def _run(job: str, step: str) -> str:
    return _steps(job)[step]["run"]


def _bash(script: str, tmp_path: Path, **env) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-e", "-c", script],
        env={"PATH": os.environ["PATH"], "RUNNER_TEMP": str(tmp_path), **env},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )


# ---------------------------------------------------------------- shape


def test_it_runs_weekly_or_on_dispatch_one_at_a_time():
    triggers = WORKFLOW.get("on", WORKFLOW.get(True))
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert [t["cron"] for t in triggers["schedule"]] == ["0 6 * * 1"]
    assert WORKFLOW["concurrency"] == {"group": "catalog-publish", "cancel-in-progress": False}


def test_both_formats_are_built_on_linux():
    assert JOBS["build"]["strategy"]["matrix"] == {"format": ["mlx", "gguf"]}
    assert set(JOBS["build"]["strategy"]["matrix"]["format"]) == set(trust.FORMATS)
    assert set(catalog_snapshot.FORMATS) == set(trust.FORMATS)
    assert {job["runs-on"] for job in JOBS.values()} == {"ubuntu-latest"}


def test_the_jobs_run_in_order_and_each_is_bounded():
    assert {name: job.get("needs") for name, job in JOBS.items()} == {
        "build": None,
        "pack": "build",
        "sign": "pack",
        "publish": "sign",
    }
    # `needs` skips a job whose dependency failed, unless its `if` says otherwise.
    assert {name: job["if"] for name, job in JOBS.items() if "if" in job} == {
        "sign": "github.ref == 'refs/heads/main'"
    }
    assert all(0 < job["timeout-minutes"] <= 120 for job in JOBS.values())
    assert "continue-on-error" not in TEXT and "always()" not in TEXT


def test_each_job_has_the_permissions_it_uses():
    assert WORKFLOW["permissions"] == {}
    assert {name: job["permissions"] for name, job in JOBS.items()} == {
        "build": {"contents": "read"},
        "pack": {"contents": "read"},
        "sign": {},
        "publish": {"contents": "write"},
    }


def test_the_key_reaches_one_step_of_a_job_that_runs_nothing_else():
    assert re.findall(r"secrets\.\w+", TEXT) == ["secrets.CATALOG_SIGNING_KEY"]
    assert [name for name, job in JOBS.items() if "environment" in job] == ["sign"]
    assert JOBS["sign"]["environment"] == "catalog-publish"
    assert "CATALOG_SIGNING_KEY" in _steps("sign")["Sign"]["env"]
    # No checkout, no Python: the artifact is bytes to sign, not code to run.
    assert [step.get("uses") for step in JOBS["sign"]["steps"]] == [
        "actions/download-artifact@v8",
        None,
        "actions/upload-artifact@v7",
    ]
    commands = {line.split()[0] for line in _run("sign", "Sign").splitlines() if line.strip()}
    assert not commands & {"python", "python3", "pip", "node", "curl", "gh", "bash", "source"}


def test_only_the_repository_and_github_s_actions_run_beside_a_token():
    uses = {step["uses"] for job in JOBS.values() for step in job["steps"] if "uses" in step}
    assert all(re.fullmatch(r"actions/[\w/-]+@v\d+", use) for use in uses), uses
    checkouts = [
        step
        for job in JOBS.values()
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/checkout")
    ]
    assert checkouts and all(s["with"]["persist-credentials"] is False for s in checkouts)
    # Packages come from the app's lock, by hash.
    for job in JOBS.values():
        for step in job["steps"]:
            for line in step.get("run", "").splitlines():
                if "pip install" in line:
                    assert "--require-hashes" in line and "--no-deps" in line, line


def test_no_input_is_expanded_into_a_script():
    """A dispatch input goes through the environment, never into the shell's text."""
    for job in JOBS.values():
        for step in job["steps"]:
            assert "${{" not in step.get("run", ""), step.get("name")


def test_the_snapshot_pull_request_is_gone():
    assert not (WORKFLOWS / "catalog-snapshot.yml").exists()
    for path in WORKFLOWS.glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        assert "gh pr create" not in text and "catalog-snapshot-refresh" not in text, path.name


def test_the_commands_are_the_ones_the_scripts_take():
    """Each script's own parser reads the workflow's command line."""
    parser = load_script("ci/catalog_release.py")._parser()
    for job, step in (
        ("pack", "Pack the payload and the manifest to sign"),
        ("publish", "Publish on the release `catalog`"),
    ):
        argv = shlex.split(_run(job, step))
        assert argv[:2] == ["python", "scripts/ci/catalog_release.py"]
        assert parser.parse_args(argv[2:]).command == job
    reference = _steps("build")["Take the last published catalog as the reference"]["run"]
    assert reference.startswith("python scripts/dev/pull_catalog.py ")
    assert "--if-published" in reference


# ---------------------------------------------------------------- the steps, run


@needs_bash
@pytest.mark.parametrize("ref", ["refs/heads/feature", "refs/tags/v1.6.0", ""])
def test_a_dispatch_from_another_ref_is_refused_first(tmp_path, ref):
    step = JOBS["build"]["steps"][0]
    assert step["name"] == MAIN_ONLY
    refused = _bash(step["run"], tmp_path, GITHUB_REF=ref)
    assert refused.returncode == 1 and "from main only" in refused.stdout
    assert _bash(step["run"], tmp_path, GITHUB_REF="refs/heads/main").returncode == 0


@needs_bash
@pytest.mark.parametrize("reason", ["", 'the "reader" $(changed)'])
def test_the_build_step_passes_the_format_and_the_reason_as_they_are(tmp_path, reason):
    (tmp_path / "src" / "database").mkdir(parents=True)
    (tmp_path / "src" / "database" / "catalog_snapshot_mlx.json").write_text("[]")
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "python").write_text('#!/bin/sh\nfor a in "$@"; do echo "$a"; done\n')
    (tools / "python").chmod(0o755)
    done = _bash(
        _steps("build")["Build and rank the ${{ matrix.format }} catalog"]["run"],
        tmp_path,
        PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
        FORMAT="mlx",
        ACCEPT_REGRESSION=reason,
        GITHUB_STEP_SUMMARY="/dev/null",
    )
    assert done.returncode == 0, done.stderr
    argv = done.stdout.splitlines()
    accepted = ["--accept-regression", reason] if reason else []
    assert argv == [
        "-m",
        "src.database.catalog_snapshot",
        "--format",
        "mlx",
        "--summary",
        "/dev/null",
        *accepted,
    ]
    assert int((tmp_path / "built" / "built_at_mlx").read_text()) > 1_700_000_000
    assert (tmp_path / "built" / "catalog_snapshot_mlx.json").is_file()


def _signs_ed25519() -> bool:
    """OpenSSL 3 or later: macOS's own LibreSSL has no `pkeyutl -rawin`."""
    if shutil.which("openssl") is None:
        return False
    version = subprocess.run(["openssl", "version"], capture_output=True, text=True).stdout
    return re.match(r"OpenSSL ([3-9]|\d\d)\.", version) is not None


@needs_bash
def test_the_signing_step_signs_what_the_app_verifies(tmp_path, monkeypatch):
    if not _signs_ed25519():
        assert not (sys.platform == "linux" and os.environ.get("CI")), "the runner's openssl"
        pytest.skip("needs OpenSSL 3 or later")
    key = Key()
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (key.public,))
    manifest = {
        "schema": 1,
        "sequence": 10,
        "generated_at": "2027-01-15T08:00:00Z",
        "min_app_schema": 1,
        "payload": "catalog-10.json.gz",
        "sha256": "0" * 64,
        "size": 1,
    }
    raw = json.dumps(manifest).encode()
    (tmp_path / "packed").mkdir()
    (tmp_path / "packed" / "to-sign").write_bytes(trust.CONTEXT + raw)
    # The secret as `gh secret set ... < key.pem` stores it, its last newline or not.
    for secret in (key.pem, key.pem.rstrip("\n")):
        done = _bash(_run("sign", "Sign"), tmp_path, CATALOG_SIGNING_KEY=secret)
        assert done.returncode == 0, done.stderr
        assert key.pem.splitlines()[1] not in done.stdout + done.stderr
        signature = (tmp_path / "signed" / "signature").read_bytes()
        assert trust.open_manifest(trust.signed_manifest(raw, signature)).sequence == 10
        assert not list(tmp_path.rglob("*.pem"))  # the key does not outlive the step


@needs_bash
def test_without_the_secret_nothing_is_signed(tmp_path):
    (tmp_path / "packed").mkdir()
    (tmp_path / "packed" / "to-sign").write_bytes(b"x")
    done = _bash(_run("sign", "Sign"), tmp_path, CATALOG_SIGNING_KEY="")
    assert done.returncode == 1
    assert "has no secret CATALOG_SIGNING_KEY" in done.stdout
    assert not (tmp_path / "signed").exists()
