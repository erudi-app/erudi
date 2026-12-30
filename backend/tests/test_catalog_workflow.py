"""The weekly publication of the catalog (``.github/workflows/catalog-publish.yml``), read as
data, and its signing step run for real with the machine's openssl.

- both formats are built on Linux: no job waits for a macOS runner;
- it runs from ``main`` only, once a week or on dispatch;
- the private key reaches the one step of one job, which uses no action;
- without a committed public key, nothing is built;
- one job may write to the repository, and it holds no key;
- the bot's snapshot pull request is gone, with its permissions.
"""

import base64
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
    # A build that publishes nothing never takes a publication's place in the queue.
    assert WORKFLOW["concurrency"] == {
        "group": "${{ inputs.build_only && format('catalog-build-{0}', github.ref) "
        "|| 'catalog-publish' }}",
        "cancel-in-progress": False,
    }


def test_both_formats_are_built_on_linux():
    assert JOBS["build"]["strategy"]["matrix"] == {"format": ["mlx", "gguf"]}
    assert set(JOBS["build"]["strategy"]["matrix"]["format"]) == set(trust.FORMATS)
    assert set(catalog_snapshot.FORMATS) == set(trust.FORMATS)
    assert {job["runs-on"] for job in JOBS.values()} == {"ubuntu-latest"}


def test_the_jobs_run_in_order_and_each_is_bounded():
    assert {name: job.get("needs") for name, job in JOBS.items()} == {
        "ready": None,
        "build": "ready",
        "pack": "build",
        "sign": "pack",
        "publish": "sign",
    }
    # `needs` skips a job whose dependency failed, unless its `if` says otherwise.
    assert {name: job["if"] for name, job in JOBS.items() if "if" in job} == {
        "ready": "${{ !inputs.build_only }}",
        "build": "${{ !cancelled() && (inputs.build_only || needs.ready.outputs.ready == 'true') }}",
        "pack": "${{ !inputs.build_only }}",
        "sign": "github.ref == 'refs/heads/main' && !inputs.build_only",
        "publish": "${{ !inputs.build_only }}",
    }
    assert all(0 < job["timeout-minutes"] <= 120 for job in JOBS.values())
    assert "continue-on-error" not in TEXT and "always()" not in TEXT


def test_a_build_only_run_builds_from_any_branch_and_publishes_nothing():
    """What judges a change of the discovery: the two catalogs, as artifacts."""
    triggers = WORKFLOW.get("on", WORKFLOW.get(True))
    option = triggers["workflow_dispatch"]["inputs"]["build_only"]
    assert (option["type"], option["default"], option["required"]) == ("boolean", False, False)
    # Every other job is off, whatever the branch: the one that refuses a branch, and the
    # three between the build and the release.
    assert {n for n, job in JOBS.items() if "!inputs.build_only" in job.get("if", "")} == (
        set(JOBS) - {"build"}
    )
    # The job that runs can neither write nor reach the key.
    assert JOBS["build"]["permissions"] == {"contents": "read"}
    assert "environment" not in JOBS["build"] and "secrets." not in json.dumps(JOBS["build"])
    # Its reference is the snapshots of the branch; nothing else of the build changes.
    skipped = {name: s["if"] for name, s in _steps("build").items() if "if" in s}
    assert skipped == {
        "Take the last published catalog as the reference": "${{ !inputs.build_only }}"
    }


def test_each_job_has_the_permissions_it_uses():
    assert WORKFLOW["permissions"] == {}
    assert {name: job["permissions"] for name, job in JOBS.items()} == {
        "ready": {"contents": "read"},
        "build": {"contents": "read"},
        "pack": {"contents": "read"},
        "sign": {},
        "publish": {"contents": "write", "actions": "read"},
    }


def test_the_key_reaches_the_one_step_of_a_job_without_actions():
    """Whatever runs before the signature in its job could read the key."""
    assert re.findall(r"secrets\.\w+", TEXT) == ["secrets.CATALOG_SIGNING_KEY"]
    assert [name for name, job in JOBS.items() if "environment" in job] == ["sign"]
    assert JOBS["sign"]["environment"] == "catalog-publish"
    (step,) = JOBS["sign"]["steps"]
    assert set(step) == {"name", "id", "env", "run"}  # no `uses`
    assert step["env"] == {
        "CATALOG_SIGNING_KEY": "${{ secrets.CATALOG_SIGNING_KEY }}",
        "TO_SIGN": "${{ needs.pack.outputs.to_sign }}",
    }
    commands = {line.split()[0] for line in step["run"].splitlines() if line.strip()}
    assert not commands & {"python", "python3", "pip", "node", "curl", "gh", "bash", "source"}


def test_the_bytes_to_sign_and_the_signature_travel_as_job_outputs():
    assert JOBS["pack"]["outputs"] == {"to_sign": "${{ steps.manifest.outputs.to_sign }}"}
    assert JOBS["sign"]["outputs"] == {"signature": "${{ steps.sign.outputs.signature }}"}
    step = _steps("publish")["Publish on the release `catalog`"]
    assert step["env"]["SIGNATURE"] == "${{ needs.sign.outputs.signature }}"


def test_nothing_is_built_before_a_key_is_looked_for():
    assert JOBS["ready"]["outputs"] == {"ready": "${{ steps.key.outputs.ready }}"}
    step = _steps("ready")["Look for a committed public key"]
    assert step["id"] == "key" and "catalog_release.py ready" in step["run"]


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
        ("ready", "Look for a committed public key"),
        ("pack", "Pack the payload and the manifest to sign"),
        ("publish", "Publish on the release `catalog`"),
    ):
        argv = shlex.split(_run(job, step))
        assert argv[:2] == ["python", "scripts/ci/catalog_release.py"]
        # A run id is a number.
        argv = ["7" if arg == "$GITHUB_RUN_ID" else arg for arg in argv[2:]]
        assert parser.parse_args(argv).command == job
    reference = _steps("build")["Take the last published catalog as the reference"]["run"]
    # The whole command: whatever would let the build go on without its reference is a change.
    assert reference == (
        'python scripts/dev/pull_catalog.py --repo "$GITHUB_REPOSITORY" --if-published'
    )


# ---------------------------------------------------------------- the steps, run


@needs_bash
@pytest.mark.parametrize("ref", ["refs/heads/feature", "refs/tags/v1.6.0", ""])
def test_a_dispatch_from_another_ref_is_refused_first(tmp_path, ref):
    step = JOBS["ready"]["steps"][0]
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
    (tools / "python").write_text(
        # The build takes its time after the clock is read: the sequence is the content's age.
        '#!/bin/sh\ncat "$RUNNER_TEMP/built/built_at_mlx" > at_build || exit 9\n'
        'for a in "$@"; do echo "$a"; done\n'
    )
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
    assert int((tmp_path / "at_build").read_text()) > 1_700_000_000
    assert (tmp_path / "built" / "built_at_mlx").read_text() == (tmp_path / "at_build").read_text()
    assert (tmp_path / "built" / "catalog_snapshot_mlx.json").is_file()


def _signs_ed25519() -> bool:
    """OpenSSL 3 or later: macOS's own LibreSSL has no `pkeyutl -rawin`."""
    if shutil.which("openssl") is None:
        return False
    version = subprocess.run(["openssl", "version"], capture_output=True, text=True).stdout
    return re.match(r"OpenSSL ([3-9]|\d\d)\.", version) is not None


def _sign(tmp_path: Path, to_sign: bytes, key: str) -> tuple:
    output, temporary = tmp_path / "output", tmp_path / "tmp"
    output.write_text("")
    temporary.mkdir(exist_ok=True)
    done = _bash(
        _run("sign", "Sign"),
        tmp_path,
        CATALOG_SIGNING_KEY=key,
        TO_SIGN=base64.b64encode(to_sign).decode(),
        GITHUB_OUTPUT=str(output),
        TMPDIR=str(temporary),
    )
    assert list(temporary.iterdir()) == []  # the key does not outlive the step
    return done, output.read_text()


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
        "generated_at": trust.generated_at(10),
        "min_app_schema": 1,
        "payload": "catalog-10.json.gz",
        "sha256": "0" * 64,
        "size": 1,
    }
    raw = json.dumps(manifest, indent=1).encode() + b"\n"
    # The bytes as `pack` hands them over.
    (tmp_path / "packed").mkdir()
    (tmp_path / "packed" / "to-sign").write_bytes(trust.CONTEXT + raw)
    handed = tmp_path / "handed"
    done = _bash(_run("pack", "Hand over the bytes to sign"), tmp_path, GITHUB_OUTPUT=str(handed))
    assert done.returncode == 0, done.stderr
    name, _, value = handed.read_text().rstrip("\n").partition("=")
    assert name == "to_sign" and base64.b64decode(value, validate=True) == trust.CONTEXT + raw
    # The secret as `gh secret set ... < key.pem` stores it, its last newline or not.
    for secret in (key.pem, key.pem.rstrip("\n")):
        done, output = _sign(tmp_path, trust.CONTEXT + raw, secret)
        assert done.returncode == 0, done.stderr
        assert key.pem.splitlines()[1] not in done.stdout + done.stderr + output
        name, _, value = output.rstrip("\n").partition("=")
        assert name == "signature"
        signature = base64.b64decode(value, validate=True)
        assert trust.open_manifest(trust.signed_manifest(raw, signature)).sequence == 10


@needs_bash
@pytest.mark.parametrize(
    "to_sign", [b"", b"{}", b"x" + trust.CONTEXT, trust.CONTEXT + b"x" * 4096], ids=len
)
def test_the_key_signs_nothing_but_a_manifest(tmp_path, to_sign):
    done, output = _sign(tmp_path, to_sign, Key().pem)
    assert done.returncode == 1 and output == ""
    assert "not a catalog manifest" in done.stdout


@needs_bash
def test_without_the_secret_nothing_is_signed(tmp_path):
    done, output = _sign(tmp_path, trust.CONTEXT + b"{}", "")
    assert done.returncode == 1 and output == ""
    assert "has no secret CATALOG_SIGNING_KEY" in done.stdout
