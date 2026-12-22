"""The Hugging Face mock's contract job in ``.github/workflows/quality.yml``.

``backend/tests/contract/test_hf_mock_contract.py`` holds the mock's shapes to
the real Hub (a ``network`` test). It runs at the release tag, on dispatch,
and on the pull requests that could make the mock drift: a change to
``huggingface_hub`` in ``backend/requirements/`` (``scripts/ci/hf_surface.py``
reads the requirements diff) or to the mock itself. It is advisory: a Hub
that moved, or is down, is a warning annotation, never a red check, and it
never runs in the merge queue or at night.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github" / "workflows" / "quality.yml"
SURFACE = REPO / "scripts" / "ci" / "hf_surface.py"

sys.path.insert(0, str(SURFACE.parent))
import hf_surface  # noqa: E402


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _job():
    return _workflow()["jobs"]["hf-mock-contract"]


REQUIREMENT_BUMP = """\
diff --git a/backend/requirements/meta/base.txt b/backend/requirements/meta/base.txt
--- a/backend/requirements/meta/base.txt
+++ b/backend/requirements/meta/base.txt
@@ -3,7 +3,7 @@
 fastapi==0.1
-huggingface_hub==1.33.0
+huggingface_hub==1.34.0
 httpx==0.28
"""

LOCK_BUMP = """\
--- a/backend/requirements/lock/linux-cpu-prod.txt
+++ b/backend/requirements/lock/linux-cpu-prod.txt
@@ -1,2 +1,2 @@
-huggingface-hub==1.33.0 \\
+huggingface-hub==1.34.0 \\
"""

UNRELATED_BUMP = """\
--- a/backend/requirements/meta/base.txt
+++ b/backend/requirements/meta/base.txt
@@ -3,7 +3,7 @@
 huggingface_hub==1.33.0
-fastapi==0.1
+fastapi==0.2
"""


@pytest.mark.parametrize("diff", [REQUIREMENT_BUMP, LOCK_BUMP])
def test_a_huggingface_hub_change_in_the_requirements_runs_the_job(diff):
    assert hf_surface.decide([], diff) is True


def test_another_requirement_change_does_not(capsys):
    # The context line names huggingface_hub; only an added or removed line counts.
    assert hf_surface.decide(["backend/requirements/meta/base.txt"], UNRELATED_BUMP) is False


@pytest.mark.parametrize(
    "path",
    [
        "tools/inference-mock/hf_mock_server.py",
        "backend/tests/contract/test_hf_mock_contract.py",
        "scripts/ci/hf_surface.py",
    ],
)
def test_a_change_to_the_mock_or_its_contract_runs_the_job(path):
    assert hf_surface.decide([path], "") is True


def test_other_changes_do_not():
    assert hf_surface.decide(["backend/src/main.py", "frontend/src/App.jsx"], "") is False


def test_every_literal_surface_path_exists():
    for path in hf_surface.HF_SURFACE:
        assert (REPO / path).is_file(), path


def test_the_script_reads_the_changed_paths_and_the_diff(tmp_path):
    changed = tmp_path / "changed.txt"
    changed.write_text("backend/requirements/meta/base.txt\n")
    diff = tmp_path / "requirements.diff"
    diff.write_text(REQUIREMENT_BUMP)
    out = subprocess.run(
        [sys.executable, str(SURFACE), str(changed), str(diff)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out == "hf=true\n"


def test_the_paths_job_decides_the_contract_job():
    paths = _workflow()["jobs"]["paths"]
    assert paths["outputs"]["hf"] == "${{ steps.surface.outputs.hf }}"
    run = next(s for s in paths["steps"] if s.get("id") == "surface")["run"]
    assert "scripts/ci/hf_surface.py" in run
    assert "-- backend/requirements" in run
    # A dispatch on calibrate runs no test job; a tag and a dispatch run it.
    assert 'echo "hf=false"' in run and 'echo "hf=true"' in run


def test_the_contract_job_runs_the_network_test_advisory():
    job = _job()
    assert job["needs"] == "paths"
    assert "needs.paths.outputs.hf == 'true'" in job["if"]
    assert job["runs-on"] == "ubuntu-latest"
    assert job["permissions"] == {"contents": "read"}
    (step,) = [s for s in job["steps"] if "test_hf_mock_contract.py" in s.get("run", "")]
    assert step["env"]["ERUDI_TEST_NETWORK"] == "1"
    assert step["continue-on-error"] is True
    assert "-m network" in step["run"]
    (annotate,) = [s for s in job["steps"] if "::warning" in s.get("run", "")]
    assert step["id"] in annotate["if"] and "failure" in annotate["if"]


def test_the_contract_job_never_reaches_the_merge_queue_nor_the_night():
    on = _workflow()[True]  # YAML reads the `on:` key as True
    assert "merge_group" not in on and "schedule" not in on
