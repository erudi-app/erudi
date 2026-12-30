"""Where the workflows take a macOS runner, and what the required checks report on.

GitHub's hosted macOS runners are scarce, and a job that gets none is cancelled
and turns its run red, `continue-on-error` or not. No pull request, merge queue
entry nor push to `main` takes one.
"""

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_backend_ci_cancels_a_superseded_pull_request_run_and_no_other():
    # A tag's group carries the commit: a tag deleted and pushed again starts
    # its run beside the old commit's, never behind it.
    assert _load("backend-ci.yml")["concurrency"] == {
        "group": "backend-ci-${{ github.workflow }}-${{ github.ref }}-"
        "${{ github.ref_type == 'tag' && github.sha || '' }}",
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }
