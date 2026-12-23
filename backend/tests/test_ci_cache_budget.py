"""The Actions cache cleanup of a closed pull request.

`actions-cache-cleanup.yml` deletes a closed pull request's entries: the
only `pull_request_target` workflow, with no checkout and nothing from the
pull request but its number, passed through `env:` and checked.
"""

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
WARMER = "cache-warmer.yml"
CLEANUP = "actions-cache-cleanup.yml"
CACHES = ("pip", "npm", "e5_gguf", "llama_server")
PREFIXED = ("pip", "npm")
KEYS_RUN = 'python scripts/ci/actions_cache.py keys --os "$RUNNER_OS" --arch "$RUNNER_ARCH"'


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    return workflow.get("on", workflow.get(True))


def _workflows() -> dict:
    return {path.name: _load(path.name) for path in sorted(WORKFLOWS.glob("*.yml"))}


def _jobs():
    """Every (workflow, job id, job) with steps, aliased step lists once."""
    seen = set()
    for name, workflow in _workflows().items():
        for job_id, job in workflow["jobs"].items():
            steps = job.get("steps")
            if steps is None or id(steps) in seen:
                continue
            seen.add(id(steps))
            yield name, job_id, job


def _uses(step: dict) -> str:
    return step.get("uses", "")


def _cache_steps():
    for name, job_id, job in _jobs():
        for step in job["steps"]:
            if _uses(step).startswith("actions/cache"):
                yield name, job_id, job, step


def _key_name(expression: str) -> str:
    match = re.fullmatch(r"\$\{\{ steps\.cache-keys\.outputs\.(\w+) \}\}", expression)
    assert match, f"a cache key not taken from the key script: {expression!r}"
    return match.group(1)


def _step(job: dict, name: str) -> dict:
    (step,) = [s for s in job["steps"] if s.get("name") == name]
    return step


# ------------------------------------------------------------ the cleanup


def test_the_cleanup_runs_when_a_pull_request_closes():
    workflow = _load(CLEANUP)
    assert _triggers(workflow) == {"pull_request_target": {"types": ["closed"]}}
    assert workflow["permissions"] == {}
    (job,) = workflow["jobs"].values()
    assert job["permissions"] == {"actions": "write"}
    assert isinstance(job["timeout-minutes"], int)


def test_the_cleanup_runs_no_code_of_the_pull_request():
    (job,) = _load(CLEANUP)["jobs"].values()
    for step in job["steps"]:
        # No action at all, a checkout least of all: only `gh api` calls.
        assert "uses" not in step, step
        assert "${{" not in step["run"], step["name"]
    (step,) = job["steps"]
    assert step["env"]["PR_NUMBER"] == "${{ github.event.pull_request.number }}"
    assert "grep -Eq '^[1-9][0-9]{0,9}$'" in step["run"]
    assert 'ref="refs/pull/$PR_NUMBER/merge"' in step["run"]
    assert "gh api" in step["run"] and "-X DELETE" in step["run"]


def test_pull_request_target_is_the_cleanups_alone():
    for name, workflow in _workflows().items():
        if name != CLEANUP:
            assert "pull_request_target" not in _triggers(workflow), name


def test_no_run_script_interpolates_the_event():
    for name, job_id, job in _jobs():
        for step in job["steps"]:
            for expression in re.findall(r"\$\{\{[^}]*\}\}", step.get("run", "")):
                assert "github.event" not in expression, (name, job_id, step.get("name"))
                assert "inputs." not in expression, (name, job_id, step.get("name"))
