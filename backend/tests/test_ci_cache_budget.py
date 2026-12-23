"""The Actions cache budget: one writer on `main`, readers everywhere else.

- `cache-warmer.yml` runs on every push to `main` and is the only workflow
  that writes a cache entry: pip and npm per runner (the macOS leg only when
  its keys moved or its entry is gone), the e5 GGUF (Linux, Windows) and the
  contract's `llama-server` (Linux, with its sha256). In the same run it
  purges `main`'s superseded entries and every merge-queue and tag entry.
- Every other workflow, the merge queue, pull requests and tags included,
  restores (`actions/cache/restore`) and never saves, and so does every local
  composite action (the release legs' steps, .github/actions/release-build); no `cache:` input on
  `actions/setup-python` or `actions/setup-node` (those save on their own).
- Every key comes from `scripts/ci/actions_cache.py keys`, so writer and
  readers name the same entry; each cache has one path everywhere (the path
  is part of an entry's version: another path never restores it).
- `actions-cache-cleanup.yml` deletes a closed pull request's entries: the
  only `pull_request_target` workflow, with no checkout and nothing from the
  pull request but its number, passed through `env:` and checked.
- On a push to `main`, frontend-ci does not run and backend-ci runs its
  advisory macOS leg only: the Linux and Windows re-tests of a tree the merge
  queue already tested are gone (`test_ci_merge_queue_legs.py`).
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
ACTIONS = WORKFLOWS.parent / "actions"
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
    """Every (workflow, job id, job) with steps, aliased step lists once, then
    every local composite action as one job of its own (`runs.steps`): the
    release legs run theirs from .github/actions/release-build."""
    seen = set()
    for name, workflow in _workflows().items():
        for job_id, job in workflow["jobs"].items():
            steps = job.get("steps")
            if steps is None or id(steps) in seen:
                continue
            seen.add(id(steps))
            yield name, job_id, job
    for path in sorted(ACTIONS.glob("*/action.yml")):
        action = yaml.safe_load(path.read_text(encoding="utf-8"))
        name = path.relative_to(WORKFLOWS.parent).as_posix()
        yield name, "runs", {"steps": action["runs"]["steps"]}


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


# ------------------------------------------------------ one writer, on main


def test_the_composite_actions_are_walked_too():
    # The release legs run their steps from .github/actions/release-build: a
    # job there is a checkout and a `uses`, so a rule that read the workflows
    # alone would hold none of the release's caches.
    walked = {name: job for name, _, job in _jobs()}
    action = "actions/release-build/action.yml"
    assert action in walked
    names = [step.get("name") for step in walked[action]["steps"]]
    for name in ("Cache keys", "Restore the pip cache", "Restore the npm cache"):
        assert name in names, name
    assert "release.yml" in walked and "release-cuda.yml" in walked


def test_only_the_warmer_saves_a_cache():
    for name, job_id, job, step in _cache_steps():
        uses = _uses(step)
        if name == WARMER:
            assert uses.startswith(("actions/cache/restore@", "actions/cache/save@")), step
        else:
            assert uses.startswith("actions/cache/restore@"), (name, job_id, step.get("name"))


# Actions that save to the Actions cache on their own, and the input that
# decides it: (input, the value that keeps them out, the default when unset).
CACHE_WRITING_INPUTS = {
    "actions/setup-python": ("cache", None),
    "actions/setup-node": ("cache", None),
    # Its post step saves the downloaded toolkit unless told not to.
    "Jimver/cuda-toolkit": ("use-github-cache", False),
}


def test_no_action_saves_a_cache_of_its_own():
    for name, job_id, job in _jobs():
        for step in job["steps"]:
            action = _uses(step).split("@")[0]
            if action not in CACHE_WRITING_INPUTS:
                continue
            option, off = CACHE_WRITING_INPUTS[action]
            value = step.get("with", {}).get(option)
            where = (name, job_id, step.get("name"))
            if off is None:
                assert option not in step.get("with", {}), where
            else:
                assert value is off, where


def test_the_warmer_runs_on_pushes_to_main_only():
    workflow = _load(WARMER)
    assert _triggers(workflow) == {"push": {"branches": ["main"]}}
    assert workflow["permissions"] == {}
    # A newer push replaces a pending run; a running one is never cancelled
    # halfway through a save.
    assert workflow["concurrency"]["cancel-in-progress"] is False


def test_the_warmers_restores_are_lookups():
    for step in _load(WARMER)["jobs"]["warm"]["steps"]:
        if _uses(step).startswith("actions/cache/restore@"):
            assert step["with"]["lookup-only"] is True, step["name"]
            assert "restore-keys" not in step["with"], step["name"]


def test_the_warmer_saves_each_cache_only_on_a_lookup_miss():
    steps = _load(WARMER)["jobs"]["warm"]["steps"]
    lookups = {
        _key_name(s["with"]["key"]): s["id"]
        for s in steps
        if _uses(s).startswith("actions/cache/restore@")
    }
    saves = {
        _key_name(s["with"]["key"]): s for s in steps if _uses(s).startswith("actions/cache/save@")
    }
    assert set(saves) == set(CACHES) == set(lookups)
    for cache, save in saves.items():
        assert f"steps.{lookups[cache]}.outputs.cache-hit != 'true'" in save["if"], cache


def test_every_restored_cache_has_its_writer():
    restored = {
        _key_name(step["with"]["key"])
        for name, _, _, step in _cache_steps()
        if name != WARMER and _uses(step).startswith("actions/cache/restore@")
    }
    assert restored == set(CACHES)


# ------------------------------------------------- one key, one path, per cache


def test_every_cache_step_takes_its_key_from_the_key_script():
    for name, job_id, job, step in _cache_steps():
        cache = _key_name(step["with"]["key"])
        assert cache in CACHES, (name, job_id, cache)
        restore_keys = step["with"].get("restore-keys")
        if restore_keys is not None:
            assert cache in PREFIXED, (name, job_id, step["name"])
            assert _key_name(restore_keys) == f"{cache}_prefix"
        ids = [s.get("id") for s in job["steps"]]
        assert "cache-keys" in ids, (name, job_id)
        keys = job["steps"][ids.index("cache-keys")]
        assert keys["run"].startswith(KEYS_RUN), (name, job_id)
        assert keys["run"].rstrip().endswith('>> "$GITHUB_OUTPUT"'), (name, job_id)
        assert ids.index("cache-keys") < job["steps"].index(step), (name, job_id)


def test_each_cache_has_one_path_everywhere():
    paths: dict[str, set] = {}
    for name, job_id, job, step in _cache_steps():
        cache = _key_name(step["with"]["key"])
        paths.setdefault(cache, set()).add(step["with"]["path"].strip())
    assert paths == {
        "pip": {"${{ steps.pip-cache.outputs.dir }}"},
        "npm": {"${{ steps.npm-cache.outputs.dir }}"},
        "e5_gguf": {"backend/artifacts/kb-embedder"},
        "llama_server": {
            "backend/artifacts/llama-cpp/cpu/bin/llama-server\n"
            "backend/artifacts/llama-cpp/cpu/bin/llama-server.sha256"
        },
    }


def test_the_cache_folders_are_found_the_same_way_everywhere():
    for name, job_id, job, step in _cache_steps():
        cache = _key_name(step["with"]["key"])
        if cache not in PREFIXED:
            continue
        ids = [s.get("id") for s in job["steps"]]
        folder = job["steps"][ids.index(f"{cache}-cache")]["run"]
        expected = {
            "pip": 'echo "dir=$(python -m pip cache dir)" >> "$GITHUB_OUTPUT"',
            "npm": 'echo "dir=$(npm config get cache)" >> "$GITHUB_OUTPUT"',
        }[cache]
        assert folder.strip() == expected, (name, job_id)


def test_a_restored_llama_server_is_checked_against_its_digest():
    for name, job_id, job, step in _cache_steps():
        if _key_name(step["with"]["key"]) != "llama_server" or name == WARMER:
            continue
        hit = f"steps.{step['id']}.outputs.cache-hit == 'true'"
        (verify,) = [s for s in job["steps"] if "digest verify" in s.get("run", "")]
        assert hit in verify["if"], (name, job_id)


# --------------------------------------------------------------- the warmer


def test_the_warmer_jobs_ask_for_what_they_use_only():
    jobs = _load(WARMER)["jobs"]
    assert set(jobs) == {"plan", "warm", "purge"}
    # Listing main's entries needs `actions: read`, deleting them `write`; a
    # save goes through the runner's own cache token, not this one.
    assert jobs["plan"]["permissions"] == {"contents": "read", "actions": "read"}
    assert jobs["warm"]["permissions"] == {"contents": "read"}
    assert jobs["purge"]["permissions"] == {"contents": "read", "actions": "write"}
    for job in jobs.values():
        assert isinstance(job["timeout-minutes"], int)
        for step in job["steps"]:
            if _uses(step).startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False


def test_the_plan_decides_the_legs_the_macos_one_included():
    jobs = _load(WARMER)["jobs"]
    plan = jobs["plan"]
    (run,) = [s for s in plan["steps"] if "actions_cache.py plan" in s.get("run", "")]
    assert run["env"]["GITHUB_TOKEN"] == "${{ github.token }}"
    assert "|" not in run["run"].replace("||", "")  # the script's status is the step's
    assert set(plan["outputs"]) == {"keys", "legs"}
    warm = jobs["warm"]
    assert warm["needs"] == "plan"
    assert warm["if"] == "needs.plan.outputs.legs != '[]'"
    # No static leg: macOS runs only when the plan names it (its pip or npm
    # key moved, or its entry is gone).
    assert warm["strategy"]["matrix"] == {"include": "${{ fromJSON(needs.plan.outputs.legs) }}"}
    assert warm["runs-on"] == "${{ matrix.os }}"
    assert warm["strategy"]["fail-fast"] is False


def test_a_warmer_leg_checks_its_keys_against_the_plan():
    keys = _step(_load(WARMER)["jobs"]["warm"], "Cache keys")
    assert keys["id"] == "cache-keys"
    assert '--planned "$PLANNED"' in keys["run"]
    assert keys["env"]["PLANNED"] == "${{ needs.plan.outputs.keys }}"


def test_the_warmer_fills_what_the_readers_install():
    steps = _load(WARMER)["jobs"]["warm"]["steps"]
    runs = "\n".join(s.get("run", "") for s in steps)
    # backend-ci and N1: the dev entrypoint within the prod lock.
    assert "check_backend_lock.py constraints" in runs
    assert "backend/requirements/entrypoints/dev/$REQS" in runs
    # The smoke gate and the release: the prod lock through their own script,
    # kept off the job's PATH and environment.
    assert (
        "env -u GITHUB_PATH -u GITHUB_ENV bash scripts/ci/install_backend_requirements.sh" in runs
    )
    assert "npm ci --ignore-scripts" in runs
    assert "scripts/dev/backend/build_e5_gguf.py" in runs
    assert "bash scripts/dev/backend/build-llamacpp-cpu-linux.sh" in runs


def test_the_server_is_compiled_with_the_dev_venvs_cmake():
    # As backend-ci and N1 compile it on a miss: the dev entrypoint's cmake
    # (meta/dev.txt), never whichever one the runner image carries.
    steps = _load(WARMER)["jobs"]["warm"]["steps"]
    names = [s.get("name") for s in steps]
    venv = _step({"steps": steps}, "Create the dev venv")
    assert "steps.pip-lookup.outputs.cache-hit != 'true'" in venv["if"]
    assert "matrix.llama && steps.llama-lookup.outputs.cache-hit != 'true'" in venv["if"]
    assert names.index("Look up the contract's llama-server") < names.index("Create the dev venv")
    compile_ = _step({"steps": steps}, "Compile the contract's llama-server")
    assert names.index("Create the dev venv") < names.index("Compile the contract's llama-server")
    assert "test -x backend/venv/bin/cmake" in compile_["run"]


def test_the_pip_cache_is_saved_before_anything_else_fills_it():
    # The e5 conversion installs torch into its own venv: saved after it,
    # the pip entry would carry it.
    steps = _load(WARMER)["jobs"]["warm"]["steps"]
    names = [s.get("name") for s in steps]
    assert names.index("Save the pip cache") < names.index("Produce the KB embedding GGUF")


def test_the_warmer_records_the_servers_digest_before_saving_it():
    steps = _load(WARMER)["jobs"]["warm"]["steps"]
    names = [s.get("name") for s in steps]
    digest = _step({"steps": steps}, "Record the compiled llama-server's digest")
    assert "llama_contract_infra.py digest write" in digest["run"]
    assert names.index("Record the compiled llama-server's digest") < names.index(
        "Save the contract's llama-server"
    )
    for name in ("Compile the contract's llama-server", "Save the contract's llama-server"):
        assert "matrix.llama" in _step({"steps": steps}, name)["if"]
    for name in ("Produce the KB embedding GGUF", "Save the KB embedding GGUF"):
        assert "matrix.e5" in _step({"steps": steps}, name)["if"]


def test_the_purge_runs_after_the_legs_even_when_none_ran():
    purge = _load(WARMER)["jobs"]["purge"]
    assert purge["needs"] == ["plan", "warm"]
    assert "!cancelled()" in purge["if"]
    assert "needs.plan.result == 'success'" in purge["if"]
    (run,) = [s for s in purge["steps"] if "actions_cache.py purge" in s.get("run", "")]
    assert run["env"]["KEYS"] == "${{ needs.plan.outputs.keys }}"
    assert '--keys "$KEYS"' in run["run"]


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


# A stand-in for `gh api`: a GET prints the listing through the real `jq`
# with the step's filter (gh applies `--jq` the same way); a DELETE records
# the id, answering 404 for an id in $FAKE_GONE.
FAKE_GH = r"""#!/usr/bin/env bash
set -euo pipefail
filter=""
method=GET
path=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    api|--paginate) shift ;;
    -X) method="$2"; shift 2 ;;
    -f|-F) echo "$2" >> "$FAKE_DIR/fields"; shift 2 ;;
    --jq) filter="$2"; shift 2 ;;
    *) path="$1"; shift ;;
  esac
done
if [ "$method" = GET ]; then
  jq -r "$filter" "$FAKE_DIR/listing.json"
  exit 0
fi
id="${path##*/}"
echo "$id" >> "$FAKE_DIR/deleted"
if grep -qx "$id" "$FAKE_DIR/gone" 2>/dev/null; then
  echo "gh: Not Found (HTTP 404)" >&2
  exit 1
fi
"""

needs_bash_and_jq = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash") or not shutil.which("jq"),
    reason="runs the step under bash with jq",
)


def _run_cleanup(tmp_path, listing, pr="42", gone=()):
    (step,) = next(iter(_load(CLEANUP)["jobs"].values()))["steps"]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(FAKE_GH, encoding="utf-8")
    gh.chmod(0o755)
    (tmp_path / "listing.json").write_text(json.dumps(listing), encoding="utf-8")
    (tmp_path / "gone").write_text("".join(f"{i}\n" for i in gone), encoding="utf-8")
    summary = tmp_path / "summary.md"
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "FAKE_DIR": str(tmp_path),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_STEP_SUMMARY": str(summary),
        "GH_TOKEN": "t",
        "REPO": "erudi-app/erudi",
        "PR_NUMBER": pr,
    }
    done = subprocess.run(
        ["bash", "-c", step["run"]], env=env, capture_output=True, text=True, check=False
    )
    deleted = tmp_path / "deleted"
    ids = deleted.read_text(encoding="utf-8").split() if deleted.exists() else []
    return done, ids


@needs_bash_and_jq
def test_a_hostile_key_never_makes_the_cleanup_delete_another_entry(tmp_path):
    # A pull request's own workflow chooses its keys: one carrying a newline
    # and a main entry's id must not reach a DELETE, nor the log as a
    # workflow command.
    hostile = "x\n999 0 y\n::error::injected"
    listing = {
        "total_count": 3,
        "actions_caches": [
            {"id": 7, "ref": "refs/pull/42/merge", "key": hostile, "size_in_bytes": 1},
            {"id": 8, "ref": "refs/pull/42/merge", "key": "pip-a", "size_in_bytes": 1},
            # Another ref in the answer (the server filter is not trusted).
            {"id": 999, "ref": "refs/heads/main", "key": "pip-main", "size_in_bytes": 1},
        ],
    }
    done, ids = _run_cleanup(tmp_path, listing)
    assert done.returncode == 0, done.stdout + done.stderr
    assert ids == ["7", "8"]
    assert "injected" not in done.stdout and "pip-a" not in done.stdout
    assert "ref=refs/pull/42/merge" in (tmp_path / "fields").read_text(encoding="utf-8")


@needs_bash_and_jq
def test_an_entry_already_gone_is_not_a_cleanup_failure(tmp_path):
    listing = {
        "total_count": 1,
        "actions_caches": [{"id": 5, "ref": "refs/pull/42/merge", "key": "k", "size_in_bytes": 1}],
    }
    done, ids = _run_cleanup(tmp_path, listing, gone=(5,))
    assert done.returncode == 0, done.stdout + done.stderr
    assert ids == ["5"]


@needs_bash_and_jq
@pytest.mark.parametrize("pr", ["", "0", "42; rm -rf /", "1e3", "-1"])
def test_a_pull_request_number_that_is_not_one_deletes_nothing(tmp_path, pr):
    done, ids = _run_cleanup(tmp_path, {"total_count": 0, "actions_caches": []}, pr=pr)
    assert done.returncode == 1 and ids == []


def test_pull_request_target_is_the_cleanups_alone():
    for name, workflow in _workflows().items():
        if name != CLEANUP:
            assert "pull_request_target" not in _triggers(workflow), name


# What a `run:` script must never interpolate: the event payload and the
# head branch (both chosen by whoever opens the pull request), the inputs,
# and the index form that reaches either without the dotted name.
FORBIDDEN_IN_RUN = ("github.event", "github.head_ref", "github[", "inputs.", "inputs[")


def _expressions(text: str) -> list[str]:
    """Every `${{ ... }}` of ``text``, read as GitHub reads it: a `}`, a line
    break or a `}}` inside a quoted string does not end the expression (a
    quote is doubled to escape it). An unterminated one runs to the end."""
    found, start = [], text.find("${{")
    while start != -1:
        i, quoted = start + 3, False
        while i < len(text):
            if text[i] == "'":
                quoted = not quoted
            elif not quoted and text.startswith("}}", i):
                break
            i += 1
        found.append(text[start + 3 : i])
        start = text.find("${{", i + 2)
    return found


def _forbidden(expression: str) -> list[str]:
    compact = re.sub(r"\s+", "", expression)
    return [name for name in FORBIDDEN_IN_RUN if name.replace(" ", "") in compact]


@pytest.mark.parametrize(
    "text",
    [
        "echo ${{ github.event.pull_request.title }}",
        "echo ${{ format('{0}}', github.event.pull_request.title) }}",
        "echo ${{\n  github.event.pull_request.title\n}}",
        "git checkout ${{ github.head_ref }}",
        "echo ${{ github['event']['pull_request']['title'] }}",
        "echo ${{ github [ 'head_ref' ] }}",
        "echo ${{ inputs.purpose }}",
    ],
)
def test_the_scan_finds_a_hostile_interpolation(text):
    assert any(_forbidden(e) for e in _expressions(text)), text


def test_the_scan_lets_a_harmless_one_through():
    text = "echo ${{ matrix.os }} ${{ runner.temp }} ${{ github.workspace }}"
    assert not any(_forbidden(e) for e in _expressions(text))


def test_no_run_script_interpolates_the_event():
    for name, job_id, job in _jobs():
        for step in job["steps"]:
            for expression in _expressions(step.get("run", "")):
                assert not _forbidden(expression), (name, job_id, step.get("name"))


# ------------------------------------------------- the release quality stages


def test_the_release_quality_workflows_are_held_too():
    # They call quality.yml with `frozen_from`; every rule above reads them
    # (no save, no event interpolated into a script, no pull_request_target).
    workflows = _workflows()
    for name in ("release-quality.yml", "release-quality-rehearsal.yml"):
        assert name in workflows
        assert "pull_request_target" not in _triggers(workflows[name])
        for job in workflows[name]["jobs"].values():
            for step in job.get("steps", []):
                assert not _uses(step).startswith("actions/cache"), (name, step.get("name"))


def test_a_frozen_leg_reads_no_cache():
    # The frozen bench runs what the release froze, from no cache entry.
    steps = _load("quality.yml")["jobs"]["n1"]["steps"]
    cache_steps = [
        s
        for s in steps
        if s.get("id") == "cache-keys" or _uses(s).startswith("actions/cache/restore@")
    ]
    assert len(cache_steps) == 4
    for step in cache_steps:
        assert "inputs.frozen_from == ''" in step["if"], step["name"]


# ---------------------------------------------- no re-test of main's tree


def test_frontend_ci_does_not_run_on_pushes():
    assert set(_triggers(_load("frontend-ci.yml"))) == {"pull_request", "merge_group"}


def test_docs_installs_its_tooling_without_a_cache():
    # docs/requirements.txt is small and no warmer leg installs it.
    build = _load("docs.yml")["jobs"]["build"]
    (python,) = [s for s in build["steps"] if _uses(s).startswith("actions/setup-python@")]
    assert "cache" not in python["with"]
