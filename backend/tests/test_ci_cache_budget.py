"""The Actions cache budget: one writer per cache on `main`, readers everywhere else.

- `cache-warmer.yml` runs on every push to `main` and writes every cache but
  one: pip and npm (Linux, Windows), the e5 GGUF (Linux, Windows) and the
  contract's `llama-server` (Linux, with its sha256). It has no macOS leg, so
  no macOS job reads a cache: each downloads. In the same run it purges `main`'s
  superseded entries (the CUDA compile cache's included) and every
  merge-queue and tag entry.
- `cuda-compile-cache.yml` writes the CUDA compile cache (ccache, Windows and
  Linux) and nothing else: on a push to `main` that changes one of its
  inputs (the llama.cpp pin, the CUDA build scripts, the pinned ccache, the
  key script), compiled on a lookup miss only, cold, with the release's
  toolchain. The warmer never compiles it. The release's CUDA legs restore it
  (by prefix too) and compile through ccache; no other leg names it.
- Every other workflow, the merge queue, pull requests and tags included,
  restores (`actions/cache/restore`) and never saves, and so does every local
  composite action (the release legs' steps, .github/actions/release-build); no `cache:` input on
  `actions/setup-python` or `actions/setup-node` (those save on their own).
- Every key comes from `scripts/ci/actions_cache.py keys`, so writer and
  readers name the same entry; each cache has one path everywhere (the path
  is part of an entry's version: another path never restores it).
- A closed or merged pull request's entries go with the warmer's purge
  (`actions: write`, `pull-requests: read` to read the state); no workflow runs
  on `pull_request_target`.
- On a push to `main`, neither frontend-ci nor backend-ci runs: the merge
  queue already tested that tree (`test_ci_merge_queue_legs.py`).
"""

import importlib.util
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
CUDA_WRITER = "cuda-compile-cache.yml"
RELEASE_BUILD = "actions/release-build/action.yml"
WARMED = ("pip", "npm", "e5_gguf", "llama_server")
CACHES = (*WARMED, "ccache_cuda")
PREFIXED = ("pip", "npm", "ccache_cuda")
# Which workflow saves which cache: one writer each.
WRITERS = {WARMER: set(WARMED), CUDA_WRITER: {"ccache_cuda"}}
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


def test_each_cache_has_one_writer_on_main():
    saved: dict[str, set] = {}
    for name, job_id, job, step in _cache_steps():
        uses = _uses(step)
        if uses.startswith("actions/cache/save@"):
            saved.setdefault(name, set()).add(_key_name(step["with"]["key"]))
        else:
            assert uses.startswith("actions/cache/restore@"), (name, job_id, step.get("name"))
    assert saved == WRITERS


def test_the_warmer_never_compiles_the_cuda_compile_cache():
    # A full CUDA compile takes hours: it belongs to its own writer, never to
    # the run every merge starts.
    text = (WORKFLOWS / WARMER).read_text(encoding="utf-8")
    for word in ("ccache", "build-llamacpp-cuda", "Jimver/cuda-toolkit"):
        assert word not in text, word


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
    assert set(saves) == set(WARMED) == set(lookups)
    for cache, save in saves.items():
        assert f"steps.{lookups[cache]}.outputs.cache-hit != 'true'" in save["if"], cache


def test_every_restored_cache_has_its_writer():
    restored = {
        _key_name(step["with"]["key"])
        for name, _, _, step in _cache_steps()
        if name not in WRITERS and _uses(step).startswith("actions/cache/restore@")
    }
    assert restored == set(CACHES)


def test_no_macos_runner_reads_a_cache():
    # The warmer writes no macOS entry: a job that only runs on macOS has no
    # cache step, and a step shared with other runners skips itself there.
    # catalog-snapshot.yml keeps its restore (a miss) until its macOS leg goes.
    for job_name in (("e2e-mac.yml", "e2e-mac"), ("quality.yml", "mlx-integration")):
        steps = _load(job_name[0])["jobs"][job_name[1]]["steps"]
        for step in steps:
            assert step.get("id") != "cache-keys", job_name
            assert not _uses(step).startswith("actions/cache"), job_name
    shared = {
        "backend-ci.yml": _load("backend-ci.yml")["jobs"]["backend-ci"]["steps"],
        "app-build-smoke.yml": _load("app-build-smoke.yml")["jobs"]["app-smoke"]["steps"],
        "quality.yml": _load("quality.yml")["jobs"]["n1"]["steps"],
        RELEASE_BUILD: _release_steps(),
    }
    guarded = ("cache-keys", "pip-cache", "npm-cache")
    for name, steps in shared.items():
        for step in steps:
            uses_pip_or_npm = _uses(step).startswith("actions/cache/restore@") and _key_name(
                step["with"]["key"]
            ) in ("pip", "npm")
            if step.get("id") in guarded or uses_pip_or_npm:
                assert "runner.os != 'macOS'" in str(step.get("if")), (name, step.get("name"))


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
        "ccache_cuda": {CCACHE_DIR},
    }


def test_the_cache_folders_are_found_the_same_way_everywhere():
    for name, job_id, job, step in _cache_steps():
        cache = _key_name(step["with"]["key"])
        if cache not in ("pip", "npm"):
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
    # The purge reads a pull request's state before deleting its entries.
    assert jobs["purge"]["permissions"] == {
        "contents": "read",
        "actions": "write",
        "pull-requests": "read",
    }
    for job in jobs.values():
        assert isinstance(job["timeout-minutes"], int)
        for step in job["steps"]:
            if _uses(step).startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False


def test_the_plan_decides_the_legs():
    jobs = _load(WARMER)["jobs"]
    plan = jobs["plan"]
    (run,) = [s for s in plan["steps"] if "actions_cache.py plan" in s.get("run", "")]
    assert run["env"]["GITHUB_TOKEN"] == "${{ github.token }}"
    assert "|" not in run["run"].replace("||", "")  # the script's status is the step's
    assert set(plan["outputs"]) == {"keys", "legs"}
    warm = jobs["warm"]
    assert warm["needs"] == "plan"
    assert warm["if"] == "needs.plan.outputs.legs != '[]'"
    # No static leg: a runner starts only when the plan names it.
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


# -------------------------------------------------- the CUDA compile cache

CCACHE_DIR = "${{ runner.temp }}/ccache-cuda"
LAUNCHER = "${{ steps.ccache.outputs.path }}"
# What the CUDA compiles run with, in the writer and in the release alike:
# ccache as CMake's launcher of every language the build compiles (nvcc
# included), the compiler checked by content (its mtime differs on every
# fresh runner, so `mtime` would miss everything) and a bounded entry: 1 GB
# per OS, so even two entries per OS (a superseded one and its successor)
# and the warmer's 3 to 4 GB stay under the repository's 10 GB.
CCACHE_ENV = {
    "CMAKE_C_COMPILER_LAUNCHER": LAUNCHER,
    "CMAKE_CXX_COMPILER_LAUNCHER": LAUNCHER,
    "CMAKE_CUDA_COMPILER_LAUNCHER": LAUNCHER,
    "CCACHE_DIR": CCACHE_DIR,
    "CCACHE_COMPILERCHECK": "content",
    "CCACHE_MAXSIZE": "1G",
}
CUDA_COMPILES = {
    "Build the CUDA llama-server (Windows CUDA leg)": (
        "Windows",
        "pwsh",
        "./scripts/dev/backend/build-llamacpp-cuda-win.ps1",
    ),
    "Build the CUDA llama-server (Linux CUDA leg)": (
        "Linux",
        "bash",
        "bash scripts/dev/backend/build-llamacpp-cuda-linux.sh",
    ),
}
CCACHE_REPORT = "Report the CUDA compile cache"
# The steps the writer runs exactly as the release's CUDA legs do: the same
# toolkit, the same toolchain (the lock's cmake on Windows), the same ccache,
# the same compile. A hit needs the same compiler and the same command line.
SHARED = (
    "Install CUDA Toolkit (Windows — network)",
    "Install CUDA Toolkit (Linux — toolkit-only, no driver)",
    "Free disk space (Linux CUDA build)",
    "Install backend dependencies",
    "Install ccache",
    *CUDA_COMPILES,
    CCACHE_REPORT,
)
MISS = "steps.ccache-lookup.outputs.cache-hit != 'true'"


def _key_script():
    spec = importlib.util.spec_from_file_location(
        "erudi_actions_cache_budget", WORKFLOWS.parents[1] / "scripts/ci/actions_cache.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _writer_job() -> dict:
    (job,) = _load(CUDA_WRITER)["jobs"].values()
    return job


def _release_steps() -> list:
    return yaml.safe_load((ACTIONS / "release-build" / "action.yml").read_text(encoding="utf-8"))[
        "runs"
    ]["steps"]


def test_the_cuda_writer_runs_when_an_input_of_its_key_changes_on_main():
    workflow = _load(CUDA_WRITER)
    script = _key_script()
    triggers = _triggers(workflow)
    assert set(triggers) == {"push", "workflow_dispatch"}
    assert triggers["workflow_dispatch"] is None
    push = triggers["push"]
    assert push["branches"] == ["main"]
    # Every input of the key, so a change that moves the key compiles it,
    # and the workflow itself. A path that does not move the key costs a
    # lookup: the compile runs on a miss alone.
    assert set(push["paths"]) == {
        script.LLAMA_SUBMODULE,
        *script.CUDA_BUILD_SCRIPTS.values(),
        script.CCACHE_INSTALLER,
        "scripts/ci/actions_cache.py",
        f".github/workflows/{CUDA_WRITER}",
    }
    assert workflow["permissions"] == {}
    assert workflow["concurrency"]["cancel-in-progress"] is False


def test_the_cuda_writer_writes_mains_entries_alone_with_what_it_needs():
    job = _writer_job()
    # A dispatch from another branch would save an entry that branch alone reads.
    assert job["if"] == "github.ref == 'refs/heads/main'"
    # A save goes through the runner's own cache token, not this one.
    assert job["permissions"] == {"contents": "read"}
    assert isinstance(job["timeout-minutes"], int) and job["timeout-minutes"] <= 360
    (checkout,) = [s for s in job["steps"] if _uses(s).startswith("actions/checkout@")]
    assert checkout["with"] == {"persist-credentials": False}
    assert job["strategy"]["fail-fast"] is False
    assert job["runs-on"] == "${{ matrix.os }}"


def test_the_cuda_writer_compiles_on_the_release_cuda_legs_runners():
    (release,) = _load("release-cuda.yml")["jobs"].values()
    legs = lambda job: {  # noqa: E731
        (leg["os"], leg["reqs"]) for leg in job["strategy"]["matrix"]["include"]
    }
    assert legs(_writer_job()) == legs(release)


def test_the_cuda_writer_compiles_on_a_lookup_miss_alone_and_cold():
    steps = _writer_job()["steps"]
    names = [s.get("name") for s in steps]
    (lookup,) = [
        s
        for s in steps
        if _uses(s).startswith("actions/cache/restore@")
        and _key_name(s["with"]["key"]) == "ccache_cuda"
    ]
    assert lookup["id"] == "ccache-lookup"
    # Cold: the entry holds one compile's objects, never a previous entry's.
    assert lookup["with"]["lookup-only"] is True
    assert "restore-keys" not in lookup["with"]
    for step in steps[names.index(lookup["name"]) + 1 :]:
        assert MISS in step.get("if", ""), step.get("name")
    (save,) = [s for s in steps if _uses(s).startswith("actions/cache/save@")]
    assert _key_name(save["with"]["key"]) == "ccache_cuda"
    assert save["with"]["path"] == CCACHE_DIR


def test_the_cuda_writer_compiles_as_the_release_does():
    writer = {s.get("name"): s for s in _writer_job()["steps"]}
    release = {s.get("name"): s for s in _release_steps()}
    for name in SHARED:
        mine, theirs = writer[name], release[name]
        for field in ("uses", "with", "run", "shell"):
            assert mine.get(field) == theirs.get(field), (name, field)
        env = lambda step: {  # noqa: E731
            k: v for k, v in step.get("env", {}).items() if k != "REQS"
        }
        assert env(mine) == env(theirs), name
        for runner_os in ("Windows", "Linux"):
            only = f"runner.os == '{runner_os}'"
            assert (only in mine.get("if", "")) == (only in theirs.get("if", "")), name
        if name != "Install backend dependencies":  # every leg's, the CUDA ones included
            assert "inputs.llama_build == 'cuda'" in theirs["if"], name
    assert writer["Install backend dependencies"]["env"]["REQS"] == "${{ matrix.reqs }}"
    # The writer compiles the CUDA flavour alone: the CPU one is not cached.
    assert not any("build-llamacpp-cpu" in s.get("run", "") for s in writer.values())


def test_the_cuda_toolkit_is_the_one_the_key_names():
    toolkit = _key_script().CUDA_TOOLKIT
    jimver = [
        step
        for steps in (_writer_job()["steps"], _release_steps())
        for step in steps
        if _uses(step).startswith("Jimver/cuda-toolkit@")
    ]
    assert len(jimver) == 4
    for step in jimver:
        assert step["with"]["cuda"] == toolkit, step["name"]


def test_the_cuda_writer_saves_its_entry_with_the_statistics_zeroed():
    steps = _writer_job()["steps"]
    names = [s.get("name") for s in steps]
    zero = _step({"steps": steps}, "Zero the CUDA compile cache's statistics")
    assert zero["env"] == {"CCACHE": LAUNCHER, "CCACHE_DIR": CCACHE_DIR}
    assert zero["run"].strip() == '"$CCACHE" --zero-stats'
    (save,) = [s for s in steps if _uses(s).startswith("actions/cache/save@")]
    for compile_ in CUDA_COMPILES:
        assert names.index(compile_) < names.index(CCACHE_REPORT)
    # A release's report then counts its own compile alone.
    assert names.index(CCACHE_REPORT) < names.index(zero["name"]) < names.index(save["name"])


def test_the_compile_cache_is_reported_to_the_job_summary_even_after_a_failure():
    # A failed compile still reports what it hit and missed.
    conditions = {
        CUDA_WRITER: f"always() && {MISS}",
        RELEASE_BUILD: "always() && inputs.llama_build == 'cuda'",
    }
    for where, steps in ((CUDA_WRITER, _writer_job()["steps"]), (RELEASE_BUILD, _release_steps())):
        report = _step({"steps": steps}, CCACHE_REPORT)
        assert report["env"] == {"CCACHE": LAUNCHER, "CCACHE_DIR": CCACHE_DIR}, where
        assert report["run"].strip() == "bash scripts/ci/ccache_report.sh", where
        assert report["if"] == conditions[where], where


REPORT = WORKFLOWS.parents[1] / "scripts" / "ci" / "ccache_report.sh"
needs_bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs the report under bash"
)


def _report(tmp_path, ccache: str | None, configured: bool = True) -> str:
    build = tmp_path / "backend/forks/llama-cpp/build-cuda/CMakeFiles/3.31.6"
    if configured:
        build.mkdir(parents=True)
        (build / "CMakeCXXCompiler.cmake").write_text(
            'set(CMAKE_CXX_COMPILER "C:/VS/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/cl.exe")\n'
            'set(CMAKE_CXX_COMPILER_ARG1 "")\n'
            'set(CMAKE_CXX_COMPILER_VERSION "19.44.35211.0")\n'
        )
        (build / "CMakeCUDACompiler.cmake").write_text(
            'set(CMAKE_CUDA_COMPILER "C:/CUDA/v12.8/bin/nvcc.exe")\n'
            'set(CMAKE_CUDA_HOST_COMPILER "")\n'
            'set(CMAKE_CUDA_COMPILER_VERSION "12.8.93")\n'
        )
    summary = tmp_path / "summary.md"
    env = {
        "PATH": os.environ["PATH"],
        "GITHUB_STEP_SUMMARY": str(summary),
        "ImageOS": "win22",
        "ImageVersion": "20261214.1",
        "CCACHE_DIR": str(tmp_path / "ccache-cuda"),
    }
    if ccache is not None:
        fake = tmp_path / "fake-ccache"
        fake.write_text(f'#!/bin/sh\necho {ccache} "$@"\n')
        fake.chmod(0o755)
        env["CCACHE"] = str(fake)
    done = subprocess.run(
        ["bash", str(REPORT)], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return summary.read_text(encoding="utf-8")


@needs_bash
def test_the_report_names_the_image_and_the_compilers_beside_the_statistics(tmp_path):
    # An image update (a new MSVC) between the write and the tag misses
    # everything under an unchanged key: the two summaries show it.
    text = _report(tmp_path, "Hits: 812")
    assert "win22 20261214.1" in text
    assert "MSVC/14.44.35207/bin/Hostx64/x64/cl.exe" in text and "19.44.35211.0" in text
    assert "nvcc.exe" in text and "12.8.93" in text
    assert "Hits: 812 --show-stats --verbose" in text


@needs_bash
def test_the_report_of_a_leg_that_never_got_to_compile_still_writes(tmp_path):
    text = _report(tmp_path, None, configured=False)
    assert "win22 20261214.1" in text
    assert "not configured" in text and "ccache is not installed" in text


def test_the_release_restores_the_cuda_compile_cache_on_the_cuda_legs_alone():
    steps = _release_steps()
    names = [s.get("name") for s in steps]
    (restore,) = [
        s
        for s in steps
        if _uses(s).startswith("actions/cache/restore@")
        and _key_name(s["with"]["key"]) == "ccache_cuda"
    ]
    assert restore["if"] == "inputs.llama_build == 'cuda'"
    # By prefix too: after a llama.cpp bump, before the writer has saved the
    # new entry, most objects still hit in the previous one.
    assert restore["with"]["restore-keys"] == "${{ steps.cache-keys.outputs.ccache_cuda_prefix }}"
    install = _step({"steps": steps}, "Install ccache")
    assert install["if"] == "inputs.llama_build == 'cuda'"
    assert install["id"] == "ccache"
    for name, (runner_os, _, _) in CUDA_COMPILES.items():
        cpu = f"Build the CPU llama-server too ({runner_os} CUDA leg)"
        assert (
            names.index("Install ccache")
            < names.index(restore["name"])
            < names.index(name)
            < names.index(cpu)
            < names.index("Build backend bundle")
        ), name


def test_the_launcher_is_set_on_the_cuda_compiles_alone():
    release = {s.get("name"): s for s in _release_steps()}
    for name, (runner_os, shell, run) in CUDA_COMPILES.items():
        step = release[name]
        assert step["if"] == f"inputs.llama_build == 'cuda' && runner.os == '{runner_os}'"
        assert step["shell"] == shell and step["run"].strip() == run
        assert step["env"] == CCACHE_ENV
    # The other legs (and the CPU compile of a CUDA leg) compile as before.
    for runner_os in ("Windows", "Linux"):
        generic = release[f"Build llama-server ({runner_os} inference binary)"]
        assert generic["if"] == f"runner.os == '{runner_os}' && inputs.llama_build != 'cuda'"
    for workflow, job_id, job in _jobs():
        for step in job["steps"]:
            env = step.get("env", {})
            touched = [k for k in env if "COMPILER_LAUNCHER" in k or k.startswith("CCACHE")]
            if not touched:
                continue
            assert workflow in (CUDA_WRITER, RELEASE_BUILD), (workflow, step.get("name"))
            assert step["name"] in (
                *CUDA_COMPILES,
                CCACHE_REPORT,
                "Zero the CUDA compile cache's statistics",
            ), (workflow, step.get("name"))


def test_ccache_is_installed_by_the_pinned_script_in_two_places_only():
    for workflow, job_id, job in _jobs():
        for step in job["steps"]:
            run = step.get("run", "")
            if "ccache" not in run.lower() or "CCACHE" in step.get("env", {}):
                continue
            assert workflow in (CUDA_WRITER, RELEASE_BUILD), (workflow, step.get("name"))
            assert step["name"] == "Install ccache"
            assert run.strip() == (
                'python scripts/ci/install_ccache.py --dest "$RUNNER_TEMP/ccache" '
                '>> "$GITHUB_OUTPUT"'
            )


def test_no_expression_is_expanded_inside_the_cuda_writers_scripts():
    for step in _writer_job()["steps"]:
        assert "${{" not in step.get("run", ""), step.get("name")


# -------------------------------------------------------------- pull requests


def test_no_workflow_runs_on_pull_request_target():
    # GitHub restricts the event on public repositories by default: a run on
    # it ends in `startup_failure`.
    for name, workflow in _workflows().items():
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


def test_the_release_checklist_checks_the_cuda_compile_cache_before_tagging():
    # The release legs read the entry on a tag alone, and GitHub evicts one
    # unread for 7 days: tagging is where it is checked.
    text = (WORKFLOWS.parents[1] / "docs/dev/release-qa-checklist.md").read_text(encoding="utf-8")
    before, _, _ = text.partition("## Read the draft's Quality blocks first")
    assert "## Before tagging" in before
    section = before.split("## Before tagging", 1)[1]
    for needle in (
        "python scripts/ci/actions_cache.py keys --os Windows --arch X64",
        "python scripts/ci/actions_cache.py keys --os Linux --arch X64",
        "gh cache list --key ccache-cuda- --ref refs/heads/main",
        "gh workflow run cuda-compile-cache.yml --ref main",
        "gh cache delete",
    ):
        assert needle in section, needle
