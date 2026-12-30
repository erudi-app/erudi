"""The release's quality stages, their rehearsal, the promotion's wait, and their tooling.

- a tag push runs two release workflows, ``release.yml`` (job ``build``: the
  macOS, Windows CPU and Linux CPU legs) and ``release-cuda.yml`` (job
  ``build-cuda``: the two CUDA legs, the slowest), whose legs run the steps of
  one composite action (``.github/actions/release-build``);
- ``.github/workflows/release-quality.yml`` runs after each release run
  (``workflow_run`` on either completed), from ``main``'s definition: a
  ``gate`` checks the run was a ``v*`` tag push of this repository with at
  least one build leg green and names the stage that follows it (``n1`` after
  ``release.yml``, ``cudabundle`` after ``release-cuda.yml``), the stage's
  installers are fetched from the draft (a draft is visible only to a token
  that may write the contents), ``quality.yml`` is called for that stage
  (``n1``: the frozen backend of each installer; ``cudabundle``: the CUDA
  installers, without a GPU), and the stage annotates the draft: the statuses
  as release assets and a "Quality" block in the notes, the draft checked
  before every write;
- the release workflows call no quality workflow: a defect on the quality
  side can never stop the build legs or the draft;
- ``release-quality-rehearsal.yml`` plays the same calls on a published
  release and never writes to it;
- ``release-promote.yml`` refuses unless every build leg of both release runs
  of the tag is green, unless every quality status on the draft lets the
  release go (both stages' legs, the macOS end-to-end job when the tag's suite
  runs on macOS, the capabilities of the release; INFRA, an upstream drift and
  a planned capability only with their waiver), and while a quality stage of
  the tag runs; ``dry_run`` checks all of it and publishes nothing;
- ``scripts/ci/release_api.py`` (the GitHub API),
  ``scripts/ci/fetch_draft_backend.py`` (an installer fetched, verified and
  unpacked to its frozen backend, the status bound to it) and
  ``scripts/ci/release_quality.py`` (the gate, the block, the annotation, the
  promotion's checks), run here against stand-ins.

Nothing here reaches GitHub: the workflows are read as data, the scripts run
against a fake API, fake archives and fake unpackers.
"""

import hashlib
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml  # langchain-core's dependency, in every lock (and meta/dev.txt)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
QUALITY_WORKFLOWS = ("quality.yml", "release-quality.yml", "release-quality-rehearsal.yml")

needs_posix = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="runs stand-in unpackers as shell scripts",
)
needs_bash = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None, reason="runs a step under bash"
)


def _load(relative):
    spec = importlib.util.spec_from_file_location(Path(relative).stem, REPO_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _workflow(name):
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    # PyYAML reads the bare `on:` key as the boolean True.
    return data, data.get("on", data.get(True))


def _step(job, name):
    (step,) = [s for s in job["steps"] if s.get("name") == name]
    return step


# ======================= the workflows =======================

LEVEL = {"none": 0, "read": 1, "write": 2}


def _local_callee(uses: str) -> str | None:
    prefix = "./.github/workflows/"
    return uses[len(prefix) :] if uses.startswith(prefix) else None


def _needed(name: str, seen=()) -> dict[str, str]:
    """Every permission the jobs of a workflow declare, its own calls included."""
    assert name not in seen, f"a call cycle through {name}"
    data, _ = _workflow(name)
    needed: dict[str, str] = {}
    for job_name, job in data["jobs"].items():
        assert "permissions" in job, f"{name}: {job_name} declares no permissions"
        granted = dict(job["permissions"])
        callee = _local_callee(job.get("uses", ""))
        if callee:
            granted = _merge(granted, _needed(callee, (*seen, name)))
        needed = _merge(needed, granted)
    return needed


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for scope, level in b.items():
        if LEVEL[level] > LEVEL[out.get(scope, "none")]:
            out[scope] = level
    return out


def _calls():
    """(workflow, job name, job) for every job that calls a local workflow."""
    for path in sorted(WORKFLOWS.glob("*.yml")):
        data, _ = _workflow(path.name)
        for job_name, job in data["jobs"].items():
            if _local_callee(job.get("uses", "")):
                yield path.name, job_name, job


def test_every_caller_grants_what_its_callee_declares():
    calls = list(_calls())
    assert {(w, _local_callee(j["uses"])) for w, _, j in calls} == {
        ("release-quality.yml", "quality.yml"),
        ("release-quality-rehearsal.yml", "quality.yml"),
        ("release-quality.yml", "e2e-mac.yml"),
        ("release-quality-rehearsal.yml", "e2e-mac.yml"),
    }
    for workflow, job_name, job in calls:
        granted = job.get("permissions")
        assert granted is not None, f"{workflow}: {job_name} grants nothing explicitly"
        for scope, level in _needed(_local_callee(job["uses"])).items():
            assert LEVEL[granted.get(scope, "none")] >= LEVEL[level], (
                f"{workflow}: {job_name} grants {scope}: {granted.get(scope)}, "
                f"its callee needs {level}"
            )


def test_every_reusable_call_gives_exactly_the_inputs_its_callee_declares():
    """Required inputs given, no unknown key, each value of its declared type
    (an expression is a string the runner evaluates; a literal must match)."""
    for workflow, job_name, job in _calls():
        _, triggers = _workflow(_local_callee(job["uses"]))
        declared = (triggers.get("workflow_call") or {}).get("inputs") or {}
        given = job.get("with") or {}
        where = f"{workflow}: {job_name}"
        assert set(given) <= set(declared), f"{where}: unknown {set(given) - set(declared)}"
        for name, spec in declared.items():
            if spec.get("required"):
                assert name in given, f"{where}: required input {name} missing"
        for name, value in given.items():
            kind = declared[name]["type"]
            if isinstance(value, str) and value.startswith("${{") and value.endswith("}}"):
                continue
            expected = {"string": str, "boolean": bool, "number": (int, float)}[kind]
            assert isinstance(value, expected), f"{where}: {name} is not a {kind}"
            assert not (kind == "number" and isinstance(value, bool)), f"{where}: {name}"


def test_the_release_runs_call_no_quality_workflow():
    # The stages follow the release runs (workflow_run): an invalid called
    # workflow, a missing input or a permission mismatch on the quality side
    # can never stop the build legs or the draft.
    for name, job_name in (("release.yml", "build"), ("release-cuda.yml", "build-cuda")):
        data, _ = _workflow(name)
        for job in data["jobs"].values():
            assert "uses" not in job, name
        text = (WORKFLOWS / name).read_text(encoding="utf-8")
        for workflow in QUALITY_WORKFLOWS:
            assert f"./.github/workflows/{workflow}" not in text, (name, workflow)
        assert set(data["jobs"]) == {job_name}, name


def test_release_quality_follows_a_release_run_of_a_tag_of_this_repository():
    data, triggers = _workflow("release-quality.yml")
    names = [_workflow(name)[0]["name"] for name in ("release.yml", "release-cuda.yml")]
    assert triggers == {"workflow_run": {"workflows": names, "types": ["completed"]}}
    assert data["permissions"] == {}
    # The run's name carries the tag: the promotion finds the stages of a tag by it.
    assert data["run-name"] == "Release quality ${{ github.event.workflow_run.head_branch }}"
    gate = data["jobs"]["gate"]
    for condition in (
        "github.event.workflow_run.event == 'push'",
        "github.event.workflow_run.head_repository.id == github.event.workflow_run.repository.id",
        "github.event.workflow_run.repository.id == github.repository_id",
        "startsWith(github.event.workflow_run.head_branch, 'v')",
        "github.event.workflow_run.conclusion != 'cancelled'",
    ):
        assert condition in gate["if"], condition
    assert gate["permissions"] == {"contents": "read", "actions": "read"}
    check = _step(gate, "Check the release run")
    assert check["env"]["TAG"] == "${{ github.event.workflow_run.head_branch }}"
    assert check["env"]["RELEASE_RUN"] == "${{ github.event.workflow_run.id }}"
    # Which release workflow ran decides the stage that follows it.
    assert check["env"]["WORKFLOW"] == "${{ github.event.workflow_run.path }}"
    assert "release_quality.py gate" in check["run"]
    assert '--workflow "$WORKFLOW"' in check["run"]
    assert gate["outputs"] == {
        key: f"${{{{ steps.gate.outputs.{key} }}}}" for key in ("tag", "stage", "legs")
    }


def test_both_stages_run_on_the_gated_tag():
    data, _ = _workflow("release-quality.yml")
    calls = {
        job["with"]["stage"]: (name, job)
        for name, job in data["jobs"].items()
        if job.get("uses") == "./.github/workflows/quality.yml"
    }
    assert set(calls) == {"n1", "cudabundle"}
    for stage, (name, job) in calls.items():
        assert name == f"quality-{stage}"
        assert job["needs"] == ["gate", "fetch-draft"], name
        # Each run of the workflow plays the stage its release run calls for.
        assert job["if"] == (
            "${{ !cancelled() && needs.gate.result == 'success'"
            f" && needs.gate.outputs.stage == '{stage}' }}}}"
        ), name
        assert job["with"] == {
            "frozen_from": "release:${{ needs.gate.outputs.tag }}",
            "stage": stage,
        }
        assert job["permissions"] == {"contents": "read", "actions": "read"}, name
        assert "secrets" not in job, name


def test_the_stages_never_share_the_called_workflows_concurrency_group():
    # quality.yml groups its runs as quality-<run id>-<stage>; a caller that
    # took the same group would wait on its own callee forever.
    for name in (
        "release.yml",
        "release-cuda.yml",
        "release-quality.yml",
        "release-quality-rehearsal.yml",
    ):
        data, _ = _workflow(name)
        groups = [str((data.get("concurrency") or {}).get("group", ""))]
        groups += [
            str((j.get("concurrency") or {}).get("group", "")) for j in data["jobs"].values()
        ]
        for group in groups:
            assert not group.startswith("quality-"), (name, group)


def test_only_the_fetch_and_the_annotations_may_write():
    data, _ = _workflow("release-quality.yml")
    writers = {
        name
        for name, job in data["jobs"].items()
        if "write" in (job.get("permissions") or {}).values()
    }
    assert writers == {"fetch-draft", "annotate-n1", "annotate-cudabundle", "annotate-e2e-mac"}
    for name in writers:
        assert data["jobs"][name]["permissions"] == {"contents": "write"}, name


def _fetch_run(job):
    (step,) = [s for s in job["steps"] if "fetch_draft_backend.py fetch" in s.get("run", "")]
    return step


def test_the_draft_is_fetched_once_per_leg_and_handed_on_as_an_artifact():
    data, _ = _workflow("release-quality.yml")
    job = data["jobs"]["fetch-draft"]
    assert job["needs"] == "gate"
    # The legs of the stage the gate named (release_quality.py gate, `legs`).
    assert job["strategy"]["matrix"] == {"leg": "${{ fromJSON(needs.gate.outputs.legs) }}"}
    assert job["strategy"]["fail-fast"] is False
    step = _fetch_run(job)
    assert "--source draft" in step["run"]
    assert step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert step["env"]["TAG"] == "${{ needs.gate.outputs.tag }}"
    (upload,) = [
        s for s in job["steps"] if s.get("uses", "").startswith("actions/upload-artifact@")
    ]
    assert upload["with"]["name"] == "n1-frozen-${{ matrix.leg }}"
    # The manifest goes on even when the fetch failed: the leg reads why.
    assert upload["if"] == "always()"
    assert upload["with"]["compression-level"] == 0


def test_the_quality_workflow_fetches_a_published_release_with_the_same_steps():
    rq, _ = _workflow("release-quality.yml")
    q, _ = _workflow("quality.yml")
    draft, published = rq["jobs"]["fetch-draft"], q["jobs"]["fetch"]
    assert published["permissions"] == {"contents": "read"}
    # A release run's stages fetch the draft in release-quality.yml.
    assert "github.event_name != 'workflow_run'" in published["if"]
    assert "inputs.frozen_from != ''" in published["if"]
    names = lambda job: [s.get("name") for s in job["steps"]]  # noqa: E731
    assert names(published) == names(draft)
    assert _fetch_run(published)["run"] == _fetch_run(draft)["run"].replace(
        "--source draft", "--source published"
    )
    assert _fetch_run(published)["env"]["TAG"] != _fetch_run(draft)["env"]["TAG"]
    for a, b in zip(draft["steps"], published["steps"]):
        if a.get("uses", "").startswith("actions/upload-artifact@"):
            assert a == b


def test_each_stage_annotates_the_draft_after_its_own_legs():
    data, _ = _workflow("release-quality.yml")
    jobs = {stage: data["jobs"][f"annotate-{stage}"] for stage in ("n1", "cudabundle")}
    for stage, job in jobs.items():
        assert job["needs"] == ["gate", f"quality-{stage}"], stage
        # A stage skipped in this run writes nothing: its block is the other run's.
        assert job["if"] == (
            "${{ !cancelled() && needs.gate.result == 'success'"
            f" && needs.gate.outputs.stage == '{stage}' }}}}"
        ), stage
        # The two stages and the promotion of a tag write one at a time, each
        # on a release it has just read.
        assert job["concurrency"] == {
            "group": "release-quality-annotate-${{ needs.gate.outputs.tag }}",
            "cancel-in-progress": False,
        }
        downloads = [
            s for s in job["steps"] if s.get("uses", "").startswith("actions/download-artifact@")
        ]
        statuses = [s for s in downloads if s["with"].get("pattern") == "n1-status-*"]
        assert statuses and statuses[0]["continue-on-error"] is True  # missing: GATE_RED
        runs = [s.get("run", "") for s in job["steps"]]
        (annotate,) = [r for r in runs if "release_quality.py annotate" in r]
        for option in (
            "--stage",
            "--tag",
            '--run-id "$GITHUB_RUN_ID"',
            '--run-attempt "$GITHUB_RUN_ATTEMPT"',
        ):
            assert option in annotate, (stage, option)
        # Every write goes through the script, which reads the draft before each.
        for run in runs:
            assert "gh release" not in run and "gh api" not in run
    # The two jobs differ by their stage alone.
    as_n1 = json.loads(json.dumps(jobs["cudabundle"]).replace("cudabundle", "n1"))
    assert as_n1 == jobs["n1"]


def test_the_rehearsal_plays_the_same_calls_and_never_writes():
    data, triggers = _workflow("release-quality-rehearsal.yml")
    assert set(triggers) == {"workflow_dispatch"}
    assert triggers["workflow_dispatch"]["inputs"]["tag"]["required"] is True
    assert data["permissions"] == {}
    for name, job in data["jobs"].items():
        assert set(job["permissions"].values()) <= {"read"}, name
        assert "release-quality.yml" not in job.get("uses", ""), name
    text = (WORKFLOWS / "release-quality-rehearsal.yml").read_text(encoding="utf-8")
    for write in ("gh release", "gh api", "release_quality.py annotate", "--source draft"):
        assert write not in text, write
    rq, _ = _workflow("release-quality.yml")
    for stage in ("n1", "cudabundle"):
        release_call = rq["jobs"][f"quality-{stage}"]
        job = data["jobs"][f"quality-{stage}"]
        assert job["uses"] == release_call["uses"], stage
        assert job["permissions"] == release_call["permissions"], stage
        assert job["with"] == {"frozen_from": "release:${{ inputs.tag }}", "stage": stage}
        assert "secrets" not in job, stage


def test_the_rehearsal_reports_each_stage_to_its_summary():
    data, _ = _workflow("release-quality-rehearsal.yml")
    job = data["jobs"]["report"]
    assert job["strategy"]["matrix"]["stage"] == ["n1", "cudabundle"]
    assert job["if"] == "${{ !cancelled() }}"
    runs = "\n".join(s.get("run", "") for s in job["steps"])
    assert "release_quality.py render" in runs and "release_quality.py annotate" not in runs
    assert '--run-id "$GITHUB_RUN_ID"' in runs and '--run-attempt "$GITHUB_RUN_ATTEMPT"' in runs
    uploads = [s for s in job["steps"] if s.get("uses", "").startswith("actions/upload-artifact@")]
    assert uploads and uploads[0]["if"] == "always()"


def test_the_rehearsal_plays_the_mac_end_to_end_job_as_the_release_run_does():
    # The same call as the release run's, read-only: a tag whose suite does
    # not run on macOS (v1.4.2) is skipped by name by the job's check
    # (scripts/ci/e2e_mac.py ready), never counted as passed.
    data, _ = _workflow("release-quality-rehearsal.yml")
    rq_data, _ = _workflow("release-quality.yml")
    job, release_call = data["jobs"]["e2e-mac"], rq_data["jobs"]["e2e-mac"]
    assert job["uses"] == release_call["uses"] == "./.github/workflows/e2e-mac.yml"
    assert job["permissions"] == release_call["permissions"] == {"contents": "read"}
    assert job["with"] == {"tag": "${{ inputs.tag }}"}
    assert "secrets" not in job
    assert not any(name.startswith("annotate") for name in data["jobs"])


def test_the_release_run_tests_the_mac_app_once_per_tag_and_annotates_its_status():
    data, _ = _workflow("release-quality.yml")
    call, annotate = data["jobs"]["e2e-mac"], data["jobs"]["annotate-e2e-mac"]
    # In each run that follows release.yml, beside the n1 legs
    # (it builds its own test app, so it never waits for the draft's fetch).
    assert call["needs"] == "gate"
    stage_n1 = "needs.gate.result == 'success' && needs.gate.outputs.stage == 'n1'"
    assert stage_n1 in call["if"] and "!cancelled()" in call["if"]
    assert call["with"] == {"tag": "${{ needs.gate.outputs.tag }}"}
    assert call["permissions"] == {"contents": "read"}
    assert annotate["needs"] == ["gate", "annotate-n1", "e2e-mac"]
    # Skipped only when the check said the tag's suite does not run on macOS
    # (`ran` 'false'): a check that failed leaves `ran` empty, and the
    # annotation then writes the missing status as GATE_RED on the draft, so
    # no status of an earlier run stands for this one.
    assert stage_n1 in annotate["if"] and "needs.e2e-mac.outputs.ran != 'false'" in annotate["if"]
    assert "ran == 'true'" not in annotate["if"]
    assert annotate["permissions"] == {"contents": "write"}
    (download,) = [
        st
        for st in annotate["steps"]
        if st.get("uses", "").startswith("actions/download-artifact@")
    ]
    assert download["with"]["name"] == "e2e-mac-status"
    assert download["continue-on-error"] is True  # missing: GATE_RED
    run = _step(annotate, "Annotate the draft")["run"]
    assert "release_quality.py annotate" in run and '--stage "$STAGE"' in run
    assert _step(annotate, "Annotate the draft")["env"]["STAGE"] == "e2e-mac"
    # The tag's commit now, not the one the job built from.
    assert 'git fetch --no-tags --depth 1 origin "refs/tags/$TAG"' in run
    assert '--commit "$commit"' in run
    assert "gh release" not in run and "gh api" not in run


def test_the_promotion_waits_for_the_quality_stages_of_its_tag():
    data, _ = _workflow("release-promote.yml")
    check, promote = data["jobs"]["quality-stages"], data["jobs"]["promote"]
    # Refused before anything, and again as the very last step before the
    # release is published.
    assert "release_quality.py busy" in _step(check, "Refuse while a quality stage runs")["run"]
    assert promote["needs"] == "quality-stages"
    names = [s.get("name") for s in promote["steps"]]
    busy = names.index("Check the builds and the stages, right before publishing")
    assert busy == names.index("Promote — un-draft the release") - 1
    # The last step before the release is published reads it all again, in
    # this order: every build leg of both release runs green (builds), both
    # stages written on the draft after those runs ended (statuses), no stage
    # of the tag running (busy). A leg re-run in between is caught by one of
    # the three.
    assert names.index("Checkout code") < busy
    commands = [
        line.split("release_quality.py ", 1)[1].split()[0]
        for line in promote["steps"][busy]["run"].splitlines()
        if "release_quality.py" in line
    ]
    assert commands == ["builds", "statuses", "busy"]
    assert promote["steps"][busy]["run"].startswith("set -euo pipefail")
    assert "gh run" not in json.dumps(data)
    for job in (check, promote):
        assert job["permissions"]["actions"] == "read"
    # GitHub keeps one pending job per concurrency group: a promotion in the
    # annotations' group could evict a stage's pending annotation. It joins
    # no group; the group holds the two annotate jobs alone.
    assert "concurrency" not in data
    for name, job in data["jobs"].items():
        assert "concurrency" not in job, name
    rq_data, _ = _workflow("release-quality.yml")
    in_group = [
        name
        for name, job in rq_data["jobs"].items()
        if "release-quality-annotate" in str((job.get("concurrency") or {}).get("group", ""))
    ]
    assert sorted(in_group) == ["annotate-cudabundle", "annotate-e2e-mac", "annotate-n1"]
    # The n1 run's two annotations follow one another: each run has at most
    # one job in the group, so a pending one is never evicted by a third.
    assert "annotate-n1" in rq_data["jobs"]["annotate-e2e-mac"]["needs"]


@pytest.mark.parametrize(
    "workflow",
    [
        "release.yml",
        "release-cuda.yml",
        "release-quality.yml",
        "release-quality-rehearsal.yml",
        "e2e-mac.yml",
    ],
)
def test_no_schedule_no_pull_request_target_no_inherited_secret(workflow):
    data, triggers = _workflow(workflow)
    assert "schedule" not in triggers and "pull_request_target" not in triggers
    for name, job in data["jobs"].items():
        assert job.get("secrets") != "inherit", name
        if job.get("uses"):
            assert "secrets" not in job, name


@pytest.mark.parametrize(
    "workflow", ["release-quality.yml", "release-quality-rehearsal.yml", "e2e-mac.yml"]
)
def test_the_quality_stages_read_no_secret_but_their_own_token(workflow):
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    assert "secrets." not in text and "HF_TOKEN" not in text


@pytest.mark.parametrize(
    "workflow",
    ["release-quality.yml", "release-quality-rehearsal.yml", "release-promote.yml", "e2e-mac.yml"],
)
def test_no_expression_is_expanded_inside_a_script(workflow):
    data, _ = _workflow(workflow)
    for job in data["jobs"].values():
        for step in job.get("steps", []):
            assert "${{" not in step.get("run", ""), step.get("name")


def _input_check(workflow, job, name, tmp_path, **env):
    data, _ = _workflow(workflow)
    step = _step(data["jobs"][job], name)
    return subprocess.run(
        ["bash", "-c", step["run"]],
        env={**os.environ, "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"), **env},
        capture_output=True,
        text=True,
    )


BAD_TAGS = ("1.4.2", "v1.4", "main", "v1.4.2; rm -rf /", "", "v1.4.2\nv1.4.3", "v1.4.2\n")


@needs_bash
def test_the_rehearsal_tag_fails_closed(tmp_path):
    check = ("release-quality-rehearsal.yml", "check", "Check the tag")
    for tag in ("v1.4.2", "v1.4.99-rehearsal.1"):
        assert _input_check(*check, tmp_path, TAG=tag).returncode == 0, tag
    for tag in BAD_TAGS:
        assert _input_check(*check, tmp_path, TAG=tag).returncode != 0, repr(tag)


# ======================= the build legs =======================

# Every step of a build leg lives in one composite action; each release
# workflow's build job checks out and runs it, so no leg can drift from another.
RELEASE_WORKFLOWS = ("release.yml", "release-cuda.yml")
RELEASE_BUILD = ".github/actions/release-build"
LEG_INPUTS = ("variant", "reqs", "spec", "release_script", "llama_build", "eb_extra_args")
# The macOS signing and notarization secrets, handed to the action by the mac leg only.
SIGNING = {
    "csc_link": "CSC_LINK",
    "csc_key_password": "CSC_KEY_PASSWORD",
    "apple_id": "APPLE_ID",
    "apple_app_specific_password": "APPLE_ID_PASSWORD",
    "apple_team_id": "APPLE_TEAM_ID",
}


def _action():
    return yaml.safe_load((REPO_ROOT / RELEASE_BUILD / "action.yml").read_text(encoding="utf-8"))


def _build_jobs():
    """(workflow, job name, job) for every job of the release workflows."""
    for workflow in RELEASE_WORKFLOWS:
        data, _ = _workflow(workflow)
        for name, job in data["jobs"].items():
            yield workflow, name, job


def _legs(job):
    return job["strategy"]["matrix"]["include"]


def test_every_build_leg_checks_out_then_runs_the_release_build_action():
    for workflow, name, job in _build_jobs():
        where = f"{workflow}: {name}"
        assert job["strategy"]["fail-fast"] is False, where
        assert job["runs-on"] == "${{ matrix.os }}", where
        checkout, build = job["steps"]
        assert checkout["uses"].startswith("actions/checkout@"), where
        # llama.cpp's source, for the inference binary of the Windows and Linux legs.
        assert checkout["with"] == {"submodules": "recursive"}, where
        assert build["uses"] == f"./{RELEASE_BUILD}", where
        given = build["with"]
        for key in LEG_INPUTS:
            assert given.pop(key) == f"${{{{ matrix.{key} }}}}", (where, key)
        mac = [leg for leg in _legs(job) if leg["variant"] == "mac-arm"]
        if not mac:
            assert given == {}, f"{where}: no mac leg, no signing secret"
            continue
        assert given == {
            key: f"${{{{ matrix.variant == 'mac-arm' && secrets.{secret} || '' }}}}"
            for key, secret in SIGNING.items()
        }, where


def test_every_leg_gives_the_action_what_it_reads():
    action = _action()
    assert action["runs"]["using"] == "composite"
    declared = action["inputs"]
    assert set(declared) == {*LEG_INPUTS, *SIGNING}
    for key in ("variant", "reqs", "spec", "release_script"):
        assert declared[key]["required"] is True, key
    for _, name, job in _build_jobs():
        for leg in _legs(job):
            assert {"os", "variant", "reqs", "spec", "release_script", "eb_extra_args"} <= set(
                leg
            ), (name, leg)
            assert set(leg) <= {"os", *LEG_INPUTS}, (name, leg)
            assert leg.get("llama_build", "") in ("", "cpu", "cuda"), (name, leg)


def test_no_action_reads_a_secret_of_its_own():
    # A composite action has no `secrets` context: an action that named one
    # would read nothing, and a leg would build unsigned without a word. The
    # secrets are the caller's to hand in.
    actions = sorted((REPO_ROOT / ".github" / "actions").glob("*/action.yml"))
    assert REPO_ROOT / RELEASE_BUILD / "action.yml" in actions
    for path in actions:
        assert "secrets." not in path.read_text(encoding="utf-8"), path.parent.name


def test_the_signing_secrets_reach_the_mac_steps_alone():
    # A composite action reads no `secrets`: the leg hands them in, and only the
    # steps of the mac leg read them.
    for step in _action()["runs"]["steps"]:
        text = json.dumps(step)
        if step.get("if") == "inputs.variant == 'mac-arm'":
            continue
        for key in SIGNING:
            assert f"inputs.{key}" not in text, step.get("name")
    # A shell step of a composite action has no default shell.
    for step in _action()["runs"]["steps"]:
        if "run" in step:
            assert step.get("shell") in ("bash", "pwsh"), step.get("name")


def test_the_cuda_legs_build_in_a_workflow_of_their_own():
    # The CUDA legs (Windows about 134 min, Linux about 72) build in their own
    # run, so the draft's other installers, and the stage that tests them,
    # never wait for the slowest compile.
    variants = {}
    for workflow, name, job in _build_jobs():
        assert name == {"release.yml": "build", "release-cuda.yml": "build-cuda"}[workflow]
        # `build (<variant>)`: the name the gate and the promotion read.
        assert job["name"] == "build (${{ matrix.variant }})", workflow
        legs = [leg["variant"] for leg in _legs(job)]
        variants[workflow] = legs
        for leg in _legs(job):
            cuda = leg.get("llama_build") == "cuda"
            assert cuda == (workflow == "release-cuda.yml"), (workflow, leg["variant"])
    assert variants == {
        "release.yml": ["mac-arm", "win-cpu", "linux-cpu"],
        "release-cuda.yml": ["win-cuda", "linux-cuda"],
    }
    # Each leg in exactly one workflow, and each workflow is the one whose
    # stage tests that leg's installer (release_quality.py RELEASES).
    assert {path.split("/")[-1]: r["builds"] for path, r in rq.RELEASES.items()} == {
        w: tuple(v) for w, v in variants.items()
    }
    assert sorted(r["stage"] for r in rq.RELEASES.values()) == sorted(n1_leg.STAGES)
    for path, release in rq.RELEASES.items():
        assert path.startswith(".github/workflows/"), path
        assert len(release["builds"]) == len(n1_leg.STAGES[release["stage"]]), path


def test_the_two_release_workflows_differ_by_their_legs_alone():
    release, triggers = _workflow("release.yml")
    cuda, cuda_triggers = _workflow("release-cuda.yml")
    assert release["name"] == "Release" and cuda["name"] == "Release CUDA"
    assert triggers == cuda_triggers == {"push": {"tags": ["v*"]}}
    assert release["permissions"] == cuda["permissions"] == {"contents": "write"}
    # Concurrency groups span the repository: sharing one, a tag's CUDA run
    # would wait for its other run to end.
    assert release["concurrency"] == {
        "group": "release-${{ github.ref }}",
        "cancel-in-progress": False,
    }
    assert cuda["concurrency"] == {
        "group": "release-cuda-${{ github.ref }}",
        "cancel-in-progress": False,
    }
    build, build_cuda = release["jobs"]["build"], cuda["jobs"]["build-cuda"]
    for job in (build, build_cuda):
        assert "permissions" not in job and "env" not in job and "if" not in job
    strip = lambda job: {  # noqa: E731
        **job,
        "strategy": None,
        "steps": [
            {**s, "with": {k: v for k, v in s.get("with", {}).items() if k not in SIGNING}}
            for s in job["steps"]
        ],
    }
    assert strip(build) == strip(build_cuda)
    # Each leg's installer goes to the release by its own name; the CUDA
    # ones keep the names the quality stage fetches (fetch_draft_backend.py).
    extra = {leg["variant"]: leg["eb_extra_args"] for leg in _legs(build_cuda)}
    assert "${productName}-Setup-${version}-cuda.${ext}" in extra["win-cuda"]
    assert "${productName}-${version}-cuda.${ext}" in extra["linux-cuda"]
    assert fetch_tool.ASSETS["cudabundle-win"][0] == "Erudi-Setup-{version}-cuda.exe"
    assert fetch_tool.ASSETS["cudabundle-linux"][0] == "Erudi-{version}-cuda.AppImage"
    for leg in _legs(build_cuda):
        assert "-c.publish.channel=cuda" in leg["eb_extra_args"], leg["variant"]
    for leg in _legs(build):
        assert leg["eb_extra_args"] == "", leg["variant"]


def test_the_build_action_runs_every_release_check_on_every_leg():
    # The checks that hold whatever the leg: none may be skipped on one.
    steps = {s.get("name"): s for s in _action()["runs"]["steps"]}
    for name in (
        "Install backend dependencies",
        "Build backend bundle",
        "Check the frozen backend ships python-docx's default parts",
        "Check the frozen backend is a release build",
        "Probe the shell tool in the frozen backend",
        "Canary boot with the seam variables set",
    ):
        assert "if" not in steps[name], name
    # The three inference-binary checks run on every leg that ships llama-server.
    assert steps["Verify the bundled inference binary"]["if"] == "inputs.llama_build != ''"


# ======================= the release API =======================

release_api = _load("scripts/ci/release_api.py")


class _Response(io.BytesIO):
    def __init__(self, body=b"", status=200):
        super().__init__(body)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_the_api_finds_one_release_by_tag_across_pages():
    pages = {
        1: [{"id": n, "tag_name": f"v0.{n}.0", "draft": False} for n in range(100)],
        2: [{"id": 500, "tag_name": "v1.5.0", "draft": True}],
    }
    seen = []

    def opener(request, timeout=None):
        seen.append(request)
        page = int(request.full_url.rsplit("&page=", 1)[1])
        return _Response(json.dumps(pages.get(page, [])).encode())

    api = release_api.ReleaseApi("erudi-app/erudi", token="t0k", opener=opener)
    assert api.find("v1.5.0")["id"] == 500
    assert all(r.get_method() == "GET" for r in seen)
    # The token is never handed to the storage a download redirects to.
    assert "Authorization" not in seen[0].headers
    assert seen[0].unredirected_hdrs["Authorization"] == "Bearer t0k"
    with pytest.raises(LookupError):
        api.find("v9.9.9")


def test_a_notes_edit_names_the_tag_of_the_draft():
    # GitHub drops the tag of a draft release whose PATCH does not name it: a
    # body-only edit turned v1.4.99-rehearsal.1's draft into an
    # `untagged-...` one, which no later lookup by tag found.
    seen = []

    def opener(request, timeout=None):
        seen.append(request)
        return _Response(b"{}")

    release_api.ReleaseApi("o/r", token=None, opener=opener).update_body(9, "Notes.", "v1.5.0")
    (request,) = seen
    assert request.get_method() == "PATCH"
    assert json.loads(request.data) == {"body": "Notes.", "tag_name": "v1.5.0"}


def test_two_releases_on_one_tag_is_not_a_choice_the_api_makes():
    def opener(request, timeout=None):
        body = [{"id": 1, "tag_name": "v1.5.0"}, {"id": 2, "tag_name": "v1.5.0"}]
        return _Response(json.dumps(body if request.full_url.endswith("&page=1") else []).encode())

    with pytest.raises(LookupError, match="2 releases"):
        release_api.ReleaseApi("o/r", token=None, opener=opener).find("v1.5.0")


def test_the_api_reads_the_latest_push_run_of_a_workflow_on_a_tag():
    seen = []

    def opener(request, timeout=None):
        seen.append(request.full_url)
        runs = [{"id": 9, "head_branch": "v1.5.0-rc.1"}, {"id": 8, "head_branch": "v1.5.0-rc.1"}]
        if "branch=v1.5.0-rc.1" not in request.full_url:
            runs = []
        return _Response(json.dumps({"workflow_runs": runs}).encode())

    api = release_api.ReleaseApi("o/r", token=None, opener=opener)
    assert api.tag_run("release-cuda.yml", "v1.5.0-rc.1") == {"id": 9, "head_branch": "v1.5.0-rc.1"}
    assert seen[0].startswith(
        "https://api.github.com/repos/o/r/actions/workflows/release-cuda.yml/runs?"
    )
    assert "event=push" in seen[0]
    assert api.tag_run("release-cuda.yml", "v1.5.1") is None


def test_a_network_failure_is_an_infra_error():
    import urllib.error

    def opener(request, timeout=None):
        raise urllib.error.URLError("connection reset")

    with pytest.raises(release_api.ApiError) as raised:
        release_api.ReleaseApi("o/r", token=None, opener=opener).releases()
    assert raised.value.infra is True

    def server_error(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 502, "Bad Gateway", None, None)

    with pytest.raises(release_api.ApiError) as raised:
        release_api.ReleaseApi("o/r", token=None, opener=server_error).releases()
    assert raised.value.infra is True

    def forbidden(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", None, None)

    with pytest.raises(release_api.ApiError) as raised:
        release_api.ReleaseApi("o/r", token=None, opener=forbidden).releases()
    assert raised.value.infra is False


# ======================= fetching and unpacking a frozen backend =======================

fetch_tool = _load("scripts/ci/fetch_draft_backend.py")
n1_leg = _load("scripts/ci/n1_leg.py")
# The errors the fetch catches are those of the module it loaded itself.
ApiError = fetch_tool.release_api.ApiError


def test_every_leg_of_every_stage_names_its_installer():
    legs = {leg for stage in n1_leg.STAGES.values() for leg in stage}
    assert set(fetch_tool.ASSETS) == legs
    names = {leg: fetch_tool.asset_name(leg, "v1.4.2") for leg in legs}
    # The names electron-builder gives the five installers of a release.
    assert names == {
        "macos-mlx": "Erudi-1.4.2-arm64-mac.zip",
        "ubuntu-cpu": "Erudi-1.4.2.AppImage",
        "windows-cpu": "Erudi-Setup-1.4.2.exe",
        "cudabundle-linux": "Erudi-1.4.2-cuda.AppImage",
        "cudabundle-win": "Erudi-Setup-1.4.2-cuda.exe",
    }
    assert fetch_tool.asset_name("ubuntu-cpu", "v1.4.99-rehearsal.1") == (
        "Erudi-1.4.99-rehearsal.1.AppImage"
    )
    for bad in ("1.4.2", "v1.4", "release:v1.4.2", "v1.4.2/../x", "v1.4.2\n", "v1.4.2\nv2"):
        with pytest.raises(ValueError):
            fetch_tool.asset_name("ubuntu-cpu", bad)


BLOB = b"an installer, byte for byte"
BLOB_SHA = hashlib.sha256(BLOB).hexdigest()


class FakeApi:
    """The release API, its releases given; a download writes `blob`."""

    def __init__(self, releases, blob=BLOB, fail_listing=0, short_downloads=0):
        self._releases = releases
        self.blob = blob
        self.fail_listing = fail_listing
        self.short_downloads = short_downloads
        self.downloads = []

    def releases(self):
        if self.fail_listing:
            self.fail_listing -= 1
            raise ApiError("connection reset", infra=True)
        return self._releases

    def find(self, tag):
        return release_api.ReleaseApi.pick(self.releases(), tag)

    def download_asset(self, asset_id, dest):
        self.downloads.append(asset_id)
        data = self.blob
        if self.short_downloads:
            self.short_downloads -= 1
            data = data[:5]
        Path(dest).write_bytes(data)
        return len(data), hashlib.sha256(data).hexdigest()


def _release(draft=True, tag="v1.5.0", assets=None, digest=True):
    if assets is None:
        assets = [fetch_tool.asset_name(leg, tag) for leg in fetch_tool.ASSETS]
    return {
        "id": 77,
        "tag_name": tag,
        "draft": draft,
        "html_url": f"https://github.com/o/r/releases/tag/{tag}",
        "assets": [
            {
                "id": 1000 + i,
                "name": name,
                "size": len(BLOB),
                "digest": f"sha256:{BLOB_SHA}" if digest else None,
            }
            for i, name in enumerate(assets)
        ],
    }


def _fetch(tmp_path, api, leg="ubuntu-cpu", source="draft", tag="v1.5.0"):
    out = tmp_path / "frozen"
    manifest = fetch_tool.fetch(api, tag, leg, source, out, sleep=lambda s: None)
    on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest
    return manifest, out


def test_a_draft_installer_is_fetched_and_verified(tmp_path):
    api = FakeApi([_release()])
    manifest, out = _fetch(tmp_path, api)
    assert manifest["error"] is None
    assert manifest["leg"] == "ubuntu-cpu" and manifest["tag"] == "v1.5.0"
    assert manifest["release"] == {
        "id": 77,
        "draft": True,
        "html_url": "https://github.com/o/r/releases/tag/v1.5.0",
    }
    assert manifest["asset"]["name"] == "Erudi-1.5.0.AppImage"
    assert manifest["asset"]["sha256"] == BLOB_SHA
    assert (out / "Erudi-1.5.0.AppImage").read_bytes() == BLOB


@pytest.mark.parametrize("source, draft", [("draft", False), ("published", True)])
def test_a_release_of_the_other_kind_is_refused_before_any_download(tmp_path, source, draft):
    api = FakeApi([_release(draft=draft)])
    manifest, out = _fetch(tmp_path, api, source=source)
    assert manifest["error"]["class"] == "defect"
    assert api.downloads == []
    assert not (out / "Erudi-1.5.0.AppImage").exists()


def test_a_missing_installer_is_a_defect_naming_it(tmp_path):
    api = FakeApi([_release(assets=["Erudi-1.5.0-arm64-mac.zip"])])
    manifest, _ = _fetch(tmp_path, api, leg="cudabundle-win")
    assert manifest["error"]["class"] == "defect"
    assert "Erudi-Setup-1.5.0-cuda.exe" in manifest["error"]["detail"]


def test_no_release_for_the_tag_is_a_defect(tmp_path):
    manifest, _ = _fetch(tmp_path, FakeApi([_release(tag="v1.4.2")]))
    assert manifest["error"]["class"] == "defect"
    assert "v1.5.0" in manifest["error"]["detail"]


def test_the_network_is_retried_then_infra(tmp_path):
    manifest, _ = _fetch(tmp_path, FakeApi([_release()], fail_listing=2))
    assert manifest["error"] is None
    manifest, _ = _fetch(tmp_path, FakeApi([_release()], fail_listing=5))
    assert manifest["error"]["class"] == "infra"


def test_a_short_download_is_retried_then_infra(tmp_path):
    manifest, _ = _fetch(tmp_path, FakeApi([_release()], short_downloads=1))
    assert manifest["error"] is None
    manifest, _ = _fetch(tmp_path, FakeApi([_release()], short_downloads=9))
    assert manifest["error"]["class"] == "infra"


def test_an_installer_unlike_its_digest_is_a_defect(tmp_path):
    api = FakeApi([_release()], blob=b"an installer, byte for bytX")
    manifest, out = _fetch(tmp_path, api)
    assert manifest["error"]["class"] == "defect"
    assert "digest" in manifest["error"]["detail"]
    assert not (out / "Erudi-1.5.0.AppImage").exists()


def test_an_asset_without_a_digest_is_checked_by_its_size(tmp_path):
    manifest, _ = _fetch(tmp_path, FakeApi([_release(digest=False)]))
    assert manifest["error"] is None
    assert manifest["asset"]["api_digest"] is None
    assert manifest["asset"]["sha256"] == BLOB_SHA


def test_the_fetch_command_exits_with_the_class(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_tool, "_api", lambda repo: FakeApi([_release(draft=False)]))
    argv = ["fetch", "--repo", "o/r", "--tag", "v1.5.0", "--leg", "ubuntu-cpu"]
    out = str(tmp_path / "o")
    assert fetch_tool.main([*argv, "--source", "published", "--out", out]) == 0
    assert fetch_tool.main([*argv, "--source", "draft", "--out", out]) == 1
    monkeypatch.setattr(fetch_tool, "_api", lambda repo: FakeApi([_release()], fail_listing=9))
    monkeypatch.setattr(fetch_tool, "RETRY_SLEEP_S", 0)
    assert fetch_tool.main([*argv, "--source", "draft", "--out", out]) == 2
    assert fetch_tool.main([*argv, "--source", "nightly", "--out", out]) == 2


# ---- unpacking ----


def _executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _fetched(tmp_path, asset_leg, data: bytes, tag="v1.5.0", **override) -> Path:
    folder = tmp_path / "asset"
    folder.mkdir()
    name = fetch_tool.asset_name(asset_leg, tag)
    (folder / name).write_bytes(data)
    manifest = {
        "schema": 1,
        "leg": asset_leg,
        "tag": tag,
        "source": "draft",
        "release": {"id": 77, "draft": True, "html_url": "u"},
        "asset": {
            "name": name,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "api_digest": None,
        },
        "error": None,
    }
    manifest.update(override)
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def _extract(tmp_path, leg, folder, tag="v1.5.0", binding=None):
    env_file, out_file = tmp_path / "env", tmp_path / "output"
    extra = ["--binding", str(binding), "--run-id", "4242", "--run-attempt", "2"] if binding else []
    code = fetch_tool.main(
        [
            "extract",
            "--leg",
            leg,
            "--tag",
            tag,
            "--asset-dir",
            str(folder),
            "--out",
            str(tmp_path / "app"),
            "--github-env",
            str(env_file),
            "--github-output",
            str(out_file),
            *extra,
        ]
    )
    read = lambda p: (  # noqa: E731
        dict(line.split("=", 1) for line in p.read_text().splitlines()) if p.exists() else {}
    )
    return code, read(env_file), read(out_file)


def _appimage(tmp_path, cuda=False) -> bytes:
    """A stand-in AppImage: run with --appimage-extract, it unpacks a tree the
    way the real one does, into ./squashfs-root."""
    script = (
        "#!/usr/bin/env bash\n"
        '[ "$1" = --appimage-extract ] || exit 9\n'
        "mkdir -p squashfs-root/resources/backend/_internal/artifacts/llama-cpp/cpu/bin\n"
        + (
            "mkdir -p squashfs-root/resources/backend/_internal/artifacts/llama-cpp/cuda/bin\n"
            "printf x > squashfs-root/resources/backend/_internal/artifacts/llama-cpp/cuda/bin/llama-server\n"
            if cuda
            else ""
        )
        + "printf '#!/bin/sh\\n' > squashfs-root/resources/backend/backend\n"
        "chmod +x squashfs-root/resources/backend/backend\n"
        "printf x > squashfs-root/resources/backend/_internal/artifacts/llama-cpp/cpu/bin/llama-server\n"
        "chmod +x squashfs-root/resources/backend/_internal/artifacts/llama-cpp/cpu/bin/llama-server\n"
    )
    return script.encode()


@needs_posix
@pytest.mark.parametrize("leg", ["ubuntu-cpu", "cudabundle-linux"])
def test_an_appimage_unpacks_to_its_backend_and_cpu_server(tmp_path, leg):
    folder = _fetched(tmp_path, leg, _appimage(tmp_path, cuda=leg == "cudabundle-linux"))
    code, env, output = _extract(tmp_path, leg, folder)
    assert code == 0
    backend = Path(env["N1_BACKEND_EXE"])
    assert backend.name == "backend" and backend.is_file()
    assert backend.parent.name == "backend" and backend.parent.parent.name == "resources"
    server = Path(env["ERUDI_QUALITY_LLAMA_SERVER"])
    # The CPU server, never the CUDA one, even in the CUDA bundle.
    assert server.parent.parent.name == "cpu" and server.is_file()
    assert output["before_session"] == "success"


@needs_posix
def test_the_leg_binds_its_status_to_the_installer_and_the_run(tmp_path):
    data = _appimage(tmp_path)
    folder = _fetched(tmp_path, "ubuntu-cpu", data)
    binding = tmp_path / "session" / "n1-binding-ubuntu-cpu.json"
    binding.parent.mkdir()
    code, _, _ = _extract(tmp_path, "ubuntu-cpu", folder, binding=binding)
    assert code == 0
    assert json.loads(binding.read_text(encoding="utf-8")) == {
        "schema": 1,
        "leg": "ubuntu-cpu",
        "tag": "v1.5.0",
        "asset": "Erudi-1.5.0.AppImage",
        "sha256": hashlib.sha256(data).hexdigest(),
        "run_id": "4242",
        "run_attempt": 2,
    }


def test_no_binding_is_written_when_the_extraction_fails(tmp_path):
    folder = tmp_path / "asset"
    folder.mkdir()
    binding = tmp_path / "n1-binding-ubuntu-cpu.json"
    assert _extract(tmp_path, "ubuntu-cpu", folder, binding=binding)[0] == 1
    assert not binding.exists()


def _fake_tool(bin_dir: Path, name: str, body: str) -> None:
    bin_dir.mkdir(exist_ok=True)
    _executable(bin_dir / name, "#!/usr/bin/env bash\n" + body)


@needs_posix
@pytest.mark.parametrize("leg", ["windows-cpu", "cudabundle-win"])
def test_an_nsis_installer_unpacks_its_app_archive(tmp_path, monkeypatch, leg):
    # 7-Zip opens an electron-builder NSIS installer: its app is a second
    # archive, $PLUGINSDIR/app-64.7z, holding resources/backend/backend.exe.
    bin_dir = tmp_path / "bin"
    _fake_tool(
        bin_dir,
        "7z",
        'out=""; src=""\n'
        'for a in "$@"; do case "$a" in -o*) out="${a#-o}";; x|-y) ;; *) src="$a";; esac; done\n'
        'mkdir -p "$out"\n'
        'case "$src" in\n'
        '  *.exe) mkdir -p "$out/\\$PLUGINSDIR"; printf 7z > "$out/\\$PLUGINSDIR/app-64.7z";;\n'
        '  *app-64.7z) d="$out/resources/backend/_internal/artifacts/llama-cpp/cpu/bin"; mkdir -p "$d";\n'
        '     printf x > "$d/llama-server.exe"; printf x > "$out/resources/backend/backend.exe";;\n'
        "  *) exit 9;;\n"
        "esac\n",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    folder = _fetched(tmp_path, leg, b"MZ an installer")
    code, env, _ = _extract(tmp_path, leg, folder)
    assert code == 0
    assert Path(env["N1_BACKEND_EXE"]).name == "backend.exe"
    assert Path(env["N1_BACKEND_EXE"]).is_file()
    assert Path(env["ERUDI_QUALITY_LLAMA_SERVER"]).name == "llama-server.exe"


@needs_posix
def test_the_mac_zip_unpacks_the_app_with_ditto(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("Erudi.app/Contents/Resources/backend/backend", "#!/bin/sh\n")
        z.writestr("Erudi.app/Contents/Info.plist", "<plist/>")
    # ditto keeps the modes, symlinks and signatures the app holds; the
    # stand-in unpacks with Python and sets the mode.
    bin_dir = tmp_path / "bin"
    _fake_tool(
        bin_dir,
        "ditto",
        '[ "$1" = -x ] && [ "$2" = -k ] || exit 9\n'
        f'"{sys.executable}" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$3" "$4"\n'
        'chmod +x "$4/Erudi.app/Contents/Resources/backend/backend"\n',
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    folder = _fetched(tmp_path, "macos-mlx", archive.getvalue())
    code, env, _ = _extract(tmp_path, "macos-mlx", folder)
    assert code == 0
    assert env["N1_BACKEND_EXE"].endswith("Erudi.app/Contents/Resources/backend/backend")
    # MLX: no llama-server, and the sentinel does not run there.
    assert "ERUDI_QUALITY_LLAMA_SERVER" not in env


@needs_posix
def test_an_installer_changed_since_its_fetch_is_refused(tmp_path):
    folder = _fetched(tmp_path, "ubuntu-cpu", _appimage(tmp_path))
    name = fetch_tool.asset_name("ubuntu-cpu", "v1.5.0")
    (folder / name).write_bytes(_appimage(tmp_path) + b"\n# changed")
    code, env, output = _extract(tmp_path, "ubuntu-cpu", folder)
    assert code == 1 and "N1_BACKEND_EXE" not in env
    assert output["before_session"] == "success"  # a defect, never INFRA


def test_another_legs_or_tags_installer_is_refused(tmp_path):
    folder = _fetched(tmp_path, "ubuntu-cpu", b"x", leg="windows-cpu")
    assert _extract(tmp_path, "ubuntu-cpu", folder)[0] == 1
    other = tmp_path / "other"
    other.mkdir()
    folder = _fetched(other, "ubuntu-cpu", b"x")
    assert _extract(tmp_path, "ubuntu-cpu", folder, tag="v1.5.1")[0] == 1


@pytest.mark.parametrize("cls, code, before", [("infra", 2, "failure"), ("defect", 1, "success")])
def test_a_failed_fetch_is_read_from_its_manifest(tmp_path, cls, code, before):
    folder = _fetched(
        tmp_path, "ubuntu-cpu", b"", error={"class": cls, "detail": "why"}, asset=None
    )
    result, env, output = _extract(tmp_path, "ubuntu-cpu", folder)
    assert result == code and "N1_BACKEND_EXE" not in env
    # The leg's verdict reads INFRA from this output, and only for the network.
    assert output["before_session"] == before


def test_no_manifest_is_a_defect(tmp_path):
    folder = tmp_path / "asset"
    folder.mkdir()
    code, _, output = _extract(tmp_path, "ubuntu-cpu", folder)
    assert code == 1 and output["before_session"] == "success"


# ======================= the quality block and the annotation =======================

rq = _load("scripts/ci/release_quality.py")


TAG = "v1.5.0"
RUN_ID = "4242"
ASSET_SHA = {leg: hashlib.sha256(leg.encode()).hexdigest() for leg in fetch_tool.ASSETS}


def _status(folder: Path, of: str, status="PASS", reasons=(), bind=True, **binding):
    """The status of leg `of`, and (`bind`) its binding, overridden by `binding`."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"n1-status-{of}.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "leg": of,
                "status": status,
                "reasons": list(reasons),
                "gates_red": [],
                "probation_red": [],
                "infra": [],
                "alerts": [],
                "ledger": {"applied": True, "armed": 0},
                "runs": [],
            }
        ),
        encoding="utf-8",
    )
    if bind:
        record = {
            "schema": 1,
            "leg": of,
            "tag": TAG,
            "asset": fetch_tool.asset_name(of, TAG),
            "sha256": ASSET_SHA[of],
            "run_id": RUN_ID,
            "run_attempt": 1,
            **binding,
        }
        (folder / f"n1-binding-{of}.json").write_text(json.dumps(record), encoding="utf-8")


def _judge(stage, folder, attempt=1, digests=None):
    return rq.judge(stage, folder, tag=TAG, run_id=RUN_ID, run_attempt=attempt, digests=digests)


def test_a_stage_reads_each_of_its_legs_and_a_missing_one_is_red(tmp_path):
    folder = tmp_path / "statuses"
    _status(folder, "ubuntu-cpu")
    _status(folder, "windows-cpu")
    _status(folder, "cudabundle-win")  # another stage's: not read here
    statuses, substituted = _judge("n1", folder)
    assert [leg for leg, _ in statuses] == ["ubuntu-cpu", "windows-cpu", "macos-mlx"]
    assert statuses[2][1]["status"] == "GATE_RED"
    assert "missing" in statuses[2][1]["reasons"][0]
    assert set(substituted) == {"macos-mlx"}
    assert rq.stage_verdict(statuses) == "GATE_RED"
    _status(folder, "macos-mlx")
    statuses, substituted = _judge("n1", folder)
    assert rq.stage_verdict(statuses) == "PASS" and substituted == {}


def test_an_unreadable_status_is_substituted(tmp_path):
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win")
    (folder / "n1-status-cudabundle-linux.json").write_text("{not json", encoding="utf-8")
    _, substituted = _judge("cudabundle", folder)
    assert set(substituted) == {"cudabundle-linux"}


def _digests():
    return {fetch_tool.asset_name(leg, TAG): sha for leg, sha in ASSET_SHA.items()}


def test_a_status_judged_in_an_earlier_attempt_of_this_run_on_the_same_installer_holds(tmp_path):
    # Re-running one failed leg: the legs that passed keep the statuses of
    # attempt 1, which judged the very installers the draft still holds.
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win", run_attempt=1)
    _status(folder, "cudabundle-linux", run_attempt=2)
    statuses, substituted = _judge("cudabundle", folder, attempt=2, digests=_digests())
    assert substituted == {} and rq.stage_verdict(statuses) == "PASS"


@pytest.mark.parametrize(
    "binding, why",
    [
        ({"sha256": "0" * 64}, "now holds"),  # the installer was replaced since
        ({"run_id": "1"}, "run 1"),  # an artifact of another run
        ({"run_attempt": 3}, "attempt 3"),  # a later attempt than this one
        ({"tag": "v1.4.2"}, "v1.4.2"),
        ({"leg": "windows-cpu"}, "windows-cpu"),
        ({"asset": "Erudi-1.5.0-cuda.AppImage"}, "Erudi-1.5.0-cuda.AppImage"),
    ],
)
def test_a_stale_status_is_red(tmp_path, binding, why):
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win", **binding)
    _status(folder, "cudabundle-linux")
    statuses, substituted = _judge("cudabundle", folder, attempt=2, digests=_digests())
    assert set(substituted) == {"cudabundle-win"} and why in substituted["cudabundle-win"]
    (status,) = [s for leg, s in statuses if leg == "cudabundle-win"]
    assert status["status"] == "GATE_RED" and "stale" in status["reasons"][0]


def test_a_status_without_its_binding_is_red(tmp_path):
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win", bind=False)
    _status(folder, "cudabundle-linux")
    statuses, substituted = _judge("cudabundle", folder)
    assert set(substituted) == {"cudabundle-win"}


def test_a_draft_asset_without_a_digest_cannot_vouch_for_a_status(tmp_path):
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win")
    _status(folder, "cudabundle-linux")
    digests = {k: v for k, v in _digests().items() if "Setup" not in k}
    _, substituted = _judge("cudabundle", folder, digests=digests)
    assert set(substituted) == {"cudabundle-win"}


def test_infra_alone_is_infra_and_a_red_wins():
    assert rq.stage_verdict([("a", {"status": "PASS"}), ("b", {"status": "INFRA"})]) == "INFRA"
    assert (
        rq.stage_verdict([("a", {"status": "GATE_RED"}), ("b", {"status": "INFRA"})]) == "GATE_RED"
    )
    # A restricted pass is never a pass.
    assert rq.stage_verdict([("a", {"status": "PASS_RESTRICTED"})]) == "GATE_RED"


def test_the_block_names_every_leg_its_status_and_first_reason(tmp_path):
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win", "GATE_RED", ["armed gate red | twice"])
    statuses, _ = _judge("cudabundle", folder)
    block = rq.render(
        "cudabundle",
        statuses,
        tag=TAG,
        ledger={"source": "main", "commit": "c" * 40, "armed": 3},
        run_url="https://github.com/o/r/actions/runs/1",
    )
    lines = block.splitlines()
    assert lines[0] == "<!-- erudi-quality:cudabundle:start -->"
    assert lines[-1] == "<!-- erudi-quality:cudabundle:end -->"
    assert "GATE_RED" in block and "cudabundle-linux" in block
    assert "armed gate red \\| twice" in block  # a table cell cannot break the table
    assert "main @ cccccccccccc" in block and "3 armed" in block
    assert "https://github.com/o/r/actions/runs/1" in block
    assert block.isascii()


def test_a_reason_cannot_forge_a_marker(tmp_path):
    folder = tmp_path / "statuses"
    start, end = rq.MARKERS["n1"]
    _status(folder, "ubuntu-cpu", "GATE_RED", [f"x {end} {start} <b>"])
    statuses, _ = _judge("n1", folder)
    block = rq.render("n1", statuses, tag=TAG, ledger={"source": "<!-- main -->", "commit": "c"})
    assert block.count(start) == 1 and block.count(end) == 1
    assert "<b>" not in block and "&lt;b&gt;" in block
    assert block.count("<!--") == 2


def test_the_block_replaces_its_own_markers_only():
    one = rq.MARKERS["n1"]
    body = "Changelog.\n"
    first = rq.splice(body, "n1", f"{one[0]}\nA\n{one[1]}")
    assert first.startswith("Changelog.\n") and first.endswith(f"{one[1]}\n")
    other = rq.splice(first, "cudabundle", "X\n".join(rq.MARKERS["cudabundle"]))
    again = rq.splice(other, "n1", f"{one[0]}\nB\n{one[1]}")
    assert "\nA\n" not in again and "\nB\n" in again
    assert again.count(one[0]) == 1 and rq.MARKERS["cudabundle"][0] in again
    assert again.startswith("Changelog.\n")
    for broken in (f"x\n{one[0]}\nno end\n", f"{one[1]}\n{one[0]}\n", f"{one[0]}{one[1]}{one[0]}"):
        with pytest.raises(ValueError):
            rq.splice(broken, "n1", "new")
    assert rq.splice(None, "n1", "new") == "new\n"


class FakeReleaseApi:
    """Records every call. Each read of the release (`release`) answers the
    next draft flag of `drafts` (True once they run out)."""

    def __init__(self, releases, drafts=()):
        self._releases = releases
        self.drafts = list(drafts)
        self.calls = []
        self.tags = []

    def releases(self):
        self.calls.append(("GET", "releases"))
        return self._releases

    def find(self, tag):
        return release_api.ReleaseApi.pick(self.releases(), tag)

    def release(self, release_id):
        (release,) = [r for r in self._releases if r["id"] == release_id]
        draft = self.drafts.pop(0) if self.drafts else release["draft"]
        self.calls.append(("GET", f"release {release_id}", draft))
        return {**release, "draft": draft}

    def delete_asset(self, asset_id):
        self.calls.append(("DELETE", asset_id))

    def upload_asset(self, release, name, data, content_type):
        self.calls.append(("POST", name, json.loads(data)))

    def update_body(self, release_id, body, tag):
        self.calls.append(("PATCH", release_id, body))
        self.tags.append(tag)


def _writes(api):
    return [c for c in api.calls if c[0] != "GET"]


def _draft(draft=True, body="Notes.", assets=()):
    return {
        "id": 9,
        "tag_name": TAG,
        "draft": draft,
        "body": body,
        "upload_url": "https://uploads.github.com/repos/o/r/releases/9/assets{?name,label}",
        "assets": [
            {"id": 300 + i, "name": n, "digest": f"sha256:{sha}"}
            for i, (n, sha) in enumerate(assets)
        ],
    }


def _installers(stage):
    return [(fetch_tool.asset_name(leg, TAG), ASSET_SHA[leg]) for leg in n1_leg.STAGES[stage]]


def _annotate(api, stage, folder, attempt=1):
    return rq.annotate(api, TAG, stage, folder, run_id=RUN_ID, run_attempt=attempt)


def test_the_annotation_writes_the_statuses_and_the_block_on_a_draft(tmp_path):
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win")
    _status(folder, "cudabundle-linux")
    stale = ("n1-status-cudabundle-win.json", "0" * 64)
    api = FakeReleaseApi([_draft(assets=[stale, *_installers("cudabundle")])])
    assert _annotate(api, "cudabundle", folder) == 0
    writes = _writes(api)
    # The previous status is replaced, the other assets untouched.
    assert ("DELETE", 300) in writes and ("DELETE", 301) not in writes
    posted = {c[1]: c[2] for c in writes if c[0] == "POST"}
    assert set(posted) == {"n1-status-cudabundle-win.json", "n1-status-cudabundle-linux.json"}
    assert all(s["status"] == "PASS" for s in posted.values())
    (patch,) = [c for c in writes if c[0] == "PATCH"]
    assert patch[2].startswith("Notes.") and rq.MARKERS["cudabundle"][0] in patch[2]
    # The edit names the draft's tag, without which GitHub drops it.
    assert api.tags == [TAG]


def test_the_draft_is_read_right_before_every_write(tmp_path):
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win")
    stale = ("n1-status-cudabundle-win.json", "0" * 64)
    api = FakeReleaseApi([_draft(assets=[stale, *_installers("cudabundle")])])
    _annotate(api, "cudabundle", folder)
    writes = [i for i, c in enumerate(api.calls) if c[0] != "GET"]
    assert len(writes) == 4  # one delete, two uploads, the notes
    for i in writes:
        assert api.calls[i - 1] == ("GET", "release 9", True), api.calls[i]


@pytest.mark.parametrize("reads", range(0, 6))
def test_no_write_follows_a_read_that_finds_the_release_published(tmp_path, reads):
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win")
    stale = ("n1-status-cudabundle-win.json", "0" * 64)
    drafts = [True] * reads + [False] * 10
    api = FakeReleaseApi([_draft(assets=[stale, *_installers("cudabundle")])], drafts=drafts)
    assert _annotate(api, "cudabundle", folder) == 1
    published = [i for i, c in enumerate(api.calls) if c[:2] == ("GET", "release 9") and not c[2]]
    if published:
        assert not [c for c in api.calls[published[0] :] if c[0] != "GET"]


def test_a_published_release_is_never_annotated(tmp_path):
    api = FakeReleaseApi([_draft(draft=False)])
    assert _annotate(api, "n1", tmp_path) == 1
    assert _writes(api) == []


def test_no_release_or_two_are_never_annotated(tmp_path):
    for releases in ([], [_draft(), {**_draft(), "id": 10}]):
        api = FakeReleaseApi(releases)
        assert _annotate(api, "n1", tmp_path) == 1
        assert _writes(api) == []


def test_a_substituted_status_is_written_then_fails_the_annotation(tmp_path):
    # A missing status goes up as the GATE_RED it stands for, the block says
    # so, and the job fails: a leg's status went missing.
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win")
    api = FakeReleaseApi([_draft(assets=_installers("cudabundle"))])
    assert _annotate(api, "cudabundle", folder) == 1
    posted = {c[1]: c[2] for c in _writes(api) if c[0] == "POST"}
    assert posted["n1-status-cudabundle-linux.json"]["status"] == "GATE_RED"
    assert [c for c in _writes(api) if c[0] == "PATCH"]


def test_a_rerun_with_a_replaced_installer_marks_its_old_status_stale(tmp_path):
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win", run_attempt=1)
    _status(folder, "cudabundle-linux", run_attempt=2)
    installers = [
        (name, "f" * 64 if "Setup" in name else sha) for name, sha in _installers("cudabundle")
    ]
    api = FakeReleaseApi([_draft(assets=installers)])
    assert _annotate(api, "cudabundle", folder, attempt=2) == 1
    posted = {c[1]: c[2] for c in _writes(api) if c[0] == "POST"}
    assert posted["n1-status-cudabundle-win.json"]["status"] == "GATE_RED"
    assert posted["n1-status-cudabundle-linux.json"]["status"] == "PASS"


def test_render_writes_the_summary_and_the_statuses_never_a_release(tmp_path, monkeypatch):
    folder = tmp_path / "statuses"
    _status(folder, "ubuntu-cpu")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(rq, "_api", lambda repo: pytest.fail("render reached the release API"))
    out = tmp_path / "out"
    argv = ["render", "--stage", "n1", "--statuses", str(folder), "--tag", TAG]
    run = ["--run-id", RUN_ID, "--run-attempt", "1", "--out", str(out)]
    assert rq.main([*argv, *run]) == 1  # not every leg is PASS
    assert rq.MARKERS["n1"][0] in summary.read_text(encoding="utf-8")
    written = sorted(p.name for p in out.iterdir())
    assert written == [
        "n1-status-macos-mlx.json",
        "n1-status-ubuntu-cpu.json",
        "n1-status-windows-cpu.json",
    ]
    assert json.loads((out / "n1-status-ubuntu-cpu.json").read_text())["status"] == "PASS"
    assert json.loads((out / "n1-status-macos-mlx.json").read_text())["status"] == "GATE_RED"


def test_the_commands_refuse_a_bad_tag_or_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(rq, "_api", lambda repo: pytest.fail("reached the API"))
    base = ["annotate", "--repo", "o/r", "--statuses", str(tmp_path), "--run-id", "1"]
    base += ["--run-attempt", "1"]
    assert rq.main([*base, "--tag", TAG, "--stage", "nightly"]) == 2
    for tag in ("1.5.0", "v1.5.0\n", "v1.5.0\nv1.5.1"):
        assert rq.main([*base, "--tag", tag, "--stage", "n1"]) == 2, repr(tag)
        gate = ["gate", "--repo", "o/r", "--release-run", "1", "--workflow", RELEASE_PATH]
        assert rq.main([*gate, "--tag", tag]) == 2
        assert rq.main(["busy", "--repo", "o/r", "--tag", tag]) == 2


# ---- the macOS end-to-end job's status on the draft ----

COMMIT = "c0ffee" + "0" * 34


def _e2e_status(folder: Path, status="PASS", reasons=(), bind=True, **binding):
    """The e2e-mac job's status (scripts/ci/e2e_mac.py status) and its binding."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "e2e-mac-status.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "leg": "e2e-mac",
                "status": status,
                "reasons": list(reasons),
                "groups": [],
            }
        ),
        encoding="utf-8",
    )
    if bind:
        record = {
            "schema": 1,
            "leg": "e2e-mac",
            "tag": TAG,
            "commit": COMMIT,
            "run_id": RUN_ID,
            "run_attempt": 1,
            **binding,
        }
        (folder / "e2e-mac-binding.json").write_text(json.dumps(record), encoding="utf-8")


def _judge_e2e(folder, attempt=1, commit=COMMIT):
    return rq.judge("e2e-mac", folder, tag=TAG, run_id=RUN_ID, run_attempt=attempt, commit=commit)


def test_the_e2e_mac_stage_has_one_leg_judged_on_its_status_and_binding(tmp_path):
    folder = tmp_path / "statuses"
    statuses, substituted = _judge_e2e(folder)
    assert [leg for leg, _ in statuses] == ["e2e-mac"]
    assert statuses[0][1]["status"] == "GATE_RED" and set(substituted) == {"e2e-mac"}
    assert "e2e-mac-status.json: missing" in statuses[0][1]["reasons"][0]
    _e2e_status(folder)
    statuses, substituted = _judge_e2e(folder)
    assert rq.stage_verdict(statuses) == "PASS" and substituted == {}
    # The N1 stages never read it.
    assert "e2e-mac" not in [leg for leg, _ in _judge("n1", folder)[0]]


@pytest.mark.parametrize(
    ("binding", "why"),
    [
        ({"tag": "v1.4.9"}, "v1.4.9"),
        ({"commit": "f" * 40}, "ffffffffffff"),
        ({"run_id": "1"}, "run 1"),
        ({"run_attempt": 2}, "attempt 2"),
        ({"leg": "macos-mlx"}, "macos-mlx"),
        ({"schema": 2}, "no readable binding"),
    ],
)
def test_an_e2e_mac_status_bound_to_anything_else_is_stale(tmp_path, binding, why):
    # A test app built from another commit (a tag moved since), another tag,
    # a later attempt or another run never vouches for this tag.
    folder = tmp_path / "statuses"
    _e2e_status(folder, **binding)
    statuses, substituted = _judge_e2e(folder)
    assert statuses[0][1]["status"] == "GATE_RED"
    assert why in substituted["e2e-mac"], substituted
    assert "e2e-mac-status.json is stale" in statuses[0][1]["reasons"][0]


def test_an_e2e_mac_status_without_its_binding_is_red(tmp_path):
    folder = tmp_path / "statuses"
    _e2e_status(folder, bind=False)
    statuses, substituted = _judge_e2e(folder)
    assert statuses[0][1]["status"] == "GATE_RED" and "e2e-mac" in substituted


def test_the_e2e_mac_block_names_the_suites_status_and_its_asset(tmp_path):
    folder = tmp_path / "statuses"
    _e2e_status(folder, "GATE_RED", ["group gestures: failed (exit 1)"])
    statuses, _ = _judge_e2e(folder)
    block = rq.render("e2e-mac", statuses, tag=TAG, run_url="https://x/runs/1")
    lines = block.splitlines()
    assert lines[0] == "<!-- erudi-quality:e2e-mac:start -->"
    assert lines[-1] == "<!-- erudi-quality:e2e-mac:end -->"
    assert "macOS end-to-end suite" in lines[1]
    assert "group gestures: failed (exit 1)" in block
    assert "`e2e-mac-status.json`" in block and "n1-status" not in block
    assert block.isascii()


def test_the_e2e_mac_annotation_writes_its_status_and_block_on_a_draft(tmp_path):
    folder = tmp_path / "statuses"
    _e2e_status(folder)
    n1_block = rq.render("n1", _judge("n1", tmp_path / "none")[0], tag=TAG)
    stale = ("e2e-mac-status.json", "0" * 64)
    api = FakeReleaseApi([_draft(body=f"Notes.\n\n{n1_block}\n", assets=[stale])])
    code = rq.annotate(api, TAG, "e2e-mac", folder, run_id=RUN_ID, run_attempt=1, commit=COMMIT)
    assert code == 0
    writes = _writes(api)
    assert ("DELETE", 300) in writes
    posted = {c[1]: c[2] for c in writes if c[0] == "POST"}
    assert set(posted) == {"e2e-mac-status.json", "e2e-mac-binding.json"}
    assert posted["e2e-mac-status.json"]["status"] == "PASS"
    # Beside it, what the annotation held it to: a reader of the draft (the
    # promotion) tells a current status from a leftover one by the commit.
    assert posted["e2e-mac-binding.json"] == {
        "schema": 1,
        "leg": "e2e-mac",
        "tag": TAG,
        "commit": COMMIT,
        "run_id": RUN_ID,
        "run_attempt": 1,
    }
    (patch,) = [c for c in writes if c[0] == "PATCH"]
    # Its own block is added; the n1 block is left as it was.
    assert rq.MARKERS["e2e-mac"][0] in patch[2] and n1_block in patch[2]
    # Every write comes right after a read that finds the draft.
    for at, call in enumerate(api.calls):
        if call[0] != "GET":
            assert api.calls[at - 1][:2] == ("GET", "release 9"), call


def test_a_missing_e2e_mac_status_goes_up_red_with_its_binding_replacing_the_old_ones(tmp_path):
    # A check or a job that left no status: the draft gets GATE_RED for this
    # commit and run, never keeps an earlier run's status and binding.
    old = [("e2e-mac-status.json", "0" * 64), ("e2e-mac-binding.json", "1" * 64)]
    api = FakeReleaseApi([_draft(assets=old)])
    code = rq.annotate(
        api, TAG, "e2e-mac", tmp_path / "none", run_id=RUN_ID, run_attempt=2, commit=COMMIT
    )
    assert code == 1  # substituted
    writes = _writes(api)
    assert ("DELETE", 300) in writes and ("DELETE", 301) in writes
    posted = {c[1]: c[2] for c in writes if c[0] == "POST"}
    assert posted["e2e-mac-status.json"]["status"] == "GATE_RED"
    assert posted["e2e-mac-binding.json"]["commit"] == COMMIT
    assert posted["e2e-mac-binding.json"]["run_attempt"] == 2


def test_the_n1_stages_publish_no_binding_asset(tmp_path):
    folder = tmp_path / "statuses"
    for leg in n1_leg.STAGES["cudabundle"]:
        _status(folder, leg)
    api = FakeReleaseApi([_draft(assets=_installers("cudabundle"))])
    assert _annotate(api, "cudabundle", folder) == 0
    names = {c[1] for c in _writes(api) if c[0] == "POST"}
    assert not any("binding" in name for name in names)


def test_the_e2e_mac_annotation_needs_the_tags_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(rq, "_api", lambda repo: pytest.fail("reached the API"))
    base = ["annotate", "--repo", "o/r", "--statuses", str(tmp_path), "--run-id", "1"]
    base += ["--run-attempt", "1", "--tag", TAG, "--stage", "e2e-mac"]
    assert rq.main(base) == 2
    assert rq.main([*base, "--commit", "c0ffee"]) == 2
    render = ["render", "--statuses", str(tmp_path), "--run-id", "1", "--run-attempt", "1"]
    assert rq.main([*render, "--tag", TAG, "--stage", "e2e-mac"]) == 2


# ---- the gate after a release run, and the promotion's checks ----

RELEASE_PATH = ".github/workflows/release.yml"
CUDA_PATH = ".github/workflows/release-cuda.yml"


class FakeActionsApi:
    def __init__(self, jobs=(), runs=(), tag_runs=None):
        self.jobs = jobs if isinstance(jobs, dict) else list(jobs)
        self.runs = list(runs)
        self.tag_runs = tag_runs or {}
        self.asked = []

    def run_jobs(self, run_id):
        self.asked.append(("jobs", run_id))
        return self.jobs[run_id] if isinstance(self.jobs, dict) else self.jobs

    def active_runs(self, workflow):
        self.asked.append(("runs", workflow))
        return self.runs

    def tag_run(self, workflow, tag):
        self.asked.append(("tag run", workflow, tag))
        return self.tag_runs.get(workflow)


def _gate(monkeypatch, capsys, api, tag=TAG, workflow=RELEASE_PATH):
    monkeypatch.setattr(rq, "_api", lambda repo: api)
    argv = ["gate", "--repo", "o/r", "--release-run", "77", "--tag", tag, "--workflow", workflow]
    code = rq.main(argv)
    return code, capsys.readouterr().out


def _outputs(out):
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line and "::" not in line)


def test_the_gate_names_the_tag_and_the_stage_when_a_build_leg_published(monkeypatch, capsys):
    jobs = [
        {"name": "build (mac-arm)", "conclusion": "failure"},
        {"name": "build (linux-cpu)", "conclusion": "success"},
    ]
    api = FakeActionsApi(jobs=jobs)
    code, out = _gate(monkeypatch, capsys, api)
    assert code == 0
    assert _outputs(out) == {
        "tag": TAG,
        "stage": "n1",
        "legs": json.dumps(list(n1_leg.STAGES["n1"]), separators=(",", ":")),
    }
    assert api.asked == [("jobs", 77)]
    assert "build (mac-arm): failure" in out


def test_the_cuda_release_run_is_followed_by_the_cudabundle_stage(monkeypatch, capsys):
    jobs = [{"name": f"build ({v})", "conclusion": "success"} for v in ("win-cuda", "linux-cuda")]
    code, out = _gate(monkeypatch, capsys, FakeActionsApi(jobs=jobs), workflow=CUDA_PATH)
    assert code == 0
    outputs = _outputs(out)
    assert outputs["stage"] == "cudabundle"
    assert json.loads(outputs["legs"]) == list(n1_leg.STAGES["cudabundle"])


@pytest.mark.parametrize("suffix", ["@refs/tags/v1.5.0", "@main"])
def test_the_gate_reads_the_workflow_path_without_its_ref(monkeypatch, capsys, suffix):
    # The Actions API may name a run's workflow with the ref it ran at.
    jobs = [{"name": "build (win-cuda)", "conclusion": "success"}]
    api = FakeActionsApi(jobs=jobs)
    code, out = _gate(monkeypatch, capsys, api, workflow=CUDA_PATH + suffix)
    assert code == 0 and _outputs(out)["stage"] == "cudabundle"


def test_the_gate_stops_when_no_build_leg_succeeded(monkeypatch, capsys):
    jobs = [{"name": "build (mac-arm)", "conclusion": "failure"}]
    code, out = _gate(monkeypatch, capsys, FakeActionsApi(jobs=jobs))
    assert code == 1 and "tag=" not in out and "stage=" not in out


def test_the_gate_refuses_a_workflow_that_is_no_release_build(monkeypatch, capsys):
    jobs = [{"name": "build (linux-cpu)", "conclusion": "success"}]
    for workflow in (".github/workflows/quality.yml", "release.yml", ""):
        api = FakeActionsApi(jobs=jobs)
        code, out = _gate(monkeypatch, capsys, api, workflow=workflow)
        assert code == 2 and "stage=" not in out, workflow
        assert api.asked == [], workflow


def _green(*variants, conclusion="success"):
    return [{"name": f"build ({v})", "conclusion": conclusion} for v in variants]


def _promotable(jobs_release=None, jobs_cuda=None, runs=None):
    jobs = {
        1: _green("mac-arm", "win-cpu", "linux-cpu") if jobs_release is None else jobs_release,
        2: _green("win-cuda", "linux-cuda") if jobs_cuda is None else jobs_cuda,
    }
    tag_runs = {"release.yml": {"id": 1}, "release-cuda.yml": {"id": 2}}
    if runs is not None:
        tag_runs = runs
    return FakeActionsApi(jobs=jobs, tag_runs=tag_runs)


def _builds(monkeypatch, capsys, api):
    monkeypatch.setattr(rq, "_api", lambda repo: api)
    code = rq.main(["builds", "--repo", "o/r", "--tag", TAG])
    return code, capsys.readouterr().out


def test_the_promotion_counts_the_legs_of_both_release_runs(monkeypatch, capsys):
    api = _promotable()
    code, out = _builds(monkeypatch, capsys, api)
    assert code == 0, out
    assert "5/5 build legs green" in out
    assert ("tag run", "release.yml", TAG) in api.asked
    assert ("tag run", "release-cuda.yml", TAG) in api.asked


@pytest.mark.parametrize(
    "release, cuda, why",
    [
        # A CUDA leg still building (no conclusion yet), or red.
        (None, _green("win-cuda") + _green("linux-cuda", conclusion=None), "build (linux-cuda)"),
        (None, _green("win-cuda") + _green("linux-cuda", conclusion="failure"), "failure"),
        # A leg missing from its run (renamed, or never started).
        (_green("mac-arm", "linux-cpu"), None, "build (win-cpu)"),
        # A leg in the wrong run: the counts add up, the legs do not.
        (_green("mac-arm", "win-cpu", "linux-cpu", "win-cuda"), _green("linux-cuda"), "win-cuda"),
    ],
)
def test_the_promotion_refuses_a_leg_that_is_not_green(monkeypatch, capsys, release, cuda, why):
    code, out = _builds(monkeypatch, capsys, _promotable(release, cuda))
    assert code == 1
    assert why in out and "::error" in out


def test_the_promotion_refuses_when_a_release_run_is_missing(monkeypatch, capsys):
    # The tag's CUDA run never started (or the release run was deleted).
    api = _promotable(runs={"release.yml": {"id": 1}})
    code, out = _builds(monkeypatch, capsys, api)
    assert code == 1 and "release-cuda.yml" in out
    assert "3/5 build legs green" in out


def test_the_promotion_refuses_when_the_builds_cannot_be_read(monkeypatch, capsys):
    class Down(FakeActionsApi):
        def tag_run(self, workflow, tag):
            raise rq.release_api.ApiError("connection reset", infra=True)

    code, out = _builds(monkeypatch, capsys, Down())
    assert code == 1 and "connection reset" in out


def test_the_promotion_waits_while_a_stage_of_its_tag_runs(monkeypatch):
    runs = [{"display_title": "Release quality v1.4.9", "status": "in_progress", "id": 1}]
    monkeypatch.setattr(rq, "_api", lambda repo: FakeActionsApi(runs=runs))
    assert rq.main(["busy", "--repo", "o/r", "--tag", TAG]) == 0
    runs.append({"display_title": f"Release quality {TAG}", "status": "queued", "id": 2})
    assert rq.main(["busy", "--repo", "o/r", "--tag", TAG]) == 1


def test_the_promotion_refuses_when_the_runs_cannot_be_read(monkeypatch):
    class Down(FakeActionsApi):
        def active_runs(self, workflow):
            raise rq.release_api.ApiError("connection reset", infra=True)

    monkeypatch.setattr(rq, "_api", lambda repo: Down())
    assert rq.main(["busy", "--repo", "o/r", "--tag", TAG]) == 1


# ---- the promotion reads what the statuses on the draft say ----

# The release runs ended at BUILT; the stages annotated the draft at ANNOTATED.
BUILT = "2026-12-23T10:00:00Z"
ANNOTATED = "2026-12-23T10:30:00Z"
N1_LEGS = [leg for stage in n1_leg.STAGES.values() for leg in stage]
# The tag's frontend/e2e/groups.json: its suite runs on macOS, or does not.
ON_MACOS = {
    "platforms": ["Linux", "Windows", "macOS"],
    "groups": {"boot": {"description": "Boot.", "specs": ["boot.spec.js"], "budget_seconds": 60}},
}
NOT_ON_MACOS = {**ON_MACOS, "platforms": ["Linux", "Windows"]}


def _capability(status="active", release="1.5.0"):
    return {"description": "A capability.", "release": release, "status": status}


# The tag's backend/tests/quality/coverage.json.
COVERAGE = {
    "capabilities": {
        "edit_message": _capability(),
        "image_memory": _capability(),
        "older_one": _capability(release="1.4.0"),
    }
}


def _said(leg, status="PASS", **fields):
    """A leg's status as `read_status` takes it."""
    return {
        "schema": 1,
        "leg": leg,
        "status": status,
        "reasons": [],
        "gates_red": [],
        "probation_red": [],
        "infra": [],
        "alerts": [],
        "ledger": {"applied": True, "armed": 0},
        "matrix": {"pairs": [], "restricted": False},
        "runs": [],
        **fields,
    }


def _drifted(leg, model="gemma3-1b", defects=(), armed_model=None, infra=(), verdict="pass"):
    """The status the quality session writes for a leg where `model` drifted
    (D1b), computed by the session's own code (status.py)."""
    clean = {
        "how": "graceful",
        "returncode": 0,
        "shutdown_event": True,
        "cut_short": False,
        "orphans": [],
        "unrequested_exit": False,
    }
    state = {
        "schema": 1,
        "leg": leg,
        "runs": [{"index": 0, "profile": "default", "state": "stopped", "stop": clean}],
        "models": {"qwen3-0.6b": {"row_id": 2}},
        "infra": list(infra),
        "defects": list(defects),
        "drift": [{"model": model, "files": ["w.gguf"], "detail": "moved on"}],
    }
    result = {
        "schema": 1,
        "leg": leg,
        "profile": "default",
        "model": {"id": "qwen3-0.6b"},
        "scenarios": [
            {
                "id": "n1.format.hello",
                "verdicts": [{"step": "s0", "check": "R2", "class": "sigma", "status": verdict}],
            }
        ],
        "summary": {
            "pass": int(verdict == "pass"),
            "fail": 0,
            "not_measured": int(verdict == "not_measured"),
            "nothing_ran": False,
        },
    }
    run = {"profile": "default", "model": "qwen3-0.6b", "run_id": "r1", "result": result}
    armed = set()
    if armed_model:
        armed.add((leg, armed_model, "n1.format.hello", "s0", "R2"))
    return rq.status_module.compute_status(
        state,
        [run],
        armed,
        ledger_applied=True,
        matrix=[("qwen3-0.6b", "default"), (model, "default")],
    )


def _json_bytes(payload) -> bytes:
    return payload if isinstance(payload, bytes) else json.dumps(payload).encode()


class FakeDraftApi(FakeReleaseApi):
    """The draft, its assets' bytes, and the latest run of each release
    workflow for the tag."""

    def __init__(self, releases, ended=None, contents=None):
        super().__init__(releases)
        self.ended = {"release.yml": BUILT, "release-cuda.yml": BUILT, **(ended or {})}
        self.contents = contents or {}

    def tag_run(self, workflow, tag):
        self.calls.append(("GET", "tag run", workflow))
        when = self.ended.get(workflow)
        return None if when is None else {"id": 1, "status": "completed", "updated_at": when}

    def download_asset(self, asset_id, dest):
        self.calls.append(("GET", "asset", asset_id))
        data = self.contents[asset_id]
        Path(dest).write_bytes(data)
        return len(data), hashlib.sha256(data).hexdigest()


def _annotated(
    stages=("n1", "cudabundle"),
    legs=None,
    blocks=None,
    at=None,
    ended=None,
    said=None,
    e2e=("status", "binding", "block"),
    e2e_said=None,
    e2e_at=ANNOTATED,
    binding=None,
    tag=TAG,
):
    """A draft both stages (`stages`) and the macOS job (`e2e`) annotated:
    each leg's status says PASS unless `said` names it."""
    said = said or {}
    names = []
    for stage in stages:
        names += [
            (f"n1-status-{leg}.json", (at or {}).get(stage, ANNOTATED), said.get(leg, _said(leg)))
            for leg in n1_leg.STAGES[stage]
        ]
    if legs is not None:
        names = [(f"n1-status-{leg}.json", ANNOTATED, said.get(leg, _said(leg))) for leg in legs]
    if "status" in e2e:
        names.append(("e2e-mac-status.json", e2e_at, e2e_said or _said("e2e-mac")))
    if "binding" in e2e:
        record = {
            "schema": 1,
            "leg": "e2e-mac",
            "tag": tag,
            "commit": COMMIT,
            "run_id": "77",
            "run_attempt": 1,
            **(binding or {}),
        }
        names.append(("e2e-mac-binding.json", e2e_at, record))
    body = "Notes."
    if blocks is None:
        blocks = (*stages, *(("e2e-mac",) if "block" in e2e else ()))
    for stage in blocks:
        start, end = rq.MARKERS[stage]
        body += f"\n{start}\nblock\n{end}"
    installers = [a for stage in n1_leg.STAGES for a in _installers(stage)]
    release = {**_draft(body=body, assets=installers), "tag_name": tag}
    contents = {}
    for i, (name, when, payload) in enumerate(names):
        release["assets"].append({"id": 900 + i, "name": name, "created_at": when})
        contents[900 + i] = _json_bytes(payload)
    return FakeDraftApi([release], ended=ended, contents=contents)


def _statuses(
    monkeypatch,
    capsys,
    api,
    tmp_path,
    *,
    manifest=ON_MACOS,
    coverage=COVERAGE,
    commit=COMMIT,
    tag=TAG,
    **waivers,
):
    """`statuses` as the promotion runs it: the tag's commit and the two files
    of its tree it reads (absent when None), and the waivers it was given."""
    monkeypatch.setattr(rq, "_api", lambda repo: api)
    tree = Path(tmp_path) / "tag-tree"
    tree.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, content in (("groups.json", manifest), ("coverage.json", coverage)):
        path = tree / name
        path.unlink(missing_ok=True)
        if content is not None:
            path.write_text(
                content if isinstance(content, str) else json.dumps(content), encoding="utf-8"
            )
        files[name] = str(path)
    argv = ["statuses", "--repo", "o/r", "--tag", tag, "--commit", commit]
    argv += ["--manifest", files["groups.json"], "--coverage", files["coverage.json"]]
    for name in ("waive_infra", "waive_drift", "waive_capability"):
        argv += [f"--{name.replace('_', '-')}", waivers.get(name, "")]
    code = rq.main(argv)
    return code, capsys.readouterr().out


def test_the_promotion_passes_when_every_status_on_the_draft_passes(monkeypatch, capsys, tmp_path):
    api = _annotated()
    code, out = _statuses(monkeypatch, capsys, api, tmp_path)
    assert code == 0, out
    # It reads; it never writes.
    assert _writes(api) == []
    assert ("GET", "tag run", "release.yml") in api.calls
    assert ("GET", "tag run", "release-cuda.yml") in api.calls
    # Every status it vouches for was read, the macOS job's and its binding included.
    read = {c[2] for c in api.calls if c[:2] == ("GET", "asset")}
    names = {a["id"]: a["name"] for a in api._releases[0]["assets"]}
    assert {names[i] for i in read} == {
        *(f"n1-status-{leg}.json" for leg in N1_LEGS),
        "e2e-mac-status.json",
        "e2e-mac-binding.json",
    }
    assert "::error" not in out


def test_the_promotion_refuses_before_the_cuda_stage_has_annotated(monkeypatch, capsys, tmp_path):
    # The n1 stage annotated while the CUDA legs still built: nothing of
    # cudabundle on the draft yet.
    code, out = _statuses(monkeypatch, capsys, _annotated(stages=("n1",)), tmp_path)
    assert code == 1
    for leg in n1_leg.STAGES["cudabundle"]:
        assert f"n1-status-{leg}.json" in out
    assert "cudabundle" in out and "::error" in out


def test_the_promotion_refuses_statuses_older_than_their_release_run(monkeypatch, capsys, tmp_path):
    # A CUDA leg re-run after cudabundle annotated the draft: its release run
    # ended after the statuses were written, and the stage that follows it has
    # not been created yet (`busy` sees nothing). The old statuses judged the
    # installers the re-run replaced.
    api = _annotated(ended={"release-cuda.yml": "2026-12-23T11:00:00Z"})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path)
    assert code == 1
    assert "cudabundle" in out and "older than" in out
    assert "stage n1" not in out


@pytest.mark.parametrize("created", [None, "", "not a time"])
def test_a_status_without_a_readable_time_is_stale(monkeypatch, capsys, tmp_path, created):
    api = _annotated()
    (asset,) = [
        a for a in api._releases[0]["assets"] if a["name"] == "n1-status-cudabundle-win.json"
    ]
    asset["created_at"] = created
    code, out = _statuses(monkeypatch, capsys, api, tmp_path)
    assert code == 1 and "n1-status-cudabundle-win.json" in out


def test_the_promotion_refuses_when_a_release_run_is_gone(monkeypatch, capsys, tmp_path):
    api = _annotated(ended={"release-cuda.yml": None})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path)
    assert code == 1 and "release-cuda.yml" in out


@pytest.mark.parametrize("absent", N1_LEGS)
def test_the_promotion_refuses_a_missing_status_of_either_stage(
    monkeypatch, capsys, tmp_path, absent
):
    legs = [leg for leg in N1_LEGS if leg != absent]
    code, out = _statuses(monkeypatch, capsys, _annotated(legs=legs), tmp_path)
    assert code == 1 and f"n1-status-{absent}.json" in out


def test_the_promotion_refuses_a_missing_block(monkeypatch, capsys, tmp_path):
    code, out = _statuses(monkeypatch, capsys, _annotated(blocks=("n1", "e2e-mac")), tmp_path)
    assert code == 1 and "block" in out and "cudabundle" in out


def test_the_promotion_refuses_without_one_release_of_the_tag(monkeypatch, capsys, tmp_path):
    code, out = _statuses(monkeypatch, capsys, FakeDraftApi([]), tmp_path)
    assert code == 1 and "0 releases" in out

    class Down(FakeDraftApi):
        def releases(self):
            raise rq.release_api.ApiError("connection reset", infra=True)

    code, out = _statuses(monkeypatch, capsys, Down([]), tmp_path)
    assert code == 1 and "connection reset" in out


def test_the_promotion_refuses_when_a_status_cannot_be_downloaded(monkeypatch, capsys, tmp_path):
    class Cut(FakeDraftApi):
        def download_asset(self, asset_id, dest):
            raise rq.release_api.ApiError("connection reset", infra=True)

    api = _annotated()
    api.__class__ = Cut
    code, out = _statuses(monkeypatch, capsys, api, tmp_path)
    assert code == 1 and "connection reset" in out


# -- what each leg's status says --


@pytest.mark.parametrize("leg", N1_LEGS)
def test_a_red_leg_of_either_stage_refuses(monkeypatch, capsys, tmp_path, leg):
    red = _said(leg, "GATE_RED", reasons=["an armed gate did not pass"])
    code, out = _statuses(monkeypatch, capsys, _annotated(said={leg: red}), tmp_path)
    assert code == 1
    assert leg in out and "GATE_RED" in out and "an armed gate did not pass" in out


@pytest.mark.parametrize(
    "content, why",
    [
        (b"{not json", "unreadable"),
        ({"schema": 2, "leg": "ubuntu-cpu", "status": "PASS"}, "not a status"),
        ({**_said("windows-cpu")}, "the status of leg windows-cpu"),
    ],
)
def test_a_status_read_as_gate_red_refuses(monkeypatch, capsys, tmp_path, content, why):
    # Read through read_status: an unreadable status, or another leg's, is GATE_RED.
    code, out = _statuses(monkeypatch, capsys, _annotated(said={"ubuntu-cpu": content}), tmp_path)
    assert code == 1 and why in out and "ubuntu-cpu" in out


def test_a_restricted_pass_is_never_a_pass(monkeypatch, capsys, tmp_path):
    # PASS_RESTRICTED: a status over part of the leg's matrix (a local run).
    restricted = _said(
        "macos-mlx", "PASS_RESTRICTED", matrix={"pairs": [["m", "default"]], "restricted": True}
    )
    code, out = _statuses(monkeypatch, capsys, _annotated(said={"macos-mlx": restricted}), tmp_path)
    assert code == 1 and "PASS_RESTRICTED" in out and "macos-mlx" in out
    # A status that says PASS over a restricted matrix is no pass either.
    lying = _said("macos-mlx", matrix={"pairs": [], "restricted": True})
    code, out = _statuses(monkeypatch, capsys, _annotated(said={"macos-mlx": lying}), tmp_path)
    assert code == 1 and "restricted" in out


INFRA_STATUS = _said(
    "windows-cpu", "INFRA", infra=[{"stage": "provision", "detail": "the hub did not answer"}]
)


def test_an_infra_leg_refuses_without_its_waiver(monkeypatch, capsys, tmp_path):
    api = _annotated(said={"windows-cpu": INFRA_STATUS})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path)
    assert code == 1 and "windows-cpu" in out and "waive_infra" in out


@pytest.mark.parametrize("ref", ["#123", "https://github.com/o/r/issues/123"])
def test_an_infra_leg_passes_with_a_waiver_naming_it_and_an_issue(
    monkeypatch, capsys, tmp_path, ref
):
    api = _annotated(said={"windows-cpu": INFRA_STATUS})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_infra=f"windows-cpu={ref}")
    assert code == 0, out
    assert "windows-cpu" in out and ref in out


@pytest.mark.parametrize(
    "waiver, why",
    [
        ("windows-cpu", "windows-cpu"),  # no issue
        ("windows-cpu=", "windows-cpu"),
        ("windows-cpu=123", "123"),  # not an issue reference
        ("windows-cpu=#0", "#0"),
        ("windows-cpu=https://github.com/other/repo/issues/123", "other/repo"),
        ("windows-cpu=https://github.com/o/r/pull/123", "pull/123"),
        ("windows-cpu=#1;windows-cpu=#2", "twice"),
        ("windows=#123", "windows"),  # no such leg
    ],
)
def test_an_infra_waiver_is_parsed_strictly(monkeypatch, capsys, tmp_path, waiver, why):
    api = _annotated(said={"windows-cpu": INFRA_STATUS})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_infra=waiver)
    assert code == 1, out
    assert "waive_infra" in out and why in out


def test_an_infra_waiver_on_a_red_leg_is_refused(monkeypatch, capsys, tmp_path):
    red = _said("windows-cpu", "GATE_RED", reasons=["an armed gate did not pass"])
    api = _annotated(said={"windows-cpu": red})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_infra="windows-cpu=#123")
    assert code == 1
    assert "waive_infra" in out and "GATE_RED" in out and "windows-cpu" in out


def test_an_infra_waiver_on_a_missing_status_is_refused(monkeypatch, capsys, tmp_path):
    # A missing status is GATE_RED (read_status), never excused as INFRA.
    legs = [leg for leg in N1_LEGS if leg != "windows-cpu"]
    api = _annotated(legs=legs)
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_infra="windows-cpu=#123")
    assert code == 1 and "waive_infra" in out and "GATE_RED" in out


def test_an_infra_waiver_that_matches_nothing_is_refused(monkeypatch, capsys, tmp_path):
    # Every leg passed: a waiver left over from an earlier attempt never passes silently.
    code, out = _statuses(
        monkeypatch, capsys, _annotated(), tmp_path, waive_infra="cudabundle-linux=#9"
    )
    assert code == 1 and "cudabundle-linux" in out and "matches nothing" in out


def test_one_waiver_per_infra_leg(monkeypatch, capsys, tmp_path):
    other = {**INFRA_STATUS, "leg": "cudabundle-win"}
    api = _annotated(said={"windows-cpu": INFRA_STATUS, "cudabundle-win": other})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_infra="windows-cpu=#1")
    assert code == 1 and "cudabundle-win" in out
    waiver = "windows-cpu=#1; cudabundle-win=https://github.com/o/r/issues/2"
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_infra=waiver)
    assert code == 0, out


# -- an upstream drift (D1b) --


def test_a_drift_refuses_without_its_waiver(monkeypatch, capsys, tmp_path):
    api = _annotated(said={"ubuntu-cpu": _drifted("ubuntu-cpu")})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path)
    assert code == 1 and "gemma3-1b" in out and "waive_drift" in out


def test_a_drift_passes_with_a_waiver_naming_its_model_and_a_reason(monkeypatch, capsys, tmp_path):
    # The drifted model was kept out: its matrix pairs and its armed gates did
    # not run. The waiver covers them, and them alone.
    drifted = _drifted("ubuntu-cpu", armed_model="gemma3-1b")
    assert drifted["status"] == "GATE_RED" and drifted["gates_red"]
    api = _annotated(said={"ubuntu-cpu": drifted})
    waiver = "gemma3-1b=the 1.5.1 tag refreshes the pin"
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_drift=waiver)
    assert code == 0, out
    assert "gemma3-1b" in out and "the 1.5.1 tag refreshes the pin" in out


def test_a_drift_waiver_covers_the_model_on_every_leg_it_drifted(monkeypatch, capsys, tmp_path):
    said = {leg: _drifted(leg) for leg in ("ubuntu-cpu", "windows-cpu", "cudabundle-linux")}
    code, out = _statuses(
        monkeypatch, capsys, _annotated(said=said), tmp_path, waive_drift="gemma3-1b=refresh"
    )
    assert code == 0, out


def test_a_drift_waiver_leaves_any_other_red_red(monkeypatch, capsys, tmp_path):
    defect = {"stage": "provision", "kind": "app_download_failed", "detail": "a 500"}
    said = {"ubuntu-cpu": _drifted("ubuntu-cpu", defects=[defect])}
    code, out = _statuses(
        monkeypatch, capsys, _annotated(said=said), tmp_path, waive_drift="gemma3-1b=refresh"
    )
    assert code == 1 and "app_download_failed" in out
    # An armed gate of another model that did not run is not the drift's.
    said = {"ubuntu-cpu": _drifted("ubuntu-cpu", armed_model="qwen3-1.7b")}
    code, out = _statuses(
        monkeypatch, capsys, _annotated(said=said), tmp_path, waive_drift="gemma3-1b=refresh"
    )
    assert code == 1 and "qwen3-1.7b" in out


def test_a_drift_waiver_on_an_infra_leg_still_needs_the_infra_waiver(monkeypatch, capsys, tmp_path):
    cause = {"stage": "provision", "model": "qwen3-1.7b", "detail": "the hub did not answer"}
    said = {"ubuntu-cpu": _drifted("ubuntu-cpu", infra=[cause])}
    api = _annotated(said=said)
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_drift="gemma3-1b=refresh")
    assert code == 1 and "waive_infra" in out
    code, out = _statuses(
        monkeypatch,
        capsys,
        api,
        tmp_path,
        waive_drift="gemma3-1b=refresh",
        waive_infra="ubuntu-cpu=#5",
    )
    assert code == 0, out


def test_a_drift_waiver_never_covers_a_red_it_cascaded_to_another_model(
    monkeypatch, capsys, tmp_path
):
    # A scenario of another model that needed the drifted one measures
    # nothing, with no infra mark: an armed gate of that model is red, and
    # the waiver, which names the drifted model alone, leaves it red.
    drifted = _drifted("ubuntu-cpu", armed_model="qwen3-0.6b", verdict="not_measured")
    assert any(g["model"] == "qwen3-0.6b" for g in drifted["gates_red"])
    api = _annotated(said={"ubuntu-cpu": drifted})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_drift="gemma3-1b=refresh")
    assert code == 1 and "qwen3-0.6b" in out and "GATE_RED" in out


@pytest.mark.parametrize(
    "waiver, why",
    [
        ("gemma3-1b", "gemma3-1b"),  # no reason
        ("gemma3-1b=  ", "gemma3-1b"),
        ("gemma3-1b=a; gemma3-1b=b", "twice"),
        ("gemma-3=refresh", "gemma-3"),  # no such model in the matrix
    ],
)
def test_a_drift_waiver_is_parsed_strictly(monkeypatch, capsys, tmp_path, waiver, why):
    api = _annotated(said={"ubuntu-cpu": _drifted("ubuntu-cpu")})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_drift=waiver)
    assert code == 1 and "waive_drift" in out and why in out


def test_a_drift_waiver_that_matches_nothing_is_refused(monkeypatch, capsys, tmp_path):
    api = _annotated(said={"ubuntu-cpu": _drifted("ubuntu-cpu")})
    waiver = "gemma3-1b=refresh; qwen3-1.7b=refresh"
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_drift=waiver)
    assert code == 1 and "qwen3-1.7b" in out and "matches nothing" in out


# -- the macOS end-to-end job --


@pytest.mark.parametrize("absent", ["status", "binding", "block"])
def test_the_e2e_mac_status_is_required_when_the_tags_suite_runs_on_macos(
    monkeypatch, capsys, tmp_path, absent
):
    present = tuple(part for part in ("status", "binding", "block") if part != absent)
    code, out = _statuses(monkeypatch, capsys, _annotated(e2e=present), tmp_path)
    assert code == 1 and "e2e-mac" in out and "::error" in out


def test_the_e2e_mac_status_must_pass(monkeypatch, capsys, tmp_path):
    red = _said("e2e-mac", "GATE_RED", reasons=["group chat: 2 tests failed"])
    code, out = _statuses(monkeypatch, capsys, _annotated(e2e_said=red), tmp_path)
    assert code == 1 and "group chat: 2 tests failed" in out


def test_the_e2e_mac_status_is_bound_to_the_commit_the_tag_names_now(monkeypatch, capsys, tmp_path):
    api = _annotated(binding={"commit": "b" * 40})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path)
    assert code == 1 and "e2e-mac" in out and "bbbbbbbbbbbb" in out
    for other in ({"tag": "v1.4.9"}, {"leg": "n1"}, {"schema": 2}):
        code, out = _statuses(monkeypatch, capsys, _annotated(binding=other), tmp_path)
        assert code == 1 and "e2e-mac-binding.json" in out, other


def test_the_e2e_mac_status_is_newer_than_the_release_run(monkeypatch, capsys, tmp_path):
    # A Release re-run starts a new Release quality run, which runs the job again.
    code, out = _statuses(monkeypatch, capsys, _annotated(e2e_at=BUILT), tmp_path)
    assert code == 1 and "e2e-mac-status.json" in out and "older than" in out


def test_the_e2e_mac_requirement_is_read_from_the_tags_tree(monkeypatch, capsys, tmp_path):
    # A tag whose suite does not run on macOS needs no status, whatever the
    # draft holds; the decision is never taken from the draft.
    api = _annotated(e2e=())
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, manifest=NOT_ON_MACOS)
    assert code == 0, out
    assert "e2e-mac" in out
    # A manifest that cannot be read is a defect of the tag.
    code, out = _statuses(monkeypatch, capsys, _annotated(), tmp_path, manifest="{broken")
    assert code == 1 and "groups.json" in out


OLD_TAG = "v1.4.9"


def test_a_tag_before_1_5_0_may_lack_the_files_of_its_tree(monkeypatch, capsys, tmp_path):
    # 1.5.0 brought frontend/e2e/groups.json's platforms and coverage.json: an
    # older tag without them runs no macOS suite and declares no capability.
    api = _annotated(e2e=(), tag=OLD_TAG)
    code, out = _statuses(
        monkeypatch, capsys, api, tmp_path, manifest=None, coverage=None, tag=OLD_TAG
    )
    assert code == 0, out


@pytest.mark.parametrize("absent", ["manifest", "coverage"])
@pytest.mark.parametrize("tag", [TAG, "v1.5.0-rc.1", "v1.6.0", "v2.0.0"])
def test_a_tag_from_1_5_0_on_refuses_without_the_files_of_its_tree(
    monkeypatch, capsys, tmp_path, absent, tag
):
    api = _annotated(tag=tag)
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, tag=tag, **{absent: None})
    name = "frontend/e2e/groups.json" if absent == "manifest" else "coverage.json"
    assert code == 1 and name in out and "1.5.0" in out


def test_a_file_present_in_an_older_tags_tree_is_read(monkeypatch, capsys, tmp_path):
    # The throwaway tag v1.4.99-rehearsal.1 holds both files: its suite runs
    # on macOS, so the e2e-mac status is required, though its version is older.
    tag = "v1.4.99-rehearsal.1"
    code, out = _statuses(monkeypatch, capsys, _annotated(e2e=(), tag=tag), tmp_path, tag=tag)
    assert code == 1 and "e2e-mac-status.json" in out
    code, out = _statuses(monkeypatch, capsys, _annotated(tag=tag), tmp_path, tag=tag)
    assert code == 0, out


def test_an_infra_waiver_for_the_e2e_mac_job(monkeypatch, capsys, tmp_path):
    # The job writes PASS or GATE_RED: a waiver on its red is refused, and one
    # on a tag whose suite does not run on macOS matches nothing.
    red = _said("e2e-mac", "GATE_RED", reasons=["the suite ended before it wrote its result"])
    api = _annotated(e2e_said=red)
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_infra="e2e-mac=#7")
    assert code == 1 and "waive_infra" in out and "GATE_RED" in out
    api = _annotated(e2e=())
    code, out = _statuses(
        monkeypatch, capsys, api, tmp_path, manifest=NOT_ON_MACOS, waive_infra="e2e-mac=#7"
    )
    assert code == 1 and "matches nothing" in out


# -- the capabilities the release declares --


def test_a_planned_capability_of_the_release_refuses(monkeypatch, capsys, tmp_path):
    coverage = {
        "capabilities": {**COVERAGE["capabilities"], "image_memory": _capability("planned")}
    }
    code, out = _statuses(monkeypatch, capsys, _annotated(), tmp_path, coverage=coverage)
    assert code == 1 and "image_memory" in out and "planned" in out
    code, out = _statuses(
        monkeypatch,
        capsys,
        _annotated(),
        tmp_path,
        coverage=coverage,
        waive_capability="image_memory=moved to 1.6.0, its scenarios are not ready",
    )
    assert code == 0, out
    assert "image_memory" in out and "moved to 1.6.0" in out


def test_only_the_capabilities_of_the_tags_release_are_required(monkeypatch, capsys, tmp_path):
    later = {"capabilities": {**COVERAGE["capabilities"], "mcp": _capability("planned", "1.6.0")}}
    code, out = _statuses(monkeypatch, capsys, _annotated(), tmp_path, coverage=later)
    assert code == 0, out
    # A pre-release tag cuts the release of its core version.
    planned = {"capabilities": {"mcp": _capability("planned", "1.5.0")}}
    code, out = _statuses(
        monkeypatch, capsys, _annotated(), tmp_path, coverage=planned, tag="v1.5.0-rc.1"
    )
    assert code == 1 and "mcp" in out


@pytest.mark.parametrize(
    "waiver, why",
    [
        ("image_memory", "image_memory"),  # no reason
        ("no_such_capability=reason", "no_such_capability"),
        ("edit_message=reason", "matches nothing"),  # active already
        ("older_one=reason", "matches nothing"),  # another release's
    ],
)
def test_a_capability_waiver_is_parsed_strictly(monkeypatch, capsys, tmp_path, waiver, why):
    code, out = _statuses(monkeypatch, capsys, _annotated(), tmp_path, waive_capability=waiver)
    assert code == 1 and "waive_capability" in out and why in out


def test_an_unreadable_coverage_refuses(monkeypatch, capsys, tmp_path):
    code, out = _statuses(monkeypatch, capsys, _annotated(), tmp_path, coverage="{broken")
    assert code == 1 and "coverage.json" in out


def test_every_refusal_is_reported_at_once(monkeypatch, capsys, tmp_path):
    # A dry run shows the whole verdict: one problem never hides the next.
    red = _said("ubuntu-cpu", "GATE_RED", reasons=["red one"])
    coverage = {"capabilities": {"mcp": _capability("planned")}}
    api = _annotated(said={"ubuntu-cpu": red}, e2e=("status", "binding"))
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, coverage=coverage)
    assert code == 1
    for what in ("red one", "e2e-mac", "mcp"):
        assert what in out


def test_an_unreadable_release_run_time_is_a_named_refusal(monkeypatch, capsys, tmp_path):
    # The release.yml run dates the n1 statuses and the e2e-mac one alike.
    api = _annotated(ended={"release.yml": "not a time"})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path)
    assert code == 1 and "no release.yml run" in out


def test_status_content_never_writes_a_workflow_command(monkeypatch, capsys, tmp_path):
    # A reason is the status's own text: printed in an ::error line, its line
    # breaks and percent signs are escaped, so it cannot start a command.
    reason = "red\n::stop-commands::x\r100%"
    red = _said("ubuntu-cpu", "GATE_RED", reasons=[reason])
    infra = _said("windows-cpu", "INFRA", infra=[{"stage": "s", "detail": "hub\n::warning::y"}])
    api = _annotated(said={"ubuntu-cpu": red, "windows-cpu": infra})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_infra="windows-cpu=#3")
    assert code == 1
    assert "red%0A::stop-commands::x%0D100%25" in out
    for line in out.splitlines():
        assert not line.startswith("::stop-commands") and not line.startswith("::warning"), line


def test_the_matrix_is_read_only_for_a_drift_waiver(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(rq, "MODELS_FILE", tmp_path / "absent-models.json")
    code, out = _statuses(monkeypatch, capsys, _annotated(), tmp_path)
    assert code == 0, out
    api = _annotated(said={"ubuntu-cpu": _drifted("ubuntu-cpu")})
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_drift="gemma3-1b=refresh")
    assert code == 1 and "absent-models.json" in out


@pytest.mark.parametrize(
    "value, fields",
    [
        ("PASS", {"reasons": ["a red reason"]}),
        ("PASS", {"gates_red": [{"model": "m", "scenario": "s", "step": "0", "check": "R2"}]}),
        ("PASS", {"infra": [{"stage": "provision", "detail": "the hub"}]}),
        ("INFRA", {"reasons": ["a red reason"], "infra": [{"stage": "s", "detail": "d"}]}),
        (
            "INFRA",
            {
                "gates_red": [{"model": "m", "scenario": "s", "step": "0", "check": "R2"}],
                "infra": [{"stage": "s", "detail": "d"}],
            },
        ),
        ("INFRA", {"infra": []}),
    ],
)
def test_a_status_that_contradicts_itself_is_gate_red(monkeypatch, capsys, tmp_path, value, fields):
    # status.py writes PASS with nothing red nor infra, and INFRA with infra
    # causes and nothing red (n1_leg.py's INFRA likewise): anything else is red.
    odd = _said("windows-cpu", value, **fields)
    api = _annotated(said={"windows-cpu": odd})
    waiver = "windows-cpu=#3" if value == "INFRA" else ""
    code, out = _statuses(monkeypatch, capsys, api, tmp_path, waive_infra=waiver)
    assert code == 1 and "windows-cpu" in out and "GATE_RED" in out


def test_a_newline_does_not_separate_waivers(monkeypatch, capsys, tmp_path):
    other = {**INFRA_STATUS, "leg": "cudabundle-win"}
    api = _annotated(said={"windows-cpu": INFRA_STATUS, "cudabundle-win": other})
    code, out = _statuses(
        monkeypatch, capsys, api, tmp_path, waive_infra="windows-cpu=#1\ncudabundle-win=#2"
    )
    assert code == 1 and "waive_infra" in out


@pytest.mark.parametrize("refused", [False, True])
def test_the_verdict_goes_to_the_job_summary(monkeypatch, capsys, tmp_path, refused):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    said = {"ubuntu-cpu": _said("ubuntu-cpu", "GATE_RED", reasons=["x"])} if refused else None
    code, _ = _statuses(monkeypatch, capsys, _annotated(said=said), tmp_path)
    assert code == int(refused)
    text = summary.read_text(encoding="utf-8")
    assert ("refuses the promotion" if refused else "lets the release go") in text


# -- the promotion workflow --


def test_the_promotion_takes_its_waivers_and_dry_run_as_inputs():
    data, on = _workflow("release-promote.yml")
    inputs = on["workflow_dispatch"]["inputs"]
    assert inputs["dry_run"]["type"] == "boolean" and inputs["dry_run"]["default"] is False
    for name in ("waive_infra", "waive_drift", "waive_capability"):
        assert inputs[name]["type"] == "string" and inputs[name]["required"] is False
        assert inputs[name].get("default", "") == ""
    promote = data["jobs"]["promote"]
    check = _step(promote, "Check the builds and the stages, right before publishing")
    # Inputs reach the shell through env, never interpolated into the script.
    assert "${{" not in check["run"]
    env = {**promote.get("env", {}), **check.get("env", {})}
    for name in ("waive_infra", "waive_drift", "waive_capability", "dry_run"):
        assert env[name.upper()] == f"${{{{ inputs.{name} }}}}", name
    for name in ("WAIVE_INFRA", "WAIVE_DRIFT", "WAIVE_CAPABILITY"):
        flag = f"--{name.lower().replace('_', '-')}"
        assert f'{flag} "${name}"' in check["run"], name
    # The tag's commit and the two files of its tree the check reads, read in
    # the same step, right before publishing.
    run = check["run"]
    assert 'git fetch --no-tags --depth 1 origin "refs/tags/$TAG"' in run
    for path in ("frontend/e2e/groups.json", "backend/tests/quality/coverage.json"):
        assert path in run
    for flag in ('--commit "$commit"', "--manifest", "--coverage"):
        assert flag in run


def test_a_dry_run_runs_every_check_and_publishes_nothing():
    data, _ = _workflow("release-promote.yml")
    promote = data["jobs"]["promote"]
    # The busy check of the first job does not keep a dry run from the others.
    assert "inputs.dry_run" in promote["if"] and "needs.quality-stages.result" in promote["if"]
    publish = _step(promote, "Promote — un-draft the release")
    assert publish["if"] == "${{ !inputs.dry_run }}"
    check = _step(promote, "Check the builds and the stages, right before publishing")
    assert "DRY_RUN" in check["run"]
    # The only step that writes is the publication.
    writes = [s.get("name") for s in promote["steps"] if "gh release" in str(s.get("run", ""))]
    assert writes == ["Promote — un-draft the release"]


CHECK_STEP = "Check the builds and the stages, right before publishing"
PUBLISH_STEP = "Promote — un-draft the release"
GUARD_STEP = "Refuse a dispatch from another ref than main"


def _tools(tmp_path, scripts):
    """Stand-ins on PATH: {name: shell body}."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, body in scripts.items():
        tool = bin_dir / name
        tool.write_text("#!/bin/sh\n" + body)
        tool.chmod(0o755)
    return bin_dir


def _bash_step(tmp_path, step, bin_dir, **env):
    full = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "TAG": TAG,
        "GITHUB_REPOSITORY": "o/r",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        **env,
    }
    return subprocess.run(["bash", "-c", step["run"]], env=full, capture_output=True, text=True)


def _run_check(tmp_path, dry_run="false", refuse=(), tree=None, listing_fails=False):
    """The check step under bash: git serves `tree` ({path: (kind, content)})
    for the tag's commit, python3 logs each check and the files it is given,
    and refuses the checks named in `refuse`."""
    data, _ = _workflow("release-promote.yml")
    check = _step(data["jobs"]["promote"], CHECK_STEP)
    store = tmp_path / "tree"
    store.mkdir()
    for path, (kind, content) in (tree or {}).items():
        key = path.replace("/", "_")
        (store / f"{key}.entry").write_text(f"100644 {kind} {'f' * 40}\t{path}\n")
        if content is not None:
            (store / f"{key}.content").write_text(content)
    log = tmp_path / "log"
    git = f"""case "$1" in
  fetch) exit 0 ;;
  rev-parse) echo {COMMIT} ;;
  ls-tree) [ "$2" = {COMMIT} ] && [ -z "{"x" if listing_fails else ""}" ] || exit 2
    f="{store}/$(printf '%s' "$4" | tr / _).entry"; [ -f "$f" ] && cat "$f"; exit 0 ;;
  show) path="${{2#{COMMIT}:}}"; cat "{store}/$(printf '%s' "$path" | tr / _).content" ;;
  *) exit 2 ;;
esac
"""
    python = f"""cmd="$2"
echo "$cmd" >> "{log}"
if [ "$cmd" = statuses ]; then
  while [ $# -gt 0 ]; do
    case "$1" in --manifest|--coverage|--commit)
      if [ "$1" = --commit ]; then echo "$1 $2" >> "{log}";
      elif [ -f "$2" ]; then echo "$1 $(cat "$2")" >> "{log}"; else echo "$1 absent" >> "{log}"; fi ;;
    esac
    shift
  done
fi
case " {' '.join(refuse)} " in *" $cmd "*) exit 1 ;; esac
exit 0
"""
    bin_dir = _tools(tmp_path, {"git": git, "python3": python})
    done = _bash_step(
        tmp_path,
        check,
        bin_dir,
        DRY_RUN=dry_run,
        WAIVE_INFRA="",
        WAIVE_DRIFT="",
        WAIVE_CAPABILITY="",
    )
    lines = log.read_text().splitlines() if log.exists() else []
    return done, lines


@needs_bash
def test_the_check_step_runs_every_check_in_a_dry_run(tmp_path):
    done, lines = _run_check(tmp_path, dry_run="true", refuse=("builds",))
    assert done.returncode == 1, done.stdout + done.stderr
    assert [line for line in lines if not line.startswith("--")] == ["builds", "statuses", "busy"]
    assert "would refuse" in (tmp_path / "summary").read_text()


@needs_bash
@pytest.mark.parametrize("refused", ["builds", "statuses", "busy"])
def test_a_real_run_stops_at_the_first_refusal(tmp_path, refused):
    done, lines = _run_check(tmp_path, refuse=(refused,))
    assert done.returncode == 1, done.stdout + done.stderr
    ran = [line for line in lines if not line.startswith("--")]
    assert (
        ran == ["builds", "statuses", "busy"][: ["builds", "statuses", "busy"].index(refused) + 1]
    )


@needs_bash
def test_a_real_run_that_passes_hands_the_checked_commit_to_the_publication(tmp_path):
    done, lines = _run_check(tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"--commit {COMMIT}" in lines
    assert f"commit={COMMIT}" in (tmp_path / "output").read_text().splitlines()


@needs_bash
def test_the_check_step_reads_the_files_of_the_tags_tree(tmp_path):
    tree = {
        "frontend/e2e/groups.json": ("blob", '{"platforms": ["macOS"]}'),
    }
    done, lines = _run_check(tmp_path, tree=tree)
    assert done.returncode == 0, done.stdout + done.stderr
    # The blob is served to statuses; the file the tree lacks stays absent.
    assert '--manifest {"platforms": ["macOS"]}' in lines
    assert "--coverage absent" in lines


@needs_bash
@pytest.mark.parametrize("kind", ["tree", "commit"])
@pytest.mark.parametrize("dry_run", ["true", "false"])
def test_a_tree_or_a_gitlink_in_place_of_a_file_refuses(tmp_path, kind, dry_run):
    tree = {"backend/tests/quality/coverage.json": (kind, None)}
    done, lines = _run_check(tmp_path, dry_run=dry_run, tree=tree)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "::error title=Promotion::backend/tests/quality/coverage.json" in done.stdout
    assert kind in done.stdout
    if dry_run == "true":
        assert "would refuse" in (tmp_path / "summary").read_text()
    else:
        assert lines == []  # refused before any check ran


@needs_bash
def test_a_tree_that_cannot_be_listed_refuses(tmp_path):
    # Never read as a file the tree lacks.
    done, lines = _run_check(tmp_path, listing_fails=True)
    assert done.returncode == 1 and lines == []
    assert "cannot be listed" in done.stdout


def _run_publish(tmp_path, remote, checked=COMMIT):
    data, _ = _workflow("release-promote.yml")
    publish = _step(data["jobs"]["promote"], PUBLISH_STEP)
    calls = tmp_path / "gh-calls"
    git = f"""[ "$1" = ls-remote ] || exit 2
printf '%s' "{remote}"
"""
    gh = f'echo "$@" >> "{calls}"\n'
    bin_dir = _tools(tmp_path, {"git": git, "gh": gh})
    done = _bash_step(tmp_path, publish, bin_dir, CHECKED_COMMIT=checked)
    return done, calls.read_text() if calls.exists() else ""


@needs_bash
@pytest.mark.parametrize(
    "remote",
    [
        f"{COMMIT}\trefs/tags/{TAG}\n",  # a lightweight tag
        f"{'a' * 40}\trefs/tags/{TAG}\n{COMMIT}\trefs/tags/{TAG}^{{}}\n",  # annotated
    ],
)
def test_the_publication_runs_when_the_tag_still_names_the_checked_commit(tmp_path, remote):
    done, calls = _run_publish(tmp_path, remote)
    assert done.returncode == 0, done.stdout + done.stderr
    assert calls.startswith(f"release edit {TAG}")
    # The publication names the tag: GitHub drops a draft's tag on an edit
    # that does not.
    assert f"--tag {TAG}" in calls and "--draft=false" in calls


@needs_bash
@pytest.mark.parametrize(
    "remote",
    [
        f"{'b' * 40}\trefs/tags/{TAG}\n",  # moved since the checks
        f"{COMMIT}\trefs/tags/{TAG}\n{'b' * 40}\trefs/tags/{TAG}^{{}}\n",  # moved, annotated
        "",  # deleted
    ],
)
def test_the_publication_refuses_a_tag_moved_since_the_checks(tmp_path, remote):
    done, calls = _run_publish(tmp_path, remote)
    assert done.returncode == 1
    assert calls == ""
    assert "::error title=Promotion::" in done.stdout


def test_both_jobs_start_by_refusing_another_ref_than_main():
    data, _ = _workflow("release-promote.yml")
    for name, job in data["jobs"].items():
        first = job["steps"][0]
        assert first["name"] == GUARD_STEP, name
        assert "if" not in first and "continue-on-error" not in first, name
    publish = _step(data["jobs"]["promote"], PUBLISH_STEP)
    assert publish["env"]["CHECKED_COMMIT"] == "${{ steps.check.outputs.commit }}"
    assert _step(data["jobs"]["promote"], CHECK_STEP)["id"] == "check"


@needs_bash
@pytest.mark.parametrize(
    "ref, code",
    [
        ("refs/heads/main", 0),
        ("refs/tags/v1.4.2", 1),
        ("refs/heads/release-old", 1),
        ("refs/heads/main-old", 1),
        ("", 1),
    ],
)
def test_the_ref_guard(tmp_path, ref, code):
    data, _ = _workflow("release-promote.yml")
    for job in data["jobs"].values():
        done = _bash_step(tmp_path, job["steps"][0], tmp_path, GITHUB_REF=ref)
        assert done.returncode == code, done.stdout + done.stderr
        assert ("::error title=Promotion::" in done.stdout) == bool(code)


def test_the_promotion_reads_the_statuses_and_no_quality_report():
    # The promotion's evidence is the statuses on the draft, read by
    # `statuses`: no report is uploaded, judged or required at promotion.
    text = (WORKFLOWS / "release-promote.yml").read_text(encoding="utf-8").lower()
    assert "report" not in text and "judge" not in text
    commands = rq._parser()._subparsers._group_actions[0].choices
    assert set(commands) == {"render", "annotate", "gate", "busy", "builds", "statuses"}


def test_a_malformed_status_field_still_refuses_with_its_reason(monkeypatch, capsys, tmp_path):
    # read_status checks the schema, the status and the leg: the other fields
    # may be anything, and a malformed one is named, never a crash.
    odd = _said("ubuntu-cpu", "GATE_RED", reasons="one reason", alerts={"x": 1}, matrix=[1])
    code, out = _statuses(monkeypatch, capsys, _annotated(said={"ubuntu-cpu": odd}), tmp_path)
    assert code == 1 and "GATE_RED: one reason" in out
