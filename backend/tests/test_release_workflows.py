"""The release's quality stages, their rehearsal, and their tooling.

- ``.github/workflows/release.yml`` calls ``release-quality.yml`` twice, once
  per stage (``n1``: the frozen backend of every OS; ``cudabundle``: the CUDA
  bundles, without a GPU), after the build legs;
- ``release-quality.yml`` fetches the stage's installers from the draft (a
  draft is visible only to a token that may write the contents), calls
  ``quality.yml`` with ``frozen_from`` and ``stage``, then annotates the
  draft: the statuses as release assets and a "Quality" block in the notes,
  on a draft only;
- ``release-quality-rehearsal.yml`` plays the same calls on a published
  release and never writes to it: the statuses stay in the run's artifacts,
  the block goes to the job summary;
- ``scripts/ci/release_api.py`` (the GitHub release API),
  ``scripts/ci/fetch_draft_backend.py`` (an installer fetched, verified and
  unpacked to its frozen backend) and ``scripts/ci/release_quality.py`` (the
  block, the annotation), run here against stand-ins.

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

needs_posix = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="runs stand-in unpackers as shell scripts",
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
    assert {(w, _local_callee(j["uses"])) for w, _, j in calls} >= {
        ("release.yml", "release-quality.yml"),
        ("release-quality.yml", "quality.yml"),
        ("release-quality-rehearsal.yml", "quality.yml"),
    }
    for workflow, job_name, job in calls:
        granted = job.get("permissions")
        assert granted is not None, f"{workflow}: {job_name} grants nothing explicitly"
        for scope, level in _needed(_local_callee(job["uses"])).items():
            assert LEVEL[granted.get(scope, "none")] >= LEVEL[level], (
                f"{workflow}: {job_name} grants {scope}: {granted.get(scope)}, "
                f"its callee needs {level}"
            )


def test_release_runs_both_quality_stages_after_the_build_legs():
    data, _ = _workflow("release.yml")
    stages = {}
    for name, job in data["jobs"].items():
        if job.get("uses") == "./.github/workflows/release-quality.yml":
            stages[job["with"]["stage"]] = (name, job)
    assert set(stages) == {"n1", "cudabundle"}
    for stage, (name, job) in stages.items():
        assert job["needs"] == "build", name
        # A red or missing leg never stops a stage: its status says so.
        assert job["if"] == "${{ !cancelled() }}", name
        assert job["with"]["tag"] == "${{ github.ref_name }}", name
        assert job["permissions"] == {"contents": "write", "actions": "read"}, name
        assert "secrets" not in job, name
        # The promotion counts the build legs by name.
        assert not job.get("name", name).startswith("build"), name


def test_the_stages_never_share_the_called_workflows_concurrency_group():
    # quality.yml groups its runs as quality-<run id>-<stage>; a caller that
    # took the same group would wait on its own callee forever.
    for name in ("release.yml", "release-quality.yml", "release-quality-rehearsal.yml"):
        data, _ = _workflow(name)
        groups = [str((data.get("concurrency") or {}).get("group", ""))]
        groups += [
            str((j.get("concurrency") or {}).get("group", "")) for j in data["jobs"].values()
        ]
        for group in groups:
            assert not group.startswith("quality-"), (name, group)


def test_release_quality_is_called_only_and_validates_its_inputs():
    data, triggers = _workflow("release-quality.yml")
    assert set(triggers) == {"workflow_call"}
    inputs = triggers["workflow_call"]["inputs"]
    assert set(inputs) == {"tag", "stage"}
    for name in ("tag", "stage"):
        assert inputs[name]["type"] == "string" and inputs[name]["required"] is True
    assert data["permissions"] == {}
    check = _step(data["jobs"]["legs"], "Check the inputs")
    assert check["env"] == {"TAG": "${{ inputs.tag }}", "STAGE": "${{ inputs.stage }}"}


def test_only_the_fetch_and_the_annotation_may_write():
    data, _ = _workflow("release-quality.yml")
    writers = {
        name
        for name, job in data["jobs"].items()
        if "write" in (job.get("permissions") or {}).values()
    }
    assert writers == {"fetch-draft", "annotate"}
    assert data["jobs"]["fetch-draft"]["permissions"] == {"contents": "write"}
    assert data["jobs"]["annotate"]["permissions"] == {"contents": "write"}
    call = data["jobs"]["n1"]
    assert call["uses"] == "./.github/workflows/quality.yml"
    assert call["permissions"] == {"contents": "read", "actions": "read"}
    assert call["with"] == {
        "frozen_from": "release:${{ inputs.tag }}",
        "stage": "${{ inputs.stage }}",
    }
    assert call["needs"] == "fetch-draft" and call["if"] == "${{ !cancelled() }}"


def _fetch_run(job):
    (step,) = [s for s in job["steps"] if "fetch_draft_backend.py fetch" in s.get("run", "")]
    return step


def test_the_draft_is_fetched_once_per_leg_and_handed_on_as_an_artifact():
    data, _ = _workflow("release-quality.yml")
    job = data["jobs"]["fetch-draft"]
    assert job["needs"] == "legs"
    assert job["strategy"]["matrix"] == {"include": "${{ fromJSON(needs.legs.outputs.n1_legs) }}"}
    assert job["strategy"]["fail-fast"] is False
    step = _fetch_run(job)
    assert "--source draft" in step["run"]
    assert step["env"]["GH_TOKEN"] == "${{ github.token }}"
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
    # A release run (a tag push) fetches its draft in release-quality.yml.
    assert "github.event_name != 'push'" in published["if"]
    assert "inputs.frozen_from != ''" in published["if"]
    assert published["strategy"] == {
        "fail-fast": False,
        "matrix": {"include": "${{ fromJSON(needs.paths.outputs.n1_legs) }}"},
    }
    names = lambda job: [s.get("name") for s in job["steps"]]  # noqa: E731
    assert names(published) == names(draft)
    assert _fetch_run(published)["run"] == _fetch_run(draft)["run"].replace(
        "--source draft", "--source published"
    )
    assert _fetch_run(published)["env"]["TAG"] != _fetch_run(draft)["env"]["TAG"]
    for a, b in zip(draft["steps"], published["steps"]):
        if a.get("uses", "").startswith("actions/upload-artifact@"):
            assert a == b


def test_the_annotation_reads_every_status_and_writes_on_a_draft_only():
    data, _ = _workflow("release-quality.yml")
    job = data["jobs"]["annotate"]
    assert job["needs"] == ["legs", "n1"]
    assert job["if"] == "${{ !cancelled() }}"
    # The two stages of a release annotate one draft: one at a time, each
    # re-reading the notes before it writes its own block.
    assert job["concurrency"] == {
        "group": "release-quality-annotate-${{ inputs.tag }}",
        "cancel-in-progress": False,
    }
    downloads = [
        s for s in job["steps"] if s.get("uses", "").startswith("actions/download-artifact@")
    ]
    statuses = [s for s in downloads if s["with"].get("pattern") == "n1-status-*"]
    assert statuses and statuses[0]["continue-on-error"] is True  # missing: GATE_RED
    runs = [s.get("run", "") for s in job["steps"]]
    (annotate,) = [r for r in runs if "release_quality.py annotate" in r]
    assert "--stage" in annotate and "--tag" in annotate
    # Every write goes through the script, which checks the draft first.
    for run in runs:
        assert "gh release" not in run and "gh api" not in run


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
    release_call = rq["jobs"]["n1"]
    calls = {
        job["with"]["stage"]: job
        for job in data["jobs"].values()
        if job.get("uses") == "./.github/workflows/quality.yml"
    }
    assert set(calls) == {"n1", "cudabundle"}
    for stage, job in calls.items():
        assert job["permissions"] == release_call["permissions"], stage
        assert job["with"]["frozen_from"] == "release:${{ inputs.tag }}", stage
        assert set(job["with"]) == set(release_call["with"]), stage
        assert "secrets" not in job, stage


def test_the_rehearsal_reports_each_stage_to_its_summary():
    data, _ = _workflow("release-quality-rehearsal.yml")
    job = data["jobs"]["report"]
    assert job["strategy"]["matrix"]["stage"] == ["n1", "cudabundle"]
    assert job["if"] == "${{ !cancelled() }}"
    runs = "\n".join(s.get("run", "") for s in job["steps"])
    assert "release_quality.py render" in runs and "release_quality.py annotate" not in runs
    uploads = [s for s in job["steps"] if s.get("uses", "").startswith("actions/upload-artifact@")]
    assert uploads and uploads[0]["if"] == "always()"


def test_the_rehearsal_skips_the_mac_end_to_end_suite_by_name():
    # No job runs the macOS end-to-end suite at a tag yet; a tag that predates
    # the suite (frontend/e2e) is said to be skipped, never silently passed.
    data, _ = _workflow("release-quality-rehearsal.yml")
    assert not any("e2e" in name for name in data["jobs"])
    step = _step(data["jobs"]["check"], "e2e-mac (macOS end-to-end suite)")
    assert "frontend/e2e" in step["run"]
    assert "skipped" in step["run"] and "GITHUB_STEP_SUMMARY" in step["run"]


@pytest.mark.parametrize(
    "workflow", ["release.yml", "release-quality.yml", "release-quality-rehearsal.yml"]
)
def test_no_schedule_no_pull_request_target_no_inherited_secret(workflow):
    data, triggers = _workflow(workflow)
    assert "schedule" not in triggers and "pull_request_target" not in triggers
    for name, job in data["jobs"].items():
        assert job.get("secrets") != "inherit", name
        if job.get("uses"):
            assert "secrets" not in job, name


@pytest.mark.parametrize("workflow", ["release-quality.yml", "release-quality-rehearsal.yml"])
def test_the_quality_stages_read_no_secret_but_their_own_token(workflow):
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    assert "secrets." not in text and "HF_TOKEN" not in text


@pytest.mark.parametrize("workflow", ["release-quality.yml", "release-quality-rehearsal.yml"])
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


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None, reason="bash")
@pytest.mark.parametrize(
    "workflow, job, step",
    [
        ("release-quality.yml", "legs", "Check the inputs"),
        ("release-quality-rehearsal.yml", "check", "Check the tag"),
    ],
)
def test_the_tag_and_stage_inputs_fail_closed(tmp_path, workflow, job, step):
    ok = {"TAG": "v1.4.2", "STAGE": "n1"}
    assert _input_check(workflow, job, step, tmp_path, **ok).returncode == 0
    assert (
        _input_check(
            workflow, job, step, tmp_path, TAG="v1.4.99-rehearsal.1", STAGE="n1"
        ).returncode
        == 0
    )
    for tag in ("1.4.2", "v1.4", "main", "v1.4.2; rm -rf /", ""):
        assert _input_check(workflow, job, step, tmp_path, TAG=tag, STAGE="n1").returncode != 0, tag
    if workflow == "release-quality.yml":
        for stage in ("cuda", "", "n1 "):
            result = _input_check(workflow, job, step, tmp_path, TAG="v1.4.2", STAGE=stage)
            assert result.returncode != 0, stage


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


def test_two_releases_on_one_tag_is_not_a_choice_the_api_makes():
    def opener(request, timeout=None):
        body = [{"id": 1, "tag_name": "v1.5.0"}, {"id": 2, "tag_name": "v1.5.0"}]
        return _Response(json.dumps(body if request.full_url.endswith("&page=1") else []).encode())

    with pytest.raises(LookupError, match="2 releases"):
        release_api.ReleaseApi("o/r", token=None, opener=opener).find("v1.5.0")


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
    for bad in ("1.4.2", "v1.4", "release:v1.4.2", "v1.4.2/../x"):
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


def _extract(tmp_path, leg, folder, tag="v1.5.0"):
    env_file, out_file = tmp_path / "env", tmp_path / "output"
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


def _status(folder: Path, leg: str, status="PASS", reasons=()):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"n1-status-{leg}.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "leg": leg,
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


def test_a_stage_reads_each_of_its_legs_and_a_missing_one_is_red(tmp_path):
    folder = tmp_path / "statuses"
    _status(folder, "ubuntu-cpu")
    _status(folder, "windows-cpu")
    _status(folder, "cudabundle-win")  # another stage's: not read here
    statuses = rq.stage_statuses("n1", folder)
    assert [leg for leg, _ in statuses] == ["ubuntu-cpu", "windows-cpu", "macos-mlx"]
    assert statuses[2][1]["status"] == "GATE_RED"
    assert "missing" in statuses[2][1]["reasons"][0]
    assert rq.stage_verdict(statuses) == "GATE_RED"
    _status(folder, "macos-mlx")
    assert rq.stage_verdict(rq.stage_statuses("n1", folder)) == "PASS"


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
    block = rq.render(
        "cudabundle",
        rq.stage_statuses("cudabundle", folder),
        tag="v1.5.0",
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
    """Records every call; a release's draft flag can change between reads."""

    def __init__(self, releases, draft_on_reread=None):
        self._releases = releases
        self.draft_on_reread = draft_on_reread
        self.calls = []

    def releases(self):
        self.calls.append(("GET", "releases"))
        return self._releases

    def find(self, tag):
        return release_api.ReleaseApi.pick(self.releases(), tag)

    def release(self, release_id):
        self.calls.append(("GET", f"release {release_id}"))
        (release,) = [r for r in self._releases if r["id"] == release_id]
        if self.draft_on_reread is not None:
            release = {**release, "draft": self.draft_on_reread}
        return release

    def delete_asset(self, asset_id):
        self.calls.append(("DELETE", asset_id))

    def upload_asset(self, release, name, data, content_type):
        self.calls.append(("POST", name, json.loads(data)))

    def update_body(self, release_id, body):
        self.calls.append(("PATCH", release_id, body))


def _writes(api):
    return [c for c in api.calls if c[0] != "GET"]


def _draft(draft=True, body="Notes.", assets=()):
    return {
        "id": 9,
        "tag_name": "v1.5.0",
        "draft": draft,
        "body": body,
        "upload_url": "https://uploads.github.com/repos/o/r/releases/9/assets{?name,label}",
        "assets": [{"id": 300 + i, "name": n} for i, n in enumerate(assets)],
    }


def test_the_annotation_writes_the_statuses_and_the_block_on_a_draft(tmp_path):
    folder = tmp_path / "statuses"
    _status(folder, "cudabundle-win")
    api = FakeReleaseApi([_draft(assets=["n1-status-cudabundle-win.json", "Erudi.exe"])])
    statuses = rq.stage_statuses("cudabundle", folder)
    block = rq.render("cudabundle", statuses, tag="v1.5.0")
    assert rq.annotate(api, "v1.5.0", "cudabundle", statuses, block) == 0
    writes = _writes(api)
    # The stale status is replaced, the other assets untouched.
    assert ("DELETE", 300) in writes and ("DELETE", 301) not in writes
    posted = {c[1]: c[2] for c in writes if c[0] == "POST"}
    assert set(posted) == {"n1-status-cudabundle-win.json", "n1-status-cudabundle-linux.json"}
    # A missing status goes up as the GATE_RED it stands for.
    assert posted["n1-status-cudabundle-linux.json"]["status"] == "GATE_RED"
    (patch,) = [c for c in writes if c[0] == "PATCH"]
    assert patch[2].startswith("Notes.") and rq.MARKERS["cudabundle"][0] in patch[2]
    # The notes are read again right before they are written.
    assert api.calls.index(("GET", "release 9")) < api.calls.index(patch)


def test_a_published_release_is_never_annotated(tmp_path):
    api = FakeReleaseApi([_draft(draft=False)])
    statuses = rq.stage_statuses("n1", tmp_path)
    assert rq.annotate(api, "v1.5.0", "n1", statuses, "block") == 1
    assert _writes(api) == []


def test_a_release_published_meanwhile_keeps_its_notes(tmp_path):
    api = FakeReleaseApi([_draft()], draft_on_reread=False)
    statuses = rq.stage_statuses("n1", tmp_path)
    assert rq.annotate(api, "v1.5.0", "n1", statuses, "block") == 1
    assert not [c for c in _writes(api) if c[0] == "PATCH"]


def test_no_release_or_two_are_never_annotated(tmp_path):
    statuses = rq.stage_statuses("n1", tmp_path)
    for releases in ([], [_draft(), {**_draft(), "id": 10}]):
        api = FakeReleaseApi(releases)
        assert rq.annotate(api, "v1.5.0", "n1", statuses, "block") == 1
        assert _writes(api) == []


def test_render_writes_the_summary_and_the_statuses_never_a_release(tmp_path, monkeypatch):
    folder = tmp_path / "statuses"
    _status(folder, "ubuntu-cpu")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(rq, "_api", lambda repo: pytest.fail("render reached the release API"))
    out = tmp_path / "out"
    code = rq.main(
        ["render", "--stage", "n1", "--statuses", str(folder), "--tag", "v1.4.2", "--out", str(out)]
    )
    assert code == 1  # not every leg is PASS
    assert rq.MARKERS["n1"][0] in summary.read_text(encoding="utf-8")
    written = sorted(p.name for p in out.iterdir())
    assert written == [
        "n1-status-macos-mlx.json",
        "n1-status-ubuntu-cpu.json",
        "n1-status-windows-cpu.json",
    ]
    assert json.loads((out / "n1-status-macos-mlx.json").read_text())["status"] == "GATE_RED"


def test_the_annotate_command_refuses_a_bad_tag_or_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(rq, "_api", lambda repo: pytest.fail("reached the API"))
    base = ["annotate", "--repo", "o/r", "--statuses", str(tmp_path)]
    assert rq.main([*base, "--tag", "v1.5.0", "--stage", "nightly"]) == 2
    assert rq.main([*base, "--tag", "1.5.0", "--stage", "n1"]) == 2
