"""The Actions cache: its keys, the warmer's plan and the purge.

``scripts/ci/actions_cache.py`` is the one place a cache key is named. Every
workflow step that restores or saves a cache takes its key from the ``keys``
command (``test_ci_cache_budget.py`` holds the workflows to it), so the writer
on ``main`` (``cache-warmer.yml``) and every reader name the same entry by
construction. The keys come from git's object ids, never from ``hashFiles``:
a Windows checkout converts line endings, so ``hashFiles`` there differs from
the Linux runner that plans the warming, while a tree or blob id is the same
on every runner.

- ``plan`` lists ``main``'s entries and names the warmer legs that have a key
  missing (an evicted entry is missing too: a miss is warmed, never skipped).
- ``purge`` deletes ``main``'s superseded entries, every entry of a
  merge-queue or tag ref (those runs never write one), every entry of a
  closed or merged pull request (an open one's are left alone) and the keys no
  workflow reads any more.
- The CUDA compile cache (``ccache-cuda-<OS>-<submodule commit>-<hash>``) is
  named here too, so the purge replaces a superseded one, but it is written by
  ``cuda-compile-cache.yml`` alone: the plan never starts a warmer leg for it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.error
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "actions_cache.py"

TREE = "1" * 40
LOCK = "2" * 40
E5_SCRIPT = "3" * 40
E5_PATCH = "4" * 40
LLAMA_COMMIT = "5" * 40
LLAMA_SCRIPT = "6" * 40
CUDA_LINUX_SCRIPT = "7" * 40
CUDA_WIN_SCRIPT = "8" * 40
CCACHE_INSTALLER = "a" * 40


@pytest.fixture(scope="module")
def cache():
    spec = importlib.util.spec_from_file_location("erudi_actions_cache", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fake_git(args):
    answers = {
        ("rev-parse", "HEAD:backend/requirements"): TREE,
        ("rev-parse", "HEAD:frontend/package-lock.json"): LOCK,
        ("rev-parse", "HEAD:scripts/dev/backend/build_e5_gguf.py"): E5_SCRIPT,
        ("rev-parse", "HEAD:scripts/dev/backend/e5-conversion.patch"): E5_PATCH,
        ("rev-parse", "HEAD:scripts/dev/backend/build-llamacpp-cpu-linux.sh"): LLAMA_SCRIPT,
        ("rev-parse", "HEAD:scripts/dev/backend/build-llamacpp-cuda-linux.sh"): CUDA_LINUX_SCRIPT,
        ("rev-parse", "HEAD:scripts/dev/backend/build-llamacpp-cuda-win.ps1"): CUDA_WIN_SCRIPT,
        ("rev-parse", "HEAD:scripts/ci/install_ccache.py"): CCACHE_INSTALLER,
        ("ls-tree", "HEAD", "backend/forks/llama-cpp"): (
            f"160000 commit {LLAMA_COMMIT}\tbackend/forks/llama-cpp"
        ),
    }
    return 0, answers[tuple(args)] + "\n"


class FakeApi:
    """The caches endpoints of the REST API, over a list of entries."""

    def __init__(self, entries, fail_delete=(), gone=(), pulls=None):
        self.entries = [dict(entry) for entry in entries]
        # number -> "open" / "closed" (a merged one is "closed"); a number
        # not listed is open. An exception is raised instead of an answer.
        self.pulls = dict(pulls or {})
        self.fail_delete = set(fail_delete)
        self.gone = set(gone)
        self.calls: list[tuple[str, str]] = []

    def __call__(self, method, url):
        self.calls.append((method, url))
        if method == "DELETE":
            cache_id = int(url.rsplit("/", 1)[1])
            if cache_id in self.fail_delete:
                raise cache_module_error(cache_id)
            if cache_id in self.gone:
                raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
            self.entries = [e for e in self.entries if e["id"] != cache_id]
            return None
        assert method == "GET"
        if "/pulls/" in url:
            answer = self.pulls.get(int(url.rsplit("/", 1)[1]), "open")
            if isinstance(answer, Exception):
                raise answer
            return {"state": answer}
        assert "/actions/caches?" in url
        query = dict(part.split("=", 1) for part in url.split("?", 1)[1].split("&"))
        ref = query.get("ref")
        selected = [e for e in self.entries if ref is None or e["ref"] == ref]
        per_page, page = int(query["per_page"]), int(query["page"])
        chunk = selected[(page - 1) * per_page : page * per_page]
        return {"total_count": len(selected), "actions_caches": chunk}


def cache_module_error(cache_id):
    return RuntimeError(f"HTTP 500 deleting {cache_id}")


def _entry(cache_id, key, ref="refs/heads/main", size=1000):
    return {"id": cache_id, "key": key, "ref": ref, "size_in_bytes": size}


def _current(cache):
    return cache.planned_keys(fake_git)


# ---------------------------------------------------------------------- keys


def test_the_keys_come_from_git_object_ids(cache):
    keys = cache.keys_for("Linux", "X64", fake_git)
    assert keys["pip"] == f"pip-Linux-X64-py3.12-{TREE}"
    assert keys["pip_prefix"] == "pip-Linux-X64-py3.12-"
    assert keys["npm"] == f"npm-Linux-X64-{LOCK}"
    assert keys["npm_prefix"] == "npm-Linux-X64-"
    assert keys["e5_gguf"].startswith("e5-gguf-Linux-")
    assert keys["llama_server"] == f"llama-server-contract-Linux-{LLAMA_COMMIT}-{LLAMA_SCRIPT}"


def test_the_e5_key_moves_with_either_of_its_inputs(cache):
    def moved(path, value):
        def git(args):
            if args == ["rev-parse", f"HEAD:{path}"]:
                return 0, value + "\n"
            return fake_git(args)

        return git

    base = cache.keys_for("Windows", "X64", fake_git)["e5_gguf"]
    for path in ("scripts/dev/backend/build_e5_gguf.py", "scripts/dev/backend/e5-conversion.patch"):
        assert cache.keys_for("Windows", "X64", moved(path, "9" * 40))["e5_gguf"] != base, path


def _moved(path, value):
    def git(args):
        if args == ["rev-parse", f"HEAD:{path}"]:
            return 0, value + "\n"
        return fake_git(args)

    return git


def test_the_cuda_compile_cache_key_names_the_submodule_and_hashes_the_rest(cache):
    for runner_os in ("Linux", "Windows"):
        keys = cache.keys_for(runner_os, "X64", fake_git)
        prefix = f"ccache-cuda-{runner_os}-"
        assert keys["ccache_cuda_prefix"] == prefix
        assert keys["ccache_cuda"].startswith(f"{prefix}{LLAMA_COMMIT}-")
        assert cache.MANAGED.match(keys["ccache_cuda"]), runner_os
    linux = cache.keys_for("Linux", "X64", fake_git)["ccache_cuda"]
    windows = cache.keys_for("Windows", "X64", fake_git)["ccache_cuda"]
    assert linux.split("-")[-1] != windows.split("-")[-1]


def test_the_cuda_compile_cache_key_moves_with_each_of_its_inputs(cache):
    base = {
        os_: cache.keys_for(os_, "X64", fake_git)["ccache_cuda"] for os_ in ("Linux", "Windows")
    }

    def key(runner_os, git):
        return cache.keys_for(runner_os, "X64", git)["ccache_cuda"]

    # The pinned ccache moves both; each OS's build script moves its own key alone.
    installer = _moved("scripts/ci/install_ccache.py", "9" * 40)
    assert key("Linux", installer) != base["Linux"] and key("Windows", installer) != base["Windows"]
    linux_script = _moved("scripts/dev/backend/build-llamacpp-cuda-linux.sh", "9" * 40)
    assert key("Linux", linux_script) != base["Linux"]
    assert key("Windows", linux_script) == base["Windows"]
    win_script = _moved("scripts/dev/backend/build-llamacpp-cuda-win.ps1", "9" * 40)
    assert key("Windows", win_script) != base["Windows"]
    assert key("Linux", win_script) == base["Linux"]

    def bumped(args):
        if args[0] == "ls-tree":
            return 0, f"160000 commit {'b' * 40}\tbackend/forks/llama-cpp\n"
        return fake_git(args)

    assert key("Linux", bumped) == f"ccache-cuda-Linux-{'b' * 40}-" + base["Linux"].split("-")[-1]


def test_the_cuda_compile_cache_key_moves_with_the_toolkit(cache, monkeypatch):
    base = cache.keys_for("Windows", "X64", fake_git)["ccache_cuda"]
    monkeypatch.setattr(cache, "CUDA_TOOLKIT", "12.9.0")
    assert cache.keys_for("Windows", "X64", fake_git)["ccache_cuda"] != base


def test_macos_has_no_cuda_compile_cache(cache):
    keys = cache.keys_for("macOS", "ARM64", fake_git)
    assert "ccache_cuda" not in keys and "ccache_cuda_prefix" not in keys


def test_each_runner_names_its_own_keys(cache):
    linux = cache.keys_for("Linux", "X64", fake_git)
    windows = cache.keys_for("Windows", "X64", fake_git)
    for name in ("pip", "npm", "e5_gguf", "llama_server"):
        assert linux[name] != windows[name], name


def test_a_git_failure_fails_the_keys(cache):
    with pytest.raises(cache.CacheKeyError):
        cache.keys_for("Linux", "X64", lambda args: (128, ""))


def test_the_keys_command_prints_step_outputs(cache, monkeypatch, capsys):
    monkeypatch.setattr(cache, "_git", fake_git)
    assert cache.main(["keys", "--os", "Linux", "--arch", "X64"]) == 0
    lines = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert lines == cache.keys_for("Linux", "X64", fake_git)


def test_a_warmer_leg_fails_when_its_keys_are_not_the_planned_ones(cache, monkeypatch, capsys):
    monkeypatch.setattr(cache, "_git", fake_git)
    planned = _current(cache)
    ok = ["keys", "--os", "Windows", "--arch", "X64", "--planned", json.dumps(planned)]
    assert cache.main(ok) == 0
    capsys.readouterr()
    # A runner whose arch moved would write entries the plan never finds.
    wrong = ["keys", "--os", "Windows", "--arch", "ARM64", "--planned", json.dumps(planned)]
    assert cache.main(wrong) == 1
    # stdout is the step's $GITHUB_OUTPUT: the annotation goes to stderr.
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "::error" in captured.err


def test_a_key_that_cannot_be_named_is_annotated_on_stderr(cache, monkeypatch, capsys):
    monkeypatch.setattr(cache, "_git", lambda args: (128, ""))
    assert cache.main(["keys", "--os", "Linux", "--arch", "X64"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "::error title=Cache keys::" in captured.err


# ---------------------------------------------------------------------- plan


def test_the_targets_are_the_two_warmer_legs(cache):
    # No macOS target: no push to main takes a macOS runner, so no job of
    # main's code writes a macOS entry and its macOS jobs download.
    targets = {(t["runner_os"], t["arch"]): t for t in cache.TARGETS}
    assert set(targets) == {("Linux", "X64"), ("Windows", "X64")}
    assert targets["Linux", "X64"]["caches"] == ["pip", "npm", "e5_gguf", "llama_server"]
    assert targets["Windows", "X64"]["caches"] == ["pip", "npm", "e5_gguf"]


def test_every_target_installs_an_existing_entrypoint_and_lock(cache):
    for target in cache.TARGETS:
        dev = REPO_ROOT / "backend/requirements/entrypoints/dev" / target["reqs"]
        lock = REPO_ROOT / "backend/requirements/lock" / target["lock"]
        assert dev.is_file() and lock.is_file(), target


def test_the_plan_names_the_cuda_compile_keys_and_never_warms_them(cache):
    current = _current(cache)
    for target in ("Linux-X64", "Windows-X64"):
        assert (
            current[target]["ccache_cuda"]
            == cache.keys_for(*target.split("-"), fake_git)["ccache_cuda"]
        )
    # main holds every key but the CUDA compile caches: no warmer leg.
    entries = [
        _entry(i, key)
        for i, key in enumerate(
            key
            for keys in current.values()
            for name, key in keys.items()
            if not name.endswith("_prefix") and name != "ccache_cuda"
        )
    ]
    assert cache.plan_legs(current, entries) == []
    for target in cache.TARGETS:
        assert "ccache_cuda" not in target["caches"], target["os"]


def test_nothing_is_warmed_when_main_holds_every_key(cache):
    current = _current(cache)
    entries = [
        _entry(i, key)
        for i, key in enumerate(
            key
            for keys in current.values()
            for name, key in keys.items()
            if not name.endswith("_prefix")
        )
    ]
    assert cache.plan_legs(current, entries) == []


def test_a_requirement_change_warms_every_leg(cache):
    current = _current(cache)
    entries = []
    for i, (target, keys) in enumerate(current.items()):
        for name, key in keys.items():
            if name.endswith("_prefix"):
                continue
            # main holds the previous requirements on every OS.
            if name == "pip":
                key = key.replace(TREE, "0" * 40)
            entries.append(_entry(len(entries), key))
    legs = cache.plan_legs(current, entries)
    assert [leg["os"] for leg in legs] == ["ubuntu-latest", "windows-latest"]


def test_a_missing_server_warms_linux_alone(cache):
    current = _current(cache)
    entries = []
    for target, keys in current.items():
        for name, key in keys.items():
            if name.endswith("_prefix") or name == "llama_server":
                continue
            entries.append(_entry(len(entries), key))
    (leg,) = cache.plan_legs(current, entries)
    assert leg["os"] == "ubuntu-latest" and leg["llama"] and leg["e5"]


def test_an_evicted_entry_is_warmed(cache):
    current = _current(cache)
    entries = [
        _entry(i, key)
        for i, key in enumerate(
            key
            for target, keys in current.items()
            for name, key in keys.items()
            if not name.endswith("_prefix") and target != "Windows-X64"
        )
    ]
    (leg,) = cache.plan_legs(current, entries)
    assert leg["os"] == "windows-latest" and leg["e5"] and not leg["llama"]


def test_an_entry_on_another_ref_does_not_count(cache):
    current = _current(cache)
    entries = [
        _entry(i, key, ref="refs/pull/7/merge")
        for i, key in enumerate(
            key
            for keys in current.values()
            for name, key in keys.items()
            if not name.endswith("_prefix")
        )
    ]
    assert len(cache.plan_legs(current, entries)) == 2


def test_the_plan_command_reads_mains_entries_and_prints_the_legs(
    cache, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(cache, "_git", fake_git)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    api = FakeApi([])
    monkeypatch.setattr(cache, "_transport", lambda token: api)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    assert cache.main(["plan", "--repo", "erudi-app/erudi"]) == 0
    out = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert json.loads(out["keys"]) == _current(cache)
    assert len(json.loads(out["legs"])) == 2
    (get,) = {url for method, url in api.calls if method == "GET"}
    assert "ref=refs/heads/main" in get
    assert all(method == "GET" for method, _ in api.calls)
    assert "missing" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_the_plan_summary_names_the_cuda_compile_caches_writer(
    cache, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(cache, "_git", fake_git)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(cache, "_transport", lambda token: FakeApi([]))
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    assert cache.main(["plan", "--repo", "erudi-app/erudi"]) == 0
    capsys.readouterr()
    rows = [line for line in summary.read_text(encoding="utf-8").splitlines() if "ccache" in line]
    assert len(rows) == 2
    for row in rows:
        assert "cuda-compile-cache.yml" in row and "warmed" not in row, row


def test_the_plan_fails_when_main_cannot_be_listed(cache, monkeypatch, capsys):
    monkeypatch.setattr(cache, "_git", fake_git)

    def broken(method, url):
        raise RuntimeError("HTTP 502")

    monkeypatch.setattr(cache, "_transport", lambda token: broken)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    assert cache.main(["plan", "--repo", "erudi-app/erudi"]) == 1
    # The plan's stdout ends up in $GITHUB_OUTPUT: its annotation goes to stderr.
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "::error" in captured.err


# --------------------------------------------------------------------- purge


def test_mains_macos_entries_are_leftovers_the_purge_deletes(cache):
    current = _current(cache)
    mac = cache.keys_for("macOS", "ARM64", fake_git)
    entries = [_entry(1, mac["pip"]), _entry(2, mac["npm"])]
    stale = cache.stale_entries(current, entries)
    assert [(entry["id"], reason) for entry, reason in stale] == [
        (1, "no current key of its runner"),
        (2, "no current key of its runner"),
    ]


def test_mains_superseded_entries_are_purged_once_the_current_one_exists(cache):
    current = _current(cache)
    pip = current["Linux-X64"]["pip"]
    old_pip = pip.replace(TREE, "0" * 40)
    stale = cache.stale_entries(current, [_entry(1, pip), _entry(2, old_pip)])
    assert [(entry["id"], reason) for entry, reason in stale] == [(2, "superseded on main")]


def test_a_prefix_entry_stays_while_the_current_one_is_missing(cache):
    # A failed warm keeps the previous entry: readers fall back to it by prefix.
    current = _current(cache)
    old_pip = current["Linux-X64"]["pip"].replace(TREE, "0" * 40)
    old_npm = current["Windows-X64"]["npm"].replace(LOCK, "0" * 40)
    assert cache.stale_entries(current, [_entry(1, old_pip), _entry(2, old_npm)]) == []


def test_a_superseded_cuda_compile_cache_goes_once_its_successor_exists(cache):
    # The release restores it by prefix: the previous one is the fallback
    # until cuda-compile-cache.yml has saved the current one.
    current = _current(cache)
    new = current["Windows-X64"]["ccache_cuda"]
    old = new.replace(LLAMA_COMMIT, "0" * 40)
    assert cache.stale_entries(current, [_entry(1, old)]) == []
    stale = cache.stale_entries(current, [_entry(1, old), _entry(2, new)])
    assert [(entry["id"], reason) for entry, reason in stale] == [(1, "superseded on main")]
    # One OS's successor does not supersede the other's.
    linux_old = current["Linux-X64"]["ccache_cuda"].replace(LLAMA_COMMIT, "0" * 40)
    assert cache.stale_entries(current, [_entry(1, linux_old), _entry(2, new)]) == []


def test_an_exact_key_entry_that_is_not_current_is_purged(cache):
    # Nobody restores e5 or llama-server by prefix: an old one is dead weight.
    current = _current(cache)
    old_llama = current["Linux-X64"]["llama_server"].replace(LLAMA_COMMIT, "0" * 40)
    old_e5 = "e5-gguf-Windows-" + "0" * 64
    stale = cache.stale_entries(current, [_entry(1, old_llama), _entry(2, old_e5)])
    assert [entry["id"] for entry, _ in stale] == [1, 2]


def test_a_managed_family_entry_of_an_unknown_runner_is_purged(cache):
    current = _current(cache)
    stale = cache.stale_entries(current, [_entry(1, "pip-Linux-ARM64-py3.12-" + TREE)])
    assert [entry["id"] for entry, _ in stale] == [1]


def test_queue_and_tag_refs_and_legacy_keys_are_purged(cache):
    current = _current(cache)
    pip = current["Linux-X64"]["pip"]
    entries = [
        _entry(1, pip, ref="refs/heads/gh-readonly-queue/main/pr-12-abc"),
        _entry(2, pip, ref="refs/tags/v1.5.0"),
        _entry(
            3, "setup-python-Linux-x64-24.04-Ubuntu-python-3.12.10-pip-ab", ref="refs/pull/3/merge"
        ),
        _entry(4, "node-cache-Linux-x64-npm-cd"),
        _entry(5, pip),
    ]
    reasons = {entry["id"]: reason for entry, reason in cache.stale_entries(current, entries)}
    assert set(reasons) == {1, 2, 3, 4}
    assert "merge queue" in reasons[1] and "tag" in reasons[2]
    assert "no workflow" in reasons[3] and "no workflow" in reasons[4]


@pytest.mark.parametrize(
    "key",
    [
        # Keys another workflow may write on main one day, sharing a family's
        # first word.
        "pip-Windows-X64-py3.12-cuda-" + "a" * 40,
        "npm-Linux-X64-" + "a" * 39,
        "e5-gguf-Linux-" + "a" * 40,
        "llama-server-contract-Linux-cuda-" + "a" * 40,
        "llama-server-contract-Linux-" + "a" * 40,
        "pip-Linux-X64-py3.12-" + "A" * 40,
        "pip-Linux-X64-py3x12-" + "a" * 40,
        "ccache-cuda-Linux-" + "a" * 40,
        "ccache-cuda-Linux-" + "a" * 40 + "-" + "b" * 63,
        "ccache-cuda-Linux-X64-" + "a" * 40 + "-" + "b" * 64,
        "ccache-Linux-" + "a" * 40 + "-" + "b" * 64,
    ],
)
def test_a_main_key_not_shaped_like_a_managed_one_is_left_alone(cache, key):
    assert cache.stale_entries(_current(cache), [_entry(1, key)]) == []


def test_a_managed_key_may_name_a_sha256_object(cache):
    # A repository in git's sha256 object format: 64-hex ids.
    current = _current(cache)
    key = "npm-Windows-X64-" + "b" * 64
    assert [e["id"] for e, _ in cache.stale_entries(current, [_entry(1, key)])] == []
    llama = "llama-server-contract-Linux-" + "c" * 64 + "-" + "d" * 64
    assert [e["id"] for e, _ in cache.stale_entries(current, [_entry(2, llama)])] == [2]


def test_unknown_keys_and_open_pull_request_entries_are_left_alone(cache):
    # Without the pull request being closed its entries stay; a key this
    # script does not manage is someone else's.
    current = _current(cache)
    entries = [
        _entry(1, current["Linux-X64"]["pip"], ref="refs/pull/5/merge"),
        _entry(2, "cuda-objects-Windows-abc"),
    ]
    assert cache.stale_entries(current, entries) == []


def _purge(cache, monkeypatch, tmp_path, api):
    """Run the purge command over ``api``: its status and its summary."""
    monkeypatch.setattr(cache, "_transport", lambda token: api)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    keys = json.dumps(_current(cache))
    status = cache.main(["purge", "--repo", "erudi-app/erudi", "--keys", keys])
    return status, summary.read_text(encoding="utf-8")


def _pull_lookups(api):
    return [url.rsplit("/repos/", 1)[1] for _, url in api.calls if "/pulls/" in url]


def test_a_closed_pull_requests_entries_are_purged_and_an_open_ones_kept(
    cache, monkeypatch, tmp_path, capsys
):
    current = _current(cache)
    pip = current["Linux-X64"]["pip"]
    api = FakeApi(
        [
            _entry(1, pip, ref="refs/pull/5/merge"),
            _entry(2, "anything-at-all", ref="refs/pull/5/merge"),
            _entry(3, pip, ref="refs/pull/6/merge"),
            _entry(4, pip),
        ],
        pulls={5: "closed", 6: "open"},
    )
    status, summary = _purge(cache, monkeypatch, tmp_path, api)
    assert status == 0
    assert [e["id"] for e in api.entries] == [3, 4]
    # One lookup per pull request, however many entries it has.
    assert sorted(_pull_lookups(api)) == ["erudi-app/erudi/pulls/5", "erudi-app/erudi/pulls/6"]
    assert "pull request closed" in summary
    capsys.readouterr()


@pytest.mark.parametrize(
    "ref",
    [
        "refs/heads/feature",
        "refs/pull/5/head",
        "refs/pull/05/merge",
        "refs/pull/5/merge/x",
        "refs/pull/x/merge",
    ],
)
def test_only_a_pull_requests_merge_ref_is_looked_up(cache, monkeypatch, tmp_path, capsys, ref):
    api = FakeApi([_entry(1, "anything", ref=ref)], pulls={5: "closed"})
    status, _ = _purge(cache, monkeypatch, tmp_path, api)
    assert status == 0
    assert [e["id"] for e in api.entries] == [1]
    assert _pull_lookups(api) == []
    capsys.readouterr()


@pytest.mark.parametrize("state", ["closed", "open"])
def test_a_pull_requests_keys_are_never_printed(cache, monkeypatch, tmp_path, capsys, state):
    # A pull request's own workflow chooses its keys: one must reach neither
    # the log (as a workflow command) nor the summary. A legacy-shaped one is
    # deleted whatever the state.
    hostile = "setup-python-x\n::error::injected | <b>"
    api = FakeApi([_entry(7, hostile, ref="refs/pull/42/merge")], pulls={42: state})
    status, summary = _purge(cache, monkeypatch, tmp_path, api)
    captured = capsys.readouterr()
    assert status == 0 and api.entries == []
    assert "injected" not in captured.out + captured.err + summary
    assert "entry 7" in summary


def test_a_pull_requests_key_is_not_printed_when_its_delete_fails(
    cache, monkeypatch, tmp_path, capsys
):
    api = FakeApi(
        [_entry(7, "x\n::warning::injected", ref="refs/pull/42/merge")],
        pulls={42: "closed"},
        fail_delete={7},
    )
    status, summary = _purge(cache, monkeypatch, tmp_path, api)
    captured = capsys.readouterr()
    assert status == 1
    assert "::error" in captured.out and "entry 7" in captured.out
    assert "injected" not in captured.out + captured.err + summary


def test_a_pull_request_that_cannot_be_read_keeps_its_entries_and_fails(
    cache, monkeypatch, tmp_path, capsys
):
    api = FakeApi(
        [
            _entry(1, "k", ref="refs/pull/8/merge"),
            _entry(2, "k", ref="refs/pull/9/merge"),
            _entry(3, "node-cache-a"),
        ],
        pulls={8: urllib.error.URLError("HTTP 502"), 9: "closed"},
    )
    status, _ = _purge(cache, monkeypatch, tmp_path, api)
    assert status == 1
    # The other deletions still happen.
    assert [e["id"] for e in api.entries] == [1]
    assert "::error" in capsys.readouterr().out


@pytest.mark.parametrize("code", [404, 410])
def test_a_pull_request_that_no_longer_exists_loses_its_entries(
    cache, monkeypatch, tmp_path, capsys, code
):
    # Deleted by GitHub or its support: it cannot run again, and a lookup that
    # fails for good must not fail every purge until the entries are evicted.
    gone = urllib.error.HTTPError("u", code, "Gone", None, None)
    api = FakeApi([_entry(1, "k", ref="refs/pull/8/merge")], pulls={8: gone})
    status, _ = _purge(cache, monkeypatch, tmp_path, api)
    assert status == 0 and api.entries == []
    assert "::error" not in capsys.readouterr().out


def test_a_pull_request_lookup_refused_keeps_its_entries(cache, monkeypatch, tmp_path, capsys):
    refused = urllib.error.HTTPError("u", 403, "Forbidden", None, None)
    api = FakeApi([_entry(1, "k", ref="refs/pull/8/merge")], pulls={8: refused})
    status, _ = _purge(cache, monkeypatch, tmp_path, api)
    assert status == 1 and [e["id"] for e in api.entries] == [1]
    capsys.readouterr()


@pytest.mark.parametrize(
    "ref",
    [
        "refs/heads/gh-readonly-queue/main/pr-12-abc",
        "refs/tags/v1.5.0",
        "refs/heads/some-branch",
    ],
)
def test_only_mains_keys_are_printed(cache, monkeypatch, tmp_path, capsys, ref):
    # A queue or tag run, or a branch, runs code its author chose: its keys
    # are that author's text.
    api = FakeApi(
        [
            _entry(7, "node-cache-x\n::error::injected", ref=ref),
            _entry(8, "node-cache-of-main"),
        ]
    )
    status, summary = _purge(cache, monkeypatch, tmp_path, api)
    captured = capsys.readouterr()
    assert status == 0 and api.entries == []
    assert "injected" not in captured.out + captured.err + summary
    assert "entry 7" in summary and "node-cache-of-main" in summary


def test_the_purge_command_deletes_every_stale_entry_and_reports_them(
    cache, monkeypatch, tmp_path, capsys
):
    current = _current(cache)
    pip = current["Linux-X64"]["pip"]
    entries = [_entry(1, pip)] + [
        _entry(i, f"node-cache-{i}", ref="refs/pull/1/merge") for i in range(10, 260)
    ]
    api = FakeApi(entries)
    monkeypatch.setattr(cache, "_transport", lambda token: api)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    args = ["purge", "--repo", "erudi-app/erudi", "--keys", json.dumps(current)]
    assert cache.main(args) == 0
    # Every page was read before anything was deleted.
    assert [e["id"] for e in api.entries] == [1]
    assert "250" in summary.read_text(encoding="utf-8")
    capsys.readouterr()


def test_a_purge_whose_delete_fails_reports_it_and_fails(cache, monkeypatch, capsys):
    current = _current(cache)
    api = FakeApi([_entry(1, "node-cache-a"), _entry(2, "node-cache-b")], fail_delete={1})
    monkeypatch.setattr(cache, "_transport", lambda token: api)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    args = ["purge", "--repo", "erudi-app/erudi", "--keys", json.dumps(current)]
    assert cache.main(args) == 1
    # The other deletions still happen.
    assert [e["id"] for e in api.entries] == [1]
    assert "::error" in capsys.readouterr().out


def test_an_entry_already_gone_is_neither_a_failure_nor_freed(cache, monkeypatch, tmp_path, capsys):
    current = _current(cache)
    api = FakeApi(
        [_entry(1, "node-cache-a", size=5_000_000), _entry(2, "node-cache-b", size=2_000_000)],
        gone={1},
    )
    monkeypatch.setattr(cache, "_transport", lambda token: api)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    args = ["purge", "--repo", "erudi-app/erudi", "--keys", json.dumps(current)]
    assert cache.main(args) == 0
    text = summary.read_text(encoding="utf-8")
    assert "Deleted 1 cache entries (2.0 MB)" in text and "1 already gone" in text
    capsys.readouterr()


def test_a_purge_without_keys_refuses(cache, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setattr(cache, "_transport", lambda token: FakeApi([]))
    assert cache.main(["purge", "--repo", "erudi-app/erudi", "--keys", "{}"]) == 2


def test_the_keys_of_this_checkout_can_be_named(cache):
    # The real git, on the real tree: every object the keys name exists.
    keys = cache.planned_keys(cache._git)
    assert set(keys) == {"Linux-X64", "Windows-X64"}
    for target in ("Linux-X64", "Windows-X64"):
        assert cache.MANAGED.match(keys[target]["ccache_cuda"]), target


def test_the_cuda_compile_cache_inputs_exist(cache):
    for path in (*cache.CUDA_BUILD_SCRIPTS.values(), cache.CCACHE_INSTALLER):
        assert (REPO_ROOT / path).is_file(), path
    assert set(cache.CUDA_BUILD_SCRIPTS) == {"Linux", "Windows"}
