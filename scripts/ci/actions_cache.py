"""The Actions cache: its keys, the warmer's plan and the purge.

    python scripts/ci/actions_cache.py keys --os <RUNNER_OS> --arch <RUNNER_ARCH> [--planned <json>]
    python scripts/ci/actions_cache.py plan --repo <owner/name>
    python scripts/ci/actions_cache.py purge --repo <owner/name> --keys <json>

The one place a cache key is named. Every workflow step that restores or
saves a cache takes its key from ``keys`` (``backend/tests/test_ci_cache_budget.py``
holds the workflows to it), so the writer on ``main`` and every reader (pull
requests, the merge queue, tags, dispatches) name the same entry. Each cache
has one writer: ``cache-warmer.yml`` for all of them but the CUDA compile
cache, which ``cuda-compile-cache.yml`` writes. The keys come from git's object ids (the tree of
``backend/requirements``, the blob of ``frontend/package-lock.json``, ...),
never from ``hashFiles``: a Windows checkout converts line endings, so
``hashFiles`` there differs from the Linux runner that plans the warming,
while an object id is the same on every runner.

``keys`` prints ``name=value`` lines for ``$GITHUB_OUTPUT``: ``pip`` and
``npm`` (with their ``*_prefix``, the ``restore-keys`` that falls back to
``main``'s previous entry), ``e5_gguf`` and ``llama_server`` (exact keys
only: a stale GGUF or server is never restored), and on Linux and Windows
``ccache_cuda`` with its prefix: the CUDA compile cache of the release's CUDA
legs, ``ccache-cuda-<OS>-<llama.cpp commit>-<sha256 of the CUDA toolkit
version, the OS's CUDA build script and the ccache installer>`` (a stale one
is a fallback: ccache reuses an object only when its inputs hash the same). ``--planned`` (the plan's
``keys`` output) fails a warmer leg whose keys are not the ones the plan
looked for: it would write entries the plan never finds.

``plan`` lists ``main``'s entries (``actions: read``) and prints ``keys``
(every target's keys, as JSON) and ``legs`` (the matrix of the warmer legs
with a key missing on ``main``; an evicted entry is missing too, so it is
warmed, never skipped). The CUDA compile cache's keys are in ``keys``, so the
purge knows the current ones, and never start a leg: the warmer does not
compile CUDA. The macOS leg is in it only when its pip or npm key
moved (a requirement or ``package-lock.json`` change) or its entry is gone.

``purge`` lists every entry of the repository (``actions: write``) and
deletes four kinds:

- on ``main``, a key shaped exactly like one this script names (``MANAGED``:
  its family, runner, Python tag and git ids, nothing else) that is not a
  current key; a pip, npm or CUDA compile one only once the current key of
  its runner exists, since it is the readers' fallback until then;
- EVERY entry of a merge-queue or tag ref, whatever its key: those runs
  restore and never write, so anything there is a leftover;
- EVERY entry of a closed or merged pull request's ref
  (``refs/pull/<number>/merge``), whatever its key: the state of each such
  pull request is read once (``pull-requests: read``). An open one's entries
  stay, and so do those of one whose state cannot be read, which fails the
  run after the other deletions (a pull request that no longer exists, HTTP
  404 or 410, counts as closed);
- the keys of ``actions/setup-python``'s and ``actions/setup-node``'s own
  ``cache:`` input (``LEGACY``), on any ref: no workflow reads them any more.

Anything else is left alone: a key on ``main`` not shaped like a managed one
(another workflow's), and an open pull request's entries. An entry already
gone when it is deleted (HTTP 404) is neither a failure nor counted as freed.

The keys of the entries on any ref but ``main`` are chosen by the code that ran
there (a pull request's own workflow can save one under any key), so such a key
is only ever matched: the log and the summary name the entry by its id.

Reads ``GITHUB_TOKEN`` and ``GITHUB_STEP_SUMMARY``. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Collection, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
API_URL = "https://api.github.com"
PER_PAGE = 100
DONE, FAILED, USAGE = 0, 1, 2

# The Python every workflow sets up (pgserver ships cp312 wheels only).
PYTHON = "3.12"
MAIN = "refs/heads/main"

# The runners the warmer fills, and what each one's readers restore. The
# names are what `runner.os` and `runner.arch` say on that runner; `os`,
# `venv_bin`, `reqs` and `lock` are the warmer leg's matrix (the dev entrypoint
# backend-ci and N1 install within the prod lock, and the prod lock the smoke
# gate and the release install).
TARGETS: List[dict] = [
    {
        "runner_os": "Linux",
        "arch": "X64",
        "os": "ubuntu-latest",
        "venv_bin": "bin",
        "reqs": "linux-cpu.txt",
        "lock": "linux-cpu-prod.txt",
        "caches": ["pip", "npm", "e5_gguf", "llama_server"],
    },
    {
        "runner_os": "Windows",
        "arch": "X64",
        "os": "windows-latest",
        "venv_bin": "Scripts",
        "reqs": "win-cpu.txt",
        "lock": "win-cpu-prod.txt",
        "caches": ["pip", "npm", "e5_gguf"],
    },
    {
        "runner_os": "macOS",
        "arch": "ARM64",
        "os": "macos-15",
        "venv_bin": "bin",
        "reqs": "mac-silicon.txt",
        "lock": "mac-silicon-prod.txt",
        "caches": ["pip", "npm"],
    },
]

# The CUDA compile cache (ccache) of the release's CUDA legs, written by
# cuda-compile-cache.yml on main, never by the warmer. Its key hashes what
# makes its objects: the toolkit (the version every Jimver/cuda-toolkit step
# of the writer and the release installs, held to this value by
# test_ci_cache_budget.py), the OS's CUDA build script and the pinned ccache.
CUDA_TOOLKIT = "12.8.1"
CUDA_BUILD_SCRIPTS = {
    "Linux": "scripts/dev/backend/build-llamacpp-cuda-linux.sh",
    "Windows": "scripts/dev/backend/build-llamacpp-cuda-win.ps1",
}
CCACHE_INSTALLER = "scripts/ci/install_ccache.py"
LLAMA_SUBMODULE = "backend/forks/llama-cpp"
# The caches whose keys the plan names (so the purge keeps the current entry
# and replaces a superseded one) but whose writer is another workflow: no
# warmer leg is started for them.
WRITTEN_ELSEWHERE = {"ccache_cuda": "cuda-compile-cache.yml"}

# The exact shape of every key this script names: the purge touches nothing
# else on main. A git id is 40 hex digits (sha1) or 64 (sha256 object format);
# the e5 and CUDA compile keys' hashes are sha256.
_RUNNER = r"[A-Za-z]+-[A-Z0-9]+"
_GIT_ID = r"(?:[0-9a-f]{40}|[0-9a-f]{64})"
MANAGED = re.compile(
    rf"^(?:pip-{_RUNNER}-py3\.[0-9]+-{_GIT_ID}"
    rf"|npm-{_RUNNER}-{_GIT_ID}"
    r"|e5-gguf-[A-Za-z]+-[0-9a-f]{64}"
    rf"|llama-server-contract-[A-Za-z]+-{_GIT_ID}-{_GIT_ID}"
    rf"|ccache-cuda-[A-Za-z]+-{_GIT_ID}-[0-9a-f]{{64}})$"
)
PREFIXED = ("pip", "npm", "ccache_cuda")
# The keys of `cache: pip|npm` on actions/setup-python and actions/setup-node,
# which no workflow uses any more.
LEGACY = ("setup-python-", "node-cache-")
QUEUE_REFS = "refs/heads/gh-readonly-queue/"
TAG_REFS = "refs/tags/"
# The ref GitHub gives a pull request's runs, and so their cache entries.
PULL_REF = re.compile(r"refs/pull/([1-9][0-9]{0,9})/merge")

Git = Callable[[Sequence[str]], Tuple[int, str]]
Transport = Callable[[str, str], Optional[dict]]


class CacheKeyError(Exception):
    """A key could not be computed (git could not name an object)."""


# ---------------------------------------------------------------------- keys


def _git(args: Sequence[str]) -> Tuple[int, str]:
    done = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=False
    )
    if done.returncode != 0 and done.stderr:
        print(f"git {args[0]} failed: {done.stderr.strip()}", file=sys.stderr)
    return done.returncode, done.stdout


def _object(git: Git, path: str) -> str:
    code, out = git(["rev-parse", f"HEAD:{path}"])
    value = out.strip()
    if code != 0 or not value:
        raise CacheKeyError(f"git cannot name HEAD:{path}")
    return value


def _submodule_commit(git: Git, path: str) -> str:
    code, out = git(["ls-tree", "HEAD", path])
    fields = out.split()
    if code != 0 or len(fields) < 3 or fields[1] != "commit":
        raise CacheKeyError(f"git cannot name the commit of the submodule {path}")
    return fields[2]


def keys_for(runner_os: str, arch: str, git: Git) -> Dict[str, str]:
    """Every cache key of the runner ``runner_os``/``arch``."""
    requirements = _object(git, "backend/requirements")
    lock = _object(git, "frontend/package-lock.json")
    e5 = hashlib.sha256(
        " ".join(
            _object(git, path)
            for path in (
                "scripts/dev/backend/build_e5_gguf.py",
                "scripts/dev/backend/e5-conversion.patch",
            )
        ).encode("ascii")
    ).hexdigest()
    llama_commit = _submodule_commit(git, LLAMA_SUBMODULE)
    llama_script = _object(git, "scripts/dev/backend/build-llamacpp-cpu-linux.sh")
    pip_prefix = f"pip-{runner_os}-{arch}-py{PYTHON}-"
    npm_prefix = f"npm-{runner_os}-{arch}-"
    keys = {
        "pip": pip_prefix + requirements,
        "pip_prefix": pip_prefix,
        "npm": npm_prefix + lock,
        "npm_prefix": npm_prefix,
        "e5_gguf": f"e5-gguf-{runner_os}-{e5}",
        "llama_server": f"llama-server-contract-{runner_os}-{llama_commit}-{llama_script}",
    }
    if runner_os in CUDA_BUILD_SCRIPTS:
        inputs = hashlib.sha256(
            " ".join(
                (
                    CUDA_TOOLKIT,
                    _object(git, CUDA_BUILD_SCRIPTS[runner_os]),
                    _object(git, CCACHE_INSTALLER),
                )
            ).encode("ascii")
        ).hexdigest()
        ccache_prefix = f"ccache-cuda-{runner_os}-"
        keys["ccache_cuda"] = f"{ccache_prefix}{llama_commit}-{inputs}"
        keys["ccache_cuda_prefix"] = ccache_prefix
    return keys


def _target_name(target: dict) -> str:
    return f"{target['runner_os']}-{target['arch']}"


def planned_keys(git: Git) -> Dict[str, Dict[str, str]]:
    """The current keys of ``main``: per target, the caches the warmer writes
    and those another workflow writes on that runner, with their prefixes."""
    planned = {}
    for target in TARGETS:
        keys = keys_for(target["runner_os"], target["arch"], git)
        wanted = {}
        for cache in [*target["caches"], *(c for c in WRITTEN_ELSEWHERE if c in keys)]:
            wanted[cache] = keys[cache]
            if cache in PREFIXED:
                wanted[f"{cache}_prefix"] = keys[f"{cache}_prefix"]
        planned[_target_name(target)] = wanted
    return planned


def _exact(keys: Dict[str, str]) -> Dict[str, str]:
    return {name: key for name, key in keys.items() if not name.endswith("_prefix")}


def _warmed(keys: Dict[str, str]) -> Dict[str, str]:
    return {name: key for name, key in _exact(keys).items() if name not in WRITTEN_ELSEWHERE}


# ---------------------------------------------------------------------- plan


def plan_legs(planned: Dict[str, Dict[str, str]], entries: List[dict]) -> List[dict]:
    """The warmer legs to run: the targets with a key ``main`` does not hold."""
    on_main = {entry["key"] for entry in entries if entry.get("ref") == MAIN}
    legs = []
    for target in TARGETS:
        keys = _warmed(planned[_target_name(target)])
        if all(key in on_main for key in keys.values()):
            continue
        legs.append(
            {
                "os": target["os"],
                "venv_bin": target["venv_bin"],
                "reqs": target["reqs"],
                "lock": target["lock"],
                "e5": "e5_gguf" in keys,
                "llama": "llama_server" in keys,
            }
        )
    return legs


# --------------------------------------------------------------------- purge


def stale_entries(
    planned: Dict[str, Dict[str, str]],
    entries: List[dict],
    closed_refs: Collection[str] = frozenset(),
) -> List[Tuple[dict, str]]:
    """The entries to delete, each with why. ``closed_refs`` are the refs of
    the pull requests that are closed or merged."""
    current = {key for keys in planned.values() for key in _exact(keys).values()}
    on_main = {entry["key"] for entry in entries if entry.get("ref") == MAIN}
    # prefix -> whether the current key of that prefix is on main
    prefixes = {
        keys[f"{cache}_prefix"]: keys[cache] in on_main
        for keys in planned.values()
        for cache in PREFIXED
        if f"{cache}_prefix" in keys
    }
    stale = []
    for entry in entries:
        key, ref = entry["key"], entry.get("ref", "")
        if ref.startswith(QUEUE_REFS):
            stale.append((entry, "merge queue ref (the queue restores, never writes)"))
        elif ref in closed_refs:
            stale.append((entry, "pull request closed"))
        elif ref.startswith(TAG_REFS):
            stale.append((entry, "tag ref (a tag restores, never writes)"))
        elif key.startswith(LEGACY):
            stale.append((entry, "a key no workflow reads any more"))
        elif ref == MAIN and MANAGED.match(key) and key not in current:
            prefix = next((p for p in prefixes if key.startswith(p)), None)
            if prefix is None:
                stale.append((entry, "no current key of its runner"))
            elif prefixes[prefix]:
                stale.append((entry, "superseded on main"))
            # else: the readers' fallback until the current key is written
    return stale


# ----------------------------------------------------------------------- API


def _transport(token: str) -> Transport:
    """``(method, url) -> parsed JSON`` (``None`` for an empty answer)."""

    def call(method: str, url: str) -> Optional[dict]:
        request = urllib.request.Request(
            url,
            method=method,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
        return json.loads(body) if body else None

    return call


def list_entries(api: Transport, repo: str, ref: Optional[str] = None) -> List[dict]:
    """Every cache entry of the repository (of ``ref`` when given), every page."""
    entries: List[dict] = []
    page = 1
    while True:
        url = f"{API_URL}/repos/{repo}/actions/caches?per_page={PER_PAGE}&page={page}"
        if ref:
            url += f"&ref={ref}"
        answer = api("GET", url) or {}
        chunk = answer.get("actions_caches") or []
        entries.extend(chunk)
        if len(chunk) < PER_PAGE or len(entries) >= int(answer.get("total_count") or 0):
            return entries
        page += 1


def closed_pull_refs(api: Transport, repo: str, entries: List[dict]) -> Tuple[List[str], int]:
    """The refs, among ``entries``'s, of closed or merged pull requests (the
    API calls both ``closed``), and how many states could not be read."""
    refs = sorted({entry.get("ref", "") for entry in entries})
    closed: List[str] = []
    unread = 0
    for ref in refs:
        match = PULL_REF.fullmatch(ref)
        if not match:
            continue
        try:
            answer = api("GET", f"{API_URL}/repos/{repo}/pulls/{match.group(1)}") or {}
        except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
            # A pull request that no longer exists cannot run again.
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (404, 410):
                closed.append(ref)
                continue
            unread += 1
            print(f"::error title=Cache purge::the state of {ref} could not be read: {exc}")
            continue
        if answer.get("state") == "closed":
            closed.append(ref)
    return closed, unread


def _label(entry: dict) -> str:
    """How an entry is named in the log and the summary: its key on ``main``,
    its id anywhere else, where the key is chosen by the code that ran there."""
    if entry.get("ref") == MAIN:
        return entry["key"]
    return f"entry {int(entry['id'])}"


def _summary(lines: List[str]) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as summary:
            summary.write("\n".join(lines) + "\n")


def _api_from_env() -> Transport:
    return _transport(os.environ.get("GITHUB_TOKEN", ""))


# ----------------------------------------------------------------------- CLI


def _annotate(message: str) -> None:
    """A workflow command, on stderr: the ``keys`` and ``plan`` steps send
    stdout to ``$GITHUB_OUTPUT``, where it would be swallowed (the runner
    reads workflow commands from either stream)."""
    print(message, file=sys.stderr)


def _keys_command(runner_os: str, arch: str, planned_json: Optional[str]) -> int:
    keys = keys_for(runner_os, arch, _git)
    if planned_json is not None:
        planned = json.loads(planned_json).get(f"{runner_os}-{arch}")
        if planned is None:
            _annotate(f"::error title=Cache keys::the plan has no target {runner_os}-{arch}")
            return FAILED
        differ = sorted(name for name, key in planned.items() if keys.get(name) != key)
        if differ:
            _annotate(
                f"::error title=Cache keys::the keys of this runner ({runner_os}-{arch}) "
                f"differ from the plan's for {', '.join(differ)}: the leg would write "
                f"entries the plan never finds"
            )
            return FAILED
    for name, key in keys.items():
        print(f"{name}={key}")
    return DONE


def _plan_command(repo: str) -> int:
    planned = planned_keys(_git)
    try:
        entries = list_entries(_api_from_env(), repo, ref=MAIN)
    except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
        _annotate(f"::error title=Cache plan::main's cache entries could not be listed: {exc}")
        return FAILED
    legs = plan_legs(planned, entries)
    on_main = {entry["key"] for entry in entries}
    lines = ["| runner | cache | key | on main |", "| --- | --- | --- | --- |"]
    for target, keys in planned.items():
        for name, key in _exact(keys).items():
            if key in on_main:
                state = "present"
            elif name in WRITTEN_ELSEWHERE:
                state = f"missing: written by {WRITTEN_ELSEWHERE[name]}"
            else:
                state = "missing: warmed"
            lines.append(f"| {target} | {name} | `{key}` | {state} |")
    _summary(lines)
    print(f"keys={json.dumps(planned, sort_keys=True)}")
    print(f"legs={json.dumps(legs)}")
    return DONE


def _purge_command(repo: str, planned_json: str) -> int:
    planned = json.loads(planned_json)
    if not planned or not all(_exact(keys) for keys in planned.values()):
        print("::error title=Cache purge::no current keys given: nothing is deleted")
        return USAGE
    api = _api_from_env()
    try:
        entries = list_entries(api, repo)
    except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
        print(f"::error title=Cache purge::the cache entries could not be listed: {exc}")
        return FAILED
    closed, unread = closed_pull_refs(api, repo, entries)
    stale = stale_entries(planned, entries, closed)
    failed = 0
    gone = 0
    freed = 0
    lines = ["| key | ref | size (MB) | why |", "| --- | --- | --- | --- |"]
    for entry, reason in stale:
        url = f"{API_URL}/repos/{repo}/actions/caches/{entry['id']}"
        try:
            api("DELETE", url)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:  # already gone (evicted since the listing)
                gone += 1
                continue
            failed += 1
            print(f"::error title=Cache purge::{_label(entry)} on {entry['ref']}: {exc}")
            continue
        except (urllib.error.URLError, OSError, RuntimeError) as exc:
            failed += 1
            print(f"::error title=Cache purge::{_label(entry)} on {entry['ref']}: {exc}")
            continue
        size = int(entry.get("size_in_bytes") or 0)
        freed += size
        lines.append(f"| `{_label(entry)}` | {entry['ref']} | {size / 1e6:.1f} | {reason} |")
    deleted = len(stale) - failed - gone
    _summary(
        [f"Deleted {deleted} cache entries ({freed / 1e6:.1f} MB), {gone} already gone.", ""]
        + lines
    )
    print(
        f"deleted {deleted} of {len(stale)} stale cache entries ({freed / 1e6:.1f} MB), "
        f"{gone} already gone"
    )
    return FAILED if failed or unread else DONE


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    keys = commands.add_parser("keys")
    keys.add_argument("--os", required=True, dest="runner_os")
    keys.add_argument("--arch", required=True)
    keys.add_argument("--planned")
    plan = commands.add_parser("plan")
    plan.add_argument("--repo", required=True)
    purge = commands.add_parser("purge")
    purge.add_argument("--repo", required=True)
    purge.add_argument("--keys", required=True)
    args = parser.parse_args(argv)

    try:
        if args.command == "keys":
            return _keys_command(args.runner_os, args.arch, args.planned)
        if args.command == "plan":
            return _plan_command(args.repo)
        return _purge_command(args.repo, args.keys)
    except CacheKeyError as exc:
        _annotate(f"::error title=Cache keys::{exc}")
        return FAILED


if __name__ == "__main__":
    sys.exit(main())
