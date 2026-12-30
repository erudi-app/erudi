"""``scripts/dev/mac_e2e.py``: the end-to-end suite on a Mac in one command.

The interruption tests drive the real command in a process of its own, with the
real runner and launcher under it and the launcher tests' fake app; only the
build and the app's path are replaced.
"""

import contextlib
import importlib.util
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

from tests.test_launch_packaged_app import _FAKE_APP

pytestmark = pytest.mark.unit

_REPO = pathlib.Path(__file__).resolve().parents[2]
_MODULE = _REPO / "scripts" / "dev" / "mac_e2e.py"
_RUNNER = _REPO / "scripts" / "ci" / "run_e2e_suite.py"

posix = pytest.mark.skipif(sys.platform == "win32", reason="flock, process groups: POSIX only")


def _load():
    spec = importlib.util.spec_from_file_location("_erudi_mac_e2e", _MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if sys.platform != "win32":
    mac = _load()


# ── What is copied, deleted and signed ───────────────────────────────────────


def _git(repo, *argv):
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *argv],
        check=True,
        capture_output=True,
    )


@posix
def test_the_copy_holds_no_environment_file_and_no_nested_repository(tmp_path):
    repo = tmp_path / "repo"
    (repo / "frontend").mkdir(parents=True)
    _git(repo, "init", "-q")
    for name in (".gitignore", "tracked.txt", "gone.txt", ".env.example", "frontend/.env"):
        (repo / name).write_text("ignored.txt\n" if name == ".gitignore" else "x")
    _git(repo, "add", "-f", ".")
    _git(repo, "commit", "-qm", "base")
    (repo / "gone.txt").unlink()
    for name in (
        "new.txt",
        "ignored.txt",
        ".env",
        ".env.local",
        "frontend/electron-builder.env",
    ):
        (repo / name).write_text("x")
    nested = repo / "nested"
    nested.mkdir()
    _git(nested, "init", "-q")
    (nested / "secret.txt").write_text("x")

    assert mac.source_files(repo) == [".env.example", ".gitignore", "new.txt", "tracked.txt"]


@posix
def test_only_a_folder_the_script_marked_is_deleted(tmp_path):
    foreign = tmp_path / "venv-mine"
    foreign.mkdir()
    with pytest.raises(mac.Usage):
        mac.remove_owned(foreign)
    assert foreign.is_dir()
    mine = mac.make_owned(tmp_path / "venv-theirs")
    link = tmp_path / "venv-link"
    link.symlink_to(mine)
    with pytest.raises(mac.Usage):
        mac.remove_owned(link)
    mac.remove_owned(mine)
    assert not mine.exists()


@posix
@pytest.mark.parametrize("named", ["", "cache", "./cache", "~/cache"])
def test_a_relative_or_empty_cache_path_is_refused(named):
    with pytest.raises(mac.Usage):
        mac.cache_dir({"HOME": "/Users/x", "ERUDI_MAC_E2E_CACHE": named})


@posix
def test_the_children_environment_is_reduced():
    env = mac.clean_env(
        {"HOME": "/h", "PATH": "/p", "GH_TOKEN": "t", "CSC_LINK": "c", "ERUDI_DATA_ROOT": "/d"}
    )
    assert set(env) == {"HOME", "PATH", "TMPDIR", "LANG"}


@posix
def test_node_modules_is_compared_with_the_lock_by_version():
    lock = {
        "packages": {
            "": {"version": "1.0.0"},
            "node_modules/a": {"version": "1.5.0"},
            "node_modules/win-only": {"version": "1.0.0", "optional": True},
        }
    }
    same = {"packages": {"node_modules/a": {"version": "1.5.0"}}}
    assert mac.node_mismatches(lock, same) == []
    old = {"packages": {"node_modules/a": {"version": "1.0.0"}, "node_modules/b": {}}}
    assert mac.node_mismatches(lock, old) == [
        "node_modules/a is 1.0.0, not 1.5.0",
        "node_modules/b is not in the lock",
    ]


@posix
@pytest.mark.parametrize(
    ("version", "supported"),
    [("v22.24.0", True), ("v22.17.0", False), ("v24.11.0", True), ("v25.9.0", False)]
    + [("v26.0.0", True)],
)
def test_node_is_checked_against_the_engines_of_package_json(version, supported):
    package = json.loads((_REPO / "frontend/package.json").read_text(encoding="utf-8"))
    assert mac.node_supported(version, package["engines"]["node"]) is supported


@posix
def test_only_an_ad_hoc_signature_passes():
    assert mac.signed_ad_hoc("Identifier=a\nSignature=adhoc\n")
    assert not mac.signed_ad_hoc("Authority=Apple Development: a@b-c.com\nSignature size=4785\n")


@posix
def test_a_partial_run_says_so_in_its_result_line():
    every = ["fresh-install", "downloads", "errors"]
    assert mac.verdict(True, [], every) == "PASS"
    assert mac.verdict(True, every, every) == "PASS"
    assert mac.verdict(True, ["errors"], every) == (
        "PASS, partial: groups errors (1 of 3; not run: fresh-install, downloads)"
    )
    assert mac.verdict(False, ["errors"], every).startswith("FAIL, partial: groups errors")


# ── An interrupted run ───────────────────────────────────────────────────────

# Runs the real command, the build replaced by one step and the suite's argv by
# the real runner on the fake app.
_DRIVER = """
import importlib.util, json, os, pathlib, signal, sys
signal.signal(signal.SIGINT, signal.default_int_handler)
here = pathlib.Path(__file__).parent
spec = importlib.util.spec_from_file_location("mac_e2e", {module!r})
mac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mac)
mac.preflight = lambda env: None
mac.forget_preferences = lambda run: None

def build(run, hook):
    if os.environ.get("PHASE") == "build":
        run.step("freeze", [sys.executable, str(here / "step.py"), str(here)])

def suite_command(run, selected):
    argv = [
        sys.executable, {runner!r}, "run", sys.executable,
        "--root", str(run.work / "e2e-root"), "--groups", str(here / "groups.json"),
        "--e2e-dir", str(here / "specs"), "--arg", str(here / "app.py"),
        "--summary-file", str(run.logs / "summary.md"),
        "--cdp-timeout", "180", "--health-timeout", "180",
        "--", sys.executable, str(here / "command.py"), str(here),
    ]
    fake = {{k: v for k, v in os.environ.items() if k.startswith(("FAKE_", "PHASE"))}}
    return argv, {{**run.env, **fake}}

mac.build = build
mac.suite_command = suite_command
mac.groups_of_the_repository = lambda: ["chat"]
sys.exit(mac.main(["--logs", os.environ["TEST_LOGS"]]))
"""

# A build step with a child of its own, both outliving the test unless stopped.
_STEP = """
import os, pathlib, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
pathlib.Path(sys.argv[1], "step.pid").write_text(f"{os.getpid()} {child.pid}")
time.sleep(120)
"""

# The launcher tests' fake app, which also records its pid and takes its time
# to end once asked to quit.
_APP = """
import atexit, os, pathlib, time
here = pathlib.Path(__file__).parent
with open(here / "app.pid", "a") as handle:
    handle.write(f"{os.getpid()} ")
def closing():
    (here / "closing").touch()
    time.sleep(float(os.environ.get("FAKE_CLOSE_DELAY", "0")))
atexit.register(closing)
exec(compile((here / "fake_app.py").read_text(), "fake_app", "exec"))
"""

_COMMAND = """
import os, pathlib, sys, time
pathlib.Path(sys.argv[1], "command.pid").write_text(str(os.getpid()))
time.sleep(float(os.environ.get("FAKE_COMMAND_SECONDS", "120")))
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return state.stdout.strip()[:1] not in ("", "Z")


def _wait_for(path: pathlib.Path, proc, seconds=60):
    deadline = time.monotonic() + seconds
    while not (path.exists() and path.stat().st_size >= 0):
        assert proc.poll() is None, proc.communicate()[0]
        assert time.monotonic() < deadline, f"{path.name} never appeared"
        time.sleep(0.05)
    time.sleep(0.3)  # the file's content, and the phase well under way


class _Driven:
    def __init__(self, tmp_path):
        self.dir = tmp_path
        (tmp_path / "specs").mkdir()
        (tmp_path / "specs" / "chat.spec.js").write_text("// spec\n")
        (tmp_path / "tmp").mkdir()
        manifest = {
            "platforms": ["Linux", "macOS"],
            "groups": {
                "chat": {"description": "d", "specs": ["chat.spec.js"], "budget_seconds": 300}
            },
        }
        (tmp_path / "groups.json").write_text(json.dumps(manifest))
        (tmp_path / "fake_app.py").write_text(_FAKE_APP)
        for name, text in (("app.py", _APP), ("step.py", _STEP), ("command.py", _COMMAND)):
            (tmp_path / name).write_text(text)
        (tmp_path / "driver.py").write_text(
            _DRIVER.format(module=str(_MODULE), runner=str(_RUNNER))
        )
        self.procs = []

    def start(self, **environment):
        env = {
            **os.environ,
            "TMPDIR": str(self.dir / "tmp"),
            "ERUDI_MAC_E2E_CACHE": str(self.dir / "cache"),
            "ERUDI_MAC_E2E_MIN_FREE_GB": "0",
            # What makes the fake app quit, as the launcher asks it on this OS.
            "FAKE_MODE": "sigterm" if sys.platform == "darwin" else "close",
            **environment,
        }
        env["TEST_LOGS"] = str(self.dir / f"logs-{len(self.procs)}")
        proc = subprocess.Popen(
            [sys.executable, str(self.dir / "driver.py")],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,  # its own group, as a terminal's job
        )
        self.procs.append(proc)
        return proc

    def pids(self) -> list:
        found = []
        for name in ("step.pid", "app.pid", "command.pid"):
            if (self.dir / name).exists():
                found += [int(p) for p in (self.dir / name).read_text().split()]
        return found

    def work_folders(self) -> list:
        return list((self.dir / "tmp").glob("erudi-mac-e2e.*"))

    def stop_leftovers(self):
        # Only the processes this test recorded or started.
        for pid in self.pids():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


@pytest.fixture
def driven(tmp_path):
    made = _Driven(tmp_path)
    yield made
    made.stop_leftovers()


# (phase, environment, the file that says the phase is under way)
_PHASES = {
    "build": ({"PHASE": "build"}, "step.pid"),
    "app-coming-up": ({"FAKE_PUBLISH_DELAY": "8"}, "app.pid"),
    "suite": ({}, "command.pid"),
    "app-closing": ({"FAKE_COMMAND_SECONDS": "0", "FAKE_CLOSE_DELAY": "4"}, "closing"),
}


@posix
@pytest.mark.parametrize(
    ("phase", "name"),
    [
        ("build", "SIGINT"),
        ("build", "SIGTERM"),
        ("app-coming-up", "SIGINT"),
        ("suite", "SIGINT"),
        ("suite", "SIGTERM"),
        ("suite", "SIGHUP"),
        ("app-closing", "SIGINT"),
    ],
)
def test_an_interrupted_run_leaves_no_process_no_folder_and_no_lock(driven, phase, name):
    signum = getattr(signal, name)  # Windows has no SIGHUP: never at import
    environment, ready = _PHASES[phase]
    proc = driven.start(**environment)
    _wait_for(driven.dir / ready, proc)

    os.killpg(proc.pid, signum)  # as Ctrl-C or a closed terminal does
    output, _ = proc.communicate(timeout=90)

    assert proc.returncode == 128 + signum, output
    assert driven.pids(), output
    assert [pid for pid in driven.pids() if _alive(pid)] == [], output
    assert driven.work_folders() == [], output
    assert "Result:" not in output
    again = driven.start(**{"FAKE_COMMAND_SECONDS": "0"})
    output, _ = again.communicate(timeout=90)
    assert again.returncode == 0, output  # the lock is free


@posix
def test_after_a_killed_run_the_next_one_waits_for_its_processes_then_cleans_up(driven):
    first = driven.start()
    _wait_for(driven.dir / "command.pid", first)
    first.kill()
    first.communicate(timeout=30)
    (leftover,) = driven.work_folders()

    refused = driven.start(FAKE_COMMAND_SECONDS="0")
    output, _ = refused.communicate(timeout=60)
    assert refused.returncode == 2 and str(leftover) in output, output
    assert leftover.is_dir()

    driven.stop_leftovers()
    for using in mac.processes_using(leftover):
        with contextlib.suppress(ProcessLookupError):  # ended since it was listed
            os.kill(using[0], signal.SIGKILL)  # this test's own run, by the pid just read
    time.sleep(1)
    for name in ("app.pid", "command.pid"):
        (driven.dir / name).unlink()
    last = driven.start(FAKE_COMMAND_SECONDS="0")
    output, _ = last.communicate(timeout=90)
    assert last.returncode == 0, output
    assert driven.work_folders() == [], output


@posix
def test_a_second_run_is_refused_while_one_is_in_progress(driven):
    first = driven.start()
    _wait_for(driven.dir / "command.pid", first)
    second = driven.start(FAKE_COMMAND_SECONDS="0")
    output, _ = second.communicate(timeout=60)
    assert second.returncode == 2 and "another run is in progress" in output, output
    os.killpg(first.pid, signal.SIGINT)
    first.communicate(timeout=90)
