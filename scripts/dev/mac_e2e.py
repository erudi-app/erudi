#!/usr/bin/env python3
"""The packaged-app end-to-end suite on a Mac, the test build included.

Usage: bash scripts/dev/mac_e2e.sh [--logs <folder>] [--keep] [group...]

The run of the release's macOS job (.github/workflows/e2e-mac.yml), on the
checkout as it is (its tracked files, and the untracked ones git does not
ignore, never a `.env` file nor a nested repository): the backend frozen as a
smoke build from the hash-checked macOS lock, its build flags checked, its
`--bashkit-probe` run (the release builds and the full-app smoke do), the app
packaged unpacked, signed ad hoc and never published, under a bundle identifier
of its own, then every group of frontend/e2e/groups.json (or the groups named)
on the MLX engine with the inference mock. No model is loaded. It ends with one
table and leaves the logs in --logs (default: a new folder under
$TMPDIR/erudi-mac-e2e-logs).

Isolation: everything is built in a temporary folder on a copy of the sources,
the app runs on throwaway data roots with Chromium's mock keychain, its signing
identity is looked up in an empty throwaway keychain, and every child gets an
environment reduced to HOME, TMPDIR, PATH and the locale. No spec applies a
delete and the probe skips its Trash check.

Kept between runs, under ~/Library/Caches/erudi-mac-e2e (or
$ERUDI_MAC_E2E_CACHE, an absolute path): the backend's venv, keyed by the
lock's hash, PyInstaller's cache, and the npm install made when the checkout's
node_modules does not match its lock. Only folders this script marked are ever
deleted.

A run interrupted (Ctrl-C, SIGTERM, SIGHUP) stops the build step or the app,
the suite and the mocks, waits for them, then deletes its temporary folder. A
folder a process still uses is kept, and the next run refuses until it ends.

$ERUDI_MAC_E2E_WAIT_HOOK, when set, is run before the build and again before
the app is launched, to wait for whatever else needs this Mac.

Exit: 0 when every group run passed; 1 when a group or a build step failed; 2
on a usage or environment error (another run in progress included); 128 + the
signal's number when interrupted.

Stdlib only.
"""

import argparse
import fcntl
import fnmatch
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
MARKER = ".erudi-mac-e2e"  # the file that makes a folder this script's to delete
WORK_PREFIX = "erudi-mac-e2e."
APP_ID = "com.erudi.app.e2e"
KEEP_VARIABLES = ("HOME", "PATH", "TMPDIR", "USER", "LOGNAME", "SHELL", "LANG", "TERM")
NODE_22 = pathlib.Path("/opt/homebrew/opt/node@22/bin")
PROD = "backend/requirements/entrypoints/prod/mac-silicon-prod.txt"
LOCK = "backend/requirements/lock/mac-silicon-prod.txt"
# electron-builder's arguments: unpacked (no DMG, no zip), never published nor
# notarized, signed ad hoc, the smoke marker (BUILD.md, "Smoke builds").
PACKAGE_ARGS = (
    "--mac", "dir", "--config", "electron-builder.yml", "--publish", "never",
    "-c.mac.identity=-", "-c.mac.notarize=false", f"-c.appId={APP_ID}",
    "-c.extraMetadata.erudiSmokeBuild=true",
)  # fmt: skip
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
STEP_STOP_SECONDS = 15
# The runner closes the app the normal way before it ends (every wait of
# launch_packaged_app.py's close adds up to less).
SUITE_STOP_SECONDS = 300
STRAGGLER_SECONDS = 15


class Usage(Exception):
    """A usage or environment error: exit 2."""


class StepFailed(Exception):
    """A step ended non-zero: exit 1."""


class Interrupted(Exception):
    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


def say(text: str, error: bool = False) -> None:
    """Print, surviving a closed or vanished terminal (SIGHUP)."""
    try:
        print(text, file=sys.stderr if error else sys.stdout, flush=True)
    except (OSError, ValueError):
        pass


# ── What is decided from data ────────────────────────────────────────────────


def clean_env(environ) -> dict:
    """The environment every child gets: no token, no signing identity, no
    ERUDI_* nor PYTHON* of the shell."""
    env = {name: environ[name] for name in KEEP_VARIABLES if environ.get(name)}
    env.setdefault("TMPDIR", "/tmp")
    env.setdefault("LANG", "en_US.UTF-8")
    return env


def cache_dir(environ) -> pathlib.Path:
    named = environ.get("ERUDI_MAC_E2E_CACHE")
    if named is None:
        return pathlib.Path(environ["HOME"]) / "Library" / "Caches" / "erudi-mac-e2e"
    if not os.path.isabs(named):
        raise Usage(f"ERUDI_MAC_E2E_CACHE must be an absolute path, not {named!r}")
    return pathlib.Path(named)


def make_owned(folder: pathlib.Path) -> pathlib.Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MARKER).touch()
    return folder


def owned(folder: pathlib.Path) -> bool:
    return not folder.is_symlink() and (folder / MARKER).is_file()


def remove_owned(folder: pathlib.Path) -> None:
    """Delete a folder this script made; refuse any other."""
    if not folder.exists() and not folder.is_symlink():
        return
    if not owned(folder):
        raise Usage(f"{folder} was not made by this script (no {MARKER}): not deleting it")
    shutil.rmtree(folder)


def never_copied(path: str) -> bool:
    """Environment files hold secrets, whatever git says of them."""
    name = path.rsplit("/", 1)[-1]
    if name == ".env.example":
        return False
    return name == ".env" or fnmatch.fnmatch(name, "*.env") or name.startswith(".env.")


def source_files(repo: pathlib.Path) -> list:
    """The checkout's files to build from: tracked ones present in the working
    tree, and untracked ones git does not ignore. Never a nested repository
    (git lists it as one `folder/` entry, or as a submodule's folder), never an
    environment file, never the llama.cpp sources."""

    def listed(*options):
        output = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-z", *options],
            check=True,
            capture_output=True,
        ).stdout
        return [os.fsdecode(entry) for entry in output.split(b"\0") if entry]

    files = []
    for path in listed("--cached") + listed("--others", "--exclude-standard"):
        source = repo / path
        if path.endswith("/") or path.startswith("backend/forks/") or never_copied(path):
            continue
        if source.is_symlink() or source.is_file():
            files.append(path)
    return sorted(set(files))


def node_mismatches(lock: dict, installed: dict) -> list:
    """The packages of `node_modules/.package-lock.json` (`installed`) that are
    not those of `package-lock.json` (`lock`). An optional package of another
    platform may be absent."""
    wanted = {k: v for k, v in lock.get("packages", {}).items() if k}
    there = {k: v for k, v in installed.get("packages", {}).items() if k}
    problems = []
    for name, entry in wanted.items():
        if name not in there:
            if not any(entry.get(flag) for flag in ("optional", "devOptional", "peer")):
                problems.append(f"{name} is not installed")
        elif there[name].get("version") != entry.get("version"):
            problems.append(f"{name} is {there[name].get('version')}, not {entry.get('version')}")
    problems += [f"{name} is not in the lock" for name in there if name not in wanted]
    return problems


def node_supported(version: str, engines: str) -> bool:
    """Whether `version` satisfies `engines` (`^x.y.z` and `>=x.y.z`, joined
    by `||`, the forms package.json uses)."""
    have = tuple(int(n) for n in re.findall(r"\d+", version)[:3])
    for clause in engines.split("||"):
        match = re.fullmatch(r"\s*(\^|>=)(\d+)\.(\d+)\.(\d+)\s*", clause)
        if match is None:
            continue
        floor = tuple(int(n) for n in match.groups()[1:])
        if have >= floor and (match[1] == ">=" or have[0] == floor[0]):
            return True
    return False


def signed_ad_hoc(codesign_output: str) -> bool:
    return "Signature=adhoc" in codesign_output.splitlines()


def verdict(passed: bool, selected: list, every: list) -> str:
    """The result line: a partial run says so."""
    line = "PASS" if passed else "FAIL"
    left = [name for name in every if selected and name not in selected]
    if left:
        line += (
            f", partial: groups {', '.join(n for n in every if n in selected)}"
            f" ({len(every) - len(left)} of {len(every)}; not run: {', '.join(left)})"
        )
    return line


def table(outcomes: list, summary: str) -> str:
    """One row per group, from the runner's result and the reporter's lines."""
    tests: dict = {}
    parts = re.split(r"^#### End-to-end tests \(macOS, group ([a-z0-9-]+)\)$", summary, flags=re.M)
    for name, body in zip(parts[1::2], parts[2::2]):
        result = re.search(r"^Result: (.*)$", body, re.M)
        if result:
            for number, word in re.findall(r"(\d+) ([a-zA-Z]+)", result.group(1)):
                seen = tests.setdefault(name, {})
                seen[word] = seen.get(word, 0) + int(number)
    lines = [f"{'group':<15}{'passed':<8}{'failed':<8}{'skipped':<9}{'suite time':<12}result"]
    for group in outcomes:
        name, launches = group["name"], group.get("launches") or [group["result"]]
        spent = sum(launch.get("command_seconds") or 0 for launch in launches)
        counts = tests.get(name, {})
        failed = sum(counts.get(w, 0) for w in ("failed", "timedOut", "interrupted"))
        last = group["result"]
        if group["exit"] == 0:
            what = "passed"
        elif last.get("skipped"):
            what = "not run"
        else:
            what = "FAILED" + (f": {last['errors'][0]}" if last.get("errors") else "")
        lines.append(
            f"{name:<15}{counts.get('passed', 0):<8}{failed:<8}{counts.get('skipped', 0):<9}"
            f"{f'{spent:.0f} s':<12}{what}"
        )
    return "\n".join(lines)


def processes_using(folder: pathlib.Path) -> list:
    """`(pid, command)` of the other processes whose command line names the
    folder. Read only: nothing is stopped from this list."""
    output = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,command="], check=True, capture_output=True, text=True
    ).stdout
    found = []
    for line in output.splitlines():
        pid, _, command = line.strip().partition(" ")
        if pid.isdigit() and int(pid) != os.getpid() and str(folder) in command:
            found.append((int(pid), command))
    return found


# ── The run ──────────────────────────────────────────────────────────────────


class Run:
    """One run's lock, temporary folder, logs and children."""

    def __init__(self, env: dict, cache: pathlib.Path, logs: pathlib.Path, keep: bool = False):
        self.env, self.cache, self.logs, self.keep = env, cache, logs, keep
        self.work = None
        self.signum = None
        self.timings: list = []
        self.waited = 0.0
        self._lock = None

    # Signals are only recorded: the waits below act on them, so none can land
    # between a child's start and the moment it is known.
    def watch_signals(self) -> None:
        def record(signum, frame):
            self.signum = self.signum or signum

        for signum in STOP_SIGNALS:
            if signal.getsignal(signum) != signal.SIG_IGN:  # nohup keeps SIGHUP ignored
                signal.signal(signum, record)

    def check_interrupted(self) -> None:
        if self.signum is not None:
            raise Interrupted(self.signum)

    def open(self, min_free_gb: int) -> None:
        """Take the lock (held by the OS until this process ends, however it
        ends), deal with a killed run's folder, make this run's."""
        self.cache.mkdir(parents=True, exist_ok=True)
        self._lock = open(self.cache / "run.lock", "a+", encoding="utf-8")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock.seek(0)
            raise Usage(f"another run is in progress ({self._lock.read().strip()})") from None
        self._lock.seek(0)
        self._drop_leftover(self._lock.read().strip())
        tmp = pathlib.Path(self.env["TMPDIR"])
        for where in (tmp, self.cache):
            free = shutil.disk_usage(where).free / 2**30
            if free < min_free_gb:
                raise Usage(f"only {free:.0f} GiB free under {where}, {min_free_gb} needed")
        # A physical path: /var is a link to /private/var, and the specs
        # compare paths.
        self.work = pathlib.Path(tempfile.mkdtemp(prefix=WORK_PREFIX, dir=tmp)).resolve()
        make_owned(self.work)
        self._lock.seek(0)
        self._lock.truncate()
        self._lock.write(str(self.work))
        self._lock.flush()

    def _drop_leftover(self, recorded: str) -> None:
        """The folder of a run that was killed: deleted, unless still in use."""
        folder = pathlib.Path(recorded)
        if not recorded or not folder.name.startswith(WORK_PREFIX) or not owned(folder):
            return
        using = processes_using(folder)
        if using:
            raise Usage(
                f"an earlier run was killed and its processes still use {folder}:\n"
                + "\n".join(f"  pid {pid}: {command[:200]}" for pid, command in using)
                + "\nEnd them, then run again."
            )
        say(f"mac_e2e: deleting the folder of an earlier run, {folder}")
        remove_owned(folder)

    def step(self, name, argv, cwd=None, env=None, stream=False, log=True, suite=False) -> None:
        """Run `argv` in a session of its own, its output to `<name>.log`
        (echoed with `stream`), and stop it if this run is interrupted: the
        suite's runner by SIGTERM, which it turns into its normal close; any
        other step by ending its process group."""
        self.check_interrupted()
        began = time.monotonic()
        path = self.logs / f"{name}.log"
        if log:
            say(f"mac_e2e: {name}")
        output = open(path, "ab") if log else None
        try:
            proc = subprocess.Popen(
                [str(a) for a in argv],
                cwd=str(cwd or self.work),
                env=env or self.env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT if output else None,
                start_new_session=True,
            )
        finally:
            if output:
                output.close()
        shown = 0
        while True:
            code = proc.poll()
            if stream:
                shown = self._echo(path, shown)
            if code is not None:
                break
            if self.signum is not None:
                self._stop(proc, name, suite)
                if stream:
                    self._echo(path, shown)
                raise Interrupted(self.signum)
            time.sleep(0.1)
        self.check_interrupted()
        if code != 0:
            if log and not stream:
                say("\n".join(path.read_text(errors="replace").splitlines()[-40:]), error=True)
            raise StepFailed(f"{name} (exit {code}{f', {path}' if log else ''})")
        if log:
            self.timings.append(f"{name} {time.monotonic() - began:.0f}s")

    @staticmethod
    def _echo(path: pathlib.Path, shown: int) -> int:
        with open(path, "rb") as handle:
            handle.seek(shown)
            chunk = handle.read()
        if chunk:
            try:
                sys.stdout.buffer.write(chunk)
                sys.stdout.flush()
            except (OSError, ValueError):
                pass
        return shown + len(chunk)

    def _stop(self, proc, name: str, suite: bool) -> None:
        say(f"mac_e2e: {signal.Signals(self.signum).name}: stopping {name}", error=True)
        try:
            if suite:
                proc.terminate()
                proc.wait(timeout=SUITE_STOP_SECONDS)
            else:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=STEP_STOP_SECONDS)
        except (ProcessLookupError, PermissionError):
            pass
        except subprocess.TimeoutExpired:
            say(f"mac_e2e: {name} did not stop in time: killing it", error=True)
        # Whatever of the step's own group is left (the group this run made).
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()

    def wait_hook(self, hook) -> None:
        if not hook:
            return
        began = time.monotonic()
        self.step("wait", [hook], log=False)
        self.waited += time.monotonic() - began

    def close(self) -> None:
        """Delete the temporary folder, unless a process still uses it. Never
        raises: the run's outcome is already decided."""
        try:
            if self.work is None:
                return
            if self.keep:
                say(f"Kept: {self.work}")
                return
            deadline = time.monotonic() + STRAGGLER_SECONDS
            while (using := processes_using(self.work)) and time.monotonic() < deadline:
                time.sleep(0.5)
            if using:
                say(
                    f"mac_e2e: {self.work} is kept, these processes still use it: "
                    + ", ".join(str(pid) for pid, _ in using),
                    error=True,
                )
                return
            remove_owned(self.work)
        except (OSError, subprocess.SubprocessError, Usage) as error:
            say(f"mac_e2e: could not delete {self.work}: {error}", error=True)


# ── The build (e2e-mac.yml) ──────────────────────────────────────────────────


def copy_sources(run: Run) -> None:
    began = time.monotonic()
    say("mac_e2e: sources")
    src = run.work / "src"
    for path in source_files(REPO):
        run.check_interrupted()
        target = src / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / path, target, follow_symlinks=False)
    run.timings.append(f"sources {time.monotonic() - began:.0f}s")


def backend_deps(run: Run) -> pathlib.Path:
    """The venv of the hash-checked macOS lock, cached by its hash."""
    src = run.work / "src"
    python312 = shutil.which("python3.12", path=run.env["PATH"])
    version = subprocess.run([python312, "-V"], check=True, capture_output=True).stdout
    parts = (src / LOCK).read_bytes(), (src / "scripts/ci/install_backend_requirements.sh")
    key = hashlib.sha256(parts[0] + parts[1].read_bytes() + version).hexdigest()[:16]
    root = run.cache / f"venv-{key}"
    venv = root / "backend-venv"
    if owned(root) and (root / "complete").is_file():
        try:
            run.step(
                "backend-deps-check",
                [venv / "bin/python", src / "scripts/ci/check_backend_lock.py", "installed", LOCK],
                cwd=src,
            )
        except StepFailed:
            (root / "complete").unlink()
    if not (root / "complete").is_file():
        remove_owned(root)
        make_owned(root)
        shim = run.work / "shim"
        shim.mkdir()
        (shim / "python").symlink_to(python312)
        run.step(
            "backend-deps",
            ["/bin/bash", src / "scripts/ci/install_backend_requirements.sh", PROD],
            cwd=src,
            env={**run.env, "PATH": f"{shim}:{run.env['PATH']}", "RUNNER_TEMP": str(root)},
        )
        (root / "complete").touch()
    os.utime(root)
    # The two venvs used last are kept, so two branches do not reinstall in turn.
    venvs = sorted(
        (p for p in run.cache.glob("venv-*") if owned(p)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in venvs[2:]:
        remove_owned(old)
    return venv


def frontend_deps(run: Run) -> None:
    """The checkout's node_modules when it holds exactly the lock, else an
    `npm ci` of the lock in the cache."""
    frontend = run.work / "src" / "frontend"
    lock = json.loads((frontend / "package-lock.json").read_text(encoding="utf-8"))
    modules = REPO / "frontend" / "node_modules"
    try:
        installed = json.loads((modules / ".package-lock.json").read_text(encoding="utf-8"))
        problems = node_mismatches(lock, installed)
    except (OSError, ValueError) as error:
        problems = [str(error)]
    if not problems:
        (frontend / "node_modules").symlink_to(modules.resolve())
        return
    say(f"mac_e2e: {modules} does not hold the lock ({problems[0]}): installing it in the cache")
    digest = hashlib.sha256((frontend / "package-lock.json").read_bytes()).hexdigest()[:16]
    root = run.cache / f"node-{digest}"
    if not (owned(root) and (root / "complete").is_file()):
        for old in run.cache.glob("node-*"):
            if owned(old):
                remove_owned(old)
        make_owned(root)
        for name in ("package.json", "package-lock.json"):
            shutil.copy2(frontend / name, root / name)
        run.step("frontend-deps", ["npm", "ci"], cwd=root)
        (root / "complete").touch()
    (frontend / "node_modules").symlink_to(root / "node_modules")


def package_app(run: Run) -> None:
    """The app, signed ad hoc: electron-builder looks an identity up even for
    `-`, so it is given an empty keychain to look into, never the login one."""
    frontend = run.work / "src" / "frontend"
    run.step("package", ["npm", "run", "build"], cwd=frontend)
    keychain = run.work / "adhoc.keychain-db"
    run.step("keychain", ["security", "create-keychain", "-p", "erudi-mac-e2e", keychain])
    try:
        run.step(
            "electron-builder",
            ["npx", "--no-install", "electron-builder", *PACKAGE_ARGS],
            cwd=frontend,
            env={**run.env, "CSC_IDENTITY_AUTO_DISCOVERY": "false", "CSC_KEYCHAIN": str(keychain)},
        )
    finally:
        # Not through `step`, which refuses once interrupted.
        subprocess.run(["security", "delete-keychain", str(keychain)], capture_output=True)


def check_signature(run: Run) -> None:
    src = run.work / "src"
    app = src / "frontend/dist/mac-arm64/Erudi.app"
    run.step("signature", ["/bin/bash", src / "scripts/ci/check_mac_app_signature.sh", app])
    for signed in (app, app / "Contents/Resources/backend/backend"):
        details = subprocess.run(
            ["codesign", "-dvv", str(signed)], capture_output=True, text=True
        ).stderr
        if not signed_ad_hoc(details):
            raise StepFailed(f"signature ({signed.name} is not signed ad hoc)")


def build(run: Run, hook) -> None:
    copy_sources(run)
    src = run.work / "src"
    run.wait_hook(hook)
    venv = backend_deps(run)
    frontend_deps(run)
    run.env["PATH"] = f"{venv / 'bin'}:{run.env['PATH']}"
    run.step(
        "freeze",
        [
            venv / "bin/pyinstaller", "backend/backend-mac-silicon.spec",
            "--distpath", src / "backend/dist", "--workpath", run.work / "pyi",
        ],
        cwd=src,
        env={
            **run.env,
            "ERUDI_SMOKE_BUILD": "1",
            "PYINSTALLER_CONFIG_DIR": str(run.cache / "pyinstaller"),
        },
    )  # fmt: skip
    backend = src / "backend/dist/backend/backend"
    run.step(
        "build-flags",
        [venv / "bin/python", src / "scripts/ci/check_build_flags.py", backend,
         "--expect-smoke", "true"],
        cwd=src,
    )  # fmt: skip
    run.step(
        "bashkit-probe",
        [backend, "--bashkit-probe"],
        env={**run.env, "ERUDI_DATA_ROOT": str(run.work / "probe")},
    )
    if "=FAIL" in (run.logs / "bashkit-probe.log").read_text(errors="replace"):
        raise StepFailed(f"bashkit-probe ({run.logs / 'bashkit-probe.log'})")
    package_app(run)
    shutil.rmtree(run.work / "pyi", ignore_errors=True)
    check_signature(run)


# ── The suite ────────────────────────────────────────────────────────────────


def suite_command(run: Run, selected: list) -> tuple:
    """The runner's argv and environment."""
    src = run.work / "src"
    app = src / "frontend/dist/mac-arm64/Erudi.app/Contents/MacOS/Erudi"
    argv = [
        "python", src / "scripts/ci/run_e2e_suite.py", "run", app,
        "--root", run.work / "e2e-root", "--gate", "--summary-file", run.logs / "summary.md",
    ]  # fmt: skip
    for name in selected:
        argv += ["--group", name]
    python = shutil.which("python", path=run.env["PATH"])
    argv[0] = python or sys.executable
    return argv, {**run.env, "HF_HOME": str(run.work / "hf-home"), "PYTHONUNBUFFERED": "1"}


def collect_logs(run: Run) -> None:
    """The runner's logs and results (never the data folders)."""
    root = run.work / "e2e-root"
    wanted = ("*.json", "*/launch-output*.log", "*/logs/**/*", "*/mock-control/**/*")
    try:
        for pattern in (*wanted, "*/electron/**/*.log"):
            for source in root.glob(pattern):
                if source.is_file() and not source.is_symlink():
                    target = run.logs / source.relative_to(root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
        results = run.work / "src/frontend/e2e/test-results"
        if results.is_dir():
            shutil.copytree(results, run.logs / "test-results", dirs_exist_ok=True)
    except OSError as error:
        say(f"mac_e2e: some logs could not be copied: {error}", error=True)


def forget_preferences(run: Run) -> None:
    """The test app's preferences, under its own identifier: macOS writes them
    at each launch."""
    subprocess.run(["defaults", "delete", APP_ID], capture_output=True)


# ── The command ──────────────────────────────────────────────────────────────


def groups_of_the_repository() -> list:
    manifest = REPO / "frontend/e2e/groups.json"
    return list(json.loads(manifest.read_text(encoding="utf-8"))["groups"])


def preflight(env: dict) -> None:
    """The machine and its tools; Node 22, CI's, when Homebrew has it."""
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise Usage("macOS on Apple Silicon only")
    if (NODE_22 / "node").is_file():
        env["PATH"] = f"{NODE_22}:{env['PATH']}"
    for tool in ("python3.12", "node", "npm", "npx", "git"):
        if shutil.which(tool, path=env["PATH"]) is None:
            raise Usage(f"{tool} is not on PATH")
    version = subprocess.run(
        [shutil.which("node", path=env["PATH"]), "-v"], capture_output=True, text=True
    ).stdout.strip()
    package = json.loads((REPO / "frontend/package.json").read_text(encoding="utf-8"))
    engines = package.get("engines", {}).get("node", "")
    if not node_supported(version, engines):
        say(
            f"mac_e2e: WARNING: node {version} is outside the versions package.json supports"
            f" ({engines}); CI builds with Node 22",
            error=True,
        )


def commit_of(repo: pathlib.Path) -> str:
    def git(*argv):
        return subprocess.run(
            ["git", "-C", str(repo), *argv], check=True, capture_output=True, text=True
        ).stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=normal")
    return git("rev-parse", "--short", "HEAD") + ("+uncommitted" if dirty else "")


def logs_folder(named, env: dict) -> pathlib.Path:
    if named is None:
        parent = pathlib.Path(env["TMPDIR"]) / "erudi-mac-e2e-logs"
        logs = parent / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    else:
        logs = pathlib.Path(named)
    logs.mkdir(parents=True, exist_ok=True)
    if any(logs.iterdir()):
        raise Usage(f"the logs folder is not empty: {logs}")
    return logs.resolve()


def suite(run: Run, selected: list, every: list, commit: str, build_seconds: float) -> int:
    """The suite, then the table; the runner's verdict."""
    argv, env = suite_command(run, selected)
    say("mac_e2e: suite (Erudi windows open and close on this screen)")
    passed = True
    try:
        run.step("suite", argv, cwd=run.work, env=env, stream=True, suite=True)
    except StepFailed:
        passed = False
    finally:
        collect_logs(run)
        forget_preferences(run)
    lines = []
    try:
        result = run.work / "e2e-root" / "e2e-result.json"
        outcomes = json.loads(result.read_text(encoding="utf-8"))["groups"]
        summary = (run.logs / "summary.md").read_text(encoding="utf-8")
        lines.append(table(outcomes, summary))
    except (OSError, ValueError, KeyError) as error:
        passed = False
        lines.append(f"No result: the suite ended before it wrote one, see suite.log ({error!r}).")
    lines += [
        "",
        f"Commit: {commit}",
        f"Build: {build_seconds:.0f}s, waited {run.waited:.0f}s; steps: {', '.join(run.timings)}",
        f"Result: {verdict(passed, selected, every)}",
        f"Logs: {run.logs}",
    ]
    text = "\n" + "\n".join(lines)
    (run.logs / "table.txt").write_text(text + "\n", encoding="utf-8")
    say(text)
    return 0 if passed else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="mac_e2e.sh", description=__doc__.split("\n")[0])
    parser.add_argument("groups", nargs="*", metavar="group")
    parser.add_argument("--logs", help="where the logs go (an empty or new folder)")
    parser.add_argument("--keep", action="store_true", help="keep the temporary build folder")
    args = parser.parse_args(argv)
    run = None
    try:
        every = groups_of_the_repository()
        unknown = [name for name in args.groups if name not in every]
        if unknown:
            raise Usage(f"unknown group {', '.join(unknown)} (groups: {', '.join(every)})")
        env = clean_env(os.environ)
        cache = cache_dir(os.environ)
        preflight(env)
        hook = os.environ.get("ERUDI_MAC_E2E_WAIT_HOOK")
        min_free = int(os.environ.get("ERUDI_MAC_E2E_MIN_FREE_GB") or 18)
        run = Run(env, cache, logs_folder(args.logs, env), keep=args.keep)
        run.watch_signals()
        run.open(min_free)
        commit = commit_of(REPO)
        say(f"mac_e2e: {REPO} at {commit}, logs in {run.logs}")
        began = time.monotonic()
        build(run, hook)
        build_seconds = time.monotonic() - began - run.waited
        run.wait_hook(hook)
        return suite(run, args.groups, every, commit, build_seconds)
    except Interrupted as stop:
        say(f"mac_e2e: interrupted ({stop}): no result", error=True)
        return 128 + stop.signum
    except StepFailed as error:
        say(f"mac_e2e: FAILED at {error}", error=True)
        return 1
    except Usage as error:
        say(f"mac_e2e: {error}", error=True)
        return 2
    finally:
        if run is not None:
            run.close()


if __name__ == "__main__":
    sys.exit(main())
