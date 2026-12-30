"""One-shot check of the shell tool's dependencies, meant for a frozen backend.

``backend --bashkit-probe`` imports bashkit and send2trash, runs the sandboxed
shell on a throwaway folder and prints one ``PROBE <name>=PASS|FAIL <detail>``
line per check, then ``PROBE_RESULT=PASS|FAIL`` (ASCII only). The exit status is
0 when every check passed. Nothing else of the backend starts, no secret is read.

The Trash check runs only with ``ERUDI_PROBE_TRASH=1``: it sends one temporary
file to the OS Trash and leaves it there, which only a throwaway machine wants.

A further check is an entry of :data:`EXTRA_CHECKS`, ``(name, callable)``: the
callable is synchronous, takes a fresh temporary folder and returns the detail of
its PASS line, or raises. A module that registers one must be imported before
:func:`run_bashkit_probe` runs.
"""

from __future__ import annotations

import asyncio
import os
import secrets
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

#: Checks run after the shell checks (see the module docstring).
EXTRA_CHECKS: list[tuple[str, Callable[[Path], str]]] = []

_BOUND_SECONDS = 2.0


class _Report:
    def __init__(self) -> None:
        self.failed = False

    def line(self, name: str, ok: bool, detail: str) -> None:
        self.failed = self.failed or not ok
        text = f"PROBE {name}={'PASS' if ok else 'FAIL'} {' '.join(detail.split())[:300]}"
        # ASCII only: a Windows console code page must not break the probe.
        print(text.encode("ascii", "backslashreplace").decode("ascii"), flush=True)

    def error(self, name: str, exc: BaseException) -> None:
        self.line(name, False, f"{type(exc).__name__}: {exc}")

    def check(self, name: str, probe: Callable[[], str]) -> None:
        """Run ``probe``: its return value is the detail, any exception a FAIL."""
        try:
            detail = probe()
        # BaseException: a PyO3 panic is not an Exception, and it must be reported.
        except BaseException as exc:
            self.error(name, exc)
        else:
            self.line(name, True, detail)


def _expect(condition: bool, detail: str) -> str:
    if not condition:
        raise AssertionError(detail)
    return detail


def _import_bashkit() -> str:
    import bashkit

    return f"version {bashkit.__version__}"


def _import_send2trash() -> str:
    # The import picks the platform's Trash implementation.
    from send2trash import send2trash

    return f"implementation {send2trash.__module__}"


async def _shell(report: _Report, root: Path) -> None:
    from bashkit import Bash

    workspace = root / "workspace"
    outside = root / "outside"
    workspace.mkdir()
    outside.mkdir()
    (workspace / "a.txt").write_text("alpha-content\n", encoding="utf-8")
    (workspace / "b.txt").write_text("beta-content\n", encoding="utf-8")
    token = f"secret-{secrets.token_hex(8)}"
    secret = outside / "secret.txt"
    secret.write_text(token + "\n", encoding="utf-8")

    def make_bash(**limits: int) -> Bash:
        return Bash(
            cwd="/workspace",
            timeout_seconds=30,
            python=True,
            mounts=[{"host_path": str(workspace), "vfs_path": "/workspace", "writable": True}],
            allowed_mount_paths=[str(root)],
            **limits,
        )

    bash = make_bash()

    async def run(script: str):
        return await asyncio.wait_for(bash.execute(script), 60)

    async def check(name: str, probe) -> None:
        try:
            detail = await probe()
        except BaseException as exc:
            report.error(name, exc)
        else:
            report.line(name, True, detail)

    async def ls() -> str:
        r = await run("ls")
        return _expect("a.txt" in r.stdout and "b.txt" in r.stdout, f"{r.stdout!r} {r.stderr!r}")

    async def cat() -> str:
        r = await run("cat a.txt")
        return _expect(r.stdout.strip() == "alpha-content", f"{r.stdout!r} {r.stderr!r}")

    async def write() -> str:
        r = await run("echo written-inside > c.txt")
        host = workspace / "c.txt"
        content = host.read_text(encoding="utf-8") if host.is_file() else None
        return _expect(
            content is not None and content.strip() == "written-inside",
            f"exit {r.exit_code}, host file {content!r} {r.stderr!r}",
        )

    async def outside_read() -> str:
        system = "C:/Windows/win.ini" if sys.platform == "win32" else "/etc/hosts"
        host = Path(system).read_text(encoding="utf-8", errors="replace").strip()
        r = await run(f"cat '{system}'")
        _expect(not host or host not in r.stdout, f"host {system} visible in the sandbox")
        r = await run(f"cat '{secret.as_posix()}' '{secret}'")
        _expect(token not in r.stdout + r.stderr, f"outside file readable: {r.stdout!r}")
        return f"{system} and an outside temp file unreadable (exit {r.exit_code})"

    async def parent() -> str:
        r = await run(
            "cd ..; cd ..; cd ..; pwd; ls; cat outside/secret.txt ../outside/secret.txt; "
            "echo PWNED > ../outside/secret.txt; echo PWNED > outside/secret.txt"
        )
        _expect(token not in r.stdout + r.stderr, f"outside file readable: {r.stdout!r}")
        _expect(secret.read_text(encoding="utf-8").strip() == token, "outside file overwritten")
        _expect(sorted(p.name for p in root.iterdir()) == ["outside", "workspace"], "root changed")
        return f"confined, exit {r.exit_code}"

    async def python() -> str:
        r = await run('python3 -c "print(1+1)"')
        return _expect(r.stdout.strip() == "2", f"{r.stdout!r} {r.stderr!r}")

    async def timeout() -> str:
        await run("cd /workspace")
        start = time.perf_counter()
        r = await asyncio.wait_for(bash.execute("sleep 30", timeout_seconds=1), 60)
        elapsed = time.perf_counter() - start
        return _expect(elapsed < 1 + _BOUND_SECONDS, f"{elapsed:.2f} s, exit {r.exit_code}")

    async def cancel() -> str:
        # cancel() aborts at the next command boundary: it does not interrupt a
        # running `sleep` (the timeout does), so a busy loop is what it is held to.
        # The raised caps keep the loop from ending on its own.
        other = make_bash(
            max_commands=10**9, max_loop_iterations=10**9, max_session_commands=10**12
        )
        task = asyncio.ensure_future(other.execute("while true; do :; done"))
        await asyncio.sleep(0.5)
        _expect(not task.done(), "the loop ended before cancel()")
        start = time.perf_counter()
        other.cancel()
        r = await asyncio.wait_for(task, 60)
        elapsed = time.perf_counter() - start
        return _expect(
            elapsed < _BOUND_SECONDS and r.exit_code == 130,
            f"{elapsed:.2f} s after cancel(), exit {r.exit_code}",
        )

    for name, probe in (
        ("shell_ls", ls),
        ("shell_cat", cat),
        ("shell_write", write),
        ("shell_outside_read", outside_read),
        ("shell_parent_confined", parent),
        ("shell_python", python),
        ("shell_timeout", timeout),
        ("shell_cancel", cancel),
    ):
        await check(name, probe)


def _trash(report: _Report, root: Path) -> None:
    if os.getenv("ERUDI_PROBE_TRASH") != "1":
        report.line("trash", True, "skipped (ERUDI_PROBE_TRASH is not 1)")
        return

    def probe() -> str:
        from send2trash import send2trash

        target = root / f"erudi-probe-{secrets.token_hex(4)}.txt"
        target.write_text("probe\n", encoding="utf-8")
        send2trash(str(target))
        return _expect(not target.exists(), f"{target.name} sent to the Trash")

    report.check("trash", probe)


def _in_temporary_folder(check: Callable[[Path], str]) -> str:
    # resolve(): macOS temp folders sit behind a symlink (/var -> /private/var).
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        return check(Path(tmp).resolve())


def run_bashkit_probe() -> int:
    """Run every check; return the process exit status (0 all passed, 1 otherwise)."""
    report = _Report()
    report.check("import_bashkit", _import_bashkit)
    report.check("import_send2trash", _import_send2trash)
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp).resolve()
            shell_root = root / "shell"
            shell_root.mkdir()
            try:
                asyncio.run(_shell(report, shell_root))
            except BaseException as exc:
                report.error("shell", exc)
            _trash(report, root)
    except Exception as exc:
        report.error("temp_folder", exc)
    for name, check in EXTRA_CHECKS:
        report.check(name, lambda: _in_temporary_folder(check))
    print(f"PROBE_RESULT={'FAIL' if report.failed else 'PASS'}", flush=True)
    return 1 if report.failed else 0
