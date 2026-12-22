"""The `llama-server` child's output pipe must be drained for its whole life.

Regression tests for #361. A `subprocess.Popen` pipe is a fixed-size kernel
buffer: once it is full and nobody reads it, the child blocks in `write()` --
alive, silent, and making no progress. `llama-server` logs its startup banner,
the GGUF metadata dump, and a line per request, so an undrained pipe fills on
its own during a normal session.

The writer below outputs 1 MiB, far past any platform's pipe buffer: without a
drainer it never finishes (verified by removing the drainer, the run timing
out), so the drained cases below do not pass vacuously.
"""

import subprocess
import sys

from src.engines.child_output import ChildOutputDrainer


# 1 MiB of output, far past any platform's pipe buffer (64 KiB measured on
# macOS; Windows pipes created with nSize=0 are typically smaller).
_LINE_PAYLOAD = "x" * 180
_LINES = 5000

_WRITER = (
    "import sys\n"
    f"for i in range({_LINES}):\n"
    f"    sys.stdout.write(f'line {{i}} {_LINE_PAYLOAD}\\n')\n"
    "sys.stdout.flush()\n"
)


def _spawn_writer() -> subprocess.Popen:
    """A child piped exactly the way `BaseLlamaCppEngine._spawn_child` pipes."""
    return subprocess.Popen(
        [sys.executable, "-c", _WRITER],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1,
    )


class TestDrainerUnblocksTheChild:
    def test_the_child_runs_to_completion_and_the_tail_holds_its_last_lines(self):
        # Without a drainer this child never finishes: 1 MiB is far past the
        # pipe buffer, and it blocks in write() (#361). That is a fact about
        # the OS, checked once by hand, not by every run.
        proc = _spawn_writer()
        try:
            drainer = ChildOutputDrainer(proc.stdout, name="test-writer")
            assert proc.wait(timeout=30) == 0
            drainer.join(timeout=10)
            tail = drainer.tail()
            assert f"line {_LINES - 1} " in tail
            # ...and the beginning is gone: a tail, not the whole transcript.
            assert "line 0 " not in tail
            assert len(drainer.tail(max_chars=500)) <= 500
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)


class TestTailShape:
    def test_tail_keeps_only_the_configured_number_of_lines(self):
        proc = _spawn_writer()
        try:
            drainer = ChildOutputDrainer(proc.stdout, name="test-writer", tail_lines=5)
            assert proc.wait(timeout=30) == 0
            drainer.join(timeout=10)
            assert len(drainer.tail(max_chars=10_000).splitlines()) == 5
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)

    def test_tail_of_a_silent_child_is_empty(self):
        proc = subprocess.Popen(
            [sys.executable, "-c", "pass"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        drainer = ChildOutputDrainer(proc.stdout, name="test-silent")
        assert proc.wait(timeout=30) == 0
        drainer.join(timeout=10)
        assert drainer.tail() == ""

    def test_tail_is_readable_before_the_child_exits(self):
        """The crash report must not have to wait for EOF to say something."""
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys,time;sys.stdout.write('hello\\n');sys.stdout.flush();time.sleep(30)",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        try:
            drainer = ChildOutputDrainer(proc.stdout, name="test-slow")
            assert drainer.wait_for_output(timeout=10) is True
            assert "hello" in drainer.tail()
        finally:
            proc.kill()
            proc.wait(timeout=10)

    def test_drainer_on_an_already_closed_stream_does_not_raise(self):
        """Shutdown races must not raise out of the reader thread."""
        proc = _spawn_writer()
        try:
            proc.stdout.close()
            drainer = ChildOutputDrainer(proc.stdout, name="test-writer")
            drainer.join(timeout=10)
            assert not drainer.is_running()
            assert drainer.tail() == ""
        finally:
            proc.kill()
            proc.wait(timeout=10)
