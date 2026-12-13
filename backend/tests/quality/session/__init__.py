"""The quality session: a real backend for the quality tests.

It starts a backend (from sources through `backend/run.py`, or frozen) on a
data root of its own, provisions the gate's pinned models outside the
backend's models folder, restarts it on the same root under a profile, stops
it the way Electron does and writes the leg's status. `cli.py` is the command
line (`python -m tests.quality.session`); `docs/dev/quality-gates.md`
describes the whole run.

Standard library only, like the engine (test_engine_stdlib_only.py): it runs
before any test dependency is installed and beside a frozen backend.
"""
