"""pytest configuration of the quality tests.

The quality run drives a backend it shares no code with, a frozen build
included: it runs with `--confcutdir=tests/quality`, which keeps
`tests/conftest.py` (its database, `run`, `src`) out, and this file imports
nothing from `src` either. A test marked `quality` runs against the session
named by `ERUDI_QUALITY_SESSION` (the folder `python -m tests.quality.session
start` wrote); without one it is skipped, never run against nothing, and the
leg's status then finds no run recorded, which is GATE_RED.
"""

import os
from pathlib import Path

import pytest

SESSION_VARIABLE = "ERUDI_QUALITY_SESSION"


def pytest_collection_modifyitems(config, items):
    if os.environ.get("ERUDI_QUALITY_SESSION"):
        return
    skip = pytest.mark.skip(
        reason=f"no quality session: set {SESSION_VARIABLE} to the folder the session started"
    )
    for item in items:
        if item.get_closest_marker("quality") is not None:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def quality_session():
    """The running session (`tests.quality.session.state.SessionState`)."""
    from tests.quality.session.state import SessionState

    return SessionState.load(Path(os.environ["ERUDI_QUALITY_SESSION"]))
