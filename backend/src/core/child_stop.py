"""How long the backend waits for a child process it stops.

Every inference and embedding child is stopped the same way: the polite stop
signal (SIGTERM, SIGINT for ``llama-server``, ``terminate`` on Windows), a wait
of ``CHILD_STOP_TIMEOUT_S``, then the kill and a wait of
``CHILD_KILL_TIMEOUT_S`` for it to be reaped. The lifespan shutdown stops two of
them (the chat child, the Knowledge Base embedding child), so both bounds are
part of the shutdown budget shared with Electron
(``backend/tests/fixtures/shutdown_budget.json``).
"""

CHILD_STOP_TIMEOUT_S = 5.0
CHILD_KILL_TIMEOUT_S = 2.0
