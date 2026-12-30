---
title: Backend Launcher
description: How the unified Erudi backend launcher works in development and production, and how it picks its port.
---

# Backend Launcher

`backend/run.py` is a single entrypoint for launching the Erudi FastAPI backend on every
build target: macOS (Apple Silicon), Windows (CUDA/CPU), and Linux (CUDA/CPU). It is also
what you run locally in development. It emits newline-delimited JSON events on stdout so
the Electron shell can track backend state.

It is not a thin wrapper around uvicorn. If you touch the file, preserve the stdout
protocol below.

## Responsibilities

- Configure third-party libraries for deterministic, low-noise startup (BLAS
  threads, tokenizers, transformers' advisory warnings).
- Give the packaged backend a TLS trust store (macOS and Linux bundles): when
  `SSL_CERT_FILE` is unset and the default CA file of the bundled OpenSSL does not exist
  (the macOS bundle links psycopg's `libcrypto`, whose default path is a build directory),
  point `SSL_CERT_FILE` at the first existing system CA bundle on Linux (`/etc/ssl/certs/ca-certificates.crt`, `/etc/pki/tls/certs/ca-bundle.crt`, `/etc/ssl/cert.pem`, `/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem`), else at the bundled certifi file (always on macOS), before anything creates an SSL context,
  and log that once at INFO. A `SSL_CERT_FILE` set in the environment (a corporate proxy's CA; one written in a
  `.env` file is read too late) is never replaced, an existing default CA file is kept, and Windows is untouched because Python
  reads the Windows certificate store there. This is what lets the web search tool's
  DuckDuckGo engine verify its connection.
- Force the Windows selector event-loop policy for library compatibility.
- Normalize stdout/stderr to line-buffered mode so lifecycle events flush immediately.
- Detect PyInstaller bundles and relocate runtime data and logs to OS-appropriate,
  user-writable folders.
- Preserve the macOS `~/Library/Application Support/erudi/backend/prod` symlink behaviour.
- Initialize multiprocessing with the `spawn` strategy before importing heavy modules
  (FastAPI and the app) — the MLX children depend on it.
- Launch uvicorn on `127.0.0.1:27182` (scanning 27182-27199 if busy) in a background
  thread, monitor readiness, and emit structured error events for crashes, timeouts, or
  port conflicts.
- Shut down cleanly when the parent process dies, bounded so a quit is a quit.

## Ports

Erudi's canonical port is **27182** — the leading digits of Euler's number *e* (2.7182…),
a wink for an app built for erudites. It is also a safe default on every OS: unassigned
by IANA, below every ephemeral range (Linux 32768-60999, Windows/macOS 49152-65535, plus
the Windows Hyper-V/WSL exclusions inside that range), and clear of the crowded local LLM
defaults (Ollama 11434, LM Studio 1234, vLLM 8000, llama.cpp and Tomcat 8080).

The whole Erudi footprint sits in the 271xx-273xx block:

| Range | Owner |
|---|---|
| 27182-27199 | FastAPI backend (`CANONICAL_PORT` + `PORT_SCAN_COUNT = 18` in `backend/run.py`) |
| 27200-27299 | `llama-server` child process (CPU and CUDA engines) |
| 27300-27399 | `mlx_vlm.server` child process (MLX engine) |

The backend prefers 27182 and scans forward to 27199 on collision, stopping short of
27200 so it can never take a port from an inference pool. The resolved port is announced
in the `starting` and `ready` events, and the renderer uses the announced value — it
never assumes 27182.

Override the port on the command line:

```bash
cd backend && source venv/bin/activate
python run.py --port 8000
```

### `BACKEND_PORT` is development-only

The backend itself never reads `BACKEND_PORT`; it takes `--port`. The variable is read in
two places only:

- `scripts/dev/dev-start.sh`, which uses it to kill whatever is on the port and to launch
  both processes;
- `frontend/src/main.js`, **in development mode only**, where the Electron main process
  assumes the backend is already running and health-checks
  `http://127.0.0.1:${BACKEND_PORT}/erudi/health/` (default 27182).

In a packaged build Electron spawns the backend itself and captures the real port from
the JSON events, so `BACKEND_PORT` has no effect there.

```bash
# Run both on a non-default port in development
BACKEND_PORT=8000 bash scripts/dev/dev-start.sh
```

`BACKEND_PORT` is documented as dev-only in
[`backend/.env.example`](https://github.com/erudi-app/erudi/blob/main/backend/.env.example).

### Checking which port answers

```bash
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/health/
# {"status":"ok","message":"Backend is running","db":"ok"}
```

The trailing slash is required. If the renderer reports
`ERR_CONNECTION_REFUSED` on `/erudi/health/`, read the backend's `ready` event to see the
port it actually bound, and align `BACKEND_PORT` with it.

## Data and log locations

| Mode | Data directory | Log directory |
|------|----------------|---------------|
| Development | `backend/data` | `backend/logs` |
| macOS bundle | `~/Library/Application Support/erudi/backend/prod/data` | `~/Library/Logs/erudi` |
| Windows bundle | `%LOCALAPPDATA%\erudi\backend\prod\data` | `%LOCALAPPDATA%\erudi\logs` |
| Linux bundle | `${XDG_DATA_HOME:-~/.local/share}/erudi/backend/prod/data` | `${XDG_STATE_HOME:-~/.local/state}/erudi/logs` |

`backend/run.py` initializes `src.launcher.runtime_paths` with these directories before
importing the app, so `src/core/config.py` and `src/core/logging.py` adopt them on
import. `ERUDI_DATA_ROOT` overrides the root.

The backend writes `backend.log` inside the log directory (rotating, 10 MB, 10 backups).
See [Logging & Traceability](../logging.md) for the Electron-side log and request-id
correlation.

## Lifecycle events

Every event is one JSON object per line on stdout, with a `ts` field (UTC ISO-8601 with
milliseconds and a `Z` suffix) so it can be correlated with the Electron and backend
logs. The reader must tolerate interleaved non-JSON log lines.

```json
{"event":"starting","arch":"...","mode":"...","data_path":"...","ts":"..."}
{"event":"phase","phase":"preparing_database","ts":"..."}
{"event":"ready","port":27182,"ts":"..."}
{"event":"shutdown","ts":"..."}
{"event":"startup_error","code":"NO_PORT_AVAILABLE","message":"...","ts":"..."}
{"event":"engine_notice","code":"CUDA_DRIVER_TOO_OLD","gpu_name":"...","ts":"..."}
{"event":"catalog_updated","sequence":1790000060,"generated_at":"2026-09-21T14:14:20Z","ts":"..."}
```

### Startup phases

`phase` events report startup progress so the loader can say what is happening. They are
emitted from inside the FastAPI lifespan through `emit_phase`
(`backend/src/launcher/events.py`), which `run.py` injects on `app.state`; under plain
uvicorn they are a no-op.

| Phase | Emitted before |
|---|---|
| `preparing_database` | starting the embedded PostgreSQL cluster (first run pays a one-time `initdb`) |
| `recovering_database` | waiting for a PostgreSQL cluster to finish WAL crash recovery after an unclean shutdown |
| `running_migrations` | the Alembic upgrade to head |
| `loading_catalog` | seeding and reconciling the model catalog from the newest one on this computer, bundled or saved |
| `waiting_previous_session` | sent by the Electron main process, not the backend: the previous backend still holds the data folder (`DATA_DIR_IN_USE`) and main is waiting for it |

Phases are informational. Readiness is the `ready` event or a confirming health check —
never a phase.

### Catalog updated

`catalog_updated` is emitted while the backend serves, when the background refresh has applied a
newer model catalog ([catalog publication](../dev/catalog-publication.md#how-the-app-reads-it)):
its sequence and its date. An open Models page reads its lists again
(`frontend/src/shared/hooks/useCatalogUpdate.js`); nothing else depends on it.

### Engine notice

`engine_notice` is emitted from the lifespan, after the migrations and the catalog, when
the selected engine is `CUDA_Engine` and the pre-flight finds a GPU or a driver below what
the bundled CUDA build needs. It is **not** a startup failure — the backend is healthy and
about to serve — so the frontend holds it until the app is past `ready` and shows it as a
decision, not as an error screen.

```json
{
  "event": "engine_notice",
  "code": "CUDA_DRIVER_TOO_OLD",
  "gpu_name": "NVIDIA GeForce GTX 1080",
  "compute_capability": "6.1",
  "driver_cuda_version": "12.1",
  "required_cuda_version": "12.8",
  "raw": "...",
  "ts": "..."
}
```

| Code | Meaning |
|---|---|
| `CUDA_COMPUTE_CAPABILITY_TOO_LOW` | the card is below compute capability 5.0; no driver fixes it |
| `CUDA_DRIVER_TOO_OLD` | the driver's CUDA version is below what this card needs to run the bundled build |

At most one notice per boot, and none at all when a reading is unavailable. The floors and
where each comes from are in `backend/src/engines/cuda_compatibility.py`; the
per-generation table is in [Hardware Detection](hardware.md).

### Error codes

`startup_error` carries one of:

| Code | Meaning |
|---|---|
| `DATA_DIR_IN_USE` | another backend holds the data folder's lock (the frontend respawns for up to 30 s while the previous backend ends) |
| `NO_PORT_AVAILABLE` | every port in the 27182-27199 scan is busy (transient; the frontend retries) |
| `CRASH_BEFORE_READY` | the server thread exited before binding a port |
| `PORT_TIMEOUT` | the server did not bind within the startup window |
| `IMPORT_ERROR` | the FastAPI application failed to import |
| `DATA_PREP_ERROR` | data directories could not be prepared |
| `UNEXPECTED_ERROR` | unhandled exception in the server thread |
| `POLLING_ERROR` | unhandled exception in the startup polling loop |

A non-zero process exit code also signals a startup failure.

## Shutdown and orphan prevention

A backend that outlives its parent is a stranded process holding a port, a model, and a
database cluster. Two environment variables control the guards, both documented in
`backend/.env.example`:

| Variable | Effect |
|---|---|
| `ERUDI_WATCH_STDIN` | Set to `1` by the Electron main process: the launcher exits on stdin EOF, which is what a dead parent produces. |
| `ERUDI_NO_PARENT_WATCHDOG` | Set to `1` to disable the parent-process watchdog for a deliberately detached run. |

The parent watchdog otherwise polls every couple of seconds. Whichever path triggers the
stop (watchdog, SIGTERM relay, stdin EOF), it goes through `request_shutdown`, which first
interrupts every model download: each transfer stops at its next chunk. It then interrupts
every conversation turn (`src/domains/conversations/turns.py`): the model call of each one
gets the cancellation a Stop delivers, the turn is closed in the thread, the text streamed
so far is saved (the interrupted marker when there was none), and its stream still ends on
`done` with both row ids. Right after, it tells a model load in progress to stop
(`request_load_stop`, `src/engines/base_engine.py`): a turn stopped while its model loads leaves at
once and the load goes on in the background, and a new conversation's title is what loads its
model, so a load would otherwise outlast the turns and hold the drain below. It comes after the
turns, so a turn still waiting for its load ends on the interrupted path, never on a stopped-load
error. From then on no load starts: a title, a compaction or an arena turn that takes the
generation lock afterwards ends at once without loading (a title keeps its default name).
uvicorn's wait for in-flight requests is bounded
(`GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS`, 5 s; a download is a request's background task), then
the lifespan shutdown runs. It interrupts the turns and tells the load to stop again, in that
order (for a shutdown that did not come through `request_shutdown`), then its first step waits, for at most
`CONVERSATION_WORK_STOP_SECONDS` (15 s), for every piece of conversation work to end: a turn
whose request uvicorn cancelled still writes its answer in its `finally`, and uvicorn starts
the lifespan in the same instant as that cancellation. Then the downloads are interrupted
again and their tasks awaited for a few seconds, the stopped model load is awaited
(`LOAD_STOP_TIMEOUT_SECONDS`, 5 s counted from the latest of the shutdown request and the
load's own stop, so this wait overlaps uvicorn's and the drain; its thread terminates the child
it spawned), the inference
child is terminated, the prune of older checkpoints the lifespan cancelled as it began (right
after it told the load to stop) is waited for (`CHECKPOINT_PRUNE_CANCEL_SECONDS`, 2 s counted
from that cancel: the batch in flight rolls back, `docs/guides/conversations.md`, "The thread's
older checkpoints") before the ephemeral conversations are purged and the checkpointer closes,
and the embedded PostgreSQL cluster is stopped. An interrupted download writes nothing more: its
job stays `running` and its partial files stay on disk, and the next start resolves both (a
complete artifact is kept, anything else removed and the job recorded as interrupted by the
shutdown).

The exit itself is bounded. Once the lifespan has stopped its services, the launcher waits
at most `EXIT_GRACE_SECONDS` (2 s) for the server thread, emits `shutdown`, and arms an exit
deadline: if a thread still holds the interpreter's exit `EXIT_GRACE_SECONDS` later (the
exit joins every executor thread, and a transfer parked in a network read is one), the
process logs which threads and ends. The exit deadline is armed before the `shutdown`
event is written: when the parent was killed, stdout is a broken pipe, and an event with
no reader is dropped (said once at INFO), never an error. A shutdown that never reports is
cut off `SHUTDOWN_HARD_LIMIT_SECONDS` (60 s) after the request, logged at ERROR: that last
resort can leave the database unstopped, and the next start then runs a crash recovery. A
server loop that is stuck (a call blocking it) never even starts the lifespan shutdown, which
uvicorn begins at most `GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS` after the request: the lifespan sets
`app.state.services_stopping` as it begins, and when it has not
`LIFESPAN_START_LIMIT_SECONDS` (that timeout plus `LIFESPAN_START_MARGIN_SECONDS`, 8 s) after
the request, the launcher leaves at once, with an ERROR (`The server loop did not start its
shutdown ...`), instead of waiting for the hard limit.
Each step of the lifespan shutdown is guarded, so a step that fails is logged (ERROR, with
its traceback) and the next ones, the PostgreSQL stop above all, still run.

The Electron main process asks the backend to stop (stdin closed; SIGTERM on macOS and
Linux) for a restart (the inference-engine switch, Retry), Clear All Data and a quit, and
kills the process tree only when the backend has not exited
`BACKEND_SHUTDOWN_GRACE_MS` (65 s, `frontend/src/utils/backendShutdown.js`) later: longer
than the backend's own outer bound (the stdin poll, `SHUTDOWN_HARD_LIMIT_SECONDS`, then
`EXIT_GRACE_SECONDS`), so the kill only ever ends a backend that no longer runs its own
shutdown. Every bounded wait of a clean shutdown fits inside the hard limit (the child stops,
`src/core/child_stop.py`, and the deletion of a stopped child's log files, retried for at most
`child_log_discard_seconds` while Windows still holds one, included, and an allowance for the
cluster's own stop). Both sides
are checked against one table, `backend/tests/fixtures/shutdown_budget.json`
(`backend/tests/test_shutdown_budget.py`, `frontend/src/utils/backendShutdown.test.js`).
At a quit the window is hidden at once, before the wait, and a second launch during it shows
nothing; before a quit or Clear All Data the window is told (`backend_stopping`), so it sends
nothing more and announces nothing.

### One backend per data folder

Before anything touches the data folder, the launcher takes an exclusive OS lock on
`<data dir>/backend.lock` (`flock` on macOS and Linux, `msvcrt.locking` on Windows) and
holds it for the life of the process. A second backend on the same folder stops with
`DATA_DIR_IN_USE` before it starts the cluster. The lock is the operating system's, so it
is released however the process ends, and a leftover file never blocks a start; the file
only carries the holder's pid for the message. Instances started with their own
`ERUDI_DATA_ROOT` (the integration tests, a QA run beside the app) each lock their own
folder. A packaged Electron app also holds a single-instance lock: a second launch brings
the running window forward and quits. A dev run (`npm start`) does not take it, since it
shares the lock's key with an installed Erudi and spawns no backend of its own.

Right after a quit the previous backend can still hold the folder for a while (up to about
20 s with a request to drain). The Electron main process waits it out: on
`DATA_DIR_IN_USE` it respawns the backend every 2 s for up to 30 s. Meanwhile it does not
forward that `startup_error` to the window; it sends a `phase` event,
`waiting_previous_session`, and the loader says the previous session is still closing.
The `starting` event of the next backend clears that line. Only when the wait runs out
does the error screen show ("The previous session did not close", with the backend's own
message: which pid holds which folder); without the packaged supervisor (a dev run) the
code goes straight to the error screen. A child main stops itself before it is ready (a
Retry, a quit) settles its start quietly: no ERROR, and no safety-cap failure later. A
quit is marked whether or not a backend runs, so no respawn follows it. The backend writes the refusal at
INFO; main writes one ERROR if the wait runs out. One supervision loop runs at a time
(`frontend/src/utils/backendSupervisor.js`): a Retry supersedes the running loop, and a
quit stands it down before any respawn.

## Usage

- **Development**: `cd backend && source venv/bin/activate && python run.py --port 27182`, with `ERUDI_SESSION_TOKEN` exported (the same value as `npm start`'s: the API refuses every request without it)
- **Bundled build**: PyInstaller executes the same module; no platform-specific launcher
  is required.
- The frontend reads stdout line by line and acts on the JSON events.

### `--build-flags`

`backend --build-flags` (or `python run.py --build-flags`) is a separate mode, never
spawned by Electron. Before anything else of the launcher runs, it prints three
`KEY=value` lines and exits 0, with no JSON event and without touching the data folder:

```text
SMOKE_BUILD=False          # the flag compiled into the PYZ; `missing` in a source tree, or for a copy not loaded from the PYZ
SEAM_LOCK=closed           # smoke_build_enabled(), the lock every inference-mock seam checks (`open` outside a frozen build)
SEAM_MODULES=absent        # src.seams, the package reserved for seam code; or `present:<package>,...`
```

The release and smoke workflows read it on the frozen backend (see `BUILD.md`,
"Smoke builds and release builds").
