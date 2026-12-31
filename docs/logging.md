# 🪵 Logging & Traceability

Erudi writes two log files. Together they let you follow a single user action
from the click in the UI down to the backend work it triggered.

## Log files

| File | Written by | Contents |
|------|------------|----------|
| `backend.log` | Backend (FastAPI process) | Every HTTP request (method, path, status, duration), model generation lifecycle, knowledge-base ingestion phases, RAG searches, and the warnings and failures of the libraries the backend runs on |
| `erudi-backend.log` | Electron main process | Backend stdout/stderr (launcher lifecycle events), every UI interaction from the renderer — clicks, drops, pastes, committed input values — every uncaught renderer error, persisted via IPC, and the window's own console errors and a failed preload script |

### Where to find them

| File | Development | Packaged app |
|------|-------------|--------------|
| `backend.log` | `backend/logs/backend.log` | macOS: `~/Library/Logs/erudi/backend.log` · Windows: `%LOCALAPPDATA%\erudi\logs\backend.log` · Linux: `${XDG_STATE_HOME:-~/.local/state}/erudi/logs/backend.log` |
| `erudi-backend.log` | `backend/logs/erudi-backend.log` | macOS: `~/Library/Logs/erudi/erudi-backend.log` · Windows: `%LOCALAPPDATA%\erudi\logs\erudi-backend.log` · Linux: `${XDG_STATE_HOME:-~/.local/state}/erudi/logs/erudi-backend.log` |

Both files share one folder. The Electron main process writes `erudi-backend.log` from its first line, and creates the folder itself, so the file is there when the backend never starts. When that folder cannot be created or written, the app log goes to the system's temporary directory instead, with a `WARNING` naming the failure; the error screen, Diagnostics and *Open log folder* give the file really written.

With `ERUDI_DATA_ROOT` set, both files are in `<root>/logs/` (and the updater's `main.log` in `<root>/electron/logs/`), so an instance beside the installed app shares no log with it. *Help → Clear All Data* deletes every log above ([privacy.md](privacy.md#what-clear-all-data-removes)).

### Rotation

- `backend.log` rotates at 10 MB and keeps up to 10 previous files (`backend.log.1` … `backend.log.10`).
- `erudi-backend.log` rotates at 10 MB and keeps one previous file, `erudi-backend.old.log`.

### One log per app version

Both files belong to the version of Erudi that is running. The log folders
outlive updates and reinstalls, so at the **first start of another version**
each file is moved into its history before anything is written to it:
`backend.log` becomes `backend.log.1` (the older ones shift up, as in a size
rotation) and `erudi-backend.log` becomes `erudi-backend.old.log`. A restart, or
a reinstall of the same version, keeps the file as it is. The version of the
last start is kept beside each file (`backend.log.version`,
`erudi-backend.log.version`); the backend learns the app version from the
Electron main process (`ERUDI_APP_VERSION`), and a backend started by hand,
without it, never moves its file. A version file that cannot be read as a
version counts as unknown, and the file is moved. Only the installed app that
holds the single-instance lock moves the app log: a second launch, which hands
over to the running app, and a development run (`npm start`) never do.

The first line of a version's file says so: `Diagnostics starts here: … app
version X`. When a file cannot be moved — on Windows, another program holding
it open — the start goes on, that marker line is written into the old file,
followed by a `WARNING` naming the failure, and the Diagnostics page reads only
what follows the last marker. Every start of the backend also writes
`Erudi backend starting, app version X`, so a raw read of a file shows where
each version begins.

All timestamps in both files are UTC, ISO-8601, with milliseconds — so lines
from the two files can be correlated reliably.

## Request-id correlation

Every user interaction in the renderer gets a request id of the form `fe-…`.
The frontend sends it as the `X-Request-ID` header on the resulting API call,
the backend injects the same id into every log line produced while handling
that request, and echoes it back in the response.

One user click therefore leaves this trail:

1. `erudi-backend.log` — the UI event (click, drop, paste, input) with its `fe-…` id.
2. `backend.log` — the HTTP request line and all backend work it triggered (generation, ingestion, RAG search), each line tagged with the same `fe-…` id.

## Log level

The default level is `INFO` everywhere. Set the `ERUDI_LOG_LEVEL` environment
variable to change it — for example `DEBUG` when investigating an issue:

```bash
# Development (backend)
cd backend && ERUDI_LOG_LEVEL=DEBUG python run.py

# Packaged app: set the variable in the environment before launching, e.g. on macOS
ERUDI_LOG_LEVEL=DEBUG open -a Erudi
```

## The Diagnostics page

Neither log file has to be found by hand. The **Diagnostics** page — where the
**Report a bug** entry at the bottom of the sidebar leads — shows the same information the
two files carry, without leaving the app:

- **Your setup**: the Erudi version, the operating system and architecture, the
  selected inference engine, the CPU and GPU (with VRAM and compute capability
  on NVIDIA), the model held in memory, the backend's Python version, and the
  state of the embedded database. The absolute path of both log files is not
  listed on screen — **Open log folder** is how you get to them — but it still
  travels in the copied report below, for whoever triages the issue.
- **Recent errors**: the last 200 records at `WARNING` or above **of the
  version now running** (see [One log per app version](#one-log-per-app-version);
  older versions' records stay in the files), merged from
  three sources and sorted on one timeline — `backend.log`,
  `erudi-backend.log`, and the errors this window caught itself — minus any
  `ERROR`/`CRITICAL` record that merely describes the environment rather than
  Erudi being wrong (a machine with no network, HuggingFace rate-limiting or
  down, the user's disk, port or data folder — see `frontend/src/utils/bugCounter.js`'s
  `isEnvironmental`, applied once in `diagnosticsReport.js` so the list, the
  copied report and the badge below can never disagree). `WARNING` records are
  never filtered this way. Each remaining row shows its timestamp, level,
  source, request id when it has one, and how many times an identical error
  repeated: records with the same source, level and text (and stack, for an
  error this window caught) are one row, dated and identified by their latest
  occurrence. A backend line echoed into the app log is compared without the
  backend's own timestamp and request id, which differ on every occurrence.
  The main process strips the backend's terminal colour codes before echoing
  its output, and reads the level that opens an echoed line in the console's
  spelling (`[WARN]`, `[ERROR]`, `[CRIT]`) or the file's; a level quoted
  further into a line declares nothing.
  Both readers fold repeats before keeping their last 200, so a line written a
  thousand times holds one place, never all of them. When nothing was recorded, the area says so in one line and asks
  nothing — but only when all three sources answered: a source that could not
  be read is reported as missing, never counted as silence.
- **A counter on the bug icon itself**: the sidebar badges the icon with how
  many of those same (already-filtered) records are `ERROR`/`CRITICAL` and
  newer than the later of app launch and the last time this page was opened;
  it reads `9+` past nine and opening the page clears it. Nothing pops up —
  the badge is the entire surface.
- **Open log folder**, which reveals `backend.log` in the file manager.
- **Report a problem**: a button that opens this repository's bug report form
  with the version, operating system, hardware and model already filled in,
  and the contact page for reporters without a GitHub account — both there in
  either state. When there is at least one recent error, a *Copy the full
  report* button also appears; it copies the setup summary above and the error
  list, including the log paths, as plain text to paste into the form's
  **Logs** field. When nothing was recorded there is nothing to copy, so the
  button is not offered.

Three properties of that list are deliberate.

**`INFO` records never appear.** They are the ones that carry conversation
content (see [privacy](privacy.md)), and this page exists to be pasted into a
public issue. The filter is default-exclude in both readers: a record that does
not state a level of `WARNING` or above is dropped, along with its continuation
lines. In `erudi-backend.log` the levelled lines are the renderer's
(`[renderer:<ns>] WARN|ERROR …`, the window's console errors among them as
`[renderer:console] ERROR …`) and the main process's own failures
(`[main] WARN|ERROR …`: a backend that exited, a spawn that failed, a renderer
that crashed); main's lifecycle chatter carries no level and stays out.

**An environmental `ERROR` never appears either.** A no-network HuggingFace
download, a rate-limited or degraded HuggingFace API, a gated repository this
install has no token for, the machine's disk, the app's port or its data folder being taken by
something else — none of these are Erudi getting something wrong, so none of
them belong on a page whose whole point is nudging a real defect toward a
report. The exclusion is one predicate, `isEnvironmental` in
`frontend/src/utils/bugCounter.js`, matched against the error codes and
message shapes the app itself produces for each case (documented inline,
patch by patch). A failed model download names its code in every record of
it (`Download job N failed (code=offline) ...`); its environment codes
(`ENVIRONMENTAL_DOWNLOAD_CODES`, the same list as the backend's
`download_errors.py`) are excluded whatever the interface language. A download
refused before any byte for what the user asked for (`REFUSED_DOWNLOAD_CODES`)
is no failure record at all: `Download job N refused (code=not_runnable) ...`
at INFO, and at WARNING for a repository naming a file outside the model
folder (`HOSTILE_DOWNLOAD_CODES`, `unsafe_file_name`), a hostile-input signal
Diagnostics shows and the bug counter does not count — never a request to Erudi's OWN backend or one of its
inference children, which stays counted no matter how "connection"-shaped its
message reads.

**Each error appears once.** The same failure is legitimately written by more
than one writer, and the merge removes the overlap rather than the writers: an
uncaught renderer error is shown from the app log (the record that survives a
reload), with the session buffer contributing only its repeat count; the app
log's echo of the backend's stdout is dropped when the backend answered, since
`backend.log` holds the same record with its traceback, and kept when it did
not, since it is then the backend's last words.

**The page sends nothing.** It reads `GET /erudi/diagnostics/` over loopback,
reads the app log through the Electron preload bridge, and reads this window's
error buffer from memory. What reaches a bug tracker is what you copy and paste
there yourself. Warnings and errors can still quote a filename or a query, so
the report block says so next to the text.

The page also survives the case it is most needed in. If the backend does not
answer, the backend half of the report is reported as missing rather than
silently left empty, and the app's own version, platform, log path and errors
are still shown — which is usually enough to describe a backend that will not
start.

## The inference child's own log

Inference runs in a child process, and what that child prints is the only
account of a model that would not load or a server that died mid-answer.

`llama-server` (CPU and NVIDIA) is a subprocess whose merged output the backend
drains as it comes: nothing of it is written to a file of its own, and its last
lines travel inside the backend's records.

`mlx_vlm.server` (Apple Silicon) is a *process*, not a subprocess — the backend
has no pipe to it — so the child redirects its own standard output and error,
including everything MLX and Metal write from native code, into a file beside
`backend.log`:

| File | Where |
|------|-------|
| `mlx-child-<port>.log` | Development: `backend/logs/` · Packaged app: next to `backend.log` (the table at the top of this page) |
| `embedder-child-<port>.log` | Same place — the Knowledge Base **embedding child** (#594, ports 27400-27499): a second `mlx_vlm.server` process on Apple Silicon, the bundled CPU `llama-server --embedding` on Windows and Linux (its stdout/stderr redirected there by the backend), captured the same way |

- One file per spawn, named after the port that child serves. The previous
  spawn's file is kept as `mlx-child-<port>.log.1`; older ones are removed, so
  a port never holds more than two.
- Once the live file passes 2 MB it is copied to `.1` and emptied in place, so
  a talkative server cannot fill the disk. In place, because the child is
  writing to that file as it happens.
- Stopping a model — switching to another one, the idle reap, quitting — deletes
  both files. A child that died on its own keeps them: that output is the whole
  account of the death. On Windows a file another process still holds open
  cannot be deleted (a sharing violation, `WinError 32`): the deletion is retried
  for at most 1 s in all, then the file is left in place with one `WARNING`
  naming it (`Could not delete the stopped child's log <file> (...); left in
  place, the next child on this port rolls it`), and the next spawn on that port
  rolls it like any previous file. The stop itself never fails on it. The stop
  ends every process the child started before the deletion runs (on Windows,
  the child's job object, `src/core/child_stop.py`), so a refusal there is a
  transient hold, such as a file scanner reading it. The embedding child follows the same rules with its own
  stop reasons (its fixed 5-minute idle release, the backend's shutdown); the
  backend's record of its death quotes its tail exactly like the chat child's.
- A report quotes only the child it is about. Ports are reused, so a new child
  can inherit the previous one's file as `mlx-child-<port>.log.1`; that older
  file is read only when it belongs to the running child, so two crashes on one
  port never read as one.

The backend quotes the tail of that file in the record it writes when the child
crashes, fails its readiness probe, or is found dead by a later request — so
the child's last words appear on the **Diagnostics** page and in a copied
report, without anyone having to find the file.

A child of either kind that dies during an answer is also what the failed turn's
**Details** names: `<server> child is dead (pid …, port …, exit code …)`, the
line that follows `Agent streaming failed: llm=…` in that record (ahead of the
child's last output), instead of the HTTP error the broken connection raised
(see [When a turn fails](guides/conversations.md#when-a-turn-fails)). When that tail (or the
failure's own message) holds the Metal out-of-memory line, the record is one `WARNING` without
traceback (the app answers with its own curated turn, like the other curated kinds, so no bug
badge), ending with `; Metal out of memory: <the line>`, and the turn is the curated "model too
large for this computer" one, its Details keeping the line. Only what the child wrote since the
turn began counts.

Each model call of a turn writes one `INFO` line to `backend.log`:
`Model call: thread_id=<id> hop=<n> prompt_tokens=<n> completion_tokens=<n>`, from the usage the
server reports with the call. `hop` is the call's ordinal in the turn (the tool round-trips of the
agent loop); `<id>` is the conversation's thread. A call that ends without usage (it failed, was cut or abandoned: the fatal hop of an
out-of-memory) writes, once, `Model call: thread_id=<id> hop=<n> failed est_prompt_tokens=<n>
est_budget_tokens=<n>`, where the counts are the app's own estimates of the request, not a measure:
`est_prompt_tokens` at about 4 characters per token, `est_budget_tokens` as the output budget
counts it (the script weight of each new text, a digit as the loaded model's tokenizer spends it),
tool schemas included in both. The line says `cut` instead of `failed` when the app ended the call
because the model kept writing tool calls. When complete calls remain and run, one `WARNING` from
the chat client before it gives the reason and the counts (`Tool calls of one model call bounded:
reason=... kept=<n> dropped=<n>`, a call counted once, also written when a server that reports its
calls at the end sent more than are kept); a call the model wrote as text and the client read as one
is no degradation: one `INFO` (`Tool call written as text read as a call: model=...`), nor is a shell command
it called as a tool (`Shell command called as a tool read as a bash call: calls=..., model=...`), and the call's
line says `cut` when the client closed the request after `</tool_call>`; when none remains, the turn ends on the loop line and the runner writes
the one `WARNING` (`Agent stopped inside a tool call that never ended: reason=... kept=0
dropped=<n>`). A call the engine rejects on its preflight and the app retries
once is one call and writes the single line of the attempt that answered. The lines carry counts
only, no content and no path; they are one per call, like the `ChatOpenAI built` line of each turn,
and the summary and title clients write none. A memory kept or forgotten is one `INFO` line with
its rule key and its id (`Memory kept: key=memory.global, id=k3f9qz`). **A memory's title, detail,
search and file name reach no log**: the shell writes one line per command, with what it did
to the files and the length of its text, never the text itself (it holds what the command writes: a file, a
memory, a skill), a request to `/erudi/memory/<id>` is logged with `<id>` (`loggable_path`), the
interface's client logs neither its body nor its query, and the interaction tracer names what is
used in a part marked `data-private` by its test id, without its words. A
skill installed, switched, deleted or forced is one `INFO` line with its name, never its description
nor its text. The lines per call are what the prompt size per hop is read from
when a memory problem is measured.

### Inference mocks (smoke builds only)

The end-to-end suite replaces the inference and embedding children, and the published model
catalog, with test doubles in a smoke build (`docs/dev/architecture/engines.md`, "Inference-mock seams"). At boot the
backend writes one line about them, and none when no `ERUDI_MOCK_*` variable is set:

| Line | Level | When |
|------|-------|------|
| `inference mock active: <variables>` | `WARNING` | a seam is armed: the inference children of this run are test doubles |
| `inference mock refused: ERUDI_DATA_ROOT is not set, ignoring <variables>` | `WARNING` | a seam would arm, but a mock never runs without its own data root; the real children run |
| `seam variable set but seam inactive: <variables>` | `INFO` | a variable is set in a build that ignores it (every release) |

The lines name the variables, never their values. An MLX child running a double says so in
its own log (`mlx-child-<port>.log`, `embedder-child-<port>.log`), at `WARNING`.

### The model catalog's refresh

The background refresh of the model catalog writes one `INFO` line when it applies a newer catalog
(`Model catalog refreshed: <sequence>, <date>`), `DEBUG` when there is none, and one line for a
failure however many days it lasts: the next identical one is `DEBUG`. Being offline is `INFO`, a
refused signature or an unusable proxy is a `WARNING`, a database that failed is an `ERROR`. The table of every case is in
[Catalog publication](dev/catalog-publication.md#how-the-app-reads-it). No line carries the address
a transfer was redirected to: GitHub signs it.

## What the libraries say

The backend runs on other people's code, and when that code has something to
report it says so through its own logger: `pgserver` quoting the postmaster's
log after a failed start, Alembic explaining a refused migration, uvicorn's
`Application startup failed`, `huggingface_hub` on a download it had to give
up on.

Those records go to `backend.log` too, in the same format as Erudi's own, so
they appear on the **Diagnostics** page and in a copied report alongside the
app's — a failure whose cause is in a library is no longer a failure with no
explanation.

Four deliberate limits:

- **`WARNING` and above only.** A library's `INFO` (Alembic's per-revision
  lines, transfer progress, uvicorn's startup chatter) reports no defect, is
  never shown on the Diagnostics page, and every line of it shortens the
  history rotation keeps of the records that do matter. `ERUDI_LOG_LEVEL`
  makes *Erudi* more verbose; it does not open this floor.
- **Nothing of it reaches standard output.** Only the file is shared: the
  backend's stdout is the launcher's event channel, and a library writing
  into it would break the app's startup.
- **A database start that succeeds is not an error.** After an unclean
  shutdown, PostgreSQL replays its log before it accepts connections, which
  can outlast `pgserver`'s ten-second start wait. `pgserver` then writes
  `Timeout starting server.` at `ERROR`, and Erudi waits for the recovery to
  finish and joins the server. When that start completes, Erudi's own logger
  writes pgserver's record at `INFO` instead: it stays in `backend.log`, but
  never reaches the Diagnostics page's error list or the copied report. A
  start that really fails still shows pgserver's record at `ERROR`, unchanged.
- **Advice is not an error.** When the Hub answers a request with advice in
  a response header -- such as asking for a `HF_TOKEN` -- `huggingface_hub`
  logs it at `WARNING`. The bridge writes that specific record at `INFO`
  instead: it stays in `backend.log`, and stays off the Diagnostics page. The
  library's own warnings about failed or retried requests keep their level.

## The embedded database's own log

The bundled PostgreSQL writes everything it has to say — WAL replay after an
unclean shutdown, a corrupt page, a full disk, the `FATAL` that stopped a boot
— to a single file inside its data directory:

| File | Where |
|------|-------|
| `log` | Development: `backend/data/postgres/log` · Packaged app: `<data dir>/postgres/log`, beside the cluster (macOS: `~/Library/Application Support/erudi/backend/prod/data/postgres/`) |

Erudi's own records say what the app asked the cluster to do; that file is the
only place the server's answer is written. So when starting or joining the
cluster fails, the backend attaches the last 40 lines this start's attempt
wrote to it (a start that joins a running server quotes nothing written
before it began) to the failure —
they travel inside the single `ERROR` the startup writes to `backend.log`, and
therefore appear on the **Diagnostics** page and in a copied report. Only a
window at the end of the file is read.

PostgreSQL appends to that file and never rotates it. Erudi does, at a start
that launches the server: the file becomes `log.1` (replacing the one before)
and the server writes a fresh `log`. A start that joins a server still running
— one finishing a crash recovery — leaves the file it writes to alone. When
`pgserver` quotes the file after a start that timed out or failed (see
[What the libraries say](#what-the-libraries-say)), it quotes all of it; Erudi
cuts that record down to the lines written since this start began, whichever
level it is then written at, so a recovery never replays days of earlier
starts.

PostgreSQL writes the statement that failed into that log, and exactly one
statement in Erudi carries a secret — the one that sets the database password
at every start. That statement is excluded from the server's log for as long as
it runs, and any password literal quoted from the file is replaced by
`[redacted]` before it can reach a record. Two layers, because a password must
not depend on one setting being right.

## Uncaught errors in the app window

An exception that escapes a React render, an uncaught `window.onerror`, and an
unhandled promise rejection are all recorded: they go to `erudi-backend.log`
under the namespace `renderer:uncaught` and into the session buffer the
Diagnostics page reads (which shows the file record once, with the buffer's
repeat count). Identical errors are counted rather than logged again, so a
render loop costs one line and a repeat count instead of filling the file.
A render that throws replaces the screen with a recoverable page carrying the
error, a *Reload* button and the same report block.

The window's console is recorded too, for what happens before any of that is
in place. A window that stays empty usually says why only there: a bundle
that fails to parse, a module that throws while it is evaluated (before the
capture is installed), a script the Content Security Policy refuses. The main
process writes each console message at level error as
`[renderer:console] ERROR <message> (<file>:<line>)`, and a preload script
that fails as `[main] ERROR The window's preload script failed: <file>` with
its stack (`frontend/src/utils/rendererConsole.js`). Every file URL and
absolute path in either record, in the message as in its source, is reduced
to its file name: a packaged app's folders carry the user's name, and these
records are meant to be pasted into a public issue. Each distinct console
error is written once, and after 100 of them one `WARN` line says the rest
are not. A failure is still recorded once:

- the renderer logger's own lines (`[<namespace>] …`) are left to the bridge,
  which already writes them; once the preload has failed the bridge is
  missing, so they are written here instead, an uncaught error the capture
  recorded included, until a bridge message comes from the window after all
  (a preload that failed after it exposed the bridge);
- the capture marks the uncaught error or rejection it records as handled,
  so Chromium prints no `Uncaught …` line of its own for it;
- the root is created without React's console report of an error
  `AppErrorBoundary` caught, which the boundary records; another boundary's
  error is printed as React prints it in production, and written here;
- Electron's own messages (a source under `node:electron/` or
  `electron/js2c/`) are left out: the one an app meets, "Unable to load
  preload script" and its error, is the preload record above;
- the policy's refusal of a remote image (`Loading the image '…`) is by
  design and is not written.

A failed request (a 4xx answer, a refused connection) prints nothing the main
process receives, and neither does a missing bundle. A window that mounts
nothing without any error says nothing here: the launch check of the packaged
app in CI reads the window itself and fails when its `#root` stays empty or
holds the app's error page (`scripts/ci/launch_packaged_app.py`,
[frontend/e2e/README.md](https://github.com/erudi-app/erudi/blob/main/frontend/e2e/README.md)).

## Logging rules

The Diagnostics page is only as truthful as the records underneath it. Every
place where something can go wrong — an `except` block, a `.catch(...)`, a
child-process exit, a timeout, a retry, a fallback, a global handler — follows
these rules, in both processes.

### Level

- **`ERROR`** — the operation the user or the app needed did not happen: a
  request ended in 5xx, an inference child died or never became ready, a
  download or an ingestion failed, the database or a migration failed, a
  background task died, the backend or the renderer crashed. The record
  always carries the exception: `logger.error(..., exc_info=True)` or
  `logger.exception(...)` in Python, the error object (its stack) in JS.
- **`WARNING`** — the app recovered or degraded on its own, and a maintainer
  would want to know: a retry that succeeded after failures, a fallback that
  was taken (the other `llama-server` flavour, the processor because NVML sees
  no GPU, a default title, an answer without its knowledge-base excerpts), a
  file skipped, an invalid value replaced by a default, a child that printed
  something alarming but kept running, a probe that timed out once. A file
  of the user's that is not what its extension says (a text renamed `.docx`,
  a PDF locked by a password) is a skipped file: the extractor raises
  `UnreadableDocumentException`, and the Knowledge Base job or the attachment
  reader writes one `WARNING` line naming the file and the parser's verdict,
  without a traceback. The verdict is taken from the parsers' own exceptions,
  with two accepted approximations: a pypdf `PdfReadError` raised while a
  page is extracted, and a `KeyError` python-docx or openpyxl raises while
  opening the package, count as the file's fault even in the rare case where
  the library is. So is a
  curated failed turn (a prompt that does not fit the window, a model that
  did not start answering in time or went silent mid-answer): the runner flags it
  `curated: true`, the stream's `error` event carries the flag and the page
  logs it at `WARNING`, so it does not badge the bug icon. A generic failure
  (and a model that fails to load) is an `ERROR`.
- **`INFO`** — the expected outcomes of user actions and the normal
  lifecycle. A 4xx that the client asked for — a model deleted a moment ago
  (404), a guarded delete (409), a rejected input (422) — is one of them: it is
  not a defect, and it must not fill a page meant for bug reports. The backend
  logs it at `INFO` in the request's record, and the API client logs the same
  status at `info` on its side. So is a Knowledge Base job that indexed
  nothing because of the user's files alone (scans, empty or invalid files,
  each already named at its own level): the job fails for the user to see,
  the task boundary writes one `INFO` line, and the renderer logs the failure
  at `warn`. When one of the job's files failed for an internal cause, that
  file's own record is the `ERROR` with the traceback, and the job's outcome
  is an `ERROR` without one (one traceback per failure). A file whose bytes
  cannot be read when the job starts (moved, deleted, a denied read, or a
  wrong path from the app: they look the same) is such a `failed` file, at
  `ERROR`.
- Nothing that indicates a defect is logged at `INFO`/`DEBUG` or not at all.

### One record per failure

A failed request has exactly one record, written where the exception is
handled, never where it is raised: the handler for `AppBaseException`
(`backend/src/core/exceptions.py`) writes the method, path, status, Erudi code,
message and the trace the raiser attached, at the level of the status; the
fallback handler for anything else writes the traceback at `ERROR`, for a crash
inside a streaming body too. Constructing an exception logs nothing, so an
exception that is caught and recovered from leaves no record, and a repository
or an endpoint does not log before raising. An `except` that recovers logs its
own outcome, at the level of what it did.

A background task nobody awaits (`BackgroundTasks`, `asyncio.create_task`, a
thread) writes its own record at its boundary, with the traceback: that
record is the only trace of its death. A task created with `create_task` has a
done callback for the same reason.

### Content

A record says what failed, on what, and why: the model id, path, port, request
id, exit code or HTTP status, and the exception with its traceback when it was
unexpected. Huge payloads are truncated, and a `data:<mime>;base64,` URL (an image the
model could not decode quotes it back in its error) is cut to
`data:<mime>;base64,<N chars>` (parameters such as `;charset=` kept) in the
message and the traceback, by a filter on both handlers (`DataUrlFilter`, also
on what `RootFileBridge` forwards and on uvicorn's own handlers, attached in
`run.py`: `uvicorn.error` writes to stderr, not through ours). The MLX child
log (`mlx-child-<port>.log`) gets the same reduction from a log-record factory
the child installs before mlx-vlm configures its handlers
(`install_data_url_record_factory`), since mlx-vlm quotes the whole URL in its
"Failed to load image" error. Secrets never reach a line: the
`HF_TOKEN`, the key of a cloud provider (its SDK's errors carry the request, so they are replaced by
`CloudCallException` before anything logs them, and the renderer logs no body of a
`/providers/` request), the `--api-key` minted for `llama-server`, the local API's session
token (`ERUDI_SESSION_TOKEN`, the `X-Erudi-Session` header: a refused request's
`INFO` record names its code, `SESSION_TOKEN_REQUIRED`, `SESSION_TOKEN_INVALID`
or `SESSION_TOKEN_NOT_CONFIGURED`, never a value), database URLs with a
password, `Authorization` headers; argv, headers and environment blocks are
not logged. A request's path is the client's text (any web page can send
one to the loopback API): every record that names it writes it on one line,
its line-breaking characters percent-encoded (`%0A`), and cut past 512
characters (`loggable_path`, `src/core/logging.py`), so a request cannot
write a record of its own.

### Silence

No `except Exception: pass`, `except: return None`, `.catch(() => {})` or empty
`catch {}` without a comment saying why the failure is genuinely irrelevant. A
silent branch that would hide a real failure gets a record at the level above.

### Process boundaries

A parent logs the failures of its children. The backend logs an inference
child that exits with its pid, port, exit code and the tail of its output
(`llama-server` is drained by `ChildOutputDrainer`; `mlx_vlm.server` captures
itself — see [The inference child's own log](#the-inference-childs-own-log)).
The Electron main process logs the
backend's exit (`ERROR` unless main asked it to stop), a spawn that failed,
every `startup_error` it receives, and what no `catch` sees: an uncaught
exception or unhandled rejection in the main process, a renderer or Chromium
child process that is gone, a window that stops responding, a preload script
that fails, and the window's console errors. The backend
launcher (`backend/run.py`) writes every `startup_error` it emits to
`backend.log` with its traceback, and the lifespan logs a failed startup
before it propagates, because uvicorn reports it on stderr only.

## First requests that stall at startup

When the window's first requests to the backend take seconds to start, the
backend's own log shows nothing wrong: it answers as soon as a request reaches
it. Quit the running Erudi first (a second launch hands over to the running
instance and quits, so the flag would never reach it), then launch the app with
Chromium's network log:

```bash
# macOS
/Applications/Erudi.app/Contents/MacOS/Erudi --log-net-log=/tmp/erudi-netlog.json
```

```powershell
# Windows (the installer puts Erudi in the user's profile)
& "$env:LOCALAPPDATA\Programs\Erudi\Erudi.exe" --log-net-log="$env:TEMP\erudi-netlog.json"
```

Open the file in the [NetLog viewer](https://netlog-viewer.appspot.com/) and look
at the phase that holds each request: `PROXY_RESOLUTION_SERVICE` (waiting for the
system proxy configuration), `HTTP_CACHE`, or a socket-pool wait such as
`SOCKET_POOL_STALLED_MAX_SOCKETS_PER_GROUP` (Chromium opens at most 6 sockets per
host). The API client records `duration_ms` for each of its requests in
`erudi-backend.log`, which tells which requests to look for.

## A slow Knowledge Base job

Every Knowledge Base job ends with one `INFO` line, after its outcome line,
that says where its time went:

```
KB job 7 timings: total_ms=4720 spawn_ms=4712 read_ms=1 chunk_ms=745 tokenizer_ms=744 embed_ms=3980 db_ms=14
```

- `spawn_ms` — starting the embedding child (process start, model load, the
  two-stage probe), about 0 when it was already running. It runs on its own
  thread beside the job, from the moment the job's first file has been read
  and holds text to index: `none` when no file held any (duplicates, images,
  scans, empty or invalid files), `running` when the job ended first, and
  `spawn_error=<type>` beside it when the start failed. That failure has one
  record: the `ERROR` of the file that needed the child when the job's
  embedding was waiting for the start (no second spawn); when the start
  failed before the job needed the child, the job spawns again and logs the
  first failure as one `WARNING` (`KB job N: the embedding child failed to
  start beside the job and started on a second try: ...`) if that works, or
  the file's `ERROR` for the second failure if it does not.
- `read_ms` — extracting the files; `chunk_ms` — chunking them, which includes
  `tokenizer_ms`, the e5 tokenizer's load (0 when it was already loaded). The
  tokenizer is released 60 seconds after its last use (`e5 tokenizer released
  after 60 s unused`), so a job started more than a minute after the previous
  one's end loads it again. When the tokenizer was released mid-job and the
  input bound reloads it during the embedding, that load lands in
  `tokenizer_ms` and in `embed_ms` instead. The rest of `chunk_ms` is the
  splitting, plus, on the first job after a start, the import of the text
  splitters (`langchain_text_splitters`). That import tries `transformers`,
  which the Windows and Linux builds do not ship and which, on macOS, the MLX
  engine has usually imported already. What the first job's import costs on an
  installed Windows or Linux app is checked in QA (`QA-SCENARIOS.md`: the
  first Knowledge Base job after a start).
- `embed_ms` — the embedding requests, including the wait for the child when
  it was not ready yet; `db_ms` — the vector store's writes.

On the first job after a start, `spawn_ms` and the first file's chunking
(`tokenizer_ms` included) are paid at the same time, so `total_ms` is below
`spawn_ms + chunk_ms`. Only the first file's reading comes before the start
(tens of milliseconds for a text, Word or small PDF file). The lines that
describe each step (`Embedding child ready: ... ready in`, `Document chunked`,
`Embedded batch via child`, `KB chunks added`) are still written.

## A backend stopped during an answer

Switching the inference engine, Retry, Clear All Data and a quit stop the
backend; an answer being written then ends like a Stop, saved, before the
backend stops anything it writes to (`docs/guides/backend-run.md`, "Shutdown
and orphan prevention"). In `backend.log`, in order:

```
Interrupting 1 conversation turn(s): the backend is stopping
Turn of conversation 12 interrupted: the backend is stopping
Query completed for conversation 12: duration_ms=... response_chars=...
==== Shutting down... ====
Stopping the embedded PostgreSQL cluster (data_dir=...)
Embedded PostgreSQL stopped
```

- The first two are `INFO`: a stop the app asked for is no defect. When the
  lifespan starts while conversation work still runs (a title, a compaction,
  or a turn whose request uvicorn cancelled past its own timeout), one `INFO`
  line says it waits (`Waiting for N piece(s) of conversation work to end
  before stopping the services`), and a `WARNING` says what it left after 15 s
  (`N piece(s) of conversation work still running 15 s after the shutdown
  began; stopping without them (what they still write may be lost)`).
- A turn asked for while the backend stops is refused before it writes
  anything: `Query refused: the backend is stopping (conversation N)`, at
  `INFO`.
- The renderer writes `Answer of conversation N cut by a backend restart: kept
  as interrupted` (`info`) for a stream the restart still cut after its
  question was saved. When the new backend has no answer row for it, the turn
  shows the lost connection after all and the renderer writes the
  `Streaming error during response generation` `error` it would have written.
- On a quit or a Clear All Data, main tells the window before it stops the
  backend (`backend_stopping`). A request of the window that gets no answer
  from then on (refused, cut or timed out: the page reading a conversation
  again after its answer ended, a poll) is written at `info`, both its
  `api.failure` record and the record of the caller that logs the error it
  caught, and the API client does not retry it
  (`frontend/src/utils/backendStopping.js`). Diagnostics shows none of them. A
  status the backend answered keeps its level, and so does every failure while
  the app runs, a backend restart included. A streamed body cut by the stop
  (a title) is a request with no answer too. A backend that
  says it is ready ends this.
- An unhandled rejection or an uncaught error stays an `ERROR` even when what
  was thrown is such a failure: nothing caught it, which is a defect of its own
  (`frontend/src/utils/errorCapture.js` records its message and stack).
- A server loop too stuck to begin the lifespan shutdown is given up 8 s after
  the request: `The server loop did not start its shutdown 8s after it was
  requested (it is stuck); exiting without it ...`, an `ERROR` (the database
  was not stopped).
- A next start that logs `Postgres crash recovery finished after ...`, or a
  `Shutting down` without `Embedded PostgreSQL stopped` before it, means the
  previous backend did not finish its shutdown: the Electron log says whether
  it was killed (`exited with code ..., signal ... (stop requested)` long after
  `Stopping backend process...` or `Renderer requested a backend restart.`).

## Messages that slip into an answer

A message sent while an answer is written slips into it at its next tool step
(`docs/guides/conversations.md`, "Messages that slip into the answer"). In
`backend.log`:

| Line | Level | When |
|------|-------|------|
| `Queued message(s) slipped into the answer: conversation=N, count=K of M` | `INFO` | a tool boundary took K of the M messages it read (the first one edited or removed since stops the take) |
| `Mid-turn read of conversation N skipped: the database was busy (...)` / `Mid-turn take of ...` | `INFO` | the drain's connection, or a queue row's lock, was still busy after 2 s: nothing was taken, the next boundary tries again |
| `Mid-turn read of conversation N failed; its queued messages stay queued` / `Mid-turn take of ...` | `WARNING` | any other failure, with its traceback: the messages stay queued and run as their own turns |
| `A queued message does not fit the context window on its own (prompt_tokens=..., context_tokens=...): it stays queued for its own turn, with the K after it` | `INFO` | that message waits for its own turn, which refuses it (`Agent turn refused before generation: kind=message_too_long`, `WARNING`) |
| `A queued message of conversation N could not be prepared to slip into the answer; it stays queued` | `WARNING` | reading its documents or images failed, with the traceback: once per message and per turn, each later tool step trying it again in silence (`DEBUG`) |
| `Slipped message: an image was not read again (missing)` | `INFO` | an image of a slipped message could not be read: its row's trace names it |

## Tracing a bug (QA recipe)

1. Reproduce the problem and note the time (remember: logs are in UTC).
2. Grab both files from the locations above.
3. In `erudi-backend.log`, find the UI event at that time and copy its `fe-…` request id. *Diagnostics → Open log folder* takes you there.
4. Grep `backend.log` for that id — every backend line for that action carries it:

```bash
grep "fe-abc123" backend.log
```

> ⚠️ **Privacy** — logs include conversation and message content as well as
> document names. Review and redact them before sharing publicly, for example
> when attaching them to a GitHub issue.
