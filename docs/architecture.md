# Architecture

Technical architecture of Erudi: layering, multi-engine inference, startup sequence,
storage, and the main request flows.

## Overview

The backend is a FastAPI application organised by business domain. Each domain owns its
HTTP surface, its business logic, and its data access; infrastructure concerns (engines,
database, ingestion, launcher) live outside the domains.

```text
┌─────────────────────────────────────────────────────────────────┐
│ Frontend (Electron + React + Tailwind)                          │
│  - Contexts: KnowledgeBase, DownloadModal                       │
│  - services/api/client.js (retry, timeout, X-Request-ID,        │
│    X-Erudi-Session: the launch's session token)                 │
└────────────────┬────────────────────────────────────────────────┘
                 │ HTTP on 127.0.0.1:27182, all routes under /erudi
┌────────────────▼────────────────────────────────────────────────┐
│ Backend FastAPI                                                 │
│ ┌─────────────────────────────────────────────────────────────┐ │
│ │ endpoints.py — routes, Pydantic schemas, dependencies       │ │
│ ├─────────────────────────────────────────────────────────────┤ │
│ │ services.py — business logic, orchestration                 │ │
│ ├─────────────────────────────────────────────────────────────┤ │
│ │ repository.py — data access                                 │ │
│ ├─────────────────────────────────────────────────────────────┤ │
│ │ entities/*.py — SQLAlchemy models                           │ │
│ └─────────────────────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────────────────────┤
│ Infrastructure                                                  │
│  - engines/    MLX / CUDA / CPU behind BaseEngine               │
│  - agents/     LangChain agent runner + LangGraph checkpointer  │
│  - ingestion/  document reader, chunking, embeddings, vectors   │
│  - database/   embedded PostgreSQL + pgvector, seeding          │
│  - launcher/   runtime paths, Postgres runtime, DB watchdog     │
└─────────────────────────────────────────────────────────────────┘
```

## Domains

Routers are mounted under the `/erudi` prefix in `register_routers`
(`backend/src/core/api.py`): `llms`, `hardware`, `knowledge_base`,
`conversations`, `health`, `startup`, `user_settings`, `permissions`, `memory`, `mcp`, `secrets`.

### 1. Conversations

- **Responsibility**: chat sessions, streaming generation, message persistence
- **Endpoints**: `POST /erudi/conversations/`, `GET /erudi/conversations/`,
  `POST /erudi/conversations/{id}/query` (`regenerate: true` answers the named message again,
  rebuilt from its stored row, once it and everything after it left both stores),
  `PATCH /erudi/conversations/{id}`,
  `GET /erudi/conversations/{id}/fetch_messages`,
  `POST /erudi/conversations/{id}/generate_title`,
  `POST /erudi/conversations/{id}/compact`, `GET /erudi/conversations/{id}/context`,
  `POST /erudi/conversations/{id}/turns/{client_turn_id}/retract` (take the last turn back from
  both stores, in an exclusive section of the conversation),
  `POST /erudi/conversations/star_message` and `/unstar_message`; the queue mirror:
  `POST` / `GET /erudi/conversations/{id}/queue`, `PATCH` / `DELETE
  /erudi/conversations/queue/{queue_id}`, `POST /erudi/conversations/queue/settle`; the
  permissions of the agent's tools: `GET` / `PUT /erudi/conversations/{id}/permissions`,
  `POST /erudi/conversations/{id}/approvals/{approval_id}` (answer an approval card and resume
  the paused turn) and `.../stop`, with the global ones on `GET` / `PUT /erudi/permissions/`;
  the notes of a conversation are on `/erudi/memory`, with `conversation_id`; the
  cloud providers and their models are on `/erudi/providers`
  ([Cloud providers](guides/providers.md))
- **Entities**: `Conversation`, `Message`, `ConversationQueueItem`, `PermissionRule`,
  `ToolApproval`
- **Permissions of the agent's tools**: every tool call of a conversation turn is decided by
  the conversation's mode and the tool's rule; a call the rules ask about pauses the turn on an
  approval card (a LangGraph interrupt, its calls in `tool_approvals`), whose answer resumes it,
  and every gesture that writes to the thread while it waits refuses it first (see
  [Permissions of the tools](guides/permissions.md))
- **Queued messages**: the renderer owns the queue of the messages sent while an answer is
  being written and mirrors it in `conversation_queue`; a query carrying a `queue_id` deletes its
  row in the transaction that writes the question, and the settle the renderer asks for at every
  boot and reload puts the rest back as plain sent messages, running nothing (see
  [Queued messages](guides/conversations.md#queued-messages)); at each tool step of an
  answer, the messages sent while it is written slip into it, each one a user row and a
  message of its own in the thread (`mid_turn.py`, see
  [Messages that slip into the answer](guides/conversations.md#messages-that-slip-into-the-answer))
- **Conversation state**: held by the LangGraph checkpointer, not rebuilt from the
  message table; older turns are compacted by a summarization middleware when the
  conversation reaches its compaction threshold (a share of the working context
  window, 50-90 %, 80 % by default; the window is the smaller of the allocated
  window and the Apple-Silicon memory ceiling; see the
  [Conversations guide](guides/conversations.md)); the thread shows each compaction
  while it runs and marks where it took over (`compaction` events)
- [Reference](reference/conversations.md)

### 2. LLMs

- **Responsibility**: catalog, downloads, deletion, KB assistant binding
- **Endpoints**: `GET /erudi/llms/`, `GET /erudi/llms/search?name=`,
  `GET /erudi/llms/search/huggingface`, `POST /erudi/llms/{llm_id}/download`,
  `POST /erudi/llms/download/huggingface`, the `downloads/*` job routes,
  `GET|POST /erudi/llms/{llm_id}/update` (an installed model's newer release: preview, start; see
  [Updating a model](guides/llms.md#updating-a-model)),
  `DELETE /erudi/llms/{id}`, `GET /erudi/llms/{llm_id}/dependents`,
  `POST /erudi/llms/{assistant_id}/rebind`,
  `GET|PUT /erudi/llms/{llm_id}/conversation_defaults` (the conversation values saved for a
  model with `/config global`, read by conversation creation and the model switch),
  `GET /erudi/llms/loaded` and `POST /erudi/llms/loaded/unload` (the model in memory and the
  Unload button of the conversation settings window),
  `GET /erudi/llms/generation/status` (who holds the generation lock and how many wait)
- **Entities**: `Llm`, `DownloadJob`, `ModelDefaults`
- **Features**: Hugging Face integration, download of pre-built quants only, KB attachment
- [Reference](reference/llms.md)

### 3. Knowledge Base

- **Responsibility**: document ingestion and hybrid retrieval
- **Endpoints**: `POST /erudi/knowledge_base/create`,
  `GET /erudi/knowledge_base/{llm_id}/status`,
  `GET|POST /erudi/knowledge_base/embedding-model/status|download`, `GET|DELETE /erudi/knowledge_base/embedding-model`
- **Entities**: `KnowledgeBase`, `KnowledgeDocument`, `KBJob`; chunks live in the
  `rag.kb_chunks` table
- **Formats**: `.pdf`, `.docx`, `.xlsx`, `.csv`, `.txt`, `.md`. Images are accepted and
  recorded as `pending_vision` — no OCR tier is bundled
- **Deletion**: there is no KB delete route; a KB assistant is removed through
  `DELETE /erudi/llms/{llm_id}`
- [Reference](reference/knowledge_base.md)

### 4. Hardware

- **Responsibility**: hardware profiling and performance scoring
- **Endpoints**: `GET /erudi/hardware/app_startup`, `GET /erudi/hardware/detailed`,
  `POST /erudi/hardware/refresh`
- **Entities**: `HardwareProfile`
- [Reference](reference/hardware.md) · [Hardware guide](guides/hardware.md)

### 5. Startup and user settings

- `GET /erudi/startup/welcome-popup` drives first-run UI state (`StartupVariables`).
- `GET /erudi/startup/install_state` reports, read-only, whether the database
  holds a conversation, a knowledge base or a downloaded model; the renderer
  uses it to tell an updated install from a fresh one at the first launch of a
  version.
- `GET|PUT /erudi/user_settings/` reads and writes the UI language, the global
  web-search default, the three update switches (check, download, install),
  the default reasoning effort, the default compaction threshold, the idle
  unload delay and the system notifications switch (`UserSettings`).
  See [Internationalization](i18n.md).
- `/erudi/mcp/servers` and `/erudi/mcp/conversations/{id}` hold the MCP servers, their tools and
  their switches ([External tools](guides/mcp.md)); no answer carries a key.
- `DELETE /erudi/secrets/` deletes every key of this data folder: what Clear All Data asks before
  it stops the backend.
- Connectivity for the status pill is read in the renderer from `navigator.onLine`
  and the `online` / `offline` events, corrected by requests that fail on the wire
  (`frontend/src/utils/networkStatus.js`). No request is made to answer it.

## The app window (Electron main process)

The main process (`frontend/src/main.js`) creates one window. Its session
connects directly (`session.setProxy({ mode: "direct" })`, applied before the
window loads): the renderer only talks to the loopback backend, and Chromium
holds a request until the system proxy configuration (PAC/WPAD) is ready, loopback
included. Updates are unaffected: electron-updater downloads through its own
`electron-updater` session and keeps the system proxy. The window does not clear
the HTTP cache when it opens (the packaged app loads `file://`); only Clear All
Data does. See [Logging](logging.md) for diagnosing a startup whose first
requests stall.

The renderer reaches the main process only through the bridges `preload.js`
exposes with `contextBridge` (`backendAPI`, `updaterAPI`, `languageAPI`,
`exportAPI`, `attentionAPI`, ...). `attentionAPI` carries the system
notifications and the OS badge of answers that end out of sight:
`answerEnded({target, title, excerpt, outcome, displayed})`,
`setUnseen(targets)` and `setNotificationsEnabled(enabled)` go to main
(`attention:*` channels, accepted from the app window's main frame only);
main keeps the target of a clicked notification and says so
(`attention-event`, heard through `onOpen(callback)`); the renderer takes it
with `takePendingOpen()`, then and whenever its bridge mounts, so a click that
lands on the loading screen, or that opened a new window, is not lost. A target
is `{source, key}` (`{source: "conversation", key: "7"}`); main never reads
anything else from it. Main applies the quiet rule against
the window (displayed, visible, not minimized, focused), keeps every
notification it shows referenced until it is replaced, withdrawn or clicked,
and sets the badge (`frontend/src/utils/attentionNotifier.js`). On Windows the
packaged app calls `app.setAppUserModelId("com.erudi.app")` before it is
ready, the identifier the NSIS installer writes on its shortcuts: without it
the toasts do not show. See
[Conversations](guides/conversations.md#when-an-answer-ends-out-of-sight).

## Multi-engine architecture

### The uniform "subprocess + OpenAI-compatible HTTP" pattern

The three inference engines follow the **same pattern**: they spawn an
OpenAI-compatible HTTP server in a child process and talk to it over SSE at
`http://127.0.0.1:<port>/v1/chat/completions`. That uniformity is what lets the agent
layer address all three through a single `ChatOpenAI(base_url=...)` client, with no
per-backend code.

```text
            ┌───────────────────────────────────┐
            │ FastAPI backend (parent process)  │
            │   src/engines/<engine>.py         │
            │      └─ requests.post(stream=True)│
            └────────────────┬──────────────────┘
                             │  HTTP SSE
                             ▼
            ┌───────────────────────────────────┐
            │ OpenAI-compatible HTTP server     │
            │   /v1/chat/completions  /health   │
            │   (child process)                 │
            └───────────────────────────────────┘
```

How the child is launched differs:

- **CPU/CUDA**: `subprocess.Popen([llama-server, ...])` — a native binary at
  `backend/artifacts/llama-cpp/<cpu|cuda>/bin/llama-server`.
- **MLX**: `multiprocessing.Process(target=run_mlx_vlm_server, args=(argv,))`. There is
  no native binary on the MLX side, and a PyInstaller frozen build has no Python
  interpreter at `sys.executable` to pass `-m` to, so the process is spawned with
  `mp.spawn` (configured in `backend/run.py` via `mp.freeze_support()` and
  `set_start_method("spawn", force=True)`), which re-executes the launcher in child mode.

Shared lifecycle (port pick, two-stage `/health` + chat-ping probe, atexit storage,
last-used stamp for the idle cleanup, kwarg translation) lives in `BaseChatServerEngine`;
`BaseLlamaCppEngine` factors what is specific to `llama-server`. The SSE stream itself is
read by `ChatOpenAI` (`Erudi_Chat_OpenAI`, built by `src/agents/model_factory.py`).
See [Engines Architecture](dev/architecture/engines.md).

### Available engines

| Engine | Platform | Inference backend | Child launch | Port pool |
|---|---|---|---|---|
| **MLX_Engine** | macOS 14+ Apple Silicon | `mlx_vlm.server` | `mp.Process` | 27300-27399 |
| **CUDA_Engine** | Windows / Linux + NVIDIA | `llama-server` (CUDA build) | `subprocess.Popen` | 27200-27299 |
| **CPU_Engine** | Windows / Linux | `llama-server` (CPU build) | `subprocess.Popen` | 27200-27299 |

The FastAPI backend itself binds 27182 and scans 27182-27199, stopping short of 27200 so
the launcher and the inference pools can never fight over a port. Erudi's whole port
footprint is 271xx-273xx. See [Backend Launcher](guides/backend-run.md).

### Automatic selection

At startup the engine class is selected by `BaseEngine.get_engine()`
(`backend/src/engines/base_engine.py`):

1. **macOS ARM** (`platform.system() == "Darwin"` and `"arm" in platform.machine()`) → `MLX_Engine`
2. **Linux/Windows with an NVIDIA GPU** (`pynvml.nvmlDeviceGetCount() > 0`) → `CUDA_Engine`
3. **Otherwise** → `CPU_Engine`

`ERUDI_FORCE_CPU=1` short-circuits detection entirely and returns `CPU_Engine`.

Detection is not the last word. Once the schema is migrated, the lifespan reads
`user_settings.inference_backend` and replaces `CUDA_Engine` with `CPU_Engine` when the
user pinned the processor — safe because both carry `FORMAT_TAG = "gguf"`, so the catalog
is identical either way. On the engine that actually wins, a CUDA pre-flight compares the
GPU's compute capability and the driver's CUDA version to the floors of the bundled build
(`src/engines/cuda_compatibility.py`) and emits an `engine_notice` event when the machine
cannot run it. The event is a proposal, never an action. See
[Hardware Detection](guides/hardware.md).

Engines are never instantiated: they expose classmethods only, and the selected class is
stored on `src.core.config.LLM_Engine`.

## Agent layer (`src/agents`)

Tool calls are decided by the conversation's permissions
([Permissions](guides/permissions.md)); the shell (`src/shell`, [The agent's
shell](guides/shell.md)) runs each command on a mirror of the conversation's work folder,
or of the folder the user chose for it (where a command that only reads runs on the folder
itself, mounted read-only), kept in the agent's home, and applies only its measured effects, journaled, what it destroys or
replaces going to the Trash (except a write that keeps the file on a hard-link mirror, and the
fallback mode, which runs on the folder itself). What the agent remembers (`src/memory`, [The
agent's memory](guides/memory.md)) is files of the agent's home: their titles end the system prompt
of a turn that carries the shell, their details are read there, and three commands of the shell
change them under the same decision. So are the skills (`src/skills`, [Skills](guides/skills.md)): their
names and descriptions go in the prompt, each one in use is a read-only folder of the shell, and
installing one always asks.

Every turn runs through one streaming primitive, `AgentRunner`
(`backend/src/agents/runner.py`), built on LangChain's `create_agent`. An
[Arena](guides/conversations.md#the-arena) panel is an ephemeral conversation, so its turns are these:

- **Conversations** run with a `thread_id`, summarization enabled, and the LangGraph
  checkpointer, so history is restored from the checkpointer (only the new message is
  sent) and older turns are summarized in the agent state. Compaction fires on token
  pressure alone (the conversation's compaction threshold, 80 % of the working window by
  default), keeps a token budget of that window, and
  caps its summary; only when no window is known does a message count (20 messages,
  keep the last 10) stand in (see the [Conversations guide](guides/conversations.md)). On Apple Silicon,
  when the memory ceiling is smaller than the model's trained window, the inference
  child itself enforces it (see [Engines](dev/architecture/engines.md#context-windows));
  on the CPU engine, the window Erudi passes to `llama-server` is already the one the
  machine's RAM affords. The amber memory notice about that bound appears only when
  memory is what bounds the window — and even the projected next request fills 85 % of
  it. Under memory pressure the memory brake (below) moves that bound, and its own
  notice takes precedence.
- **Token counts are real tokens without a tokenizer in the backend**
  (`agents/token_accounting.py`), costed message by message: every client streams the
  server's usage, and the chunk that carries it is stamped with the `chars / 4` estimate
  of the request it answers (`request_tokens_est`, tool schemas included). What was inside
  the last measured request costs its measured ratio, the answers the server generated
  their exact output tokens, new text a script weight of its own (`real_tokens_est`). The
  output budget, the compaction counter and the amber-warning projection all read it; the
  first-chunk watchdog keeps its own one-token-per-byte upper bound (see Streaming budgets).
- **The permission step** (`permission_middleware.py`) decides every tool call of a
  conversation turn that carries tools; a step that asks pauses the turn on one interrupt,
  and the runner then ends the stream on `approval_request` instead of an answer, skipping the
  empty-answer line. A turn resumes from the card's answer (`resume=`, the graph
  run with `Command(resume=...)`). LangGraph's recursion limit is computed from the agent each
  turn builds for `MAX_TOOL_HOPS` tool steps (`recursion_limit_for`), and the permission step
  counts the open turn's steps from the thread, which a resume keeps (see
  [Permissions of the tools](guides/permissions.md)).

Each turn claims the engine's prefix cache for itself
(`claim_prefix`); on Apple Silicon the cache holds one conversation at a time and is
reset on a conversation change, after a compaction and at the next claim after a turn is taken
back (see
[Engines](dev/architecture/engines.md#prefix-cache-mlx)). The generators between the
service and LangGraph are consumed under `contextlib.aclosing`, and the runner iterates
LangGraph itself from a child task (`agents/isolated_stream.py`). Starlette delivers a
client disconnect as an anyio cancellation re-delivered at every await, which would
abort LangGraph's own teardown and leave the model call streaming; the child task gets a
single native cancellation instead, and the runner waits for it, shielded. Whether the
consumer closes the stream or a disconnect cancels it, the in-flight model call is closed
before the generation guard is released. Starlette never closes a body iterator itself:
a disconnect noticed while a chunk is being sent leaves the service generator suspended,
still holding the guard, until its finalization closes it the same way. The service writes
a turn's question and its answer in a task of their own, waited for shielded, so a
client that leaves never makes the re-delivered cancellation skip one. Titles have no
LangGraph: a title cut short flags the inference child, so the next prefix-cache reset
sends a barrier first.

A turn is captured as structured events — `answer`, `answer_retracted`, `thinking`,
`tool_call`, `tool_result` — which the conversation service frames as NDJSON. Every model
step's answer text streams live; a step that calls a tool retracts the text it streamed
(`answer_retracted`: narration, moved to the reasoning).

Other modules in the layer:

| Module | Role |
|---|---|
| `checkpoint.py` | Opens the `AsyncPostgresSaver` checkpointer held on `app.state.checkpointer`; `prune_thread` deletes a thread's older checkpoints in batches bounded in time, after every turn (`src/domains/conversations/checkpoint_prunes.py`, one worker for the process that the shutdown cancels as it begins) and, to the end, after a take-back or a regenerate (`keep_latest_checkpoint`) |
| `kb_mode.py` | Chooses agentic (tool-driven) vs systematic KB retrieval; `ERUDI_KB_AGENTIC` overrides |
| `permissions.py` | The permission modes, the rules, the registry of the tools' rule keys and defaults (`PERMISSION_TOOLS`), the decision (`decide`) and a card's explanation (`explanation`); pure |
| `permission_middleware.py` | The permission step of a conversation turn: decides each call, records a step that asks and pauses on one interrupt, refuses a call without running it, counts the turn's tool steps |
| `tools.py` | Tool definitions, including `search_knowledge_base` |
| `prompts.py` | System-prompt construction |
| `reasoning_effort.py` | The five reasoning-effort levels and how each is delivered on a given model (`src/engines/reasoning_lever.py` reads that model's lever) |
| `middleware.py` | Summarization and related agent middleware, among them the image sends (every image of a text-only model as its `[image]` marker; only the last image for a model that reads one image per request, every image otherwise, until a summary absorbs it), the system-role fold and the strict-alternation separators (an empty assistant message between two user messages in a row, and between a tool result and the user message after it, in the request only, for a model whose template requires it: `src/engines/alternation_capability.py` probes each rule) |
| `mid_turn.py` | The messages that slip into an answer at its tool steps: the source the conversation service implements (`src/domains/conversations/mid_turn.py`), the turn's registry of what slipped in, the notes that name to the model every message the turn still has to answer (`pending_notes`, in the request only), and the turn scope that keeps the turn's bounds on its question (`last_human_index`) |
| `model_factory.py` | Builds the chat client pointed at the engine's child server |
| `chat_model.py` | `Erudi_Chat_OpenAI`: the `ChatOpenAI` subclass carrying the streaming budgets and the servers' dedicated reasoning field |
| `tool_call_bound.py` | The bound on the tool calls of one completion: cuts a model that keeps calling, recovers a call written as text, reads a shell command called as a tool as the `bash` call it means |
| `result_room.py` | What a tool's result may take of what the window has left: cut in its middle so the answer keeps room |
| `isolated_stream.py` | Iterates an async stream (the agent's LangGraph stream) from a child task, so a client disconnect reaches it as one cancellation and it is closed before the guard is released |
| `reasoning_stream.py` | Pure extraction of `delta.reasoning_content` / `delta.reasoning` from raw chunks |
| `think_splitter.py` | Fallback splitter: inline `<think>` the server parser missed stays out of the answer |

### Streaming budgets

A local model goes quiet for two unrelated reasons, so each model call carries two
wall-clock budgets instead of langchain-openai's single `stream_chunk_timeout` (which
the client switches off):

| Silence | Budget | Why |
|---|---|---|
| Before the first chunk | `clamp(120 s, 30 s + estimated prompt tokens / 25 + encoder, ceiling + encoder)` | The model is reading the prompt. That grows with the conversation: 6878 tokens prefill in 132.9 s on an Apple M4 base running a 9B model, and a CPU-only machine is slower still. Before that, the vision encoder reads the request's images. |
| Between chunks | 120 s | Decode emits a token every few milliseconds on every engine, so two minutes of silence is a hang. |

The ceiling derives from the loaded child's allocated context window
(`effective_context_tokens`, stamped on the client per turn by the model factory):
`max(900 s, 30 s + window / 25)`, so a legitimately full window is never killed
mid-prefill — with the dynamic context window, a flat 900 s would recreate the very
kill the two budgets fixed. An unknown window keeps 900 s. No budget exceeds one hour.

The prompt size is bounded, not averaged: one token per UTF-8 byte of text, plus a flat
allowance per message, plus each image's bound — the cost a server measured for it, else
twice the loaded model's formula (see [What an image
costs](guides/conversations.md#what-an-image-costs)). A byte-level tokenizer cannot emit more tokens
than the text has bytes, so the bound holds for every language — where a character-based
heuristic would under-count Chinese or Japanese threefold and end a healthy turn on
exactly the machines this budget exists for. The bound is loose on English, so long
histories reach the ceiling; that only delays the detection of a true hang. Both
budgets apply per model call, so each hop of a tool-calling turn gets its own.

The encoder term is the time the vision encoder may spend on the request's images before
the prefill starts. The encoder reads patches, not output tokens (a Qwen token is 2 × 2
patches, a Gemma 3 image 4,096 patches pooled into 256 tokens): 0.01 s per patch of each
image at its bound (a CPU encoded a Qwen image of about 4,000 tokens, 16,000 patches, in
82 s; the rate is half that speed, like the prefill rate), and never less per image than
the flat 1,024 tokens of prefill (41 s) every image was granted before its cost was known.
It raises the ceiling too: an image is re-encoded whenever the prefix cache no longer holds
it, so a turn after a compaction pays its images again. The MLX child's own per-token wait
(`MLX_VLM_TOKEN_QUEUE_TIMEOUT`) is the one-hour maximum plus 60 s, above any budget the
parent can grant whatever its window and its images, so the parent's curated turn always
ends a long prefill first.

Either budget expiring raises `GenerationTimeoutException`, which the runner turns into
one `WARNING` (phase, budget, estimated prompt size) and an error turn that names the
cause: the model never started on a prompt this size, or it started and went silent.

## Startup sequence (lifespan)

`backend/src/core/api.py:lifespan` runs, in order:

1. **Embedded PostgreSQL** — `start_postgres(config.POSTGRES_DATA_DIR)`. On a first run
   this pays a one-time `initdb`; the phase event `preparing_database` is emitted so the
   Electron loader can say so.
2. **Bind SQLAlchemy** — `init_database(app.state.postgres.sqlalchemy_url)`.
3. **Engine selection** — `config.LLM_Engine = BaseEngine.get_engine()`. Detection only;
   the persisted preference is applied at step 6, once the column it lives in exists.
4. **Schema migration** — Alembic, forward-only, run off the event loop
   (`run_in_threadpool(run_migrations, ...)`). Phase event: `running_migrations`. See
   [Database migrations](dev/db-migrations.md).
5. **Seed and catalog** — `startup_populate_database()` sets startup variables, the
   hardware profile, and reconciles the model catalog from the newest one on this computer
   (see [Catalog snapshots](#catalog-snapshots)). Phase event: `loading_catalog`.
6. **Engine preference, idle delay and CUDA pre-flight** —
   `apply_inference_backend_preference()` swaps `CUDA_Engine` for `CPU_Engine` when the
   user pinned the processor, `apply_idle_unload_preference()` gives the engine that won
   the Settings idle unload delay (`user_settings.idle_unload_minutes`), then
   `emit_engine_notice(app)` runs the pre-flight on that engine and emits an
   `engine_notice` event if the GPU cannot drive the bundled CUDA build.
7. **KB vector store** — `init_kb_store(...)`, after the migration because its
   cross-schema foreign keys reference the business tables.
8. **Checkpointer** — `open_checkpointer(...)` on the same database, kept open for the
   app lifetime and published on `app.state.checkpointer`. Then the shell's start
   (`src/shell/startup.py:recover_at_start`) finishes every apply a crash interrupted in a
   work folder of this instance and deletes the mirrors it left ([The agent's
   shell](guides/shell.md)). Then the ephemeral sweep
   (`src/domains/conversations/ephemeral.py:sweep_at_start`) deletes every ephemeral
   conversation a crash or a force-quit left over, every checkpointer thread whose
   conversation is gone, and every work folder of this instance whose conversation is gone
   (see [Ephemeral conversations](guides/conversations.md#ephemeral-conversations)).
   A failed sweep is one `ERROR` and the start goes on. Then the approval cards left waiting
   at the last quit are closed as interrupted, from `tool_approvals`
   (`src/domains/conversations/approvals.py:close_interrupted_at_start`), before the first
   request. The queued messages are never put
   back here: the renderer asks for that at its own boot (`POST /conversations/queue/settle`),
   so a backend restarted under a living window leaves the window's queue alone.
9. **Idle cleanup task** — `config.LLM_Engine.start_cleanup_task()`; the monitor ticks
   every 30 s and unloads the model once it has been idle longer than
   `_max_idle_time`, the Settings idle delay (5 minutes by default, so about 300-330 s
   after its last use; never when the user picked Never).
10. **Database watchdog** — `start_watchdog(app)` detects a dead embedded cluster,
    resurrects it, and exposes the state on `/erudi/health/` as `db`.
11. **Post-ready backfill** — a background task verifies the tool-call wire capability of
    models downloaded before that column existed. It runs after readiness, in a
    threadpool, never inside the awaited boot sequence.
12. **Catalog refresh** — `start_catalog_refresh(...)` starts the task that looks for a newer
    published catalog, ten seconds later, then daily (see [Catalog
    snapshots](#catalog-snapshots)).
13. **GC freeze** — `gc.freeze()` as the last startup step moves every object boot built
    (catalog, ORM metadata, routers) into the collector's permanent generation, so the
    collector never scans it again (fewer and shorter full collections). It does not change
    resident memory.

At rest, after boot, the backend loads neither a model nor the document parsers (`pypdf`,
`python-docx`, `lxml`, `openpyxl`): the extractors import them in function scope, on the
first document read.

Shutdown first ends the conversation work: the turns, interrupted when the shutdown was
requested, save their answers like a Stop; a model load in progress is told to stop right
after them (a turn stopped mid-load has left it running in the background, and a new
conversation's title is what loads its model, which would otherwise hold the drain); the prune
of older checkpoints running and the catalog refresh are cancelled, without waiting; and every
piece of conversation work is awaited (at most 15 s), the MCP servers stopping beside it (at most
4 s, `MCP_STOP_SECONDS`). Then it reverses the order: interrupt
the downloads, wait for a catalog being written to the database (at most 2 s from its cancel),
cancel the backfill task, stop the watchdog, stop the cleanup task, wait for
the stopped model load (at most 5 s from the stop request, so the wait overlaps the earlier
ones), clean up the engine, wait for the prune of older checkpoints it cancelled as it began
(at most 2 s from that cancel: the batch in flight rolls back), delete the ephemeral
conversations still open (at most 10 s; the next start's sweep is the guarantee), close the
checkpointer, close the KB store, and stop the PostgreSQL cluster last. Electron waits longer
than the backend's own bound on all of this before it kills the process tree
(`docs/guides/backend-run.md`, "Shutdown and orphan prevention").

Startup phase events are informational. Readiness is the launcher's `ready` event or a
confirming health check — never a phase. `engine_notice` is informational too: it reports
a machine that cannot run the GPU build, and the app is otherwise healthy, so the frontend
holds it until after `ready` and shows it as a decision rather than an error screen.

### Catalog snapshots

The remote catalog (which quant exists for each foundation model in a given engine
format) is identical for every user, so it is resolved once at build time and shipped as
JSON: `backend/src/database/catalog_snapshot_mlx.json` and
`catalog_snapshot_gguf.json`, with the sequence they are at (`catalog_snapshot_version.json`).
Every boot reconciles the database with the snapshot for the active engine's `FORMAT_TAG`, or with
the last published catalog the app saved when it is newer, with no network call. A weekly workflow builds both formats and publishes
them, signed, on the GitHub release `catalog`; the maintainer refreshes the bundled files from it
when preparing a release (see [Catalog publication](dev/catalog-publication.md)), and the running
app fetches it in the background
([How the app reads it](dev/catalog-publication.md#how-the-app-reads-it)). The build is a
CLI that takes the format, either one on any OS:

```bash
cd backend
python -m src.database.catalog_snapshot --format mlx                 # or gguf
python -m src.database.catalog_snapshot --format mlx --ranking-only  # rank again only
```

Each catalog row carries its structured facts (`catalog_facts`: family, line, kind,
generation, total parameters, architecture, release date, downloads, likes), built by
`src/database/catalog_facts.py` during the same run; installed models read their Update state from
them on `GET /erudi/llms/local` (see [LLMs](guides/llms.md#catalog-facts)).
The same run reads the official card of every general row of the retained families and
ranks them by a league of duels on the benchmarks the cards publish
(`src/database/catalog_ranking.py`, stored as `catalog_facts.benchmarks` and
`catalog_facts.ranking`); it compares the result with the snapshot on disk and writes nothing
when the ranking or the number of rows regressed, unless the maintainer accepts it with a reason (see [Benchmark ranking](guides/llms.md#benchmark-ranking)).

## Code conventions

### Naming

- **snake_case** for variables, functions, files, directories
- **Capitalized_Snake_Case** for classes (`MLX_Engine`, `CUDA_Engine`)
- **UPPER_SNAKE_CASE** for constants
- Absolute imports: always `from src.core.config import ...`

### Domain structure

```text
backend/src/domains/<domain>/
├── __init__.py
├── endpoints.py      # FastAPI routes
├── schemas.py        # Pydantic models
├── services.py       # business logic
└── repository.py     # data access (optional)
```

Request flow:

```text
HTTP request
   ↓
endpoints.py (Pydantic validation)
   ↓
services.py (business logic)
   ↓
repository.py (DB queries)
   ↓
entities/*.py (SQLAlchemy models)
```

### Error handling

All business exceptions inherit from `AppBaseException`
(`backend/src/core/exceptions.py`), which carries a message, an HTTP status code, an
`erudi_code`, an optional `trace` (logged, never returned), and an optional `detail`
payload returned verbatim to the client.

```python
from src.core.exceptions import ModelNotFoundException, StateConflictException

raise ModelNotFoundException("qwen2.5-7b")            # 404 MODEL_NOT_FOUND
raise StateConflictException(                          # 409 STATE_CONFLICT
    "Base model has dependent assistants",
    status_code=409,
    detail={"dependents": [...]},
)
```

Two handlers are registered in `add_exception_handlers` (`core/api.py`):
`app_base_exception_handler` for `AppBaseException`, and `unhandled_exception_handler`
for bare `Exception`. Both return the same shape:

```json
{
  "success": false,
  "error": {
    "type": "MODEL_NOT_FOUND",
    "message": "Model 'qwen2.5-7b' not found",
    "detail": { "…": "present only when the exception carries one" }
  }
}
```

See [Exception Handling](dev/exceptions.md).

### Structured logging

```python
from src.core.logging import logger

logger.info("Model loaded")
```

Log-message literals must stay ASCII-only. Logs are written to
`backend/logs/backend.log` in development (rotating file, 10 MB, 10 backups). Packaged
builds write to the OS log directory instead — macOS: `~/Library/Logs/erudi/backend.log`,
Windows: `%LOCALAPPDATA%\erudi\logs\backend.log`, Linux:
`${XDG_STATE_HOME:-~/.local/state}/erudi/logs/backend.log`. See
[Logging & Traceability](logging.md).

## Persistence

Storage is an **embedded PostgreSQL cluster with pgvector**, provided by `pgserver` as
pip wheels — no Docker, no system install. The lifespan boots the cluster
(`src/launcher/postgres_runtime.py`; data directory `backend/data/postgres/` in
development, a user-writable directory in packaged builds), creates the `erudi` database
and the `vector` extension, then binds SQLAlchemy through `init_database(url)` over
psycopg3 (`postgresql+psycopg://`).

Never import `db_engine` by value — read it through `src.database.core` attributes after
initialization.

`pgserver` counts the processes using the cluster in `<pgdata>/.handle_pids.json` and stops
the postmaster on `cleanup()` only when that list is exactly the calling process. A backend
that dies without cleaning up (a crash, a forced kill, the computer shut down with Erudi
open) leaves its pid in the list, and that pid soon belongs to another process. So every
start first drops each entry that is not a live backend — a live process running the same
program, started before the list was last written — and every stop checks the postmaster
afterwards: when `cleanup()` left it running and no other live backend holds it, the backend
stops it itself with `pg_ctl -w stop -m fast` and logs one `WARNING`. A second app instance
shares the cluster, so its backend's entry is kept and the cluster is left running for it.
Both steps run under `pgserver`'s own inter-process lock. Without them the postmaster would
die with the backend at every quit, and every start would run a crash recovery.

### Server settings

The cluster runs with settings sized for one user, not with the server defaults `initdb`
writes. They live in `src/launcher/postgres_settings.py` and travel on the command line:
`postgres_runtime.py` wraps pgserver's `pg_ctl`, and every `pg_ctl start` it runs carries
one `-o "-c name=value"` per setting. A first boot, a normal start, the start a crash
recovery follows and a DB watchdog restart therefore all run with them, and no
configuration file is written (`postgresql.conf` keeps what `initdb` wrote). A start that
joins a postmaster already running — one an older version started, or a crash recovery
that finished in the background — does not restart it: that postmaster keeps its
settings until its next start, and `backend.log` says so in one `INFO` line naming each
difference. Every start `backend.log` records begins with
`Starting the embedded PostgreSQL with server settings: ...`.

| Setting | Value | Why |
|---|---|---|
| `max_connections` | computed | The sum of every connection the backend can hold at once — the business SQLAlchemy pool and its overflow, the Knowledge Base `PGEngine` pool and its overflow, the checkpointer, the drain engine, the migration engine, `pg_dump`, the direct `psycopg.connect` calls — plus a margin of 5 for a `psql`, a watchdog restart and Knowledge Base searches running at once (each opens one direct connection): 26. The pools are created from the same constants, so a pool and the limit cannot drift apart. The drain engine (`core.drain_engine`, bound and rebound with the business engine) takes the messages that slip into an answer out of the queue at its tool boundaries: one connection, no overflow, a 2 s wait for it and `SET LOCAL lock_timeout = '2s'` for a queue row, so a busy one skips the boundary instead of holding the turn, and the turn never waits behind the requests the business pool serves. |
| `shared_buffers` | `32MB` | See the measurements below: same search latency as 128 MB on a 15,000-chunk Knowledge Base, 16 MB is slower there. |
| `wal_level` | `minimal` | Nothing reads this cluster's WAL: no replica, no point-in-time recovery; the only backup is `pg_dump`, a logical dump. Index builds and tables loaded in the transaction that created them skip the WAL. |
| `max_wal_senders` | `0` | Required by `wal_level = minimal`, and no WAL sender slot is reserved. |
| `max_logical_replication_workers` | `0` | No subscription runs here; without workers the logical replication launcher is not started, one process fewer. |
| `autovacuum_max_workers` | `1` | One writer and a handful of tables: one vacuum at a time is enough, and a burst after an ingestion starts one process instead of three. |
| `min_wal_size` / `max_wal_size` | `32MB` / `256MB` | WAL kept on disk between checkpoints; after a large ingestion the folder settles lower (below). |

`work_mem`, `maintenance_work_mem` (what an HNSW build uses) and `effective_cache_size`
keep their defaults: nothing measured here says they cost anything, and
`maintenance_work_mem` would slow ingestion. The bundled server has no JIT
(`pg_jit_available()` is false), so `jit` changes nothing.

Measured on an Apple Silicon Mac, three runs per value, each on a freshly started
postmaster, 20 Knowledge Base questions asked three times (database side of the hybrid
search: the HNSW + full-text query and the similarity read, without the query
embedding):

| | Server defaults | Erudi's settings |
|---|---|---|
| Shared memory segment (`shared_memory_size`) | 143 MB | 38 MB |
| Processes at idle (postmaster, helpers, 2 clients) | 7 | 6 |
| Footprint after boot, shared memory counted once (`footprint`) | 27 MB | 18 MB |
| Footprint after the searches, 3,774 chunks | 39 MB | 30 MB |
| Footprint after the searches, 15,096 chunks | 61 MB | 49 MB |
| `pg_wal` after ingesting 15,096 chunks and 40 checkpoints | 80 MB | 64 MB |

| `shared_buffers` | 3,774 chunks, median | 15,096 chunks, median (series 1 / series 2) | 15,096 chunks, first query |
|---|---|---|---|
| 128 MB | 4.9 ms | 12.9 / 10.5 ms | 24-35 ms |
| 64 MB | 5.4 ms | 13.4 ms | 21 ms |
| 32 MB | 4.9 ms | 13.2 / 11.6 ms | 34-48 ms |
| 16 MB | 4.9 ms | 12.4 / 15.1 ms | 48-71 ms |

The Knowledge Base table and its indexes are read through the operating system's file
cache as well, which the system can reclaim, so a smaller `shared_buffers` costs little
until the hot part of the HNSW index no longer fits; on the larger Knowledge Base
16 MB crossed that line in one of two series. The WAL an ingestion writes is the same
under both levels (17.9 MB against 18.4 MB for 3,774 chunks): rows added to an existing
table are logged either way.

The pools are sized for one user too. Each connection a pool keeps open is a server
process of 5 to 9 MB, so few are kept: the business engine keeps 2 and opens up to 10
more under load, the Knowledge Base `PGEngine` keeps 1 and opens up to 2 more. A
streamed answer (chat, title) holds its request's session, and the connection
under it (`idle in transaction`), for its whole generation, waiting turns included, so
the business pool is sized on the connections in a transaction at once
(`pg_stat_activity`, `state <> 'idle'`, sampled every 50 ms):

| Session | In a transaction at once, peak | Open at once, peak |
|---|---|---|
| A Knowledge Base assistant: a question, its title, a long question, two compactions, the renderer polling on three threads | 4 | 6 |
| The worst one-user case: a Knowledge Base ingestion, two Arena answers, two titles and a chat answer at once, the renderer polling on three threads | 10 | 12 |

The worst case exhausted a business pool of 8 (`QueuePool limit ... reached` after the
pool timeout); with 12 it waited for no connection. A request that waits
`POOL_TIMEOUT_SECONDS` (30) for a connection fails with `DATABASE_BUSY` (503), one
`ERROR` record carrying the pool's own message. With the library default pools (5 kept,
10 more each) 6 client backends stayed open after the first session; with these, 4, and
the cluster's footprint at that point went from 61 MB to 33 MB. The migration engine has
no pool (`NullPool`): it holds one connection while a migration step runs and none
afterwards.

One database, three tenants:

| Tenant | Location | Owner |
|---|---|---|
| Business tables | `public` | SQLAlchemy ORM |
| Conversation state | `public` (LangGraph tables) | `AsyncPostgresSaver` |
| KB chunks | `rag.kb_chunks` | langchain-postgres `PGVectorStore` |

### Secrets

API keys and OAuth tokens live in the system's credential store: the macOS Keychain, the
Windows Credential Manager, the Secret Service on Linux (GNOME Keyring, KWallet, KeePassXC).
`src/core/secret_store.py` is the only module that reaches it (`get`, `set`, `delete`,
`delete_all`, `location`, all `async`); the database keeps at most the name of a secret, and no
secret reaches a log line or a command line.

- An entry belongs to one data folder: its service name carries a digest of the folder's path,
  so an installed app and a dev backend on the same session never share a secret. A data folder
  moved to another path starts without its secrets.
- `secret_names.json`, in the data folder, lists the names of the entries written (no store
  can list them) and says where they are, which `delete_all` reads. Damaged from outside, it
  starts anew and remembers that names were lost: each secret is still read and deleted by its
  name, and `delete_all` deletes those it knows, then fails, so Clear All Data says that keys may
  remain.
- A value longer than 600 characters is split over several entries: Windows refuses more than
  2560 bytes in one.
- Linux without a Secret Service: the secrets go to `secrets.json` in the data folder
  (`src/core/secret_file.py`), in plain text, readable by the user's account alone (created
  `0600`, replaced atomically; a symlink or another account's file is refused). `location()`
  says `system` or `file`, and the screens that take a key say it.
- The place is chosen when the first secret is written and kept until the last one is deleted.
  A Secret Service installed later leaves the file in use, so no key in it is lost; deleting
  the keys and entering them again moves them. One that disappears raises
  `SECRET_STORE_UNAVAILABLE` (409).
- A locked store, or an access the user refuses, is `SECRET_STORE_LOCKED` (409), any other
  failure `SECRET_STORE_ERROR` (500): neither ever falls back to the file.
- The calls run one at a time on a thread of their own, because the system may ask the user to
  unlock the store.

A smoke build keeps the secrets in a file named by `ERUDI_MOCK_KEYRING`
([Inference-mock seams](dev/architecture/engines.md#inference-mock-seams)), and the test suite in
memory: a test that reaches the real store fails (`tests/conftest.py`).

### Main entities

- **Llm** — catalog and local models (name, link, `local`, `quantized`, `param_size`,
  `supports_tools`, `catalog_facts`, KB binding)
- **Conversation** — chat sessions (llm_id, temperature, top_p, max_tokens, custom_prompt)
- **Message** — individual messages (conversation_id, sender, content, starred, client_turn_id;
  `attachments` on a user row: what its question carried — the words as typed, the images' and
  documents' paths — which a regenerate sends again)
- **PermissionRule** — the `permission_rules` table: a rule (`allow`, `ask`, `refuse`) for a
  tool key, global (no conversation) or a conversation's own; only what the user changed is
  stored, a key without a row keeps its default
- **ToolApproval** — the `tool_approvals` table: each call of a step that asked, under its
  card's `approval_id`, with its arguments, its position in the step, its status (`pending`,
  `approved`, `refused`, `interrupted`, `superseded`), who decided and the user's reason, and
  the paused turn's answer and question rows; the source of truth of a paused turn
- **ConversationQueueItem** — the `conversation_queue` table: a message queued behind an answer
  (`queue_id`, conversation_id, position, question, image and attachment paths), deleted with
  its conversation
- **KnowledgeBase** — KB metadata and status
- **KnowledgeDocument** — one row per ingested file, with its SHA-256 for dedup and a
  status (`active`, `empty`, `pending_vision`, `unreadable`, …)
- **KBJob** — ingestion jobs
- **DownloadJob** — download jobs (status, progress, total bytes)
- **HardwareProfile** — detected hardware and its performance scores
- **Provider** — a cloud provider: its protocol, its address, the name of its key; its
  models are `Llm` rows with `local = 3`, deleted with it
- **StartupVariables**, **UserSettings** — first-run flags and UI language

See [Entities Reference](reference/entities.md).

PostgreSQL sequences are non-transactional, so tests never assert absolute primary-key
values.

## Retrieval-augmented generation

### Ingestion pipeline (`src/ingestion`)

```text
Source files (.pdf .docx .xlsx .csv .txt .md; images → pending_vision)
   ↓  reader.py — DocumentReader routes to a per-format extractor
Markdown pivot
   ↓  cleaning.py — non-destructive cleaning (accents and casing preserved)
   ↓  chunking.py — 3-pass, token-accurate on the e5 tokenizer (frozen, shipped)
Chunks (~180 tokens, ~15 % overlap)
   ↓  embeddings.py — intfloat/multilingual-e5-small, 384 dimensions
   ↓  vector_store.py — add_kb_chunks into rag.kb_chunks
KnowledgeDocument rows (SHA-256 dedup, per-file status)
```

Chunk defaults live in `backend/src/ingestion/chunking.py`
(`DEFAULT_TARGET_TOKENS = 180`, `DEFAULT_OVERLAP_TOKENS = 27`). The tokenizer is the e5 one,
frozen in `backend/src/ingestion/e5_tokenizer.json.gz` and loaded with the `tokenizers` package,
so chunking needs neither `transformers` nor a download (the Windows and Linux builds ship no
`transformers`; on macOS only the MLX engine uses it). It is loaded on demand and released
60 seconds after its last use (`TOKENIZER_IDLE_SECONDS`), and `truncate_to_tokens` does not load it
for a text that provably fits the embedding window. Each chunk stores its token count
(`token_count` in `langchain_metadata`), which the retrieval token budget reads.

The `query:` and `passage:` prefixes required by the e5 model family are mandatory and
applied by `ChildE5Embeddings`; skipping them silently degrades retrieval.

`DocumentReader` has a second caller: `backend/src/utils/attachment_utils.py`, which turns the
documents and folders attached to a single question into delimited text blocks for
that turn. It stops at the reader — no chunking, no embedding — so the app keeps exactly
one document parser. The files are read from the copies the conversation keeps
(`domains/conversations/attachments.py`, [guide](guides/conversations.md#the-copy-a-conversation-keeps)),
which the agent's `doc` command reads again with the same extractors (`shell/documents.py`).

### Retrieval

`rag.kb_chunks` carries both a dense HNSW index (cosine over 384-dim embeddings) and a
sparse `tsvector` column (`pg_catalog.simple`). A query runs both and fuses the two
rankings with Reciprocal Rank Fusion (k = 60).

Always search through `search_kb_chunks`: langchain-postgres 0.0.17 freezes the first
query's `fts_query` on the shared hybrid config, so each call needs a fresh config.

The conversation-side entry point is `retrieve_kb_excerpts`
(`backend/src/utils/kb_utils.py`).

Whether the model retrieves by calling the `search_knowledge_base` tool (agentic) or the
service retrieves on every turn (systematic) depends on the model's tool-calling support;
`ERUDI_KB_AGENTIC` forces either mode.

See the [Knowledge Base guide](guides/knowledge_base.md).

## Context budget by model size

`get_prompting_strategy(param_size)` (`backend/src/utils/prompt_utils.py`) returns the
system-prompt tier and the **KB token budget** — a ceiling in e5 tokens (roughly 180 per
chunk), not a chunk count. The adaptive cut in `kb_utils` decides per query how much of
the budget to consume.

| Parameter size | Tier | KB token budget |
|---|---|---|
| ≤ 2B (or unknown) | `tiny` | 400 |
| ≤ 4B | `small` | 700 |
| < 8B | `medium` | 1000 |
| ≤ 16B | `large` | 1400 |
| > 16B | `xlarge` | 2000 |

## Performance notes

### Idle model cleanup

`BaseEngine` keeps a single model in memory as class state. The cleanup monitor started
in the lifespan ticks every 30 seconds and unloads the model once it has been idle
longer than `_max_idle_time`: the Settings card "Unload the model when idle" (5, 15, 30 or
60 minutes, or Never; stored as `user_settings.idle_unload_minutes`, 0 for Never). At the
default 5 minutes the model goes about 300 to 330 seconds after its last use. The lifespan
applies the delay to the engine that runs, after the CUDA-to-CPU swap, and the settings PUT
applies a change at once. The knowledge-base embedding model is not governed by it: once
used, it stays loaded until the backend stops.
A tick with nothing to reap returns without touching the lock; one that finds an idle model
takes the same lock as `generation_guard`, so it waits for a generation in flight to release
it — and the guard refreshes `_last_used` on release — which is what keeps a model from being
reaped mid-stream.

Generation lock holder: every acquisition of the generation lock (`generation_guard`,
`try_generation_guard`, `_acquire_generation_lock`) carries an optional `GenerationHolder`
label (`kind`: `conversation`, `title`, `compact`, `unload` or `maintenance`, plus the
`conversation_id` when the work belongs to a conversation). The label is set once the lock is
held and cleared when the holder leaves, whether its body ends, raises or is cancelled; a
`try_generation_guard` that is refused changes nothing. Unlabelled takers (the idle, memory
and contention ticks) read as `maintenance`, as does the re-key before an assistant delete; a
model delete is `unload`. `GET /erudi/llms/generation/status` answers
`{"busy", "holder", "waiting"}` from the lock's label and counters, taking no lock, creating
none and reading no database (no lock, or one of another loop, reads as not busy), so the
renderer can say what a queued message waits behind, including work it did not start.
`waiting` counts the queued acquisitions other than `maintenance` ones (the ticks queue on the
lock too, but nobody waits on them); a `maintenance` hold lasts well under a second and is
transient. `busy: true` with `holder: null` can show for a moment between two holders, while
the lock is handed to the next waiter. A model load a stopped request left running in the
background (below) keeps the engine `busy` while nobody holds the lock, with `holder.kind`
`load` and the `conversation_id` of the request that started it.

Model loads are detached from the request that starts them. A turn, a title or a manual
compaction resolves its model (which spawns the child and waits for it to answer, seconds to
tens of seconds) through `run_load_detached` (`base_engine.py`): a request stopped meanwhile
(the Stop button, a closed window) leaves at once, so the interrupted answer is written and the
lock released, and the load finishes in the background, registered as
`BaseEngine._pending_load`. The load reads no database row: it is handed the model's id and
weights folder (`ModelRef`), read from the row before it starts, because a load left running
ends after its request's session closed, and the commit of the interrupted answer expired its
rows. Whoever acquires the lock next settles it before doing anything
(`settle_pending_load`): a holder of the same model (same id or same weights folder) waits for
it, cancellably, and then finds the child up, so a message sent right after a Stop pays only
the rest of the load; a holder of another model stops it; the Unload button and a model delete
stop a load of their model (an Unload whose stop lands before the previous child was stopped
leaves that child loaded, and is not refused as "another model is loaded"); the idle, memory
and contention ticks skip their sample while a load runs, before and after taking the lock
(`load_in_progress`; they take it with `settle_load=False`), because a tick that held the
lock while waiting for the load would queue a turn of another model, the one that stops the
load, behind it; a model delete re-checks under the lock that its model is the loaded one
(the lock may have waited for another model's load); and `try_generation_guard` refuses with
409 while it runs, except for the unload that stops it. The shutdown stops it too: the request
tells it to stop right after the turns are interrupted (`request_load_stop`, from any thread,
set on the load's loop), and from then on no load starts: a title, a compaction or a
turn that takes the lock afterwards gets `ModelLoadCancelledException` at once (a default
title, a 409, an interrupted turn), so nothing loads into the drain. The lifespan waits for a
load still running before the engine cleanup (`stop_pending_load`, at most 5 s counted from the
latest of the request and the load's own stop, so a load stopped earlier by another model still
gets its full wait). A load is stopped through a flag
its worker thread reads (a context variable, so a memory-brake respawn in another thread never
sees it): the CUDA spawn context checks it after each GGUF read (the header, then the tensor
table, seconds each on a large file), the spawn path before the old child is stopped and
before the new one is spawned, the readiness probe at every poll and before the chat-ping, and
`_start_server` once more after the chat-ping, so a stopped load never publishes a model. A
stopped load terminates the child it spawned and raises `ModelLoadCancelledException`, which
carries no failure code and is never logged as an error; a turn whose load the shutdown stops
ends as interrupted, a manual compaction answers the neutral 409. A background load that
fails is one WARNING and is kept as `BaseEngine._failed_load` for `FAILED_LOAD_TTL_S` (60 s):
the next request for the same model gets that error, its failure code included (the CUDA
remedies), without a second load, and the first that shows it to the user (a turn, a manual
compaction) takes it and logs it; a title reads it, keeps its default name and leaves it for
the turn. A request for another model, the Unload button and the end of its time drop it. A request stopped
during a reload leaves the reload record alone (the idle/manual record is read before the
load and taken once the model is resolved) and hands its reason to the background load
(`background_reload_reason`), so the next message says why the model reloads while it waits.

The conversation settings window's Unload button (`POST /erudi/llms/loaded/unload` with the `llm_id` it
names) unloads that model on demand through `BaseEngine.unload`, under `try_generation_guard`:
refused with 409 while an answer, a reload or a memory check holds the engine, or when another
model is loaded now, otherwise the same `cleanup()` as the idle reap (shielded from a cancelled
request), so the next turn of that model reloads it exactly as after an idle unload. A load of
that model running in the background is stopped instead, and nothing is left loaded.

### The memory brake (Apple Silicon and CPU)

Under memory pressure the inference child gives memory back, at the start and the end
of every turn and every minute while it is idle (a second lifespan monitor, under the
same lock), never during an answer. On Apple Silicon the MLX child shrinks the working
window so the next turn compacts earlier, releases the prefix cache and MLX's buffer
cache, and, under critical pressure while the user is away, unloads the model, which the
next message reloads with the reduced window (`memory_reload` with `reason: "memory"` on
the wire; the idle delay's own unload sends the same event with `reason: "idle"`, the
Unload button's with `reason: "manual"`). On the CPU
engine (`llama-server`, whose KV cache is allocated in full at load) the brake restarts
the same model with a smaller window — at once under critical pressure, after two
minutes of user idle under warning — or unloads it; the turn that re-reads the
conversation shows the same reload state. The actions are bounded per pressure episode;
see [Engines](dev/architecture/engines.md#the-memory-brake-mlx) and
[the CPU brake](dev/architecture/engines.md#the-memory-brake-cpu). On the CUDA engine the
system's memory pressure does not drive the brake: only a Windows spill of the model out
of the card's memory into system memory does, with the same restart or unload, and on
Linux it never acts (see [the CUDA brake](dev/architecture/engines.md#the-memory-brake-cuda)).

### Streaming

Conversation turns stream as **NDJSON** (`application/x-ndjson`): one JSON event per
line, typed `turn`, `answer`, `answer_retracted`, `thinking`, `tool_call`, `tool_result`, `compaction`, `user_injected`, `memory_reload`, `memory_warning`, `error`,
or `done`. `turn` opens the turn once its question is persisted (its row id and the
request's `client_turn_id`); `done` closes it with the ids of the question and answer rows
(see [Conversations](guides/conversations.md#event-types)).
Title generation keeps a plain-text stream.

The renderer keeps the cost of a streamed answer flat in the length of the conversation:
answer and thinking text reach the page at most once every 33 ms (the first token at once;
every other event, the end of the turn and a dropped connection immediately), and `MarkdownRenderer`
is memoized on its text, so only the message being written is parsed again.

## Main flows

### Conversation turn

```text
POST /erudi/conversations/{id}/query  {"question": "..."}
  ↓
endpoints.query_and_respond (a reused client_turn_id, a queue_id no longer queued: 409) → StreamingResponse(application/x-ndjson)
  ↓
ConversationService.query_and_respond_stream
  ↓  waits for the conversation's earlier work (ConversationTurns.wait_for_open, 15 s bound)
  ↓  user message persisted (client_turn_id kept; its queue row deleted in the same commit) → {"t": "turn"}
  ↓  (regenerate: the named question and what follows leave both stores in an exclusive
  ↓   section registered with the turn, the question is written again under the new
  ↓   client_turn_id → {"t": "turn"}, then the attachments its send carried are read again)
AgentRunner: create_agent(thread_id, checkpointer, summarization)
  ↓  history restored from the checkpointer; KB retrieval agentic or systematic
engine child server /v1/chat/completions (SSE)
  ↓
structured events → one JSON line each → renderer
  ↓
assistant message persisted before `done` (or, when the client left, in the turn's finally)
```

A step whose rules ask the user ends the stream on `approval_request` then `done`, its answer
row holding the pending line; `POST /erudi/conversations/{id}/approvals/{approval_id}` flips
the card's rows and streams the same turn resumed, which continues that answer row.

### Model download

```text
POST /erudi/llms/{id}/download          (catalog)
  or POST /erudi/llms/download/huggingface {"link": ...}   (search / pasted link)
  ↓
Create DownloadJob (status=pending)
  ↓
Background task starts
  ↓
List repo files → gate: the repo MUST ship an artefact in the engine's format
(FORMAT_TAG: an MLX repo tag on Apple Silicon, a loadable .gguf file on CPU/CUDA;
GGUF weights published as raw byte chunks do not count)
  → otherwise InvalidInputException BEFORE a single byte is downloaded
  ↓
Download the pre-built quant from Hugging Face → update progress
  ↓
Move into place (no local conversion or quantization)
  ↓
Llm row local=1, DownloadJob status=completed
```

See the [LLMs guide](guides/llms.md).

## Quick reference

- [Core Reference](reference/core.md) — config, logging, exceptions
- [Engines Reference](reference/engines.md) — MLX, CUDA, CPU
- [Conversations Reference](reference/conversations.md) — chat endpoints
- [LLMs Reference](reference/llms.md) — model management
- [KB Reference](reference/knowledge_base.md) — ingestion and retrieval
- [Entities Reference](reference/entities.md) — SQLAlchemy models
