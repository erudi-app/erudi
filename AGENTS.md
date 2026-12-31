# Engineering guide

This is the engineering guide for working on this repository.

## What Erudi is

Desktop app that runs open-source LLMs locally. Two processes:

- **Backend** — Python **3.12** FastAPI server (3.12 is required: `pgserver` only ships wheels up to cp312), launched by `backend/run.py`, listens on `127.0.0.1:27182` by default. Routes are mounted under the `/erudi` prefix.
- **Frontend** — Electron + React + Tailwind, packaged with electron-builder. In production the main process spawns the bundled PyInstaller backend executable; in dev it expects the backend to be running already.

Hardware backend is selected at startup by `BaseEngine.get_engine()` (`backend/src/engines/base_engine.py`): `MLX_Engine` on macOS ARM, `CUDA_Engine` on Linux/Windows with NVIDIA, `CPU_Engine` otherwise. Set `ERUDI_FORCE_CPU=1` to bypass GPU detection. Detection is not final: after the migrations the lifespan applies `user_settings.inference_backend` (`auto` / `cpu`), swapping `CUDA_Engine` for `CPU_Engine` when the user pinned the processor — safe because both carry `FORMAT_TAG = "gguf"`, and the CUDA installers ship the CPU `llama-server` beside the CUDA one, run with `CUDA_VISIBLE_DEVICES=-1` so it touches no GPU — and then runs a CUDA pre-flight (`src/engines/cuda_compatibility.py`) that emits an `engine_notice` event when the GPU or its driver is below what the bundled CUDA build needs. The fallback is proposed, never applied automatically; `ERUDI_FORCE_CPU` wins over the setting. Every environment variable the backend reads is listed in `backend/.env.example` (the only secret is `HF_TOKEN`, read from the environment at runtime and never embedded in a build); `tests/test_env_example.py` fails on any new `os.getenv` that is not listed there.

**All three engines follow the same pattern**: they spawn an OpenAI-compatible HTTP server in a child process and talk to it over `http://127.0.0.1:<port>/v1/chat/completions` (SSE). The shared lifecycle (port pick, two-stage `/health` + chat-ping probe, atexit storage with proper unregister-on-swap, last-used stamp for the idle cleanup, kwarg translation) lives in `BaseChatServerEngine`; the SSE stream itself is read by `ChatOpenAI` (`Erudi_Chat_OpenAI`, built by `src/agents/model_factory.py`), not by the engine. `BaseLlamaCppEngine` sits between it and the CPU/CUDA concretes to factor what's specific to the `llama-server` binary (Popen lifecycle, GGUF picker, install-dir resolution, `repetition_penalty → repeat_penalty` kwarg rename). Concrete subclasses implement four small hooks: `_spawn_child` (CPU/CUDA via `subprocess.Popen` through `src/core/child_stop.py`'s `start_child`, which on Windows puts the child in a job object of its own so its stop, `stop_child_tree`, ends every process it started, the embedding child's too; MLX via `multiprocessing.Process(target=run_mlx_vlm_server, ...)` because PyInstaller frozen builds have no Python interpreter at `sys.executable` to pass `-m` to), `_terminate_process`, `_proc_is_alive`, and `_resolve_model_artifact`.

**Context window and memory brake.** `CPU_Engine` sizes the `llama-server` window itself: `-c = min(trained window, what 0.75 × RAM affords)` from the GGUF header (`src/engines/gguf_memory.py`). Every GGUF header read (the shape, the CUDA tensor sizes, the chat template of the capability probes) goes through Erudi's own reader, `src/engines/gguf_header.py`: it steps over the tokenizer arrays without building them (`gguf.GGUFReader` spent seconds and hundreds of MiB on them), checks every length and count against the file and caps what it builds (decoded strings, kept array items) so a hostile file costs bounded memory (its time stays proportional to its size), closes the file before it returns (an open handle locks it on Windows), and caches the header per (resolved path, device, inode, size, `mtime_ns`); the `gguf` package is imported lazily, for its GGML type table only, because the macOS build does not ship it. `CUDA_Engine` sizes the window for a full offload against the selected GPU's memory at load (`src/engines/cuda_memory.py`: `min(0.9 × VRAM, free VRAM) − 1 GiB`, read through NVML) and passes `-ngl -1 -fitt 1024`, so llama.cpp's fit places the layers while Erudi owns the window. llama-server's own `--fit` sizes the window only when the header is unreadable or unmodellable (MLA), and on CUDA when the 4096 floor does not fit; `ERUDI_CTX` pins it on the llama.cpp engines (CPU, CUDA); the MLX engine does not read it. On Windows `cudaMemGetInfo` (what fit plans with) reports the process's WDDM budget, blind to other apps, so on every spawn where fit places the layers without a window Erudi sized for a full offload (floor unfit, MLA/unreadable header, `ERUDI_CTX`) the engine runs `llama-server --list-devices` in the child's environment first and passes `-fitt 1024 + max(0, CUDA free − NVML free)` (`cuda_memory.fit_target_mib`; unreadable: the card's total stands for CUDA's figure, one WARNING). Every engine carries a memory brake sampled at safe points only (`src/engines/memory_brake.py`: `step` for MLX, `llama_step` for CPU and CUDA, whose sensors live in `src/engines/memory_pressure.py`); on the llama.cpp engines it respawns the child with a smaller window or unloads it. On CUDA RAM pressure never drives the brake and no RAM sensor is read: its only signal is the Windows WDDM spill gauge (PDH `\GPU Process Memory` Shared Usage above the child's baseline: its reading at load, at most its healthy level `cuda_memory.healthy_shared_bytes` — 128 MiB plus 1 KiB per window token with Flash Attention, 2 KiB without — and that level when the load reading is missing), which shrinks the window and respawns the child (`-ngl -2`) or unloads it; Linux has no spill by design, so there the window is sized at spawn and the brake has no signal and never acts. A child whose window was not sized, or that fit placed partly on the GPU, runs brake-off. The spill gauge cannot see another app *evicting* the child (WDDM takes resident memory out of the card and pages it back in for every token); on Windows a separate eviction gauge, notify-only, samples every CUDA child pinned to one GPU, brake-off ones included, at turn start and idle (and every 10 s while it holds): PDH `Total Committed` minus `Dedicated + Shared Usage` ≥ 256 MiB with NVML's free memory below that gap raises the amber `gpu_contention` notice (`cuda_memory.gpu_contention`, `GET /erudi/hardware/gpu_contention/status` serves the cached state), sent from the start of a turn when the cached state already says so, never an action on the child: only the notice's "Free the graphics card", the user's click, unloads the model (`POST /erudi/llms/loaded/unload`). The runner activates a hook when `_engine_overrides` finds an override anywhere in the class hierarchy, so brake hooks are bound on the concrete engines only, never on `BaseLlamaCppEngine` (which holds the bodies as `_llama_*`).

## Common commands

### Backend

```bash
# First-time setup (pick your platform)
bash scripts/dev/backend/setup-mac-silicon.sh
bash scripts/dev/backend/setup-linux-cuda.sh
.\scripts\dev\backend\setup-win-cuda.ps1

# Build llama.cpp (required before running on macOS/CPU)
bash scripts/dev/backend/build-llamacpp-cpu-macos-silicon.sh

# Packaged-app end-to-end suite on a Mac, test build included (from repo root)
bash scripts/dev/mac_e2e.sh                              # every group, or name groups

# Run dev server (from repo root). run.py supervises uvicorn and emits
# newline-delimited JSON lifecycle events on stdout — do not replace it
# with a raw `uvicorn` call when testing the Electron integration.
# The API refuses every request without the session token: export one value
# to the backend and to `npm start` (dev-start.sh does it for both windows).
export ERUDI_SESSION_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
# Windows (PowerShell): $env:ERUDI_SESSION_TOKEN = py -3.12 -c "import secrets; print(secrets.token_urlsafe(32))"
cd backend && source venv/bin/activate && python run.py --port 27182

# Alternative: uvicorn with reload (skips JSON events, fine for API-only work)
cd backend && source venv/bin/activate && PYTHONPATH=. uvicorn src.main:app --reload --port 27182

# Tests
cd backend && pytest tests/                              # full suite (local Mac)
cd backend && pytest tests/test_engines.py -x            # single file
cd backend && pytest tests/ -k "test_name"               # by name
cd backend && pytest tests/ --ignore=tests/e2e -m "not mlx_only and not quality"  # CI mode (Linux)
cd backend && pytest tests/ -m mlx_only                  # MLX integration only (Mac; CI: quality.yml)
ERUDI_TEST_THINKING=1 pytest tests/ -k thinking          # opt-in regression: <think> tokens
ERUDI_TEST_GEMMA=1 pytest tests/ -k gemma                # opt-in regression: Gemma <end_of_turn> EOS

# Lint and format
# (from the repo root; `backend scripts tools` is every .py in the repo)
ruff check backend scripts tools
ruff format backend scripts tools              # apply
ruff format --check backend scripts tools      # what CI checks
```

`pytest.ini` sets `asyncio_mode = auto`, `pythonpath = .`, and `addopts = --strict-markers` — any `@pytest.mark.<name>` not declared in `pytest.ini:markers` is a hard error. Declared markers: `unit`, `integration`, `mlx_only`, `e2e`, `network`, `quality` (a test that drives a real backend and model through the quality engine, `tests/quality/`, against the backend the quality session starts, provisions and stops: `python -m tests.quality.session`, `ERUDI_QUALITY_SESSION`, run with `--confcutdir=tests/quality`; backend-ci deselects it, see `docs/dev/quality-gates.md`). Imports use `from src.*` and `from tests._helpers import is_mlx_platform` (etc.) for the platform-skip helpers.

MLX integration tests rely on a session-scoped fixture (`mlx_test_model_path` in `tests/conftest.py`) that downloads `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (~280 MB, Apache 2.0, no HF license accept) on first run. The fixture `pytest.skip`s cleanly on non-MLX hosts.

### Frontend

```bash
cd frontend
npm install              # first time
npm start                # dev mode (expects backend already running)
npm run lint             # ESLint with autofix
npm run lint:check       # ESLint without autofix (matches CI)
npm run format:check     # Prettier check (matches CI); lint and format cover src/ and e2e/
npm run e2e              # Playwright end-to-end suite: needs a packaged smoke app, see frontend/e2e/README.md
npm run dist:mac         # macOS arm64 via electron-builder
npm run dist:win         # Windows x64 via electron-builder
npm run dist:linux       # Linux x64 AppImage via electron-builder
```

### Combined dev workflow

`bash scripts/dev/dev-start.sh` opens two Terminal windows (backend + frontend, macOS only) and kills anything on `BACKEND_PORT` first. Set `BACKEND_PORT` to override 27182.

### Production build

Backend → PyInstaller bundle → copied into `frontend/backend/` → packaged by electron-builder. See `BUILD.md` for the orchestrated scripts; the spec files are `backend/backend.spec` (Windows CUDA), `backend/backend-mac-silicon.spec` (macOS), and `backend/backend-cpu.spec` (Windows CPU and Linux CPU).

## Architecture essentials

### Backend layering (DDD)

```
backend/src/
├── main.py              FastAPI app = api.lifespan + register_routers
├── core/                api.py (lifespan, CORS, exception handler), config, hf_http, logging, exceptions, health
├── engines/             BaseEngine + MLX/CUDA/CPU — single singleton model in memory
├── agents/              LangChain layer: runner (create_agent/turn), prompts, checkpoint (AsyncPostgresSaver)
├── domains/<name>/      endpoints.py → services.py → repository.py → entities/ (Pydantic in schemas.py)
├── entities/            SQLAlchemy ORM models (Conversation, Message, Llm, KnowledgeBase, KnowledgeDocument, …)
├── database/            core.py (init_database/session), seed.py (create_tables, startup_populate_database)
├── ingestion/           KB pipeline: DocumentReader façade + *Extractor backends, cleaning,
│                        3-pass chunking (e5 tokenizer), ChildE5Embeddings, vector_store (rag.kb_chunks)
├── launcher/            runtime_paths.py (packaged vs. dev paths), postgres_runtime.py (embedded cluster)
└── utils/               kb_utils (hybrid retrieval façade), attachment_utils (per-question
                         file/folder attachments), model_images (the copy of an image a
                         model reads), prompt_utils, hf_model_metadata
```

**Attachments.** What a message carries is copied when it is sent into the conversation's work folder (`<home>/conversations/<workdir_id>/attachments`, `src/domains/conversations/attachments.py`: a clone or a copy, never a hard link; bounded; the original is used, and said, past a bound), never into a folder the user chose; the markers and `messages.attachments` name the copy, a pasted image's file in `pasted-images/` goes once its message is written, and `tidy` deletes the copies no message names, only on a message sent from the composer (any other turn may run while the composer holds a message taken back, whose copies may be the last ones). The shell shows them read-only at `/erudi/attachments` (`src/shell/readonly.py`, beside the memory) and reads them with two builtins, `doc` and `look` (`src/shell/documents.py`: parsers run in threads of their own, bounded and interrupted). An image `look` shows stays in the tool's result in the thread; `middleware.show_images` moves it into a user message in the request, because mlx-vlm drops an image in a tool message (the inference mock refuses one, `shown-image` in `wire_contract.json`). A compaction writes the names of the attachments the messages carry after its summary (`prompts.attachments_listing`), and nothing on how to read them, since a model without the shell may read that line. Every reader of a document is bounded in memory by `src/ingestion/bounds.py`. See `docs/guides/conversations.md` ("The copy a conversation keeps") and `docs/guides/shell.md` ("Documents and images").

**Skills.** Folders in the Agent Skills format under `<home>/skills`, read by `src/skills/library.py` alone; the built-in one is read from `src/skills/bundled` (a spec `datas` entry), never copied to the home. The ones switched on (`skills_state`) are named in the system prompt, first of its closing sections (skills, MCP servers, memory: what changes least first, ordered by `plan_turn` alone) and mounted read-only one by one at `/erudi/skills/<name>`. A question that starts with `/<name>` is stored as typed; `src/skills/forced.py` puts the skill before it wherever the model's text is built (`services._model_message`). A command of the shell that asks for a change beside the files is a `Recorder` (`src/shell/recorder.py`: the memory's three, `install-skill`): it writes nothing, its changes are decided under their rule keys and applied with the files. `skill.install` asks in every mode (`always_asks`), and no rule allows it. A new composer command joins `BUILT_IN_COMMANDS` (`src/skills/names.py`) and `tests/fixtures/slash_commands.json`. See `docs/guides/skills.md`.

**Images sent to a model.** `src/utils/model_images.build_user_message` is the one place an image becomes model input (a send, a regenerate; anything new that sends images goes through it or through `model_image_url`, as `look` does): each image is replaced by a copy at half its width and height (rounded down, at least 1 px), upright by its EXIF orientation, in its own format (JPEG quality 85, PNG with its alpha resampled apart from the colour and 16-bit grey kept; a BMP, a GIF's first frame and a WebP as PNG), without metadata; a JPEG is decoded straight at half size (`Image.draft`). The copy is made from the original every time and never written: the screen shows the original file, no stored file is rewritten, so nothing is reduced twice, and the same original gives the same bytes (llama.cpp's image cache keys on them). Pillow (pinned in `requirements/meta/base.txt`) is imported at boot through it, so a frozen build whose `PIL._imaging` or `PIL._webp` cannot load fails its start (`tests/test_model_images.py` holds the boot import). Blocking: call it through `run_in_threadpool`. See `docs/guides/conversations.md` ("What the model reads of an image").

**The Arena** has no backend code of its own: each panel is an ephemeral conversation, answered by the conversations' routes, services and runner. The window owns what a comparison is (`frontend/src/shared/turns/arenaStore.js` over `turnStore.js`, which holds the panels' turns under the `arena` scope and keeps them out of the sidebar's statuses, badges and notifications), and `ConversationThread.jsx` with its hooks (`useConversationThread`, `useThreadGestures`) draws a thread on both pages (`docs/guides/conversations.md`, "The Arena").

**Permissions of the agent's tools.** Every tool call of a conversation turn goes through `_PermissionMiddleware` (`src/agents/permission_middleware.py`, outermost, built on every turn that carries tools): the conversation's mode (`ask` / `auto` / `never_ask`) and the tool's rule (`allow` / `ask` / `refuse`, conversation over global over the registry default) decide it (`src/agents/permissions.py:decide`, pure). A tool that joins the agent adds its entry to `PERMISSION_TOOLS` (rule key, tool names, default, group, explained argument): rules are data, and a tool without an entry is asked. A step that asks records every call in `tool_approvals` and pauses on one `interrupt()`; the rows are the source of truth on the resumed run (a refused row never runs its call), the runner ends the stream on `approval_request` and writes no fallback answer, and `POST /conversations/{id}/approvals/{approval_id}` flips the rows (`UPDATE ... WHERE status='pending'`, 409 otherwise) and streams the resumed turn. Every gesture that writes to a thread while a card waits settles it first (`src/domains/conversations/approvals.py:settle`: Stop, model or mode change, compaction, new message refuse; take-back, regenerate, edit supersede), the queue settle skips such a conversation, and the lifespan closes the cards left pending at the last quit from the table, never from `aget_state`. The recursion limit is computed from the built agent for `MAX_TOOL_HOPS` steps (`recursion_limit_for`) and the step count is read from the thread, since each resume restarts LangGraph's budget. See `docs/guides/permissions.md`.

Routers mounted under `/erudi` (in `core/api.py:register_routers`): `llms`, `hardware`, `knowledge_base`, `conversations`, `startup`, `user_settings`, `permissions`, `memory`, `skills`, `mcp`, `secrets`, `providers`, `diagnostics` (from `domains/`) plus `health` (from `core/health.py`, not a domain). The frontend hits `http://127.0.0.1:27182/erudi/...` (see `frontend/src/config/api.js`). Every request carries the launch's session token in `X-Erudi-Session` (`src/core/session_token.py`, #89): Electron main mints it per launch (`frontend/src/utils/sessionToken.js`), hands it to the backend in `ERUDI_SESSION_TOKEN` (environment, never argv; the backend pops it so its children never inherit it) and to the window through `backendAPI.getSessionToken()` (preload, app window only); the backend refuses everything without it (401, before routing, health included; only a CORS preflight passes), and a backend started without a valid one refuses every request. A packaged app never takes a token from outside; `npm start` takes the developer's `ERUDI_SESSION_TOKEN` (export the same value to the hand-started backend; `scripts/dev/dev-start.sh` does). Every other client holds it: the e2e suite and the packaged-app launcher read it in the window over CDP, the quality session and `smoke_boot.py` mint their own, the eval harness reads it over CDP. A new client of the API, or a new route, needs nothing more; a new request path in the renderer goes through `services/api/client.js`. Every route, parameter and schema property is classified in `backend/tests/quality/api_surface.json`, and every stream or trace event type (`"t"`) is registered in `EVENT_CAPABILITIES` (`src/core/capabilities.py`, an internal registry no route serves, beside `APP_CAPABILITIES` and the capability plan `backend/tests/quality/coverage.json`): `test_api_surface.py` and `test_event_registry.py` fail on a new one left out. How to update each contract file: `docs/dev/contracts.md`.

**The agent's shell** (`src/shell`, `docs/guides/shell.md`). One `bash(command)` tool (bashkit, pinned; network off, embedded Python on, 30 s per call, output capped head + tail, a past output sent as its light copy), on a conversation's work folder mounted at `/workspace`, offered on the web tool's wire gate (plain and agentic turns, never systematic). Every command runs on a mirror of the folder in `<home>/mirrors/<instance id>/` (an APFS clone on macOS, hard links elsewhere, `cow.probe_mode`; neither, or a Linux volume that keeps no user extended attribute, which tells the mirror's folders from new ones on a reused inode: the fallback mode, which classifies the command by its text before running it on the folder, `shell/fallback.py`), its effects are measured by identity (`cow.diff`) and applied in four journaled phases (`cow.apply`: no-replace renames, the Trash last, never `rmtree` in the folder; `recover` at start before the mirror sweep). The tool decides its own calls (`SELF_DECIDING_TOOLS`: the permission middleware lets them through) from the effects' file keys (`files.read`/`create`/`move`/`overwrite`/`delete`; `move` is an item of the user's, asked by default, the agent's own moving under `create`), records its row with the effects (`tool_approvals.effects`) and pauses on its own `interrupt()`; resumed, it runs again on a fresh mirror and applies only what stays within the approval. Stop detaches a running command: its effects are never applied, its mirror goes when it returns (31 s at most); the shutdown waits `SHELL_MIRROR_DRAIN_SECONDS` for the mirror deletions, beside the KB embedder's stop, whose bound is longer. Auto mode's scope is `agent_created_paths` (each path with the identity of the agent's version: a path the user re-saved drops out) plus the paths the user typed in the conversation's stored questions (`permissions.in_auto_scope`). Identity is read with `os.lstat`, never `DirEntry.stat()` (no inode on Windows); `recover` acts only on an apply folder of Erudi's shape with a validated journal and never `rmtree`s; the fallback mode is a strict allowlist (`shell/fallback.py`: only a proven read with no redirection escapes the rules, every write follows them; none once a command outside the proof ran in the instance) and refuses `.erudi-` names; where the shell stands is `shell_state().cwd`. The card's sentences are built from the effects (`shell/effects.py`), one template per key in `tests/fixtures/shell_sentences.json` held by both sides. A conversation may work in a folder of the user's instead (`Conversation.folder_path`, fixed at creation, `ChosenSpace`; `docs/guides/shell.md`, "A folder of yours"): checked by the backend alone (`shell/folders.py`: resolved, refused by identity), never created, its presence read at each turn and each command (`folders.look`, bounded, one question at a time per folder), the shell not offered while it is missing; one command at a time per real folder, nested ones included (`FolderTurn`); a command that runs on the folder itself (a read, `shell/reads.py` only picks it, the read-only mount is the protection; every command in the fallback mode) gets a bashkit instance opened for it alone (`ShellSession._in_place`); a folder that holds Erudi's own (the user's whole home, `folders.erudi_parts`, read at each command) is never mounted itself, nor any folder above one of Erudi's or above a link on the way to one (such a link is seen, never moved, deleted nor replaced: `ErudiParts.links`, `Plan.protected`): `shell/compose.py` composes it, read-only at those levels, with one mount per other folder (`tests/test_shell_home.py` holds that no command reaches Erudi's data, in every mode); past `session.MIRROR_LIMITS` entries it gets the fallback mode; online-only files are stand-ins in the mirror, never opened (`cow.online_only`); a file the user saved meanwhile is a conflict (`Plan.versions`); an apply in it is recorded first in `<home>/applies/<instance id>/` (`shell/applies.py`) and only recorded ones are recovered. Nothing of Erudi's may ever stay in that folder, and no delete or Clear All Data touches it. `backend --bashkit-probe` checks bashkit, the Trash and the copy-on-write (`src/shell/probe.py`) in the frozen backend.

**External tools (MCP)** (`src/mcp_client`, `src/domains/mcp`, `docs/guides/mcp.md`). The user connects servers, online (streamable HTTP, a key or OAuth) or local (a command, started without a shell, with an allowlisted environment). `hub.py` keeps one `Connection` (an owner task that runs nothing of the library, and a task per try that holds the session, which the owner ends within a bound) per server that is on for everyone or in one conversation, started in the background after `ready`, stopped beside the conversation work (`MCP_STOP_SECONDS`, in the shutdown budget). A turn never waits for a server: `turn.py` builds the tools from the database (`mcp_tools`, written at each listing), leaves out those of a server that is not `ready` (`mcp_unavailable`, stream and trace) and those with no room (`SCHEMA_TOKENS`, named by `/context`). A tool is called through `langchain-mcp-adapters`' conversion with an interceptor that goes to the hub and never raises. It carries its own permission entry (`permission_of`: key `mcp:<server id>/<tool>`, default from the server's annotations, Ask without one or once its definition changed), and never a built-in tool's name. Everything a server writes is untrusted: `definitions.py` cleans and bounds it once, at the listing; a result goes through `without_markers` (`src/agents/plain_text.py`). A server's setup changes while it is stopped (`hub.stopped`). The local transport is ours (`stdio.py`), not the library's, whose process waits cannot be cancelled on Windows' selector loop. `mcp` and the adapters are imported in functions only. Keys and tokens live in the system's credential store through `src/core/secret_store.py`, the only module that imports `keyring` (docs/architecture.md, "Secrets"): never in a row, a log or an argv.

**Cloud providers** (`src/cloud`, `src/domains/providers`, `docs/guides/providers.md`). A provider is a row (name, protocol `openai` or `anthropic`, address, `key_ref`), never code; its models are `llms` rows with `local = 3` (`is_cloud`), listed by `/erudi/providers` only: every `/erudi/llms` list keeps to this computer, plus the KB assistants made from a cloud model (a row of their own with the same `provider_id` and `provider_model`, `fields_from_base`; what is learnt of the model holds for all its rows, `rows_of`; without their model or provider they become the orphans a deleted local base leaves, `local = 1` without `link`). `turn_target(llm)` (`src/agents/turn_target.py`) decides once, at the top of a turn, a title, a compaction or a context count, where it runs; the cloud target takes no lock, loads nothing and hands the runner an engine that answers its window only, so new engine probes in the runner stay optional (`getattr`), and nothing there reads `config.LLM_Engine`. `src/agents/cloud_model.py` has one client per protocol over `chat_model.erudi_client`, both giving the message shape a local model gives; the hosts of `RESPONSES_HOSTS` (OpenAI itself) are asked through the Responses API (`openai_responses.py`); Anthropic thinking never goes back, `reasoning_content` and encrypted reasoning go back to their writer. A refused optional field is a (field, value) pair left out for that model (`_refused`), never learnt from a title. Every provider error becomes a `CloudCallException` (`src/cloud/failures.py`) raised `from None`: the SDKs' own hold the key. Requests go through `src/cloud/http.py` (no redirect, a fixed list of headers, the key set last, no proxy for this computer or its network). A key belongs to an origin (`address.origin`), lives in `src/core/secret_store.py`, and never enters a log, a response or a pydantic constraint. Tests use the double `tools/inference-mock/provider_mock_server.py`.

**The agent's memory** (`src/memory`, `docs/guides/memory.md`). One `.md` file per memory, first line the title: `<home>/memory` (global) and `<home>/conversations/<workdir_id>/notes` (a conversation's), no table; `files.py` is the only module that touches them (an id is looked for among the folder's entries, never made into a path; an edit carries its `revision`, 409 `changed`; forgetting is the Trash). `index.py` builds the last section of the system prompt from the titles (stable bytes, a budget per model size, a title can open no line nor marker), only on a turn that carries the shell. `remember`, `note` and `forget` are bashkit builtins that only record (`shelf.py`): `ShellTurn` decides on the recorded changes with the measured files, under `memory.global` (Ask) and `memory.conversation` (Allow), and writes them after the files are applied, so a refused, stopped or conflicting command changes none; `/erudi` is read-only. `access.py:memory_access` is the one place that says who reads and writes what (never an ephemeral conversation; the general switch; the conversation's own). "Memory" in the engines is the computer's: a feature name there keeps to `memory_brake` and the like.

**Engine singleton.** `BaseEngine` keeps `_model`, `_tokenizer`, `_model_id`, `_last_used` as class attributes shared across requests, guarded by `_generation_lock` (taken through `_acquire_generation_lock`). An idle cleanup task (`start_cleanup_task`, 30 s tick) is registered in `lifespan`; its threshold `_max_idle_time` is the Settings idle delay (`user_settings.idle_unload_minutes`: 5, 15, 30 or 60 minutes, 0 = never; 5 by default, so a release about 300-330 s after the last use), applied by `set_idle_unload_minutes` to the engine left after the CUDA-to-CPU swap at boot and again on every settings PUT. `POST /erudi/llms/loaded/unload` (`{"llm_id"}`) unloads that model on demand through `BaseEngine.unload` (`try_generation_guard`: 409 while busy or when another model is loaded; the cleanup is shielded from a cancelled request). One child serves one set of weights: a KB assistant row copies its base's weights folder, so a live child serving those weights is re-keyed to the asking id (`adopt_loaded_model` — called by the runner at the start of every turn and manual compaction before the id-keyed probes, by `unload` with the row's link, and by `get_model_and_tokenizer`), never stopped and respawned; read-only callers outside the generation lock (the `/context` gauge, the template caps the reasoning lever plans with) answer by id or weights through `loaded_child_serves` / `chat_template_caps(llm_id, link)` without re-keying; `GET /erudi/llms/loaded` names the model that last used the child; `GET /erudi/llms/generation/status` (`{"busy", "holder": {"kind", "conversation_id"} | null, "waiting"}`, lock-free) names who holds the generation lock, from the `GenerationHolder` label each guard carries (unlabelled takers read `maintenance`; `load` while a load runs in the background, below); a model load is never awaited shielded: a turn, a title or a manual compaction resolves its model through `run_load_detached`, so a request stopped while the child loads leaves at once and the load finishes in the background, registered as `BaseEngine._pending_load`, and the next lock acquirer settles it before anything else (`settle_pending_load`, called by `_acquire_generation_lock`; guards take `model=ModelRef` and `stop_load`): the same model (id or weights) waits for it, another model stops it, the Unload button and a delete of that model stop it, `try_generation_guard` counts it as busy otherwise, the idle, memory and contention ticks skip their sample while it runs (`load_in_progress`, `settle_load=False`: a tick never holds the lock waiting for a load), and the shutdown stops it (`request_load_stop` right after the turns are interrupted, which also refuses every load that would start afterwards, then `stop_pending_load`, bounded from the latest of that request and the load's own stop); a stopped load raises `ModelLoadCancelledException` at its next check (each GGUF read and NVML step of the spawn context, every readiness poll, after the chat-ping) and terminates the child it spawned, never an error nor a CUDA failure code; a background load that fails is kept (`BaseEngine._failed_load`, for `FAILED_LOAD_TTL_S`, 60 s, cleared by Unload) and raised, failure code included, to the next request for the same model without a second load, taken by the first that shows it to the user (a turn, a compaction; a title reads it and leaves it); deleting an assistant re-keys a child keyed to it to the surviving row sharing the weights instead of stopping it; and the brake's reload record, the idle/manual unload record and the llama.cpp window memory are keyed by the resolved artifact path so they follow the weights across sibling ids (the child's alias, `erudi-<first id>`, is cosmetic). Don't instantiate engines — call class methods on the result of `BaseEngine.get_engine()`. Selected engine lives in `src.core.config.LLM_Engine`.

**Adding an engine.** Subclass `BaseEngine`, implement every `@abstractmethod` (`get_model_and_tokenizer`, `generate_stream`, `get_hardware_info`, `get_performance_evaluation`, `get_flat_hardware_data`), set `FORMAT_TAG` to the HF library tag of the pre-built artefacts it loads (`mlx` / `gguf` — the catalog, the HF search and the by-link download gate are all filtered on it), then wire it into `BaseEngine.get_engine()`. There is no local HF→engine-format conversion: the app only downloads pre-built quants. Keep OS/hardware branching out of services — it belongs in engines.

**Exceptions.** Raise `AppBaseException` subclasses (`EngineException`, `ModelNotFoundException`, `InvalidInputException` in `src/core/exceptions.py`); the global handler in `core/api.py` returns structured JSON. Don't raise bare `Exception` in domain code.

### Launcher contract

`backend/run.py` is **not** a thin wrapper — it's the production entrypoint expected by the Electron main process and emits newline-delimited JSON events on stdout: `starting`, `ready`, `shutdown`, `startup_error` (the lifespan shares the channel via `src/launcher/events.py` for `phase` and `engine_notice`, the catalog refresh for `catalog_updated`) (codes: `DATA_DIR_IN_USE`, `NO_PORT_AVAILABLE`, `CRASH_BEFORE_READY`, `PORT_TIMEOUT`, `IMPORT_ERROR`, `DATA_PREP_ERROR`, `UNEXPECTED_ERROR`, `POLLING_ERROR`). Before anything touches the data folder it takes an OS lock on `<data dir>/backend.lock` (`src/launcher/data_dir_lock.py`, `flock` / `msvcrt.locking`, released by the OS however the process ends) and stops with `DATA_DIR_IN_USE` when another backend holds it (logged at INFO: main respawns for up to 30 s while the previous backend ends); a packaged Electron app also takes `app.requestSingleInstanceLock()` (not in dev, which shares its key with an installed app), so a second launch focuses the running window and quits. It scans ports `27182-27199` (canonical port 27182 — the digits of e; the scan stops short of the inference pools at 27200+) and falls back to killing the PID on the middle of the window if all are busy. Every shutdown path (SIGTERM/SIGINT, stdin EOF, parent death) goes through `request_shutdown`, which interrupts the model downloads at once (`interrupt_active_downloads`) and the conversation turns (`interrupt_active_turns`, `src/domains/conversations/turns.py`: each one ends like a Stop, its answer saved, and its stream still ends on `done`), then tells a model load in progress to stop and refuses any new one (`request_load_stop`: after the turns, so a turn waiting for its load leaves on the interrupted path; before the drain, which a title loading the model would otherwise hold); the lifespan does both again, in that order, then its first step waits for every piece of conversation work (bounded, `CONVERSATION_WORK_STOP_SECONDS`: uvicorn starts the lifespan in the instant it cancels the requests still open, whose `finally` still writes), then it interrupts the downloads again and waits for their tasks (bounded) before it stops anything they write to, and an interrupted download leaves its job `running` and its files for the next start's cleanup; before the engine cleanup it waits for the stopped load (`stop_pending_load`, `LOAD_STOP_TIMEOUT_SECONDS` counted from the stop request, so the wait overlaps uvicorn's and the drain); the prune of older checkpoints a turn left running is cancelled as the lifespan shutdown begins, right after the load stop (`request_checkpoint_prune_cancel`, `src/domains/conversations/checkpoint_prunes.py`: its batch in flight rolls back, no prune starts afterwards), and waited for before the ephemeral purge and the checkpointer close (`cancel_checkpoint_prunes`, `CHECKPOINT_PRUNE_CANCEL_SECONDS` counted from that request, so the wait overlaps the drain). The exit is bounded: the launcher stops waiting for the server thread `EXIT_GRACE_SECONDS` after the lifespan set `app.state.services_stopped`, and `arm_exit_deadline` (armed before the `shutdown` event is written; `emit_event` drops an event whose reader is gone instead of raising) ends the process if a thread (a transfer parked in a network read) still holds the interpreter's exit after that. The 60 s hard limit from the request is an ERROR: the next start may pay a crash recovery; a server loop too stuck to begin the lifespan shutdown (`app.state.services_stopping`, set first thing by `_stop_services`) is given up `LIFESPAN_START_LIMIT_SECONDS` after the request instead, also an ERROR. Electron (restart, Clear All Data, quit) waits `BACKEND_SHUTDOWN_GRACE_MS` (`frontend/src/utils/backendShutdown.js`) before its hard kill: longer than the backend's own outer bound (the stdin poll, the hard limit, `EXIT_GRACE_SECONDS`), and every bounded wait of a clean shutdown fits inside the hard limit; both sides are checked against `backend/tests/fixtures/shutdown_budget.json`, so a new shutdown wait goes into that table. Preserve this protocol if you touch the file. Two separate modes answer outside it. `backend --build-flags`, run by the CI on the frozen backend and never by Electron, prints `SMOKE_BUILD=`, `SEAM_LOCK=` and `SEAM_MODULES=` lines (`src/core/build_flags.py`) and exits 0 before anything starts, with no JSON event. So does `backend --bashkit-probe` (`src/core/bashkit_probe.py`, run by the CI on the frozen backend): one `PROBE <name>=PASS|FAIL` line per check of the shell tool's dependencies, then `PROBE_RESULT=`; it exits 1 on any FAIL.

### Smoke builds and release builds

`smoke_build_enabled()` (`src/core/build_flags.py`) is the lock every inference-mock seam checks: open outside a frozen build, and in a frozen one only when the `_erudi_build_flags` module compiled into the PYZ (loaded by PyInstaller's PYZ loader) holds `SMOKE_BUILD = True` exactly; no module, a copy from anywhere else, or any other value keeps it closed. `src.seams` (`SEAM_PACKAGES`) is the package reserved for seam code, absent from every release: seam code lives there alone, imported only inside `if smoke_build_enabled():` (`tests/test_inference_seams.py` guards it). Five call sites replace the children, the published model catalog and the system's credential store with test doubles for the end-to-end suite: `BaseLlamaCppEngine._spawn_program` (`ERUDI_MOCK_INFERENCE_ARGV`, a JSON array replacing `[llama-server]` without looking the binary up; the rest of the argv is `_full_spawn_argv`'s, the exact argv passed to `Popen`, security flags included), `_mlx_vlm_server_runner._import_mlx_vlm_server_main` (`runpy` on `ERUDI_MOCK_MLX_SERVER`, or `ERUDI_MOCK_MLX_EMBEDDER` for an argv carrying `--embedding-model`, after everything else the runner does, with the runner's parameters appended as `--erudi-*`; the child reports through `child_warning` only), `llama_embedder._server_command` (`ERUDI_MOCK_EMBEDDER_ARGV`), `catalog_refresh.arm_catalog_seam` (`ERUDI_MOCK_CATALOG_URL`, a loopback address, with the test key of `src/seams/catalog.py` as the only one trusted) and `secret_store._choose` (`ERUDI_MOCK_KEYRING`, the JSON file that holds the secrets). Their names live in `build_flags.SEAM_VARIABLES` (each listed in `backend/.env.example`); an armed seam needs `ERUDI_DATA_ROOT` and refuses with a WARNING without it. At boot the lifespan logs `inference mock active: <variables>` (WARNING) when a seam is armed, `seam variable set but seam inactive: <variables>` (INFO) when one is set with the lock closed, nothing otherwise (`docs/dev/architecture/engines.md`, "Inference-mock seams"). A smoke build hidden-imports the seam modules, their imports, and the imports of the doubles its MLX child runs from the checkout (`pyi_build_flags.seam_hiddenimports`, `mock_sources`). The doubles are test tooling, never shipped: `tools/inference-mock/` holds the inference mock (llama, mlx and mlx-embeddings modes, a strict argv that exits 2 on an unknown flag, the `[MOCK:...]` directives, token holds through `ERUDI_MOCK_CONTROL_DIR`), the GGUF/MLX fixture builders, and the Hugging Face mock the end-to-end launcher points `HF_ENDPOINT` at (`hf_mock_server.py`: the fixture repositories, a fake e5 snapshot, the Hub routes `huggingface_hub` calls), documented in its `README.md`; the Windows/Linux embedding double is `backend/tests/fixtures/fake_llama_embedding_server.py`. The three specs generate the flags module through `backend/pyi_build_flags.py` from `ERUDI_SMOKE_BUILD` at build time (`1`: smoke build, set by `app-build-smoke.yml`; unset or `0`: release, pinned to `0` by the release builds; anything else fails the build), put its directory first in `pathex`, exclude `src.seams` from a release, and fail the build unless Analysis collected that generated file; the runtime never reads the variable. The release builds (`release.yml`: macOS, Windows CPU, Linux CPU; `release-cuda.yml`: the two CUDA legs; every step of a leg in the composite action `.github/actions/release-build`) check each leg's frozen backend before publishing: `scripts/ci/check_build_flags.py` (the PYZ table of contents, the flags module compared with the generated one without running it, and `--build-flags`), then a canary boot with every seam variable set, whose `backend.log` must say `seam variable set but seam inactive`, must not say `inference mock active` nor `inference mock refused`, and which must write nothing into `backend/dist`; the smoke gate runs the same check with `--expect-smoke true`, which requires every module of `src/seams/` in the PYZ and `SEAM_MODULES=present:src.seams`. Every release and smoke leg also runs `backend --bashkit-probe` with `ERUDI_PROBE_TRASH=1`. See `BUILD.md`, "Smoke builds and release builds".

### Frontend layering

```
frontend/src/
├── main.js              Electron main: spawns/kills backend (process group on POSIX,
│                        taskkill /F /T on Windows), parses backend JSON events,
│                        owns auto-update via electron-updater
├── preload.js           contextBridge surface for the renderer
├── renderer.js          React entry
├── App.jsx              react-router-dom routes (paths in utils/routes.js)
├── pages/               top-level screens (ChatPage = the home page, ConversationPage, ArenaPage, …)
├── components/          shared UI (Tailwind + lucide-react + framer-motion); AppLayout puts the
│                        one Sidebar and the SearchPalette around every page
├── contexts/            React contexts (KnowledgeBase, DownloadModal)
├── services/api/client.js  fetch wrapper with retry + timeout + error normalization
├── config/api.js        API_BASE_URL = http://127.0.0.1:27182/erudi
└── utils/               logger, hardwareTransform
```

`nodeIntegration` is off — anything renderer-needs-from-Node goes through `preload.js` via `contextBridge.exposeInMainWorld` and `ipcMain.handle`.

`frontend/e2e/` holds the Playwright end-to-end suite (`@playwright/test`, pinned with the lock): specs (`*.spec.js`) that drive the **packaged** app over CDP, never `npm start`, with the inference children replaced by the mocks of `tools/inference-mock/`; their helpers (CDP, backend API, backend log and its ERROR allowlist, the mock's control directory) carry Vitest unit tests (`e2e/**/*.test.js`). `frontend/e2e/groups.json` puts every spec in exactly one group (checked by `backend/tests/test_run_e2e_suite.py`) and names the runner OSes the suite runs on (`platforms`); `scripts/ci/run_e2e_suite.py` starts one app per group on a fresh data root (`scripts/ci/launch_packaged_app.py --e2e`) and runs that group's specs while it is up; a group with `"launches": 2` then quits its app and starts it again on the same data root (`--relaunch`, the close of each launch checked) for a second run of its specs, which see the launch they run in (`ERUDI_E2E_LAUNCH`) and what the first launch kept (`helpers/relaunch.js`). Each test fails on a backend ERROR record written since the previous test unless it allows it, and the run fails on any ERROR record of the whole log no test allowed. A spec reads UI state through `data-testid` attributes, and installs the fixtures of the engine it drives (`helpers/hfFixtures.js`: GGUF on Windows and Linux, MLX on macOS, from `ERUDI_E2E_ENGINE`). `scripts/dev/mac_e2e.sh [group...]` builds the test app and runs the suite on a Mac in one command (the maintainer's check before a pull request that changes the app is queued, "CI gates"). See `frontend/e2e/README.md`.

**Model catalog.** The rows with `local = 0` come from the newest catalog on the computer: the bundled snapshots (`src/database/catalog_snapshot_<format>.json`, their sequence in `catalog_snapshot_version.json`, bundled by the specs) or the last published one, saved in `<data>/catalog/` and verified at each read (`src/database/catalog_store.py`). `src/database/catalog_refresh.py` looks for a newer one ten seconds after the start, then daily, or after 15 min to 4 h while GitHub is out of reach (switch `user_settings.catalog_refresh_enabled`; no request without a committed public key), applies it through `Database_Seeder.apply_catalog` (the boot's reconcile: installed rows untouched) and emits `catalog_updated`. A published catalog is read through `src/core/catalog_trust.py` alone, with the highest sequence ever applied (`startup_variables.catalog_sequence`) as the floor, for a download and for the saved catalog; any failure keeps the catalog in use. See `docs/dev/catalog-publication.md`, "How the app reads it".

## Conventions

- **Python**: `snake_case` files/functions, `Capitalized_Snake_Case` classes (yes, with underscores — see `MLX_Engine`, `CUDA_Engine`), absolute imports from `src.*`. Use `pathlib.Path`, never string paths. Logging via `from src.core.logging import logger` — no `print()` in production paths.
- **Error logging follows `docs/logging.md`** ("Logging rules"): one record per failure, written where it is handled (the request handler, the task boundary), at the level of what happened — `ERROR` with the traceback when the operation did not happen, `WARNING` when the app degraded on its own, `INFO` for a 4xx the client asked for.
  No silent `except`/`catch` without a comment saying why; a parent logs its children's deaths (inference child, backend, renderer); secrets (`HF_TOKEN`, the llama-server `--api-key`, database URLs) never reach a log line.
- **ASCII-only where it executes or gets parsed**: log-message literals (`logger.*(...)` strings) and machine-parsed bundled data files (e.g. `alembic.ini`) must stay ASCII-only — no `→`, `—`, accents. Non-ASCII is fine in comments and docstrings (Python reads source as UTF-8 regardless of locale).
- **Async-first.** Don't block the event loop with synchronous I/O in endpoints/services.
- **Ruff config** (`backend/ruff.toml`) only enforces `F` + `E7`. `E501`/`E402`/`F841`/`E701` are intentionally ignored — don't reintroduce them as blockers. `ruff format` is the project's only formatter, and `backend/ruff.toml` sets `line-length = 100` at the top level so the formatter and the linter agree without CLI flags. The root `ruff.toml` carries the same width for the Python outside `backend/` (`scripts/ci/smoke_boot.py`, the dev-tooling modules in `scripts/dev/` and the eval harness in `tools/eval-harness/`); ruff picks the nearest config per file and never merges the two. `ruff format` runs from `.pre-commit-config.yaml` and is checked in CI — never hand-format around it.
- **Frontend**: ESLint + Prettier are enforced by CI (`lint:check`, `format:check`).
- **Frontend copy is translated**: no hardcoded user-facing string in JSX or in the Electron menus/dialogs — every string is a `t('ns:key')` over `frontend/src/locales/<lang>/*.json` (`en` source of truth; `fr`, `es`, `zh`), guarded by `locales.test.js` and the `i18next/no-literal-string` ESLint rule. See `docs/i18n.md`.
- **Documentation moves with the code, in the same change** — see `CONTRIBUTING.md` (Documentation).
- **Documentation is present-tense** — see `CONTRIBUTING.md` (Documentation).
- **Tests, mocks and contracts move with the code, in the same change** — see `CONTRIBUTING.md` (Tests, mocks and contracts move with the code). The packaged-app E2E suite (`frontend/e2e/`, mocked inference via `tools/inference-mock/` and the embedding double), the engine wire contract (`backend/tests/fixtures/wire_contract.json`), the API/event registries, and the DB migrations with their schema tests are updated by the PR that changes the behaviour they describe; backend-ci fails on the mechanical part, and the minimal real-server contract runs against a real `llama-server` when its inputs change and at every release tag, so the mock cannot drift silently.
- **Commits**: `type(scope): description` (`feat`, `fix`, `docs`, `chore`, `ci`), carrying no attribution trailers.
- **Branches and pushes**: see `CONTRIBUTING.md` (Git) — squash-merged through a protected, must-be-up-to-date `main`, so never rebase/amend a pushed branch and don't groom branch history.
- **Requirements**: never edit a single platform file blindly. Common deps live in `backend/requirements/meta/base.txt`; platform/hardware specifics in `meta/*-specs.txt`; entrypoints (`entrypoints/dev/*.txt`, `entrypoints/prod/*.txt`) compose them. Each prod entrypoint's full resolution, together with the build tool (`meta/build.txt`, PyInstaller), is locked in `lock/<entrypoint>.txt` (one file per package, by sha256), generated by `scripts/dev/lock_backend_requirements.py` (`py -3.12 scripts\dev\...` on Windows) and never edited by hand: any requirement change regenerates the locks in the same commit (`tests/test_requirements_lock.py` fails otherwise). The release and smoke builds install the lock alone, in hash-checking mode, into a fresh venv (`scripts/ci/install_backend_requirements.sh`) and fail when the venv differs from it; backend-ci checks each lock resolves on its own OS (`scripts/ci/check_backend_lock.py resolution`; the macOS lock at a release tag or on dispatch, and in the maintainer's local run) and installs each dev entrypoint within the versions of its OS's prod lock, so the tests run on the shipped versions. Read `backend/requirements/README.md` before adding a dep.

## Data and storage

- **Embedded PostgreSQL + pgvector** via `pgserver` (pip wheels, no Docker, no system install). The FastAPI lifespan boots the cluster (`src/launcher/postgres_runtime.py`, data dir `backend/data/postgres/` in dev; user-writable dir via `runtime_paths.py` in packaged builds), creates the `erudi` database + `vector` extension, then binds SQLAlchemy through `init_database(url)` (psycopg3, `postgresql+psycopg://`). Every `start_postgres` also enforces a per-cluster password: generated once into `<data_dir>/erudi_db_password`, set on the `postgres` role, required by every `host` rule of `pg_hba.conf` (`scram-sha-256`; `local` socket rules stay `trust`), and carried by both handle URLs — never log a URL unmasked, and never put it on a command line (`backup.py` hands it to `pg_dump` via `PGPASSWORD`). Never import `db_engine` by value — read it via `database.core` attributes after init. pgserver stops the postmaster on `cleanup()` only when its handle list `<pgdata>/.handle_pids.json` is exactly the calling process, so `start_postgres` first prunes every entry that is not a live backend (same program as this process, started before the list was last written; a dead backend's pid is soon reused, by any process on Windows) and `stop_postgres` stops a postmaster `cleanup()` left running (`pg_ctl -w stop -m fast`, one `WARNING`) unless another live backend still holds it — both under pgserver's own inter-process lock. A postmaster left running at quit dies with the backend and costs a crash recovery on the next start.
- **Server settings sized for one user** (`src/launcher/postgres_settings.py`): every `pg_ctl start` the backend runs carries them as `-o "-c name=value"` (the `pg_ctl` wrapper in `postgres_runtime.py`), so first boot, crash recovery and watchdog restarts all get them, and no configuration file is written; a postmaster joined while already running keeps its own until it restarts (one INFO line). `max_connections` is computed from the pool sizes declared there (business SQLAlchemy engine 2 + 10 overflow, `pool_timeout` 30 s then a `DATABASE_BUSY` 503, KB `PGEngine` 1 + 2, checkpointer, the drain engine 1 + 0 with `pool_timeout` 2 s and `SET LOCAL lock_timeout = '2s'` — the messages that slip into an answer at its tool steps, `src/domains/conversations/mid_turn.py`, a busy one skipping the boundary in silence —, `NullPool` migration engine, `pg_dump`, direct connections, margin) — a new pool or connection goes into that budget, and `init_database` (business and drain engines)/`init_kb_store` create their pools from it. Values and their measurements: `docs/architecture.md` (Persistence).
- **The agent's home** (`runtime_paths.home_dir`): `~/.erudi` in a packaged app, `<data dir>/home` in dev and under `ERUDI_DATA_ROOT` (so a test, a QA run or a dev backend never touches the installed app's), `ERUDI_HOME_DIR` when set; created at the first write (`ensure_home_dir`, which marks it `.erudi-owned`, and Clear All Data deletes it through `dataLocations.js`). It holds `conversations/<workdir_id>/`, a conversation's work folder (`Conversation.workdir_id`, a UUID; `src/domains/conversations/workdirs.py`): created at the agent's first write, marked with this instance's id (`<data dir>/erudi_instance_id`), to the Trash with its conversation (`src/utils/trash.py`, the one door to `send2trash`), deleted for good for an ephemeral one, and swept at start when its conversation is gone; a folder another instance marked, or one without a marker, is never touched. The test suite points `ERUDI_HOME_DIR` at a temporary folder and replaces the Trash with a folder of each test's own (`fake_trash`).
- One database, three tenants: business tables in `public` (SQLAlchemy), LangGraph checkpointer tables in `public` (`AsyncPostgresSaver`, conversation state; only a thread's latest checkpoint is read, and the older ones are deleted by `prune_thread` in `src/agents/checkpoint.py` — after every turn that ends normally by one worker for the whole process, one pass at a time, 5 s of work per pass, and to the end after a take-back or a regenerate — in batches each under the saver's lock with a 1 s `statement_timeout`, on the saver's own connection), KB chunks in `rag.kb_chunks` (langchain-postgres `PGVectorStore`). The schema all three build on a fresh cluster is snapshotted in `backend/tests/fixtures/db_schema.json` (`test_db_schema_snapshot.py`): a migration or a library upgrade that changes it regenerates the snapshot in the same change (`python scripts/dev/contract_snapshots.py db-schema`).
- Knowledge Base = hybrid retrieval over `rag.kb_chunks`: dense HNSW (cosine) on `multilingual-e5-small` embeddings (384-dim, `query:`/`passage:` prefixes mandatory) + sparse tsvector (`pg_catalog.simple`) fused by RRF (k=60). The embeddings come from a dedicated child process on every platform (`embeddings.get_embeddings()` → `ChildE5Embeddings`; `src/ingestion/embedder_child.py` manager — ports 27400-27499, per-spawn API key, `/health` + 1-input `/v1/embeddings` probe, ingestion lease, fixed 5-minute idle release, pre-started when a conversation with a KB opens, started on a background thread once an ingestion job's first file has been read and holds text to index, so the spawn overlaps its chunking and the tokenizer load; each job ends with a `KB job N timings:` INFO line, `docs/logging.md`), outside every engine class, gauge and brake (the Settings delete the downloaded model through `delete_embedding_artifact`: refused while a job indexes or the model downloads, after the child is stopped under its own locks; a job takes its lease before it checks the model is there): on macOS a second `mlx_vlm.server` over the local e5 snapshot the #146 gate downloads (`src/ingestion/mlx_embedder.py`), on Windows and Linux the bundled CPU `llama-server --embedding` over the e5 Q8_0 GGUF that ships in the installers (`src/ingestion/llama_embedder.py`; at start the fp32 snapshot an older version downloaded is deleted there once the GGUF is in place). The app ships no torch and no sentence-transformers. The test suite embeds through `tests/_e5_reference.py`: `ChildE5Embeddings` over vectors recorded from the real child (`tests/fixtures/e5_reference_vectors.json`; a KB test that asserts e5 semantics runs `strict_e5_reference`, and new texts are recorded on macOS with `pytest <files> --record-e5-reference`). Inputs are bounded at e5's 512-token window Erudi-side (`chunking.truncate_to_tokens`). Ingestion pipeline lives in `src/ingestion/` (DocumentReader → non-destructive cleaning → 3-pass token-accurate chunking ~180 tokens/15 % overlap → `add_kb_chunks`); chunking counts with the e5 tokenizer frozen in `src/ingestion/e5_tokenizer.json.gz` (loaded with `tokenizers` alone, collected by the PyInstaller specs, held to `transformers` by `tests/test_e5_tokenizer.py`; about 250 MB, so loaded on demand and released 60 s after its last use by a reaper thread the lifespan stops, `chunking.TOKENIZER_IDLE_SECONDS`, and never loaded by `truncate_to_tokens` for a text that provably fits), and each chunk stores its count as `token_count` in `langchain_metadata`, which the retrieval token budget reads (a chunk without one, ingested before counts were stored, is counted when retrieved); per-file dedup via `KnowledgeDocument` SHA-256. Images/scanned PDFs are accepted as `pending_vision` (no OCR tier bundled yet). ⚠ langchain-postgres 0.0.17 freezes the first query's `fts_query` on the shared hybrid config — always search through `search_kb_chunks` (fresh config per call).
- Tests run against a REAL throwaway pgserver cluster (session-scoped fixture in `tests/conftest.py`); per-test isolation via outer-transaction rollback. PG sequences are non-transactional — never assert absolute pk values.

## CI gates (must pass before merge)

- **Backend** (`.github/workflows/backend-ci.yml`, Python 3.12, two legs, three at a release tag or on dispatch; the dev entrypoint installed within the versions of the leg's prod lock): `check_backend_lock.py resolution` on the prod locks of the leg's OS, `compileall`, `ruff check backend scripts tools`, `ruff format --check backend scripts tools`, `from src.main import app`, `pytest tests/ -q --durations=25 --ignore=tests/e2e -m "not mlx_only and not quality"` (the 25 slowest tests of each leg listed in its log) in three steps with those options, each test in exactly one: `Tests (process trees)` (`PROCESS_TREE_TESTS`: the quality session's tests, `test_launch_packaged_app.py`, `test_windows_job.py`), `Tests (postmaster kills)` (`POSTMASTER_TESTS`: `test_db_watchdog.py`, `test_postgres_runtime.py`) and `Tests (the rest)`, which ignores every file of the other two, so a runner that loses its connection (the job then ends with no log) shows which group was running (`test_ci_merge_queue_legs.py` holds the partition); then the eval harness suite (`tools/eval-harness`, its own pytest root, run from that folder with the same venv and `--timeout=300`, without `-x` so a leg reports every harness failure at once, and advisory (`continue-on-error`, a warning annotation on failure) because the harness is the team's measurement tool, not the product: a few dozen deterministic tests (process classification, and the quit that signals only the elected Erudi main, by PID, after checking it again, disk accounting, report comparison, parsers), no sleep, no sampling, no model, no network; the step runs even when the backend tests failed). Every leg runs with `-x`. The `ubuntu-latest` and `windows-latest` legs (job `backend-ci`) gate merges; the `macos-15` leg is a job of its own (`backend-ci-macos`, the same steps through YAML anchors, the same check name `backend-ci (macos-15)`), advisory (`continue-on-error`), that runs on `v*` tags and on `workflow_dispatch` alone: GitHub's hosted macOS runners are scarce, so no workflow takes one on a pull request or in the merge queue, `push` takes release tags only (the merge queue already ran the Linux and Windows legs on the very tree that lands), and a tag's concurrency group carries its commit. `continue-on-error` covers a failure of the job's steps, not a job that never gets a runner: that one is cancelled and turns its run red. Before queuing a pull request, the maintainer runs the full backend suite on a Mac and resolves the macOS lock there (`python scripts/ci/check_backend_lock.py resolution backend/requirements/entrypoints/prod/mac-silicon-prod.txt`), plus `pytest tests/ -m mlx_only` when the change touches the MLX surface (the MLX engine, its child, the engine base classes and memory brake it shares, the MLX embedder child, the macOS requirements and the `mlx_only` tests), one local model at a time, and notes the run, with its commit, in a comment on the pull request; this is a practice, nothing in CI enforces it. Before a pull request that changes the app is queued, the maintainer also runs the packaged-app end-to-end suite on that Mac (`scripts/dev/mac_e2e.sh`, `frontend/e2e/README.md`, "Running it locally"), on the commit to be queued, and notes its result with that commit; a documentation-only or CI-only change is exempt. `backend/tests/test_ci_merge_queue_legs.py` holds which check runs on which event and the required check names. `pytest.ini` sets `timeout = 600` so a hung test fails instead of consuming the job. The Ubuntu leg runs against `CPU_Engine` only — keep CPU paths working. It also runs the minimal real-server contract in its own step: `llama-server` compiled from the submodule (cached by its commit) answering the engine wire contract the inference mock is held to; it runs only when the change touches one of its inputs (`INPUT_PATHS` of `scripts/ci/llama_contract_infra.py`: the llama.cpp pin, `wire_contract.json` and its generator, the real-server test and its helpers, the inference mock, the server's build script, that script, and the workflows that run the contract and compile its server, `backend-ci.yml` and `cache-warmer.yml`) and on every release tag (`v*`, which backend-ci runs on: the systematic real-contract run, which the release workflows do not wait on and the maintainer reads before promoting), a base that cannot be read running it, and a failure is a failure (a submodule that cannot be fetched fails after three tries); the server is restored from the Actions cache and verified against the sha256 stored beside it, never written by backend-ci: `cache-warmer.yml` compiles and saves it on `main` (`docs/dev/contracts.md`, "Engine wire contract").
- **Frontend** (`.github/workflows/frontend-ci.yml`, on pull requests and in the merge queue, never on a push to `main`; Node 22 — Babel 8 and Vitest 5 together need `^22.18.0 || ^24.11.0 || >=26.0.0`): `npm ci`, `npm run lint:check`, `npm run format:check`, `npm run test:run` (Vitest, the end-to-end helpers' unit tests included), `npm run build` (webpack bundles of main, preload and renderer, on every pull request commit; the full-app smoke compiles them too, on ready-for-review PRs and in the merge queue).
- **Full-app smoke** (`.github/workflows/app-build-smoke.yml`): builds the complete shippable app on Windows and Linux (job `app-smoke`) and, on dispatch alone, on macOS (job `app-smoke-macos`, the same steps through YAML anchors, advisory (`continue-on-error`); the macOS packaging is gated at the release tag by `release.yml` and the draft's QA), its backend frozen as a smoke build (`ERUDI_SMOKE_BUILD=1`, checked with `scripts/ci/check_build_flags.py --expect-smoke true`), then boots the BUNDLED backend and asserts it reaches `ready`. Like the release builds, it installs the backend's lock, hash-checked, into a fresh venv and fails when the venv differs from it (`scripts/ci/install_backend_requirements.sh`). An advisory step (`continue-on-error`, 15 min) then launches the packaged app itself on each leg (`scripts/ci/launch_packaged_app.py`: `--remote-debugging-port=0` read back from `<root>/electron/DevToolsActivePort`, a throwaway `ERUDI_DATA_ROOT`, Xvfb on Linux), waits for `/json/version`, for the window to render (an element in its `#root` that is not `AppErrorBoundary`'s error page, read over the app page's DevTools WebSocket, within the DevTools bound; an empty or crashed window fails the step and says what it showed) and for the backend named by the app log's `Backend reported ready on port N` to answer `status` and `db` `ok`, quits the app (page close on Windows and Linux, SIGTERM, a non-forced `taskkill`; each stage waits longer than `BACKEND_SHUTDOWN_GRACE_MS`) and checks the app log shows the graceful backend stop and no postmaster is left; durations go to the job summary and its logs are uploaded for 7 days on failure. On Windows and Linux only, a second step runs the Playwright end-to-end suite (gating on Windows, `--gate`, where a failed group fails the required Windows leg; advisory on Linux, `continue-on-error`) (`frontend/e2e`, `scripts/ci/run_e2e_suite.py`: one app per spec group, each on a fresh data root (two launches on one root for a group that checks what a relaunch keeps), within the time budget `groups.json` gives the group, measured from real runs: a group past its budget is stopped and reported, the runner never starts a group that could outlast the step, and the step's timeout is computed from the budgets (`step_timeout_minutes`, held by `test_run_e2e_suite.py`; `frontend/e2e/README.md`, "Budgets"), never raised by hand), each app started with `--e2e` (the inference-mock seams armed with the checkout's doubles, `HF_ENDPOINT` on the Hugging Face mock the launcher starts beside the app (`tools/inference-mock/hf_mock_server.py`: the fixture models, the e5 snapshot; nothing reaches the Hub), `ERUDI_DISABLE_AUTOUPDATE=1`, honoured only because the smoke gate packages the app with the `erudiSmokeBuild` marker, `-c.extraMetadata`): the job summary gets, as the run goes, each group's launch facts, one row per test and the close facts; a failure adds one annotation per failed group (an error on Windows, a warning on Linux) saying what happened, and uploads the logs, the mock journal and the Playwright traces for 7 days. The workflow's token is read-only (`permissions: contents: read`). No macOS step runs the suite, on a pull request or in the merge queue: the release does, on a test build of the tag's commit (`e2e-mac`, below). The Windows leg also installs a pinned published release (v1.1.2) and updates it with the new installer (`scripts/ci/check_win_update_over_release.ps1`, see `BUILD.md`, "Windows update over an existing install"). It is the heaviest gate and the one most likely to fail on a packaging change — it runs on `pull_request` (ready for review) and in the merge queue (Windows and Linux there). The Windows leg is the required check; **the Linux leg is advisory**, not required: Linux has never had a manual pass on real hardware, so its signal is not yet trusted enough to block a merge. Read it, don't ignore it.

The required checks of `main` are `backend-ci (ubuntu-latest)`, `backend-ci (windows-latest)`,
`frontend-ci` and `app-smoke (windows-latest, win-cpu-prod.txt, backend-cpu.spec, dist:win)`.
These workflows run on `pull_request` and again in the merge queue (their
macOS jobs on neither), on the candidate merged with `main` — so every change is validated twice, the second
time against the code it will actually land beside (backend-ci also runs on `v*`
tags, where it always runs the real-server contract; the release workflows do not wait on it). None of them filters on
paths: a required check that a path filter skips never reports at all, which
blocks the pull request forever. A push to `main` re-runs none of them: filling
the cache is the cache warmer's job.

GitHub's hosted macOS runners are short of capacity, and a job that gets none is cancelled after about 15 to 20 minutes ("The job was not acquired by Runner"): `retry-unscheduled-jobs.yml` (`scripts/ci/retry_unscheduled.py`) re-runs the failed and cancelled jobs of such a run, after Backend CI, App Build Smoke, Quality, Release quality, Release quality rehearsal and E2E mac, when at least one job was left without a runner (cancelled, no runner, that annotation) and the run's attempt is below 4. The run's other non-green jobs go with it, named in the job summary, only when each is a known dependent (a job named `annotate...`, which fails when a job it needs never ran); any other failure, a cancel by a concurrency group or by a person, or a run changed since (re-run by someone, a pull request moved past its commit) is left alone, and so are merge-queue entries and forks. A re-run requested with `GITHUB_TOKEN` may not raise the `workflow_run` of other workflows, so the retry fires at most until the fourth attempt, and `Release` is not retried: a re-run by hand chains Release quality after it, a re-run by this workflow may not, so the release's mac leg stays a maintainer's re-run. The workflow runs none of the run's code.

**The Actions cache** (10 GB per repository) has one writer per cache, on `main`:
**`cache-warmer.yml`**, on every push to `main`, for every cache but the CUDA
compile cache, which **`cuda-compile-cache.yml`** writes (below); every other run (pull requests, the merge queue, tags,
dispatches) restores `main`'s entries with `actions/cache/restore` and saves none,
and no workflow sets `cache:` on `actions/setup-python` or `actions/setup-node`.
Every key comes from `scripts/ci/actions_cache.py keys` (git object ids, the same on
every runner: `hashFiles` differs on a Windows checkout, whose line endings are
converted): `pip-<OS>-<arch>-py3.12-<tree of backend/requirements>` and
`npm-<OS>-<arch>-<blob of package-lock.json>` (restored by prefix too, so a pull
request whose requirements moved falls back to `main`'s previous entry),
`e5-gguf-<OS>-<hash>` and `llama-server-contract-<OS>-<submodule commit>-<build
script blob>` (exact only), and `ccache-cuda-<OS>-<submodule commit>-<hash>`
(Windows, Linux; by prefix too). The warmer's `plan` job lists `main`'s entries and starts
a `warm` leg only on a runner with a key missing (an evicted entry is missing too:
it is warmed, never skipped): Linux (pip, npm, the e5 GGUF, the contract's
`llama-server` with its sha256) and Windows (pip, npm, the e5 GGUF). There is no
macOS leg (a push to `main` takes no macOS runner), so no macOS entry is written
and the macOS jobs (release tags, release stages, dispatches) download, their
restore steps skipped. The warmer compiles the server with the dev venv's cmake
(`meta/dev.txt`), as backend-ci and N1 do on their own misses. Its `purge` job then
deletes, on `main`, the superseded entries of the keys the script names (matched on
their whole shape, `MANAGED`; a pip, npm or CUDA compile one once its successor exists), every
entry of a merge-queue or tag ref whatever its key, every entry of a closed or merged
pull request's ref (`refs/pull/<number>/merge`; the job reads each one's state,
`pull-requests: read`, and keeps the entries of an open one or of one it cannot read,
which fails it; one that no longer exists, HTTP 404 or 410, counts as closed), and `actions/setup-python`'s and `actions/setup-node`'s own keys on
any ref; any other key is left alone. The keys of any ref but `main` are chosen by
the code that ran there, so they are only matched, never printed. A merged pull
request's entries normally go with the push that merges it, else at the next push to
`main`, where a closed one's go too. No workflow
runs on `pull_request_target`, which GitHub restricts on public repositories by
default.
No action may save a cache of its own (`cache:` on the setup actions,
`use-github-cache` on `Jimver/cuda-toolkit`, set to `false`).
**The CUDA compile cache** is the ccache folder of a full, cold compile of the
CUDA `llama-server`, one entry per OS, keyed on the llama.cpp commit and a
sha256 of the CUDA toolkit version (`CUDA_TOOLKIT` in `actions_cache.py`, which
every `Jimver/cuda-toolkit` step of the writer and the release must install),
the OS's CUDA build script and `scripts/ci/install_ccache.py` (ccache 4.14.4,
downloaded from its release and checked against a pinned sha256, kept off
`PATH`). `cuda-compile-cache.yml` writes it on a push to `main` that changes one
of those inputs (a path filter: it is no check) and on dispatch from `main`,
compiling only on a lookup miss, with the release's own steps (runner image,
toolkit, lock, ccache, compile command; the tests hold them equal: a hit needs
the same compiler and command line); the warmer never compiles CUDA. The CUDA
legs of `.github/actions/release-build`, and nothing else, restore it (by
prefix too) and compile through it (`CMAKE_{C,CXX,CUDA}_COMPILER_LAUNCHER`,
`CCACHE_COMPILERCHECK=content`, `CCACHE_MAXSIZE=1G`, so two entries per OS and
the warmer's stay under 10 GB), then write its hits and misses, the runner image
and the compilers to the job summary, even after a failed compile. ccache reuses
an object only when its hash of the source and headers, the command line and the
compiler driver's content matches; that is ccache's guarantee, and what a CUDA leg
ships is still held by its three inference-binary checks. An entry is immutable
and its key does not name the runner image: an image update (a new MSVC) between
the write and a tag misses everything, and a maintainer deletes the entry and
dispatches the writer again. Unread for 7 days, an entry is evicted by GitHub: the
release checklist checks it before a tag (`docs/dev/release-qa-checklist.md`). Its size and its gain are measured on the
throwaway tag before anything is claimed (`BUILD.md`, "The CUDA compile cache").
`backend/tests/test_ci_cache_budget.py` holds all of it, and
`backend/tests/test_actions_cache.py` the script. To watch on the first runs: the
Windows entries are written on `windows-latest` and read on `windows-2022` too (the
Windows N1 leg, the Windows legs of the release builds, `.github/actions/release-build`
run by `release.yml` and `release-cuda.yml`). An entry restores only when its
version (its path and compression) matches as well as its key, so a reader on
`windows-2022` whose `Restore the pip cache` step logs `Cache not found for input
keys` while the warmer's `plan` summary lists that key as present has a different
version: compare the two runs' cache paths (`Find the pip cache folder`).

Not a gate, but worth knowing: **`llamacpp-build.yml`** compiles the inference
binary, and is the only pull-request check that does (once merged, a change of
the llama.cpp pin or of a CUDA build script is compiled again on `main` by
`cuda-compile-cache.yml`, for the release's CUDA compile cache). It is path-filtered to pull
requests touching `scripts/dev/backend/build-llamacpp-*` or the llama.cpp
submodule. Change a compile flag anywhere else and nothing verifies it before a
release tag. Its four legs are the four builds that ship: CPU and CUDA, on Linux
and Windows. It also starts what it compiles: the CPU binary is run with
`--version`, which prints llama.cpp's build header and exits 0 from the argument
parser without loading a model. The CUDA binary cannot be started on a runner —
ggml links the NVIDIA driver library (`libcuda.so.1` / `nvcuda.dll`, shipped with
the driver, not the toolkit), so the loader fails before `main()`. The Linux CUDA
leg checks instead that every dependency but that one resolves; the Windows CUDA
leg checks the CUDA runtime DLLs landed beside the server. The release builds
apply the same three checks to the copy PyInstaller froze into `backend/dist`,
which is a separate claim: the freeze copies the file into a new tree and can
pick up the wrong flavour, drop a sibling library, or lose the executable bit.
A tag runs two release workflows that publish to one draft: `release.yml` (job
`build`: macOS, Windows CPU, Linux CPU) and `release-cuda.yml` (job
`build-cuda`: the two CUDA legs, the slowest compile, in a run of their own so
the other installers and the quality stage that tests them never wait for
them). Every leg, a job named `build (<variant>)`, checks out and runs the one
composite action `.github/actions/release-build`, so no leg drifts from another;
the mac leg alone hands it the signing secrets. The CUDA legs compile the CUDA
flavour through `main`'s CUDA compile cache (above), and compile and
bundle the CPU flavour too (the processor engine runs it), and check each copy
at its own path: the CPU copy is started there as well, and must not carry the
CUDA runtime. Neither runs
inference: no CI job runs a llama.cpp model, only the release QA pass on real
hardware does. The exceptions are in `quality.yml`, below: it runs the MLX engine
on a real model, and its N1 legs run small real models on the CPU engine and the
MLX engine, from the sources or, after a release run, on the frozen backend of
the draft's installers.

Not a gate either: **`catalog-publish.yml`** (weekly and on dispatch, `main`
only) builds the model catalog of both formats on Linux
(`src/database/catalog_snapshot.py --format mlx|gguf`), holds it to the
last published one (`catalog_guard.py`, `catalog_ranking.guard`), and publishes it signed (Ed25519) on the fixed prerelease
`catalog`, which must never become the repository's latest release: the app's
updater reads that one. The private key is a secret of the environment
`catalog-publish`, read by the only step of the `sign` job, which uses no action
and runs only the runner's `openssl`; `publish` is the only job that may write.
Until a public key is committed, the weekly run ends green without building. A dispatch with
`build_only` builds from any branch and stops there, both catalogs kept as artifacts: what a change of
the discovery is judged on. The public keys and
the one verifier are `src/core/catalog_trust.py` (`cryptography` and the standard
library only); a catalog is never read another way. The bundled
`catalog_snapshot_*.json` are refreshed from it by the maintainer
(`scripts/dev/pull_catalog.py`, release checklist), never by a bot. See
`docs/dev/catalog-publication.md`; `backend/tests/test_catalog_workflow.py`,
`test_catalog_release.py` and `test_catalog_trust.py` hold it.

Not a gate either, and it must never become a required check:
**`quality.yml`**, the tests on real models and against the real Hub. Its
`hf-mock-contract` job holds the Hugging Face mock of the end-to-end suite to
the real Hub (`tests/contract/test_hf_mock_contract.py`, marked `network`,
opt-in with `ERUDI_TEST_NETWORK=1`), advisory, at the release tag, on dispatch
and on pull requests that change `huggingface_hub` in `backend/requirements/`
or the mock (`scripts/ci/hf_surface.py`; `docs/dev/contracts.md`, "Hugging
Face mock contract"). Its `mlx-integration` job runs
`pytest tests/ -m mlx_only` on `macos-15` (Metal works on the hosted runner) with
the real `mlx_vlm` child and the fixture model at the commit
`MLX_TEST_MODEL_REVISION` pins (`tests/conftest.py`), downloaded on every run
(the suite then runs with `HF_HUB_OFFLINE=1`) and never cached. The job only
restores `main`'s pip entry and writes no cache entry. It runs on `v*` tags and
on `workflow_dispatch`, never on a pull request: a change that touches the MLX
surface is run with `pytest tests/ -m mlx_only` on the maintainer's Mac (above).
Its `n1` jobs play the N1 gate (`docs/dev/quality-gates.md`, "N1 in CI"), one leg per job, on
a backend started from the sources: `ubuntu-cpu` and `windows-cpu` on pull
requests that touch the engine surface (`scripts/ci/n1_surface.py`: narrow on
purpose, the inference binary and its build, the locks, the engines (not the
files only the MLX engine runs), the model
factory and chat model, the embedder children, the wire contract and the
quality gate itself; anything else, this workflow included, runs N1 by a
dispatch on its branch, `gh workflow run quality.yml --ref <branch> -f
purpose=run`); `macos-mlx` never runs on a pull request, the three run on
dispatch. With `frozen_from: release:vX.Y.Z` (a release stage, a frozen
dispatch) the legs of a stage play instead the frozen backend unpacked from
that release's installers (`scripts/ci/fetch_draft_backend.py`: `n1`, the
three legs on the Linux AppImage, the Windows CPU setup and the macOS zip;
`cudabundle`, `cudabundle-win` and `cudabundle-linux` on the two CUDA
installers, without a GPU, so `CPU_Engine` and the CPU `llama-server` they
ship, on a subset of the scenarios); a frozen leg builds nothing, restores no
cache, installs the test tools alone and never runs the suite. A leg starts the session, provisions its models through the app's own
download (`--mode download`), runs `pytest tests/quality/n1` under each profile,
then always stops and writes `n1-status-<leg>.json`; the status alone is its
verdict (`scripts/ci/n1_leg.py verdict`: the job summary, an annotation, a
failed job unless `PASS`; `INFRA` when the requirements, the submodule, the
compile, the e5 conversion or, on a frozen leg, the installer's fetch failed for
the network before any session), advisory on a pull request. The job is bounded at 240 minutes, every step too, and the tests' bound
is a deadline (`n1_leg.py budget`: the time left minus the reserve the steps
after them need, at most 170) so the stop, the status and the uploads always
run. The ledger it applies is the pull request's own, else `main`'s (the
`ledger` job). A leg from the sources restores `main`'s pip entry, the
real-server contract's `llama-server` (verified against its digest; compiled on
a miss, and always on Windows) and the e5 GGUF (converted on a miss) read-only;
a frozen leg restores no cache. The weights are downloaded by the app
on every run, never cached. Dispatch inputs: `purpose` `run` runs the three N1
legs, the suite and the mock contract; `calibrate` runs them and records each
leg's verdicts
(`scripts/ci/fold_calibration.py record`, the artifact `n1-calibration-<leg>`,
kept 90 days), and the `calibration` job folds the last ten calibration and tag
runs per leg into what may be armed, what to disarm and the risk bounds (it
arms nothing), reading the records only through the runs the Actions API lists
(dispatches on `main`, and the `Release quality <tag>` runs of
`release-quality.yml`, of this repository) and stamping each with its run's
metadata; `frozen_from` (`release:vX.Y.Z`, a published release) and `stage`
(`n1` or `cudabundle`) replay a release stage, its installers fetched by the
workflow's own `fetch` job with its read-only token. `workflow_call` (inputs
`frozen_from`, `stage`, no purpose) is the release stages' entry:
`release-quality.yml` after a release run (the event there is `workflow_run`),
which records each leg as a tag calibration run, and
`release-quality-rehearsal.yml`; a call without its frozen source is refused,
and its groups and ledger artifact carry the stage. A frozen leg writes beside
its status what it judged (`n1-binding-<leg>.json`), and fails its start when
the extraction named no backend. A tag push runs the suite, not N1. Never in
the merge queue, never at night (no `schedule`), nothing on a draft pull
request. A new push cancels the pull request's own run; across pull requests
each N1 leg runs one job at a time (`concurrency: quality-n1-<leg>`, one running
and one pending, so the legs hold at most two of the organisation's 20 hosted
runners); GitHub cancels a pending job when another
queues: a cancelled job did not run, re-run it by hand. The MLX
fixture skips instead of failing when it cannot run,
so `scripts/ci/check_mlx_junit.py` reads the junit report and fails the job
unless the sentinel test passed, none failed and every skip is one of the
opt-in ones it lists (an xfail, or a module-level skip of a module with no
`mlx_only` test, is reported, not counted). `TestToolCallReal` runs in a
separate step that reports without gating: it failed once on the runner and
passes on a Mac, and the cause is not established; it stays advisory until it
is. On a failure the step keeps the whole response in the assertion and the
child's log (`ERUDI_TEST_ARTIFACTS_DIR`), and the job uploads both.

**The release's quality stages** (`docs/dev/quality-gates.md`, "The release
stages"). `release-quality.yml` runs when a release run completes
(`workflow_run` on `release.yml` and `release-cuda.yml`) and plays the stage
that follows it: `n1` after `release.yml`, `cudabundle` after
`release-cuda.yml`, so `n1` never waits for the CUDA compile; neither release
workflow calls anything of it, so a defect on the quality side never stops the
build legs or the draft. GitHub runs `main`'s definition at that moment: the
stages a tag gets, and the engine and scenarios they play, are `main`'s then.
Both runs are named `Release quality <tag>`. A `gate` lets only a `v*` tag push
of this repository through, with at least one build leg green, and names the
stage from the run's workflow path and the stage's legs
(`release_quality.py gate --workflow`); `fetch-draft` (`contents: write`: a
draft is listed only to a token that may write) takes each of those legs'
installer from the draft; `quality-<stage>` calls `quality.yml` with
`frozen_from: release:<tag>`, the other stage's call skipped; `annotate-<stage>`
(`contents: write`, `scripts/ci/release_quality.py`) holds each status to its
binding (the tag, the installer's sha256 the draft still holds, this run at no
later attempt; else stale, `GATE_RED`), puts each leg's `n1-status-<leg>.json`
among the draft's assets and rewrites the stage's "Quality" block between its
own markers in the draft's notes, reading the release right before every
write and writing nothing more once it finds it published; it fails when a
status was substituted (missing, unreadable, stale). A red leg is a red run and
a red block, which the maintainer reads before the QA pass (from the first
green block, `n1`) and the promotion; `release-promote.yml` refuses unless
every build leg of both release runs of the tag is green
(`release_quality.py builds`), unless every quality status on the draft lets
the release go (`release_quality.py statuses`: every leg's status of both
stages among its assets, uploaded after the run's `updated_at`, so a build leg
re-run since makes them stale, each stage's block in its notes, and each status
downloaded and `PASS`; the `e2e-mac` status, binding and block when the tag's
own `groups.json` runs the suite on macOS, bound to the commit the tag names
now and `PASS`; every capability of the tag's release `active` in its
`coverage.json`; `INFRA`, an upstream drift and a capability not `active` only
with the dispatch's `waive_infra` (`<leg>=<issue>`), `waive_drift`
(`<model>=<reason>`) or `waive_capability` (`<capability>=<reason>`), a waiver
that matches nothing refused; quality-gates.md, "What the promotion requires")
and while a `Release quality <tag>` run is in progress (checked first, and
again after `builds` and `statuses` in one step right before publishing,
which then publishes only while the tag still names the commit they read;
`dry_run` runs them all and publishes nothing), runs from `main` only (both
jobs refuse another ref), and joins
no concurrency group (the annotations' group, `release-quality-annotate-<tag>`,
holds the annotate jobs alone, at most one of each run at a time, so none is
evicted). No job takes a `quality-`
concurrency group (quality.yml's own). The `n1` run also runs **the macOS
end-to-end suite** (`e2e-mac`, `.github/workflows/e2e-mac.yml`; quality-gates.md,
"The macOS end-to-end job"), the only macOS run of the suite: it rebuilds the
app from the tag's commit as a test build (the signed installer has no seam:
the smoke flag, the smoke marker, `electron-builder --mac dir`, never
published, read-only token, artifacts `e2e-mac-*` only), runs every group of
the tag's `groups.json` on the MLX engine (`run_e2e_suite.py run --gate`; the
launcher's `--e2e` on macOS arms the MLX seams, leaves the processor engine
unforced, uses Chromium's mock keychain and names the engine in
`ERUDI_E2E_ENGINE` so the specs install the MLX fixtures), and leaves
`e2e-mac-status.json` bound to the tag, its commit and the run
(`scripts/ci/e2e_mac.py`); `annotate-e2e-mac`, after `annotate-n1`, writes it
and its block on the draft (`release_quality.py annotate --stage e2e-mac
--commit`). A tag whose `groups.json` does not name macOS among its
`platforms` (v1.4.2, every tag before the job) is skipped by name, never
counted as passed. The promotion requires that status `PASS` on a tag whose
suite runs on macOS;
`workflow_dispatch` on `e2e-mac.yml` replays the suite on any tag, read-only.
`release-quality-rehearsal.yml` (`workflow_dispatch`, `tag`) makes the same
calls on a published release with read-only tokens only (the two stages and
`e2e-mac.yml`), renders each stage's block to its job summary and keeps the
statuses in the run's artifacts. It cannot exercise the two release workflows' legs
through the shared action, the draft's fetch, the annotation's writes nor the
`workflow_run` trigger on each release run: the throwaway tag
`v1.4.99-rehearsal.1` must run them before the 1.5.0 tag.
`backend/tests/test_release_workflows.py` holds the build legs (each in
exactly one release workflow, the two jobs alike but for their legs, every
check on every leg), the trigger and the gate, the release workflows calling no
quality workflow, the promotion's count of the legs and its reading of the statuses and waivers, the permissions (each caller grants
what its callee declares) and the inputs of every call, the stages, the draft
checks, the promotion's wait, the rehearsal's read-only tokens and the
triggers (no `schedule`, no `pull_request_target`).

## Logs

- App log: `erudi-backend.log`, written by `frontend/src/main.js` in the backend's log folder, the same on the three OSes (`dataLocations.appLogFile`; `backend/logs/` in a run from source, `<root>/logs/` under `ERUDI_DATA_ROOT`). Main creates that folder and marks it as Erudi's before its first line (`frontend/src/utils/appLog.js`), so the log is there when the backend never starts; only when that folder cannot be created or written does the log go to the temporary folder, and every path the app shows is the file really written. Clear All Data deletes the log file by file before its folder, and the three files released versions left in the temporary folder; a start that finishes a clear writes its own lines back (`settle`). Besides the backend's output and the renderer's logger, it receives the window's console errors (`[renderer:console] ERROR`, `frontend/src/utils/rendererConsole.js`: those no other writer records, their paths reduced to file names) and a failed preload script, so a window that stays empty can say why. Backend's own logger writes to `backend/logs/backend.log`.
- The Electron side never hardcodes a data or log folder: `frontend/src/utils/dataLocations.js` resolves the backend's (Open Data Folder, Clear All Data, pasted images, the log folders Diagnostics may reveal) and is checked against `runtime_paths.py` through one table, `backend/tests/fixtures/runtime_paths_layout.json`. Move a folder in either and update the table. Clear All Data deletes a folder only when it carries `.erudi-owned` (`runtime_paths.OWNERSHIP_SENTINEL`, written by the backend for its data and log folders and by `utils/folderOwnership.js` for Electron's): a new folder Erudi deletes needs the same.
- MLX inference child: `logs/mlx-child-<port>.log` beside `backend.log` (`src/engines/mlx_child_log.py`). The `mlx_vlm.server` child has no pipe the parent can drain, so it redirects its own stdout/stderr there; the parent quotes the tail in every crash report. Two files per port, rolled at 2 MB, deleted on an orderly stop. See `docs/logging.md`.
- Frontend (production): electron-log default location.
