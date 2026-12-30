# Contributing to Erudi

Thank you for your interest in contributing. This document explains how the project is structured, how to set up a dev environment, and what we expect from pull requests.

---

## Table of Contents

- [How to contribute](#how-to-contribute)
- [Dev environment setup](#dev-environment-setup)
- [Project conventions](#project-conventions)
- [Backend guide](#backend-guide)
- [Frontend guide](#frontend-guide)
- [Submitting a pull request](#submitting-a-pull-request)
- [Good first issues](#good-first-issues)

---

## How to contribute

0. **Reporting a bug?** Open **Diagnostics** in the app (**Report a bug** at
   the bottom of the sidebar goes there — a small badge appears on it when the
   app has recorded a real defect since your last visit, and disappears once
   you open the page). It shows your version, hardware, engine and recent
   errors; when there is at least one, a *Copy the full report* button copies
   it all to your clipboard. Either way, **Report on GitHub** opens the bug
   report form with the first fields already filled — paste the copied text
   into the **Logs** field. Everything is read on your machine; the app sends
   none of it anywhere.
1. **Open an issue first** for anything non-trivial (new features, engine changes, architecture decisions). It saves everyone time if we align before you write code.
2. **Fork and branch** — branch off an up-to-date `main`, name your branch descriptively (`fix/cpu-engine-port-reuse`, `feat/ollama-backend`, etc.).
3. **Keep PRs focused** — one concern per PR. A bug fix doesn't need a refactor attached.
4. **Test on your platform** — at minimum run the dev stack end-to-end before opening a PR.

---

## Dev environment setup

See [README.md](README.md) for the full setup walkthrough. The short version:

```bash
# 1. Clone
git clone https://github.com/erudi-app/erudi.git && cd erudi

# 2. Backend (pick your platform script)
bash scripts/dev/backend/setup-mac-silicon.sh

# 3. Build llama.cpp (pick your platform script)
bash scripts/dev/backend/build-llamacpp-cpu-macos-silicon.sh

# 4. Run
cd backend && source venv/bin/activate && python run.py
cd frontend && npm install && npm start
```

---

## Project conventions

### Python

- Python 3.12 exactly — `pgserver` only publishes cp312 wheels, and CI pins `3.12` on all three OS legs
- No type annotations required on code you didn't write, but add them to new public methods
- Logging via the shared app logger: `from src.core.logging import logger` — no bare `print()` in production paths
- Exceptions: use `EngineException` (from `src.core.exceptions`) for engine errors, `DatabaseException` for DB errors — don't raise generic `Exception` in domain code
- Keep engine-specific code inside the engine classes (`CUDA_Engine`, `CPU_Engine`, `MLX_Engine`) — `base_engine.py` and `services.py` should stay platform-agnostic

### Formatting

Python is formatted by **`ruff format`**, and by nothing else. Ruff is also the
linter, so one tool covers both and there is no second formatter to disagree
with it. The width is 100 columns everywhere: `backend/ruff.toml` sets it for
`backend/`, and the root `ruff.toml` sets it for the Python outside it. Ruff
finds the right one per file, so no command here needs a flag. Frontend code is
formatted by Prettier, unchanged.

Let the hooks do it for you:

```bash
pip install pre-commit
pre-commit install
```

That runs `ruff --fix` and `ruff format` on the Python files in each commit,
pinned to the same version `backend/requirements/meta/dev.txt` installs and CI
uses. Or run it by hand, from the repository root:

```bash
ruff format backend scripts tools            # apply
ruff format --check backend scripts tools    # what CI asks
```

The tree was reformatted in one pass, so `git blame` on a Python file can land
on that commit instead of the change you were looking for. This makes git skip
it:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

GitHub's blame view already skips it without any setup.

### JavaScript / React

- ESLint config is in `.eslintrc.json` — run `npm run lint` before committing
- Components in `frontend/src/components/`, pages in `frontend/src/pages/`
- IPC between main and renderer goes through `preload.js` — don't add `nodeIntegration: true`

### Git

- Conventional commits: `type(scope): description` — `feat`, `fix`, `docs`, `chore`, `ci`. One logical change per commit (`fix(cpu-engine): stop the frozen build from reusing a stale port`)
- Branch from an **up to date** `main`; the repo requires branches to be current before they can merge
- **Never rebase or amend a branch you have already pushed.** Rewriting history forces a force-push, which dismisses reviews and strands inline comments on SHAs that no longer exist. When GitHub says your branch is behind, use **"Update branch"** (or `git merge origin/main`) and push normally
- Don't groom the branch history either — PRs are squash-merged through a merge queue, so the individual commits are discarded anyway
- Don't commit `.env` files, model files, `venv/`, `node_modules/`, or PyInstaller `dist/`/`build/` directories

### Documentation

**Documentation moves with the code, in the same change.** A pull request that
alters behaviour and leaves a page describing the old behaviour is incomplete —
not "to be finished later". Before you open it, search the repository for every
mention of what you touched (the function name, the endpoint, the file path, the
behaviour itself) and correct each one:

- `README.md` — what the app is and what it does
- `docs/` — the published site, `docs/privacy.md` above all
- Comments and docstrings next to the code you changed
- `CLAUDE.md` and this file, when a convention or a gate changes
- `QA-SCENARIOS.md`, when a scenario's expected result changes

This matters most where the documentation *is* the product. Erudi promises that
nothing leaves your machine, and `docs/privacy.md` is where that promise is
spelled out request by request. A page that still lists a request the app no
longer makes is not a stale detail; it is a false statement about the thing
people install this app for.

**Write in the present tense, describing what is true now.** Documentation is
not a changelog: no "this used to…", no "we fixed…", no history of how the code
got here. That story belongs in the commit message and the pull request, where
reviewers look for it. The page describes the software as it stands today.

### Tests, mocks and contracts move with the code, in the same change

Every functional or technical change adapts, in the same pull request:

- **the automated end-to-end tests** (`frontend/e2e/`): a flow you add or
  change is a flow the packaged-app suite must exercise;
- **the mocks** (`tools/inference-mock/` and the embedding double
  `backend/tests/fixtures/fake_llama_embedding_server.py`): the inference
  children are mocked in the end-to-end suite, so any change to how Erudi
  talks to `llama-server` or `mlx_vlm.server` (argv, endpoints, SSE shape,
  `/props`, `/v1/settings`, `/v1/cache/reset`, reasoning or tool-call fields)
  updates the matching mock in the same pull request; the same holds for the
  Hugging Face mock (`tools/inference-mock/hf_mock_server.py`) when Erudi
  calls the Hub differently;
- **the interface contracts between layers**:
  - API: routes and request schemas (`backend/tests/quality/api_surface.json`);
  - DB: every schema change ships its Alembic migration, and
    `test_migrations.py` and `test_entities_schema.py` hold the migrated schema
    and the ORM entities together; the checkpointer and `rag.kb_chunks` tables
    are held by a schema snapshot (`backend/tests/fixtures/db_schema.json`);
  - subprocesses: the engine wire format
    (`backend/tests/fixtures/wire_contract.json`), the NDJSON stream events
    (`EVENT_CAPABILITIES` in `backend/src/core/capabilities.py`), the
    launcher's lifecycle events (`backend/run.py`), and the cross-process
    tables `shutdown_budget.json` and `runtime_paths_layout.json`
    (`backend/tests/fixtures/`);
  - build contracts: a dependency change regenerates the locks
    (`scripts/dev/lock_backend_requirements.py`) in the same commit, and a
    change that affects what the frozen bundle contains updates the PyInstaller
    specs and their tests (`test_spec_files.py`).

CI enforces the mechanical part. `test_wire_contract.py` fails when the engine
wire format changes without the mock, and the mock rejects an unknown spawn
flag. `test_wire_field_reads.py` extracts the SSE and response fields the
parsers read from the code and compares them to the contract. A minimal
real-server contract runs against a real `llama-server` when one of its inputs
changes (the submodule pin, the wire contract, the mock) and on every release
tag, so the mock cannot drift silently; the full real-server suites
(`backend/tests/contract/test_real_llama_server_contract.py`,
`backend/tests/contract/test_real_mlx_server_contract.py`) run the mock suite's test ids
against each real server on demand, and `backend/tests/contract/test_hf_mock_contract.py`
holds the Hugging Face mock to the real Hub (`quality.yml`, job
`hf-mock-contract`). `test_api_surface.py` fails on an
unclassified route or request property, and `test_event_registry.py` fails on
an unregistered stream event. What CI cannot judge, whether the end-to-end
scenarios still describe the feature, is on the author and the reviewer: the
pull-request template asks for it explicitly. [docs/dev/contracts.md](docs/dev/contracts.md)
lists each contract, what turns it red, and the command that updates it.

---

## Backend guide

### Engine system

The backend selects an inference engine at startup based on hardware:

```
src/engines/
├── base_engine.py            ← abstract base + engine selection logic
├── cuda_engine.py            ← NVIDIA GPU via llama-server subprocess (Windows/Linux)
├── cpu_engine.py             ← CPU via llama-server subprocess (all platforms, fallback)
├── mlx_engine.py             ← Apple Silicon via mlx_vlm.server child process (macOS ARM)
└── _mlx_vlm_server_runner.py ← picklable target for the MLX server child process
```

The MLX engine runs `mlx_vlm.server` (pinned `mlx-vlm==0.6.17`), which is a
superset of `mlx_lm.server`: same wire protocol, plus vision and native tool
calling. There is no `embedder_engine.py` — embeddings are handled outside the
engine layer by `ChildE5Embeddings` in `src/ingestion/embeddings.py`, over a
dedicated embedding child process (`intfloat/multilingual-e5-small`, 384
dimensions; `src/ingestion/embedder_child.py`).

All three inference engines follow the same pattern: they spawn an
OpenAI-compatible HTTP server in a child process and talk to it over
`http://127.0.0.1:<port>/v1/chat/completions` (streaming SSE). The shared
lifecycle (port pick, two-stage `GET /health` + chat-ping probe, atexit
storage, idle-cleanup active marker, kwarg translation) lives in
**`BaseChatServerEngine`**; the SSE stream itself is read by `ChatOpenAI`
(`Erudi_Chat_OpenAI`, built by `src/agents/model_factory.py`). **`BaseLlamaCppEngine`**
sits between it and the CPU/CUDA concretes to factor the bits specific
to the `llama-server` binary (Popen lifecycle, GGUF picker, install-dir
resolution, `repetition_penalty → repeat_penalty` wire-name rename).

Inheritance:
```
BaseEngine
└── BaseChatServerEngine
    ├── MLX_Engine        (mp.Process + mlx_vlm.server)
    └── BaseLlamaCppEngine
        ├── CPU_Engine    (Popen + llama-server, -ngl 0)
        └── CUDA_Engine   (Popen + llama-server cuda, -c sized on the VRAM, -ngl -1 with fit)
```

Adding a new chat-server engine: subclass `BaseChatServerEngine` (or
`BaseLlamaCppEngine` if it wraps `llama-server`) and implement the four
hooks: `_spawn_child`, `_terminate_process`, `_proc_is_alive`,
`_resolve_model_artifact`. Register the class in `base_engine.get_engine()`.

### API domains

```
src/domains/
├── conversations/      ← chat, message history, context/memory
├── llms/               ← model catalog, download, management
├── knowledge_base/     ← multi-format ingestion, pgvector hybrid RAG
├── arena/              ← side-by-side model comparison
├── hardware/           ← hardware detection and scoring
├── user_settings/      ← persisted user preferences
├── diagnostics/        ← environment summary + filtered log tail for bug reports
└── startup/            ← first-run seeding, job cleanup
```

Each domain has `endpoints.py` (FastAPI routes), `repository.py` (DB queries) and `schemas.py` (Pydantic models); most also have `services.py` (business logic).

### Running backend tests

```bash
cd backend
source venv/bin/activate
pytest tests/                                            # full suite (local Mac)
pytest tests/ -q --ignore=tests/e2e -m "not mlx_only and not quality"    # the tests backend-ci runs (in three steps)
pytest tests/ -m "mlx_only"                              # only MLX integration (Mac; CI: quality.yml)
pytest tests/ -m "e2e"                                   # only full-stack e2e tests
```

Pytest markers (declared in `backend/pytest.ini`):

- `unit` — fully mocked, no external dep, runs everywhere
- `integration` — cross-component, may hit DB/filesystem
- `mlx_only` — requires Apple Silicon + `mlx-vlm` + a downloaded MLX model;
  skipped automatically off Apple Silicon by `is_mlx_platform()`
  (`backend/tests/_helpers.py`), which mirrors `BaseEngine.get_engine()`.
  In CI they run in the `mlx-integration` job of `quality.yml` (macos-15, not a
  required check), on release tags and on dispatch
- `e2e` — full-stack via FastAPI TestClient + real model
- `network` — hits the live Hugging Face API; opt-in via `ERUDI_TEST_NETWORK=1`.
  backend-ci skips it; the `hf-mock-contract` job of `quality.yml` runs the
  Hugging Face mock's contract (`tests/contract/test_hf_mock_contract.py`)
- `quality` — drives a real backend and a real model through the quality engine
  (`tests/quality/`); deselected in backend-ci, played by the N1 legs of
  `quality.yml`, see `docs/dev/quality-gates.md`

`pytest.ini` sets `addopts = --strict-markers`, so any `@pytest.mark.<name>` not
declared there is a hard error.

MLX integration tests use a shared session-scoped fixture
(`mlx_test_model_path`) that downloads `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
(~280 MB, Apache 2.0, no HF license accept) on first run via
`huggingface_hub.snapshot_download` — cached locally afterwards.

Test-mode environment variables:

- `ERUDI_TEST_THINKING=1` — enable the `<think>` token regression suite
  against `mlx-community/Qwen3-0.6B-4bit` (~600 MB)
- `ERUDI_TEST_GEMMA=1` — enable the Gemma `<end_of_turn>` EOS regression
  test against `mlx-community/gemma-3-270m-it-4bit`
- `ERUDI_MLX_TEST_MODEL_DIR=/path` — override the default HF cache for
  the standard MLX test model (offline / pre-seeded environments)
- `ERUDI_MLX_THINKING_MODEL_REPO=mlx-community/...` — override the
  thinking-test model repo
- `ERUDI_FORCE_CPU=1` — short-circuit GPU detection in
  `BaseEngine.get_engine()` to force `CPU_Engine` for testing fallback paths

### Updating a dependency

Backend dependencies are declared in `backend/requirements/meta/` and composed
by the entrypoints (`backend/requirements/README.md`). What a release bundles is
locked: `backend/requirements/lock/<platform>-prod.txt` pins every package of
each prod entrypoint's resolution, transitive ones and PyInstaller included, to
one file by its sha256, and the release and smoke builds install that lock and
nothing else.

1. Change the declared requirement (a pin in `meta/base.txt`, a new line in a
   `meta/*-specs.txt`, the PyInstaller pin in `meta/build.txt`, …). A dev tool
   (`meta/dev.txt`) is not locked: backend-ci installs the dev entrypoints
   within the prod lock of their OS, so the tests run on the shipped versions,
   and only the tool's own packages resolve freely.
2. Regenerate the locks, from any OS, with Python 3.12:

   ```bash
   python3.12 scripts/dev/lock_backend_requirements.py
   py -3.12 scripts\dev\lock_backend_requirements.py      # Windows
   ```

   The existing locks seed the resolution, so only what your change requires
   moves. To move a transitive package on purpose (a security fix in a package
   nothing declares), name it: `--upgrade-package <name>`. When pip reports a
   conflict with a locked version, rerun with `--upgrade-package` for the
   package it names.
3. Commit the requirement change and the locks together. The lock diff is the
   list of everything the change moves in the shipped app: say in the pull
   request why each native package that changes is expected to. backend-ci fails
   when a requirement file changed without the locks being regenerated, or a
   lock was edited by hand (`backend/tests/test_requirements_lock.py`), and when
   a lock does not resolve on its own OS (`scripts/ci/check_backend_lock.py
   resolution`). backend-ci resolves the macOS lock at a release tag or on
   dispatch only: on a pull request, run it on a Mac
   (`python scripts/ci/check_backend_lock.py resolution backend/requirements/entrypoints/prod/mac-silicon-prod.txt`).

Dependabot does not open version updates for the backend's Python requirements
(`.github/dependabot.yml` explains why). A security alert on a backend package
is fixed by hand the same way: bump the declared pin, or `--upgrade-package` a
transitive one, and regenerate. A Dependabot security pull request that edits a
requirement or lock file without the generator is closed and redone that way,
since nothing has resolved the set it proposes.

---

## Frontend guide

The frontend is Electron + React, bundled with webpack and packaged with
electron-builder (`frontend/electron-builder.yml`).

```
frontend/src/
├── main.js             ← Electron main process (backend lifecycle, IPC)
├── preload.js          ← IPC bridge (contextBridge)
├── renderer.js         ← React entry point
├── pages/              ← top-level route components
├── components/         ← shared UI components
└── services/api/       ← API client wrappers
```

### Useful commands

```bash
cd frontend

npm start            # dev mode (hot reload)
npm run lint         # ESLint with autofix
npm run lint:check   # ESLint without autofix (what CI runs)
npm run format:check # Prettier check (what CI runs)
npx vitest run       # unit tests (renderer + utils)
npm run dist:mac     # macOS DMG + zip
npm run dist:win     # Windows NSIS installer
npm run dist:linux   # Linux AppImage
```

Every user-facing string goes through `t('ns:key')` over
`frontend/src/locales/<lang>/*.json` — hardcoded copy in JSX or in the Electron
menus/dialogs is caught by the `i18next/no-literal-string` ESLint rule and by
`locales.test.js`. See `docs/i18n.md`.

### IPC pattern

Main process exposes handlers in `main.js` via `ipcMain.handle(...)`. The renderer calls them via the preload bridge:

```javascript
// preload.js — exposed to renderer
contextBridge.exposeInMainWorld('diagnosticsAPI', {
  getAppInfo: () => ipcRenderer.invoke('app:getInfo'),
  // ...
})

// main.js
ipcMain.handle('app:getInfo', () => ({ version: app.getVersion(), /* ... */ }))

// In renderer
const info = await window.diagnosticsAPI.getAppInfo()
```

Don't call Node APIs directly from renderer code. A handler that takes a path or
other input from the renderer checks it in the main process before acting on it
(`fs:readImageAsDataURL` and `logs:reveal` are examples), and the decision lives in
a tested module under `frontend/src/utils/`.

---

## Submitting a pull request

Run the same gates CI runs, locally, before you push.

**Backend** (`.github/workflows/backend-ci.yml`, Python 3.12, blocking on
`ubuntu-latest` and `windows-latest`). No pull request takes a macOS runner:
GitHub's hosted ones are scarce, so the `macos-15` leg runs at release tags and on
dispatch only (`gh workflow run backend-ci.yml --ref <branch>`, how to run a branch
on macOS without a Mac).
Before queuing a pull request, the maintainer runs the full backend suite on a
Mac and resolves the macOS lock there
(`python scripts/ci/check_backend_lock.py resolution backend/requirements/entrypoints/prod/mac-silicon-prod.txt`),
plus `pytest tests/ -m mlx_only` when the change touches the MLX surface (below),
and notes the run, with its commit, in a comment on the pull request. Nothing in
CI enforces that run. A macOS job that GitHub never gave a runner (cancelled with "The job
was not acquired by Runner") is re-run on its own, at most until the fourth attempt
(`retry-unscheduled-jobs.yml`), with the `annotate` jobs that failed for it; any
other failure is yours to read. The release's mac leg is the exception: re-run it by
hand, which chains the quality stage after it, and a re-run by that workflow may not. The commands:

```bash
ruff check backend scripts tools
ruff format --check backend scripts tools

cd backend
pytest tests/ -q --ignore=tests/e2e -m "not mlx_only and not quality"

# the eval harness suite, from its own folder
cd ../tools/eval-harness
pytest tests -q
```

**The packaged app on a Mac.** Before a pull request that changes the app is
queued, the maintainer runs the end-to-end suite on a Mac, on the commit to be
queued, and notes the result, with its commit, in the same comment:

```bash
bash scripts/dev/mac_e2e.sh            # every group; name groups to run fewer while working
```

It builds the test app and runs the suite on the MLX engine with the inference
mock, the run the release's macOS job does on the tag
([frontend/e2e/README.md](frontend/e2e/README.md), "Running it locally"). A change
to documentation only, or to CI only, is exempt. No pull request runs it on
macOS in CI, so this is the check that sees a macOS failure before the release.

**Frontend** (`.github/workflows/frontend-ci.yml`, Node 22 — Babel 8 and Vitest 5 together need `^22.18.0 || ^24.11.0 || >=26.0.0`):

```bash
cd frontend
npm run lint:check
npm run format:check
npm run test:run
npm run build
```

**Full-app smoke** (`.github/workflows/app-build-smoke.yml`) also blocks the merge,
through its Windows leg. It builds the complete shippable app on Windows and Linux, its backend frozen as a
smoke (test) build (`BUILD.md`, "Smoke builds and release builds"), then boots the
bundled backend and asserts it reaches `ready`. An advisory step (`continue-on-error`) then
launches the packaged app itself on each leg (`scripts/ci/launch_packaged_app.py`:
`--remote-debugging-port=0`, a throwaway `ERUDI_DATA_ROOT`, Xvfb on Linux), waits for
`/json/version`, for the window to render (an element in its `#root`) and for the
backend's health route, quits the app the way the OS does (page close, SIGTERM) and reports the durations in the job summary; its logs are uploaded for 7 days
when it fails. The Playwright end-to-end suite (`frontend/e2e`) then runs on the
Windows and Linux legs: on Windows a failed group fails the leg and blocks the
merge, on Linux it is advisory. A failed group says what happened in an
annotation and in the job summary, and the `e2e-failure-<OS>` artifact keeps its
logs and Playwright traces for 7 days (`frontend/e2e/README.md`, "In CI"). When
the merge queue drops a pull request on such a failure, read it first; a failure
that does not reproduce is re-run from the pull request's failed job, then the
pull request is queued again. On Windows it also installs a pinned
published release (v1.1.2) and updates it with the installer it just built. You cannot
reproduce it in one command, but it is the gate most likely to catch a packaging
or dependency change, so expect it to run for a while after you mark a pull
request ready for review. Its **Linux leg
is advisory** — Linux has never had a manual pass on real hardware, so a red Linux
leg is a warning worth reading rather than a merge blocker. Its **macOS leg runs
on dispatch only** (`gh workflow run app-build-smoke.yml --ref <branch>`); the
macOS packaging is checked at the release tag.

Every gate runs twice: once on your pull request, then again in the merge queue on
your branch merged with `main`. A green pull request can still fail in the queue if
`main` moved underneath it — that is the point of the second pass, not a flake.
Once merged, the commit is not tested again on Linux or Windows (the queue tested
that very tree); `main` runs the cache warmer.

Your runs restore the Actions cache (pip, npm, the e5 GGUF, the contract's
`llama-server`) and never write it: `cache-warmer.yml` writes `main`'s entries
after each merge (Linux and Windows; the macOS jobs, of releases and
dispatches, download). A pull request that changes `backend/requirements/` or
`frontend/package-lock.json` restores `main`'s previous entry and downloads the
rest; one that bumps the llama.cpp submodule compiles the contract's server.
Once merged, a bump of the submodule (or a change to a CUDA build script) also
starts `cuda-compile-cache.yml`, which compiles the CUDA `llama-server` through
ccache for the release's CUDA legs (a couple of hours on Windows); nothing waits
for it.

If your change touches the MLX surface (the MLX engine, its child, the engine
base classes and memory brake it shares, the MLX embedder child, the macOS
requirements and the `mlx_only` tests), no pull-request check runs it: run it on
an Apple Silicon Mac with `cd backend && pytest tests/ -m mlx_only`, one local
model at a time. In CI, `mlx-integration (macos-15)` of **`quality.yml`** runs
that suite on a real small model with the real `mlx_vlm` child on every release
tag and on demand (`gh workflow run quality.yml --ref <branch> -f purpose=run`).

If your change touches `huggingface_hub` in `backend/requirements/`, or the
Hugging Face mock of the end-to-end suite (`tools/inference-mock/hf_mock_server.py`,
its contract test, `scripts/ci/hf_surface.py`), **`quality.yml`** also runs
`hf-mock-contract (ubuntu)`: the mock's answers held to the real Hub's
(`docs/dev/contracts.md`, "Hugging Face mock contract"). It is advisory: a
drift is a warning annotation, not a red check; read it, and update the mock
in the same pull request. It also runs on every release tag and on demand.
Locally: `cd backend && ERUDI_TEST_NETWORK=1 pytest tests/contract/test_hf_mock_contract.py -m network`.

If your change touches the engine surface (how a model is served and read: the
engines, the model factory and the chat model, the embedder children, the locks
(files only the MLX engine runs excepted),
the llama.cpp submodule and its CPU build scripts, the quality session, plan and
scenarios; listed in `scripts/ci/n1_surface.py`), **`quality.yml`** also runs
the N1 gate on small real models: `n1 (ubuntu-cpu)` and `n1 (windows-cpu)`
(`n1 (macos-mlx)` runs on dispatch and at a release). A leg runs long (its job
is bounded at four hours); it is advisory (a red leg is a warning on the pull
request, never a blocked merge) and never runs in the merge queue. Only one leg
of each kind runs at a time across all pull requests, so yours may wait, or
show as cancelled when a later one queued: re-run it by hand. Its job summary
gives the leg's status and why; read a red one as you would a red test
(`docs/dev/quality-gates.md`, "N1 in CI", says how).

The surface is narrow because each leg holds a shared runner for hours. If your
change can move what a real model makes of the app's requests from elsewhere
(the agent runner, the conversations, the download path, the launcher, this
workflow), run N1 on your branch yourself:

```bash
gh workflow run quality.yml --ref <your branch> -f purpose=run
```

If your change touches `scripts/dev/backend/build-llamacpp-*` or the llama.cpp
submodule, **`llamacpp-build.yml`** will compile the inference binary for you and
then start it. It is the only place in CI that does either, so treat a failure
there as real: nothing else will catch a bad compile flag before a release tag.

Starting it means running `llama-server --version`, which prints llama.cpp's build
header and exits 0 from inside the argument parser, before any model is loaded.
That is enough to prove the file is a loadable executable for the target
architecture and that every library it links resolves — none of which a check on
the filename can tell you. The CUDA binary is the exception: ggml links the NVIDIA
driver library (`libcuda.so.1` on Linux, `nvcuda.dll` on Windows), which ships with
the driver rather than the toolkit, so a driverless runner cannot load it at all
and no argument changes that. The Linux CUDA leg checks that every *other*
dependency resolves; the Windows CUDA leg checks that the CUDA runtime DLLs landed
next to the server, which is what lets a user run the build with only a driver
installed. On a release tag, the release builds (`release.yml` and
`release-cuda.yml`, whose legs share `.github/actions/release-build`) apply the
same three checks to the copy PyInstaller froze into `backend/dist` — a separate claim, because the freeze
copies the file into a new tree and can pick up the wrong flavour, drop a sibling
runtime library, or lose the executable bit. The CUDA installers carry the CPU
build as well, for the processor engine: `release-cuda.yml` compiles it on the
CUDA legs, checks each copy at its own path, starts the CPU copy there too, and refuses
a CPU folder that holds the CUDA runtime. `llamacpp-build.yml` compiles all four
builds that ship (CPU and CUDA, Linux and Windows). Neither workflow runs
inference: no CI job runs a llama.cpp model, and the release QA pass on real
hardware is the first thing that does. The MLX engine is the exception: the
`mlx-integration` job above runs it on a real model.

Then:

1. Test the full dev stack end-to-end on your platform
2. Update every page your change makes inaccurate — see [Documentation](#documentation). No gate enforces this; a reviewer will ask
3. Write a clear PR description: what changed, why, and how to test it
4. Reference any related issues (`Closes #123`)

PRs are squash-merged through a merge queue, so keep the PR title in the
`type(scope): description` form — it becomes the commit on `main`.

PRs that touch engine code (`cuda_engine.py`, `cpu_engine.py`, `mlx_engine.py`, `base_engine.py`) should be tested on the relevant platform before merging.

---

## Good first issues

Look for issues tagged `good first issue` on GitHub. Some areas that are always welcome:

- **Documentation** — improve setup guides, add docstrings to undocumented methods
- **Tests** — the test suite has gaps, especially around engine selection and model download flows
- **Linux support** — the CPU and CUDA builds are produced by CI, but they get far less real-hardware testing than macOS and Windows
- **Error messages** — many engine errors surface as generic 500s; better user-facing messages are always useful
