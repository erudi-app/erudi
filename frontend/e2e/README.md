# End-to-end suite

Playwright specs that drive the **packaged** Erudi app, the build a user
installs, over the Chrome DevTools Protocol. The backend, the engine, the
database, Electron and the renderer all run for real; only the inference
children (`llama-server`, `mlx_vlm.server`, the embedding child) are replaced by
the mocks of `tools/inference-mock/`, through seams that only a smoke build
carries (BUILD.md, "Smoke builds and release builds").

The suite never starts the app. `scripts/ci/launch_packaged_app.py` launches
it, waits for the DevTools endpoint and the backend's health, runs the suite
while the app is up, then quits the app and checks its shutdown. `npm start`
and a headless browser are no substitute: the specs test what ships.

## Layout

| Path                     | What it is                                                                       |
| ------------------------ | -------------------------------------------------------------------------------- |
| `playwright.config.js`   | one worker, one app, specs only (`*.spec.js`), reports to `test-results/`        |
| `fixtures.js`            | the `test` and `expect` every spec imports (below)                               |
| `boot.spec.js`           | the app boots on a fresh data root and shows the Models page offline             |
| `helpers/environment.js` | the app under test, from the launcher's environment                              |
| `helpers/cdp.js`         | the DevTools endpoint, the CDP connection, the app window                        |
| `helpers/backendApi.js`  | a small client for the backend the app spawned                                   |
| `helpers/backendLog.js`  | the backend log's records, the per-test ERROR check and its allowlist            |
| `helpers/mockControl.js` | the mock's control directory: holds, releases, journal                           |
| `reporters/summary.js`   | the run as Markdown, for the CI job summary                                      |
| `**/*.test.js`           | the helpers' unit tests, run by Vitest (`npm run test:run`), never by Playwright |

## What the launcher hands the suite

`launch_packaged_app.py <app> --e2e --data-root <dir> [--xvfb] --command-cwd frontend -- <command>`
starts the app with `--remote-debugging-port=0` on a fresh data root and, with
`--e2e`, in the end-to-end environment:

| Variable                    | Value                                                                                            |
| --------------------------- | ------------------------------------------------------------------------------------------------ |
| `ERUDI_MOCK_INFERENCE_ARGV` | `[<python>, <repo>/tools/inference-mock/mock_server.py]`: the chat mock in llama mode            |
| `ERUDI_MOCK_EMBEDDER_ARGV`  | `[<python>, <repo>/backend/tests/fixtures/fake_llama_embedding_server.py]`: the embedding double |
| `ERUDI_MOCK_CONTROL_DIR`    | `<data root>/mock-control`: holds and journal                                                    |
| `HF_ENDPOINT`               | `http://127.0.0.1:9`, a closed port: nothing reaches the Hugging Face hub, no model downloads    |
| `ERUDI_DISABLE_AUTOUPDATE`  | `1`: Electron never loads its updater                                                            |

`<python>` is the interpreter that runs the launcher; the embedding double
needs `tokenizers`, which the backend's venv has. A variable the caller already
set keeps its value. The seams arm only in a smoke build, and the updater switch
only in an app packaged with the smoke marker (`erudiSmokeBuild`,
`frontend/src/utils/smokeBuild.js`): a release ignores both. The launcher also
sets `ERUDI_FORCE_CPU=1` unless it is set, so every OS runs the CPU engine and
its chat child is the llama-mode mock; the MLX seams (`ERUDI_MOCK_MLX_SERVER`,
`ERUDI_MOCK_MLX_EMBEDDER`) are not set.

The command after `--` runs once the app is up, with the app's environment
plus:

| Variable                 | Value                                                                               |
| ------------------------ | ----------------------------------------------------------------------------------- |
| `ERUDI_E2E_CDP_PORT`     | the DevTools port the app bound                                                     |
| `ERUDI_E2E_BACKEND_PORT` | the backend's port, from the app log                                                |
| `ERUDI_E2E_DATA_ROOT`    | the data root: `logs/backend.log` (the backend), `logs/erudi-backend.log` (the app) |
| `ERUDI_E2E_SUMMARY_FILE` | where `reporters/summary.js` writes; the launcher adds it to the job summary        |

The command is not run when the app did not come up, and is stopped after
`--command-timeout` (600 s). Its exit code decides the launcher's.

## Writing a spec

Import `test` and `expect` from `./fixtures`, not from `@playwright/test`:

| Fixture                | Scope           | What it gives                                                                                                         |
| ---------------------- | --------------- | --------------------------------------------------------------------------------------------------------------------- |
| `e2e`                  | worker          | `cdpUrl`, `backendUrl`, `dataRoot`, `backendLog`, `appLog`, `controlDir`                                              |
| `appPage`              | test            | the app window over CDP; the test is traced, and a failure keeps `trace.zip` and a screenshot under `test-results/`   |
| `api`                  | test            | `get`, `post`, `put`, `patch`, `delete` on `/erudi/...`; a non-2xx answer throws `BackendApiError` (`status`, `body`) |
| `controlDir`           | test            | the mock's control directory                                                                                          |
| `backendLog`           | test, automatic | fails the test on an ERROR or CRITICAL record the backend wrote while it ran                                          |
| `allowedBackendErrors` | option          | `RegExp`s over a record's message that the test expects                                                               |

Rules the specs follow:

- **Read state back after every action**: through a `data-testid`
  attribute, the backend API or the mock's journal. A click that "worked" is
  not an assertion. A missing `data-testid` is added to the component in the
  same pull request.
- **Every user message a spec sends carries at least one `[MOCK:...]`
  directive, except a message slipped in while the model answers, which never
  carries one** (the mock's reading rule, `tools/inference-mock/README.md`).
  Echoes write directives back inert: assert on `[mock:`, not `[MOCK:`.
- **Holds**: `waitForHold(controlDir, token, { seen })` answers once the mock
  wrote `held-<token>` with a request id not in `seen` (a regenerate replays
  the token with a new id). Send what the turn must receive while it is held,
  wait until the app has mirrored each message (its queue entry, or its
  `data-testid`), and only then `releaseHold(controlDir, token)`.
- A hold never released ends after 90 s: the mock cuts the connection and the
  backend logs one ERROR, which a spec that lets a hold expire allowlists:
  `test.use({ allowedBackendErrors: [HOLD_TIMEOUT_ERROR] })`
  (`helpers/backendLog.js`).
- `readJournal(controlDir)` reads what each mock recorded (spawn argv,
  requests with their plan, hold transitions); it is how a spec asserts on the
  requests the model received.
- The specs share one app and run one at a time, in file order. A spec whose
  steps build on each other declares `test.describe.configure({ mode: "serial" })`.

## Running it locally

Build a smoke app first (BUILD.md, "Smoke builds and release builds"), from the
repository root:

```bash
# the backend, frozen as a smoke build (backend-cpu.spec on Windows and Linux)
ERUDI_SMOKE_BUILD=1 ERUDI_ALLOW_MISSING_INFERENCE_BINARY=1 \
  pyinstaller backend/backend-mac-silicon.spec --distpath backend/dist
# the packaged app, with the smoke marker (unpacked, no DMG, signed ad hoc)
cd frontend && npm ci && npm run build && npx electron-builder --mac dir \
  --config electron-builder.yml --publish never \
  -c.mac.identity=- -c.extraMetadata.erudiSmokeBuild=true && cd ..
```

Then run the suite against it, with the backend's venv active (the mocks run
with its Python):

```bash
python scripts/ci/launch_packaged_app.py frontend/dist/mac-arm64/Erudi.app/Contents/MacOS/Erudi \
  --e2e --data-root /tmp/erudi-e2e --command-cwd frontend \
  -- node node_modules/@playwright/test/cli.js test --config e2e/playwright.config.js
```

On a Mac where Erudi is installed, add `--arg=--use-mock-keychain`: the window's
network layer reads its cookie key from the `Erudi Safe Storage` Keychain item,
and when an Erudi signed otherwise created that item, macOS asks whether the
local build may use it. Until that prompt is answered no request from the window leaves (the
window stays on the loading screen) and the app does not quit on SIGTERM.
Chromium's mock keychain keeps the local build away from the item; deny the
prompt if one is already on screen.

The data root must not exist or be empty: the specs assume a first launch. On
Windows the app is `frontend/dist/win-unpacked/Erudi.exe`; on Linux,
`squashfs-root/AppRun` from `Erudi-*.AppImage --appimage-extract`, with `--xvfb`
on a machine without a display. `npx playwright show-trace
frontend/e2e/test-results/<test>/trace.zip` opens the trace of a failure.

## In CI

`app-build-smoke.yml` runs the suite on its Windows and Linux legs, on every
pull request ready for review and in the merge queue, right after the bare
launch step and before "Update over v1.1.2". No macOS step runs it there. The
step is advisory (`continue-on-error`, 20 minutes): its outcome never blocks a
merge, and no check of its own is added. When it fails, the job summary lists
each test, a warning annotation says so, and the `e2e-failure-<OS>` artifact
keeps the app and backend logs, the mock journal and the Playwright traces for
7 days.
