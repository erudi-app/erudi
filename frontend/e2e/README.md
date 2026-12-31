# End-to-end suite

Playwright specs that drive the **packaged** Erudi app, the build a user
installs, over the Chrome DevTools Protocol. The backend, the engine, the
database, Electron and the renderer all run for real; only the inference
children (`llama-server`, `mlx_vlm.server`, the embedding child) are replaced by
the mocks of `tools/inference-mock/`, through seams that only a smoke build
carries (BUILD.md, "Smoke builds and release builds"), and the Hugging Face
Hub by the Hugging Face mock of the same folder: models are installed through
the app's real download path, from generated fixtures, and nothing reaches the
internet.

The suite never starts the app. `scripts/ci/run_e2e_suite.py` starts one app
per group of specs, each on a fresh data root, through
`scripts/ci/launch_packaged_app.py`, which waits for the DevTools endpoint,
for the window to render and for the backend's health, runs the group's specs
while the app is up, then quits the app and checks its shutdown. The window
renders when its `#root` holds an element that is not the app's error page,
read in the app's page (its `file://` page, never a DevTools window) over its
DevTools WebSocket (`Runtime.evaluate`): the loading screen renders without a
backend, so a window still empty when the DevTools bound of the launch runs
out is an app that did not come up, and a window on the error page
(`data-testid="app-error-boundary"`, `AppErrorBoundary`) is one whose first
render crashed. The launch fails, its specs do not run, and the error says
what the window showed (its URL, its document's state, whether `#root`
exists, or the exception the page answered with); the app log printed after
it carries the window's console errors (`[renderer:console] ERROR`,
`frontend/src/utils/rendererConsole.js`) and the boundary's record of a
crash. `npm start` and a headless browser are no
substitute: the specs test what ships.

## Layout

| Path                      | What it is                                                                                                                                                                                  |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `groups.json`             | the spec groups: each runs on an app of its own, on a fresh data root                                                                                                                       |
| `playwright.config.js`    | one worker, the group's specs (`ERUDI_E2E_GROUP`), `test-results/<group>/`                                                                                                                  |
| `fixtures.js`             | the `test` and `expect` every spec imports (below)                                                                                                                                          |
| `globalTeardown.js`       | the end of a run: the whole backend log against what the tests allowed                                                                                                                      |
| `boot.spec.js`            | the app boots on a fresh data root on the home page, the welcome dialog over it, and shows the Models page from what it ships                                                               |
| `download.spec.js`        | models downloaded from the Hugging Face mock: search, progress, cancel, install                                                                                                             |
| `chat.spec.js`            | an answer streamed, stopped, reloaded and titled; its reasoning folded; the settings window and the "+" menu                                                                                |
| `queue.spec.js`           | messages queued behind an answer: run in order, pulled back, handed back by Stop; a Stop before any word, or mid-answer, then the next message's request                                    |
| `slipped.spec.js`         | messages slipped into an answer at its tool step (on Knowledge Base assistants), on a strict template too                                                                                   |
| `errors.spec.js`          | turns that fail: out of memory then a clean retry, an overflow, a hold timed out                                                                                                            |
| `gestures.spec.js`        | edit, regenerate and take back anywhere; the summarized part after a compaction                                                                                                             |
| `images.spec.js`          | images kept until a summary absorbs them: both sent, counted, summarized                                                                                                                    |
| `catalog.spec.js`         | a model catalog published between two launches: picked up in the background, the installed model kept; the model it recommends, the warning before one too big; its Settings switch         |
| `model-update.spec.js`    | an installed model updated to the newer release of a published catalog, across a reload; its open conversation moves, the old model goes                                                    |
| `persistence.spec.js`     | a model and a conversation kept across a quit and a relaunch; a turn after it                                                                                                               |
| `settings.spec.js`        | the language and the idle delay, at once and after a relaunch; the engine switch                                                                                                            |
| `shutdown.spec.js`        | a quit while an answer is being written leaves no ERROR nor WARN from the window (checked where the quit leaves the window up: macOS)                                                       |
| `arena.spec.js`           | two panels, each a conversation: one answers after the other, history, settings of one panel, commands for every panel, a narrow window, a card per panel, own work folders, listed nowhere |
| `kb.spec.js`              | an assistant made from a document; agentic turns calling the knowledge base and the calculator                                                                                              |
| `memory.spec.js`          | the agent's memory: asked for on a card, read by the next conversation, a note, the Settings card, a file changed elsewhere, the switch                                                     |
| `providers.spec.js`       | cloud models against a provider double: added from Settings, a conversation on one beside a held local answer, the memory switch, a failure, the provider gone, deleted                     |
| `skills.spec.js`          | the skills: imported, listed in the prompt, forced by `/name`, switched off, written by the agent and installed on a card that always asks                                                  |
| `folders.spec.js`         | a conversation in a folder of the user's: picked on the home page, read, changed, a delete refused, moved away and back, kept when the conversation is deleted                              |
| `shell.spec.js`           | the agent's shell: a command that creates, an answer that streams, a delete refused on its card, a new file allowed, a Stop that applies nothing                                            |
| `approvals.spec.js`       | approval cards answered (once, refused with a reason, stopped, always), the Settings card and `/permissions`; a card left at the quit, interrupted                                          |
| `helpers/environment.js`  | the app under test, from the launcher's environment                                                                                                                                         |
| `helpers/groups.js`       | the group's specs as Playwright's `testMatch`, its global timeout                                                                                                                           |
| `helpers/cdp.js`          | the DevTools endpoint, the CDP connection (a local browser: file inputs get paths), the app window                                                                                          |
| `helpers/backendApi.js`   | a small client for the backend the app runs, and the read of the launch's session token in the app window                                                                                   |
| `helpers/backendLog.js`   | the backend log's records, the ERROR checks and their allowlist                                                                                                                             |
| `helpers/mockControl.js`  | the mock's control directory: holds, releases, journal                                                                                                                                      |
| `helpers/catalog.js`      | a signed model catalog, published for the app through the mock                                                                                                                              |
| `helpers/hfFixtures.js`   | the Hugging Face mock's repositories the specs download, and their capabilities                                                                                                             |
| `helpers/provision.js`    | a model installed through the real download path, and a Knowledge Base assistant of it (a turn with tool steps), for specs that need one                                                    |
| `helpers/conversation.js` | a conversation driven through the window; the mirror wait; the mock's turns                                                                                                                 |
| `helpers/echo.js`         | the tools and the system prompt the model is given, out of an `echo-history` answer                                                                                                         |
| `helpers/locales.js`      | the interface's sentences, in the language the window speaks                                                                                                                                |
| `helpers/images.js`       | real PNG images of a chosen size, and the query that sends one                                                                                                                              |
| `helpers/providerMock.js` | the cloud provider double a spec starts and stops, and what it was asked                                                                                                                    |
| `helpers/relaunch.js`     | a group of two launches: each launch's tests, what the first keeps for the second                                                                                                           |
| `helpers/quitLog.js`      | what the app log says about one quit: the window's lines during the stop, its errors and warnings                                                                                           |
| `reporters/summary.js`    | the run as Markdown, appended to the CI job summary test by test                                                                                                                            |
| `**/*.test.js`            | the helpers' unit tests, run by Vitest (`npm run test:run`), never by Playwright                                                                                                            |

## Groups

`groups.json` names the runner OSes the suite runs on (`platforms`: `Linux`,
`Windows`, `macOS`; `run_e2e_suite.py` refuses any other, and the macOS job of
a release runs only a tag whose manifest names macOS) and maps each group to
its spec files (paths under `e2e/`) and its time budget (`budget_seconds`,
[below](#budgets)). Every `*.spec.js` belongs to
exactly one group: `run_e2e_suite.py` refuses to launch anything otherwise, and
`backend/tests/test_run_e2e_suite.py` fails on a spec in no group or in two. A
group's specs share one app, one at a time, in file order; the next group
starts a new app on a new data root.

A group with `"launches": 2` runs on two launches of its app on the same data
root: its specs run on the first launch, the app quits the way a user quits it
(its close checked as any other), then the app starts again on that data root
(`launch_packaged_app.py --relaunch`) and the specs run a second time. The
second launch runs only when the first passed. A spec of such a group
declares each launch's tests with `onLaunch(e2e, n, () => {...})` and hands
the second launch what it must find again (ids, contents) with
`keepForRelaunch(dataRoot, name, value)` and `keptFromFirstLaunch(dataRoot,
name)` (`helpers/relaunch.js`, files under `<data root>/e2e-relaunch/`). The
job summary has one section per launch (`End-to-end: relaunch (launch 2 of
2)`), and the group's annotation names the launch that failed.

| Group           | Specs                                                                                                                         | Why together, or alone                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fresh-install` | `boot.spec.js`                                                                                                                | asserts a first launch (the welcome dialog, no model installed, a clean boot log), which any spec that installs a model or writes a conversation would spoil                                                                                                                                                                                                                                                                                                                                                                                         |
| `downloads`     | `download.spec.js`, `memory.spec.js`, `skills.spec.js`                                                                        | installs models and checks the models folder, which another spec's downloads would change: the two others run after it                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `conversations` | `chat.spec.js`, `queue.spec.js`, `slipped.spec.js`                                                                            | all three start from a model installed through the download path and write conversations of their own; short, so they share one launch                                                                                                                                                                                                                                                                                                                                                                                                               |
| `errors`        | `errors.spec.js`                                                                                                              | fails turns on purpose and allows the ERROR records they leave: alone, no other spec's record can fall in its tests' windows; and its 90 s hold timeout is counted in a budget of its own                                                                                                                                                                                                                                                                                                                                                            |
| `gestures`      | `gestures.spec.js`, `images.spec.js`, `mcp.spec.js`                                                                           | install the vision fixture (a message carries an image), lower a conversation's compaction threshold until it compacts or compact it by hand, and take conversations apart from the end; `mcp.spec.js` makes an assistant and servers of its own, which neither reads, and is here for the room in the budget                                                                                                                                                                                                                                        |
| `relaunch`      | `approvals.spec.js`, `catalog.spec.js`, `model-update.spec.js`, `persistence.spec.js`, `settings.spec.js`, `shutdown.spec.js` | two launches on one data root: what the first writes (a model, a conversation, the settings, an approval card left waiting) is what the second must find. On the second launch Settings restarts the backend (the inference engine switch) after what reads it. `shutdown.spec.js` sorts last: the first launch ends on its held answer, and its second-launch test reads the app log only. Playwright runs a group's files in the order of their paths, so a spec added to this group must sort before it (`test_run_e2e_suite.py` fails otherwise) |
| `assistants`    | `arena.spec.js`, `kb.spec.js`                                                                                                 | each installs its own models and writes nothing the other reads: the Arena runs first, on the two models it installs, before the knowledge-base assistant joins the model list; `kb.spec.js` ends on the Settings' embedding model card, which on macOS deletes the model and downloads it again                                                                                                                                                                                                                                                     |

A new spec joins the group whose starting state it needs, or a new group.

Every spec runs on every OS, each engine on its own fixtures ([Installing a model](#installing-a-model)).
Two tests run on one engine only, and skip on the other with the reason: CH-I4 in `images.spec.js`,
a family that reads one image per request, needs the MLX engine (it runs in the macOS job of a
release, never on a pull request); the context-window overflow of `errors.spec.js` needs the
llama.cpp engines (the mock reproduces llama-server's error, not mlx_vlm's text detail).

## What the launcher hands the suite

`launch_packaged_app.py <app> --e2e --data-root <dir> [--xvfb] --command-cwd frontend -- <command>`
starts the app with `--remote-debugging-port=0` and, with `--e2e`, in the
end-to-end environment. `--e2e` refuses a data root that is not empty;
`--e2e --relaunch` requires one that holds an earlier launch, and the app
starts on it again. A relaunch answers for its own launch only: the DevTools
port file and the Hugging Face mock's port file are removed before the start,
and the app log's `Backend reported ready` and `Stopping backend process`
lines count from where the log ended when the app started (all of it when
main rotated the log meanwhile); its output goes to `launch-output-2.log`, the
first launch's stays in `launch-output.log`. A port file the OS will not remove
fails the launch, with its result. The close checks that the backend the app
named last no longer answers: a backend restarted during the suite may answer
on another port than the one the launch checked.

| Variable                    | Value                                                                                                                                      |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `ERUDI_MOCK_INFERENCE_ARGV` | Windows, Linux: `[<python>, <repo>/tools/inference-mock/mock_server.py]`: the chat mock in llama mode                                      |
| `ERUDI_MOCK_EMBEDDER_ARGV`  | Windows, Linux: `[<python>, <repo>/backend/tests/fixtures/fake_llama_embedding_server.py]`: the embedding double                           |
| `ERUDI_MOCK_MLX_SERVER`     | macOS: `<repo>/tools/inference-mock/mock_server.py`, run in the MLX child in place of `mlx_vlm.server` (its mlx mode)                      |
| `ERUDI_MOCK_MLX_EMBEDDER`   | macOS: the same mock, run in the knowledge base's MLX child (its mlx-embeddings mode)                                                      |
| `ERUDI_FORCE_CPU`           | macOS: empty, so the app runs the MLX engine, the one a Mac user gets                                                                      |
| `ERUDI_E2E_ENGINE`          | `llama` (Windows, Linux) or `mlx` (macOS): the engine the specs drive, whose fixtures they install (`helpers/hfFixtures.js`)               |
| `ERUDI_E2E_MCP_SERVER`      | the command, word by word (JSON), of the MCP server double (`tools/inference-mock/mcp_server.py`), which `mcp.spec.js` types into the form |
| `ERUDI_MOCK_CATALOG_URL`    | the Hugging Face mock's `/catalog`: the published model catalog, a 404 until a spec publishes one                                          |
| `ERUDI_MOCK_KEYRING`        | `<data root>/mock-keyring.json`: the secrets, in place of the credential store of the computer                                             |
| `ERUDI_MOCK_CONTROL_DIR`    | `<data root>/mock-control`: holds and journal                                                                                              |
| `HF_ENDPOINT`               | the Hugging Face mock the launcher started (below): every Hub request of the app goes there                                                |
| `ERUDI_DISABLE_AUTOUPDATE`  | `1`: Electron never loads its updater                                                                                                      |

Before the app, `--e2e` starts the Hugging Face mock
(`tools/inference-mock/hf_mock_server.py`, its README's "The Hugging Face
mock") on a free loopback port: its fixtures are built under
`<data root>/hf-mock`, its port file (`hf-mock.port`), output (`hf-mock.log`)
and journal (`journal-hf-<pid>.ndjson`) go to the control directory, and it is
stopped once the app's close is checked. The app is not launched when it does
not listen within 60 s.

These values replace the caller's: the log names each variable it replaced,
never the value. `<python>` is the interpreter that runs the launcher; the
embedding double needs `tokenizers`, which the backend's venv has. The seams arm
only in a smoke build, and the updater switch only in an app packaged with the
smoke marker (`erudiSmokeBuild`, `frontend/src/utils/smokeBuild.js`): a release
ignores both. On Windows and Linux the launcher also sets `ERUDI_FORCE_CPU=1`
unless it is set, so the app runs the CPU engine and its chat child is the
llama-mode mock. On macOS the app runs the MLX engine: the MLX child (the
`mp.Process`, the frozen build's multiprocessing bootstrap, the runner's own
code) runs the mock in place of `mlx_vlm.server`, and the knowledge base's
embedding child too. On macOS every launch of the launcher also passes
`--use-mock-keychain` to the app: Chromium keeps its cookie key out of the
login keychain, so no keychain prompt holds the window (an `Erudi Safe
Storage` item another Erudi created would make macOS ask, and until the prompt
is answered no request leaves the window and the app ignores SIGTERM).

`boot.spec.js` proves the seams are armed in the packaged backend (its startup
line `inference mock active: ...`); it starts no model, so the frozen backend
spawning the mock for real (the interpreter and library path the child gets
from a frozen parent) is first exercised by the chat specs, which load a model.

The command after `--` runs once the app is up, with the app's environment
plus:

| Variable                                 | Value                                                                                                 |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `ERUDI_E2E_CDP_PORT`                     | the DevTools port the app bound                                                                       |
| `ERUDI_E2E_BACKEND_PORT`                 | the backend's port, from the app log                                                                  |
| `ERUDI_E2E_DATA_ROOT`                    | the data root: `logs/backend.log` (the backend), `logs/erudi-backend.log` (the app)                   |
| `ERUDI_E2E_SUMMARY_FILE`                 | the job summary (when the launcher has one), which `reporters/summary.js` appends to                  |
| `ERUDI_E2E_GROUP`                        | the group, set by `run_e2e_suite.py`                                                                  |
| `ERUDI_E2E_GLOBAL_TIMEOUT_MS`            | Playwright's `globalTimeout`, set by `run_e2e_suite.py` from the group's budget ([Budgets](#budgets)) |
| `ERUDI_E2E_LAUNCH`, `ERUDI_E2E_LAUNCHES` | which launch of the group this is, of how many, set by `run_e2e_suite.py` (`1` of `1` when unset)     |

The command is not run when the app did not come up, and is stopped after
`--command-timeout` (`run_e2e_suite.py` passes the group's budget; 480 s for a
launch of its own, where Playwright's `globalTimeout` is 450 s). Its exit code
decides the launcher's. The job summary is written as the run goes: the launch
facts before the command, a row per test as it ends, the close facts last.

## Writing a spec

Import `test` and `expect` from `./fixtures`, not from `@playwright/test`:

| Fixture                | Scope           | What it gives                                                                                                                                                                                                                                                             |
| ---------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `e2e`                  | worker          | `cdpUrl`, `backendUrl`, `dataRoot`, `backendLog`, `appLog`, `controlDir`, `summaryFile`, `launch`, `launches`                                                                                                                                                             |
| `appPage`              | test            | the app window over CDP; the test is traced, and a failure keeps `trace.zip` and `failure.png` under `test-results/`                                                                                                                                                      |
| `api`                  | test            | `get`, `post`, `put`, `patch`, `delete` on `/erudi/...` of the backend the app log named last (`currentBackendUrl`: a backend restarted by an earlier test may have moved), with the launch's session token; a non-2xx answer throws `BackendApiError` (`status`, `body`) |
| `sessionToken`         | worker          | the launch's session token, read in the app window (below), for a spec that builds its own client (`createBackendApi(url, { sessionToken })`)                                                                                                                             |
| `controlDir`           | test            | the mock's control directory                                                                                                                                                                                                                                              |
| `backendLog`           | test, automatic | fails the test on an ERROR or CRITICAL record it answers for (below)                                                                                                                                                                                                      |
| `allowedBackendErrors` | option          | the records the test expects: a `RegExp` over the message, or a function of the record                                                                                                                                                                                    |

The backend refuses every request without the launch's session token
(`X-Erudi-Session`). The packaged app mints it at each launch and takes none
from outside, a smoke build included, so the suite reads it where the window's
own code does: `window.backendAPI.getSessionToken()` (the preload bridge),
evaluated in the app window over CDP (`readSessionToken`). One token serves the
whole launch, across a backend restart; a relaunch mints another. The launcher
reads it the same way for its health check; neither the launcher's code nor the
suite's logs it, nor writes it to the result or the summary. Playwright's
traces do hold it: each request the window sends carries it in its headers,
and `readSessionToken`'s `page.evaluate` answer is recorded too. A trace kept
for a failed test (and uploaded for 7 days) therefore carries the token of a
launch that ended with the run, which no backend accepts any more.

The backend's ERROR records are checked twice:

- **per test**: each test answers for every ERROR or CRITICAL record written
  since the previous test settled (the first test: since the run started), so a
  record written between two tests falls to the next one. It fails unless one
  of its `allowedBackendErrors` matches; what it allowed is recorded;
- **per run**: at the end, `globalTeardown.js` reads the whole log and fails the
  run on any ERROR or CRITICAL record no test allowed (the boot and what came
  after the last test included), and lists them in the job summary.

The log rotates at 10 MB (`backend.log.1` ... `.10`); both checks read the
backups with it, oldest first.

Rules the specs follow:

- **Read state back after every action**: through a `data-testid`
  attribute, the backend API or the mock's journal. A click that "worked" is
  not an assertion, and neither is a state a component shows before it has read
  anything (the connection pill sets `data-checked` once a health poll has
  answered). A missing `data-testid` is added to the component in the same pull
  request.
- **Every user message a spec sends carries at least one `[MOCK:...]`
  directive, except a message slipped in while the model answers, which never
  carries one** (the mock's reading rule, `tools/inference-mock/README.md`).
  Echoes write directives back inert: assert on `[mock:`, not `[MOCK:`.
- **Holds**: `waitForHold(controlDir, token)` answers once the mock wrote
  `held-<token>` with a request id no earlier call answered for that token (the
  ids are kept for the whole run, so a regenerate that replays the token waits
  for its new hold). Send what the turn must receive while it is held, wait
  until the app has mirrored each message ([the mirror wait](#the-mirror-wait)),
  and only then `releaseHold(controlDir, token)`.
- A hold never released ends after 90 s: the mock cuts the connection and the
  backend logs one ERROR. A spec that lets a hold expire allows exactly that
  record, for its conversation, with `holdTimeoutError({ threadId })`
  (`helpers/backendLog.js`): the message, that conversation and the
  cut's traceback (`httpx.ReadError` for a reset, `httpx.RemoteProtocolError`
  for a stream ended before its last chunk) must all match, so another stream
  failure stays an error. `[MOCK:error=oom]` leaves one ERROR too, which
  `childOutOfMemoryError({ threadId })` allows (an `openai.InternalServerError`
  naming `out of memory`). The conversation is known once the test has started
  it, so the entry is built when the record is checked, in the test's own
  `describe`:
  `test.use({ allowedBackendErrors: [(r) => holdTimeoutError({ threadId: ids.hold })(r)] })`.
  `[MOCK:error=overflow]` leaves a WARNING only: nothing to allow.
- **Sentences in the window's language**: a first launch speaks the OS
  locale's language. A spec that asserts on a sentence of the interface reads
  it with `localeText(await windowLanguage(appPage), "chat:errors.generationFailed")`
  (`helpers/locales.js`, the locale files themselves), and compares numbers
  through `plainNumbers` (`4,097`, `4 097` and `4.097` all read `4097`).
- `readJournal(controlDir)` reads what each mock recorded (spawn argv,
  requests with their plan, hold transitions); it is how a spec asserts on the
  requests the model received.
- A spec whose steps build on each other declares
  `test.describe.configure({ mode: "serial" })`.
- The run fails when the backend log names a Hugging Face host
  (`globalTeardown.js`, `hubUrls`): every Hub request must go to the mock.

## Reading the Models page

| `data-testid`                                 | On                                                                  | Attributes and content                                                                                                                                                                                                                                                                                                                            |
| --------------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `models-page`                                 | the page                                                            |                                                                                                                                                                                                                                                                                                                                                   |
| `installed-models`                            | "Your models"                                                       | absent when no model is installed; `installed-models-list` holds one `installed-model-row` per model (`data-model-id`), its update state in `installed-model-state` (`data-state`: `available`, `up_to_date`, `no_fit`; absent when there is nothing to say); `installed-model-update` (Update), `installed-model-updating` while its update runs |
| `recommendations`                             | the three recommendations                                           | absent when no ranked model runs on the computer, which depends on the runner's memory: assert on it only with a catalog the spec publishes itself (`catalog.spec.js`)                                                                                                                                                                            |
| `hf-search`                                   | the search box and what shows under it                              | `hf-search-input`, `hf-search-submit`; `hf-search-results` (the cards of the page shown), `hf-search-clear`                                                                                                                                                                                                                                       |
| `domain-chip`                                 | a domain of the catalog, under the box                              | `data-domain`, `aria-pressed`; its models show in `domain-models`, closed by `hf-search-clear`                                                                                                                                                                                                                                                    |
| `models-of-the-moment`                        | the grid under the search box                                       | absent while a search or a domain is open, and when the catalog has no recent release                                                                                                                                                                                                                                                             |
| `catalog-model-card`                          | a model's card, in every list                                       | `data-link` (its repository), `catalog-model-download` (disabled once installed)                                                                                                                                                                                                                                                                  |
| `pager-previous`, `pager-next`                | the arrows of a list of more than one page (cards come four a page) | `aria-disabled` at each end                                                                                                                                                                                                                                                                                                                       |
| `confirmation-confirm`, `confirmation-cancel` | the question before a download                                      | the dialog around them reads `data-variant` `plain`, or `too-big`, `slow` or `unrated` for one above what runs comfortably on this computer                                                                                                                                                                                                       |
| `update-dialog`                               | the question before an update                                       | `update-facts` (one paragraph per sentence), the switch that keeps the old model, `update-cancel`, `update-confirm` (absent without the room on the disk)                                                                                                                                                                                         |

## Reading a conversation

`helpers/conversation.js` drives a conversation the way a user does:
`startConversation(appPage, modelId, text)` opens the home page (a new
conversation) with the model (`#/erudi/chat?model=<id>`), sends the first message and answers
the conversation's id once the window shows it; `sendFromComposer(appPage,
text)` sends the next ones (Enter, then the composer empties). The window's
state is read through these `data-testid`:

| `data-testid`                                      | On                                                                             | Attributes and content                                                                                                                                                                                                                                                                                                                                               |
| -------------------------------------------------- | ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `message`                                          | each message of the thread                                                     | `data-sender` (`user`, `assistant`), `data-row-id` (its stored row, absent while only the turn store holds it), `data-streaming`, `data-error`, `data-interrupted`, `data-curated-kind`                                                                                                                                                                              |
| `message-bubble`                                   | its text bubble                                                                | what the user reads (an error's Details control included)                                                                                                                                                                                                                                                                                                            |
| `message-interrupted`                              | the "Answer interrupted" label                                                 |                                                                                                                                                                                                                                                                                                                                                                      |
| `message-notice`                                   | a notice under a message of the user                                           | `data-kind`: the notice's kind (`images_ignored`, `attachments_unreadable`, `attachments_truncated`, or one the interface does not know); its sentence                                                                                                                                                                                                               |
| `queued-message`                                   | a message waiting its turn                                                     | `data-queue-id`: the name of its row in the backend's queue                                                                                                                                                                                                                                                                                                          |
| `queue-notice`                                     | the notice near the composer                                                   | `data-kind` (`queuedHere`, `queuedBehind`, `queuedBehindArena`, `gone`, and in the Arena `arenaQueuedHere`, `arenaQueuedBehind`)                                                                                                                                                                                                                                     |
| `composer-input`, `composer-send`, `composer-stop` | the composer                                                                   | Send while nothing answers, Stop while this conversation answers                                                                                                                                                                                                                                                                                                     |
| `composer-image`, `composer-attachment`            | the composer's attachments                                                     | an image's thumbnail; a document's chip (its name)                                                                                                                                                                                                                                                                                                                   |
| `plus-menu-button`, `plus-menu`                    | the composer's "+" and the menu it opens                                       | `data-placement` (`above`, `below` on the home page); `plus-menu-attach`, then the conversation's `plus-menu-compact`, `plus-menu-context`, `plus-menu-export` (`role="menuitem"`; no export on an ephemeral conversation); the attach item alone on the home page                                                                                                   |
| `conversation-settings-button`                     | the settings icon of a conversation's header and of the home page's model line | opens the settings window (`role="dialog"`)                                                                                                                                                                                                                                                                                                                          |
| `conversation-model-picker`                        | the model's name in the conversation's header, which opens the list            |                                                                                                                                                                                                                                                                                                                                                                      |
| `conversation-settings-model`                      | the settings window's Model section                                            | `conversation-settings-model-picker` (the model's name), `conversation-settings-unload` (Unload, naming the model in memory; absent when none is)                                                                                                                                                                                                                    |
| `message-edit`, `message-regenerate`               | a message's actions                                                            | Edit on a message of the user, Regenerate on an answer (or a message without one); absent where the message offers neither; `disabled` while an approval card waits in the conversation                                                                                                                                                                              |
| `message-take-back`, `message-take-back-last`      | the take-back                                                                  | Take back my message on the live turn's message; Delete on the last exchange once its turn has ended                                                                                                                                                                                                                                                                 |
| `message-editor`                                   | an edit's inline composer                                                      | `message-editor-input`, `message-editor-send`, `message-editor-cancel`                                                                                                                                                                                                                                                                                               |
| `drop-following-confirm`, `drop-following-cancel`  | the confirmation of an edit or a regenerate                                    | its two buttons (the dialog itself is `role="dialog"`)                                                                                                                                                                                                                                                                                                               |
| `compaction-separator`                             | a compaction's separator                                                       | `data-manual` (a `/compact` run); inside the `message` it is drawn on                                                                                                                                                                                                                                                                                                |
| `context-usage`                                    | the context usage panel at the end of a thread                                 |                                                                                                                                                                                                                                                                                                                                                                      |
| `compact-dialog-confirm`, `compact-dialog-cancel`  | the buttons of the confirmation `/compact` asks                                |                                                                                                                                                                                                                                                                                                                                                                      |
| `trace-strip`                                      | the reasoning strip                                                            | `data-expanded`, `data-steps`; `trace-strip-toggle`, and a `trace-row` per step (`data-kind`: `thinking`, `tool_call`, `tool_result`)                                                                                                                                                                                                                                |
| `error-details`                                    | a failure's Details                                                            | `error-details-toggle`, `error-details-text` (the cause)                                                                                                                                                                                                                                                                                                             |
| `conversation-row`                                 | a conversation in the sidebar's Recents (on every page)                        | `data-conversation-id`, `aria-current="page"` on the open one; `conversation-row-name`, its title; its indicator is `role="status"` with `data-badge` (`answering`, `waiting`, `ready`, `failed`, `approval`)                                                                                                                                                        |
| `approval-card`                                    | an approval card waiting for an answer                                         | `data-approval-id`; per call `approval-card-call` (the exact call, in full) and `approval-card-explanation`; the answers `approval-allow-once`, `approval-allow-conversation`, `approval-allow-always`, `approval-refuse`, and `approval-refuse-reason-toggle`, `approval-refuse-reason-input`, `approval-refuse-reason-submit` (disabled while the reason is empty) |
| `approval-line`                                    | a card once answered or ended                                                  | `data-approval-id`, `data-decision` (`allowed`, `refused`, `interrupted`), `data-by` (`user`, `stop`, `model_change`, `mode_change`, `compaction`, `new_message`, `quit`; empty for a request that ended with no decision), `data-scope` (`once`, `conversation`, `always`, empty); `approval-line-reason`, the user's reason                                        |
| `tool-permission-note`                             | a call decided without a card                                                  | `data-permission` (`never_ask`, `auto`, `refused_by_rule`)                                                                                                                                                                                                                                                                                                           |
| `composer-send-blocked`                            | the tooltip of the disabled send                                               | while a card waits (`composer-send` disabled, `composer-stop` refuses the card)                                                                                                                                                                                                                                                                                      |

The other screens the specs drive:

| `data-testid`                                                             | On                                                                                               | Attributes and content                                                                                                                                                                                                                                                                                                                                          |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `home-page`                                                               | the home page (a new conversation, where the app opens)                                          | `home-greeting` (`data-period`: `morning`, `afternoon`, `evening`), `home-ephemeral-toggle` (`aria-pressed`) and `home-ephemeral-notice` while it is on                                                                                                                                                                                                         |
| `home-model-line`                                                         | the line under the home page's composer                                                          | `home-model-picker` (the model's name), `home-effort`, `conversation-settings-button`                                                                                                                                                                                                                                                                           |
| `home-no-model`                                                           | the line that replaces it while no model can answer                                              | `home-choose-model`, its link to the Models page                                                                                                                                                                                                                                                                                                                |
| `welcome-modal`                                                           | the first-launch welcome dialog, over the home page while no model is installed                  | `data-loading` until the computer's evaluation answered (Escape then closes it)                                                                                                                                                                                                                                                                                 |
| `sidebar`                                                                 | the sidebar of every page                                                                        | `data-collapsed`; `sidebar-new-conversation`, `sidebar-search`, `sidebar-models`, `sidebar-knowledge-base`, `sidebar-arena`, `sidebar-settings`, `sidebar-report-bug` (`aria-current="page"` on the current one), `sidebar-collapse`, `recents-toggle`, `connection-status`                                                                                     |
| `search-palette`                                                          | the search palette (the sidebar's Search, ⌘K / Ctrl+K)                                           | `search-palette-input`; a `search-result` per conversation (`data-conversation-id`, `aria-selected`): `search-result-title`, `search-result-excerpt`, `search-result-date`                                                                                                                                                                                      |
| `arena-panel`                                                             | an Arena panel (its messages are a conversation's: `message`, `queued-message`, `approval-card`) | `data-model`: the name of the panel's model; `data-conversation-id`: its conversation                                                                                                                                                                                                                                                                           |
| `arena-new-comparison`                                                    | the Arena's new-comparison button, once a prompt was sent                                        |                                                                                                                                                                                                                                                                                                                                                                 |
| `kb-model`                                                                | a model in the Knowledge Base page's library                                                     | `data-model-id`, `data-selected`                                                                                                                                                                                                                                                                                                                                |
| `kb-assistant-name`                                                       | the new assistant's name field                                                                   |                                                                                                                                                                                                                                                                                                                                                                 |
| `kb-file-input`                                                           | the hidden file input behind Browse files                                                        | `setInputFiles` adds a document by its path                                                                                                                                                                                                                                                                                                                     |
| `kb-file`                                                                 | each document picked                                                                             | `data-path`: the absolute path Electron resolved                                                                                                                                                                                                                                                                                                                |
| `kb-file-notice`                                                          | the notice of documents refused (unsupported, no path, over the cap)                             |                                                                                                                                                                                                                                                                                                                                                                 |
| `kb-create`, `kb-confirm`                                                 | Create Assistant, then its confirmation                                                          |                                                                                                                                                                                                                                                                                                                                                                 |
| `kb-result`                                                               | the end of the job, before the form resets (3 s on a success)                                    | `data-state` (`success`, `partial`)                                                                                                                                                                                                                                                                                                                             |
| `settings-title`                                                          | the Settings page's title                                                                        | in the interface language                                                                                                                                                                                                                                                                                                                                       |
| `settings-language`, `settings-idle-unload`, `settings-inference-backend` | the Settings selects                                                                             | `value`; the Inference engine card shows only on a CUDA engine, or on a processor pinned from one                                                                                                                                                                                                                                                               |
| `settings-permissions`                                                    | the Settings permissions card                                                                    | `permission-mode-ask`, `-auto`, `-never_ask` (`aria-pressed`); a `permission-rule` per tool (`data-tool-key`) with `permission-rule-allow`, `-ask`, `-refuse` (`aria-pressed`)                                                                                                                                                                                  |
| `conversation-permissions`, `permissions-window`                          | a conversation's permissions: its settings window's section, the `/permissions` window           | `conversation-permission-mode-ask`, `-auto`, `-never_ask`; a `conversation-permission-rule` per rule of its own (`data-tool-key`) with `conversation-permission-rule-remove`; `conversation-permissions-settings-link`, `permissions-window-settings-link`; on the home page the section carries `data-draft="true"` and holds the mode only (sent at creation) |

What the model received is in the mock's journal: `turnRequests(readJournal(controlDir))`
keeps the chat mock's turn requests in order (without the readiness probes, the
titles and the summaries), and `carrierText(request.body)` is the message the
mock read for each (the last user message carrying a directive). The journal
holds the requests of every spec the group's app ran so far: a spec picks its
own by their carriers, never by their position.

The directives the conversation specs use: `tokens=N` and `delay=Nms` (an
answer slow enough to be seen streaming, and stopped mid-way), `think` (the
reasoning strip), `answer-hold=<token>` (an answer held while messages queue
behind it, or never released), `error=oom` and `error=overflow`. A plain
conversation offers the model no tool (`backend/src/agents/kb_mode.py`, zero
tools in plain mode; the web search apart, which would reach the internet), so
the tool rounds are `kb.spec.js`'s: `calculator` and `search_knowledge_base`
ride a knowledge-base assistant's agentic turns, which a model with a chat
template gets on its own (`supports_tools` and `supports_tools_wire`, no
`ERUDI_KB_AGENTIC`). `tool=<name>` makes the first hop call the tool, and
`echo-history` makes the answer hop quote the request it received, the tool's
result included.

### The mirror wait

A message sent while an answer is written shows as queued at once, and the
window writes it to the backend's queue (`POST /conversations/{id}/queue`)
afterwards, asynchronously: a queued message is sent only once its row exists,
and a reload or a quit finds it again there. A spec that releases the held
answer before that write races it. So, before `releaseHold`, it waits for the
rows:

```js
const ids = await queuedIds(appPage); // each queued bubble's data-queue-id
await waitForMirror(api, conversationId, ids); // GET /conversations/{id}/queue until all are there
releaseHold(controlDir, token);
```

`waitForMirror` polls until every id has its row (a late row is waited for, a
failed read retried) and fails naming the rows still missing.

## Budgets

Each group has a time budget (`budget_seconds` in `groups.json`): the time its
specs may take, set to twice the slowest run measured on the hosted runners
(the job summary's `Suite: passed in N s` line of each group, Windows being the
slowest), rounded up to the half minute, at least two minutes; a new group
starts from its run on a development machine and is revisited from its first
job summaries. Today `fresh-install` and `downloads` come from the hosted
runners (10.5 s and 20.2 s on Windows, `downloads` before `memory.spec.js` joined it, estimated
at 35 s more from the shell spec's tests: an assistant made, then ten short turns, and before
`skills.spec.js`, estimated at 25 s more: an assistant, then seven short turns; neither measured); `conversations`, `errors`, `gestures`
and `assistants` from a development machine (about 21 s, 95 s, 9 s and 24 s,
`conversations` before `folders.spec.js` joined it, estimated at 25 s more;
`assistants` before `shell.spec.js` joined it, estimated at 30 s more, its Stop
included, before `arena.spec.js` asked three prompts of two panels and compacted both, a model
swap for each answer, estimated at 25 s more, and before the Settings test of `kb.spec.js`, a few
seconds, not measured;
`gestures` before `images.spec.js` joined it, which is estimated at 20 s
more, and before `mcp.spec.js`, estimated at 35 s more: an assistant made, four servers
started, about ten short turns; not measured), to revisit from their first Windows job summaries. `relaunch` took 2.7 s
then 4.0 s on a development machine before `approvals.spec.js` joined its first
launch; with it, that launch is estimated at about 40 s from the per-test times
of a partial Windows run (13.4 s for the seven tests it ran, the approval spec's
first two at 2.2 s and 4.8 s; about 5 s for each of the five approval tests it
did not run), so twice it stays under the 150 s that its longest test sets
(below); its second launch waits for the published catalog (10 s after the
start) and includes a backend restart, and `model-update.spec.js` adds an
estimated 20 s to it (two downloads, one of them held, a reload, two turns on
two children), never measured. Both are to read again from its first complete
Windows job summary. A group of two
launches has a budget per launch, measured on its slower launch. A budget also
covers the group's longest test: Playwright's global timeout (the budget less
30 s) is at least that test's own `test.setTimeout`, sized to its inner waits
(the engine switch's restart and `kb.spec.js`'s ingestion and gate,
`arena.spec.js`'s streams: 120 s each), so `relaunch` and `assistants` hold
150 s, the first half minute whose global timeout reaches 120 s.
`test_run_e2e_suite.py` holds every budget to that shape.

On macOS every budget is multiplied by a factor (`BUDGET_FACTORS` in
`run_e2e_suite.py`, 1.5; 1 on Windows and Linux, where the budgets are
measured): the hosted macOS runner (3 vCPU, the frozen MLX child) is slower.
The factor is an estimate, to recalibrate from the `Suite: passed in N s`
lines of the first tag's macOS job summary. A development Mac (Apple M-series)
runs every group within its scaled budget, busy with other work too: the
slowest measured there are `conversations` 115 s, `errors` 110 s, `assistants`
80 s and `relaunch` 106 s over its two launches. Every bound below uses the budgets as scaled for the OS
the run is on, the step's timeout included (`step_timeout_minutes(groups,
"macOS")` for the macOS job).

- **Per group**: `run_e2e_suite.py` gives each launch of the group the budget as
  `--command-timeout`, and Playwright's `globalTimeout` (in
  `ERUDI_E2E_GLOBAL_TIMEOUT_MS`) ends 30 s before it, so Playwright reports
  first. Past its budget, the suite's process tree is stopped, the app closes
  the normal way and its close is checked; the group is reported as timed out
  and the next group runs. Each launch also gets bounds tighter than the
  launcher's own (DevTools and the window's render 60 s, the backend's port
  120 s, its health 30 s).
- **Per run**: the run's bound is every group's budget, plus 2 minutes per
  group for its launch and close (measured under 25 s), each counted once per
  launch of the group, plus one worst-case
  launch and close (every launch bound, and every wait of the close: the
  suite's kill, the page-close requests, each graceful stage, the app's kill,
  the port release and its probes, the Hugging Face mock's stop and kill,
  Xvfb's stop) kept in hand; more when a group of two launches has too
  little after it to carry its second launch's worst case (`run_seconds` keeps
  every group's worst case in hand, whatever the order). The run counts the step's timeout from the step's
  start, which the workflow exports first (`ERUDI_E2E_STEP_STARTED`, read as
  `--step-started`; without it, from the run's own start), so the setup before
  the run is counted, and never starts a group whose worst case no longer fits
  in what is left: that group is reported as not run, so the step's timeout
  never cuts a launch and never leaves an app running before the next step.
- **The workflow step**: its `timeout-minutes` is the run's bound plus 2
  minutes of setup (Xvfb's install), rounded up to the minute
  (`step_timeout_minutes`); `test_run_e2e_suite.py` fails when the workflow
  holds another value, and when the step would pass 45 minutes. A group that
  needs more time is a budget to revisit from its measured runs, never a
  timeout raised by hand.

## Installing a model

A spec that needs a model installs it the way a user does, through the app's
download path against the Hugging Face mock, in one call:

```js
import { provisionModel } from "./helpers/provision";
import { HF_FIXTURES } from "./helpers/hfFixtures";

const model = await provisionModel(api); // the reference model
const vision = await provisionModel(api, { fixture: HF_FIXTURES.vision });
```

`provisionModel` posts the repository to `POST /llms/download/huggingface` (the
route the search's Download button calls), waits for the job to complete
(`waitForDownload`: a failed or cancelled job throws `DownloadFailedError` at
once, with its code), then for the row to be final (`waitForFinalModel`:
`local` 1 and the three capabilities the backend computes from the files after
the job completes, none left `null`), checks those capabilities against the
fixture's and answers the row: its `id` to chat with, its `link`
(`<data root>/data/models/<id>`). The default `timeoutMs` is 120 s.

Each engine installs its own format only (the search and the by-link download
are filtered on it): the llama.cpp engines GGUF files, the MLX engine MLX
snapshots. `HF_FIXTURES` holds the fixtures of the engine the run drives
(`ERUDI_E2E_ENGINE`, set by the launcher; `E2E_ENGINE` in the helper), one per
role, so a spec names the role, never the format; `OTHER_ENGINE_FIXTURES`
holds the other engine's, which this engine's search never lists.

| Role (`HF_FIXTURES`) | GGUF repository (Windows, Linux)                                         | MLX repository (macOS)                                           | Capabilities                                                                                             |
| -------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `reference`          | `erudi-e2e/Erudi-Fixture-Template-GGUF`: the `template` GGUF             | `erudi-e2e/Erudi-Fixture-MLX`: the `text` snapshot               | tools, wire tools, no vision                                                                             |
| `vision`             | `erudi-e2e/Erudi-Fixture-Vision-GGUF`: the model and its projector       | `erudi-e2e/Erudi-Fixture-Vision-MLX`: a Qwen2-VL snapshot        | tools, wire tools, vision; an image costs the same tokens on both (Qwen2-VL, 14-pixel patches, 2 x 2)    |
| `mistral`            | `erudi-e2e/Erudi-Fixture-Mistral-GGUF`: the strict Mistral v0.3 template | `erudi-e2e/Erudi-Fixture-Mistral-MLX`: the same template         | tools, wire tools, no vision; an empty answer before a user message after another or after a tool result |
| `slow`               | `erudi-e2e/Erudi-Fixture-Slow-GGUF`: the model padded to 12 MiB          | `erudi-e2e/Erudi-Fixture-Slow-MLX`: its weights padded to 12 MiB | as `reference`; its transfer holds on `SLOW_HOLD_TOKEN` (`hf-slow`) past its first range                 |
| `rateLimited`        | `erudi-e2e/Erudi-Fixture-RateLimited-GGUF`                               | `erudi-e2e/Erudi-Fixture-RateLimited-MLX`                        | as `reference`; its weights answer 429 once, then are served                                             |
| `oneImage`           | none                                                                     | `erudi-e2e/Erudi-Fixture-OneImage-MLX`: a LLaVA 1.6 snapshot     | as `vision`, a family mlx-vlm serves one image per request                                               |

A plain conversation carries no tool (the backend's `kb_mode.plan_turn`), so a
turn the mock answers with a tool step (`tool=`, `tool-hold`) runs on a
Knowledge Base assistant of an installed model, built the way the Create
Assistant page builds it:

```js
const assistant = await provisionKnowledgeBaseAssistant(api, model, {
  name: "Notes",
  paths: [notesFile], // absolute paths, for example under e2e.dataRoot
});
```

It first makes sure the knowledge base's embedding model is there
(`provideEmbeddingModel`: on macOS it downloads it, as the gate of the
Create Assistant page asks a user to; elsewhere it ships with the app), then
posts `POST /knowledge_base/create`, waits for the job to be `completed`
(a failed one throws `KnowledgeBaseFailedError`, with its code) and answers the
assistant's row, after checking it carries tools (`supports_tools` and
`supports_tools_wire`, inherited from the base): its turns get the calculator
and the knowledge-base search.

The slow model is the one for a download in progress: `waitForHold(controlDir,
SLOW_HOLD_TOKEN)` answers once the first blocks are counted, and
`releaseHold` lets it finish. While held, the mock trickles the range so the
client's read timeout never fires; the hold still ends at 90 s. The mock's
requests are in `readJournal(controlDir)`; `hfRequests(journal, prefix)` keeps
them (`method`, `path`, `query`, `range`, `status`).

The knowledge base's embedding model: on Windows and Linux the e5 GGUF ships
with the app and `GET /knowledge_base/embedding-model/status` answers
`available: true`; on macOS the gate downloads a fake e5 snapshot from the
mock through its dialog (`download.spec.js` and `kb.spec.js` hold both
branches; the macOS one runs in the macOS job of a release, which no pull
request runs).

## Running it locally

On a Mac (Apple Silicon), one command builds the test app and runs the suite:

```bash
bash scripts/dev/mac_e2e.sh                      # every group
bash scripts/dev/mac_e2e.sh assistants errors    # the groups named
bash scripts/dev/mac_e2e.sh --logs /some/folder  # where the logs go (--keep keeps the build)
```

A run of some groups says so in its result line (`Result: PASS, partial:
groups errors (1 of 7; not run: ...)`): it is for working, not for a pull
request.

**Before a pull request that changes the app is queued**, the maintainer runs
every group on a Mac, on the commit to be queued, and notes the result with that
commit in a comment on the pull request (CONTRIBUTING.md, "Submitting a pull
request"). A change to documentation only, or to CI only, is exempt.

The command (`scripts/dev/mac_e2e.py`) runs what the release's macOS job runs
(below), on the checkout as it is: its tracked files and the untracked ones git
does not ignore, never a `.env` file nor a nested repository. The backend is
frozen as a smoke build from the hash-checked macOS lock and its build flags are
checked, the app is packaged unpacked, signed ad hoc and never published, then
the suite runs. Two things differ from that job: the frozen backend's
`--bashkit-probe` runs too, as in the release builds and the full-app smoke, and
the app has a bundle identifier of its own (`com.erudi.app.e2e`). It ends with
one table (group, tests, suite
time, result). The logs, the Playwright traces and the job summary's rows go to
`--logs` (by default a new folder under `$TMPDIR/erudi-mac-e2e-logs`). It needs
Python 3.12 and Node, 18 GiB free on the disk, and Erudi windows open and close
on the screen while the suite runs.

It builds on a copy of the sources in a temporary folder, so nothing is written
in the checkout, and every child gets an environment without the shell's tokens,
signing settings or `ERUDI_*` variables. electron-builder looks a signing
identity up in an empty keychain made for the run, so no identity of the login
keychain signs the app, and the run fails unless its signature is ad hoc. The
app runs on throwaway data roots with Chromium's mock keychain, so it uses
nothing of an installed Erudi nor of `~/.erudi`. Nothing goes to the Trash: the
probe skips its Trash check and no spec applies a delete. The test app's macOS
preferences (`com.erudi.app.e2e`) are removed after the suite.

Kept between runs, under `~/Library/Caches/erudi-mac-e2e` (or
`ERUDI_MAC_E2E_CACHE`, an absolute path): the backend's venv, keyed by the
lock's hash, PyInstaller's cache, and an `npm ci` of the lock when the
checkout's `node_modules` does not match it. The command deletes only folders it
marked as its own.

Ctrl-C, SIGTERM and a closed terminal stop the build step or the app, the suite
and the mocks, wait for them, then delete the temporary folder. A folder a
process still uses is kept, and the next run refuses until that process ends. A
second run started while one is in progress is refused.

The build by hand, for the other OSes or one step at a time (BUILD.md, "Smoke
builds and release builds"), from the repository root:

```bash
# the backend, frozen as a smoke build (backend-cpu.spec on Windows and Linux)
ERUDI_SMOKE_BUILD=1 ERUDI_ALLOW_MISSING_INFERENCE_BINARY=1 \
  pyinstaller backend/backend-mac-silicon.spec --distpath backend/dist
# the packaged app, with the smoke marker (unpacked, no DMG, signed ad hoc)
cd frontend && npm ci && npm run build && npx electron-builder --mac dir \
  --config electron-builder.yml --publish never \
  -c.mac.identity=- -c.extraMetadata.erudiSmokeBuild=true && cd ..
```

Then run every group against it, with the backend's venv active (the mocks run
with its Python):

```bash
python scripts/ci/run_e2e_suite.py run frontend/dist/mac-arm64/Erudi.app/Contents/MacOS/Erudi \
  --root /tmp/erudi-e2e
```

`--root` must not hold an earlier run: each group's data root is
`<root>/<group>` and must be empty. On Windows the app is
`frontend/dist/win-unpacked/Erudi.exe`; on Linux, `squashfs-root/AppRun` from
`Erudi-*.AppImage --appimage-extract`, with `--xvfb` on a machine without a
display. `npx playwright show-trace frontend/e2e/test-results/<group>/<test>/trace.zip`
opens the trace of a failure.

One group (or one of its specs) runs through the launcher alone, its group
named in the environment:

```bash
ERUDI_E2E_GROUP=conversations python scripts/ci/launch_packaged_app.py \
  frontend/dist/mac-arm64/Erudi.app/Contents/MacOS/Erudi --e2e --data-root /tmp/erudi-e2e-chat \
  --command-cwd frontend -- node node_modules/@playwright/test/cli.js test \
  --config e2e/playwright.config.js e2e/chat.spec.js
```

A group of two launches runs that way twice on the same data root: the second
command with `--relaunch` and `ERUDI_E2E_LAUNCH=2 ERUDI_E2E_LAUNCHES=2` (the
first with `ERUDI_E2E_LAUNCH=1 ERUDI_E2E_LAUNCHES=2`).

The budgets on a Mac are the macOS factor's ([Budgets](#budgets)).

On a Mac the run is the release's macOS job's: the MLX engine with the mock in
its MLX child and in the knowledge base's, the MLX fixtures, and Chromium's
mock keychain, so an installed Erudi's `Erudi Safe Storage` item never brings
up a keychain prompt (deny one already on screen).

## In CI

`app-build-smoke.yml` runs the suite on its Windows and Linux legs, on every
pull request ready for review and in the merge queue, right after the bare
launch step and before "Update over v1.1.2". No macOS step runs it there. On
Windows it gates (`run_e2e_suite.py run --gate`): a failed group fails the
Windows leg, a required check, so it blocks the merge. On Linux, whose leg is
advisory, the step is advisory too (`continue-on-error`). No check of its own is
added. The suite runs no retry (`retries: 0`): when the merge queue drops a pull
request on a group that fails, read the failure first; one that does not
reproduce is re-run from the pull request's failed job, then the pull request is
queued again. Its timeout is computed from the groups' budgets
([Budgets](#budgets)). When it fails, the job summary shows each group and
test, one annotation per failed group (an error on Windows, a warning on
Linux) says what happened (not run for
lack of time, did not come up, timed out, failed, closed badly), and the
`e2e-failure-<OS>` artifact keeps each group's app and backend logs, the mock
journal, the results and the Playwright traces for 7 days.

On macOS CI runs the suite at a release tag only; before that, the maintainer
runs it on a Mac ([Running it locally](#running-it-locally)). At the tag it runs in each `Release quality <tag>`
run that follows `release.yml` (again when a Release run is re-run) (`.github/workflows/e2e-mac.yml`;
`docs/dev/quality-gates.md`, "The macOS end-to-end job"): a test app built from
the tag's commit (the signed installer has no seam), every group on the MLX
engine, its budgets and its step's timeout scaled by the macOS factor ([Budgets](#budgets)). That run gates
(`run_e2e_suite.py run --gate`: its summaries do not say advisory, and
`annotate --gate --artifact e2e-mac-failure` prints errors): its status
(`e2e-mac-status.json`) and its "Quality" block go on the draft. A tag whose
`groups.json` does not name macOS is skipped by name. `gh workflow run
e2e-mac.yml -f tag=<tag>` replays it on any tag, read-only.
