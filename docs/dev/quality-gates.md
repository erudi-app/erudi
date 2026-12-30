# Quality gates

The quality gates run **deterministic evaluations on small real models**: each scenario sends real questions to a real Erudi backend, and structural checks judge the answers. The checks are built to be robust to wording: they look at the shape of the stream and of the answer (no leaked internal tag, no empty answer, the question's language, no loop, a well-formed tool call), never at an exact text.

They are the second of two layers. The first is the end-to-end suite (`frontend/e2e/`, its README): Playwright drives the packaged app with the inference children mocked, so it checks the app's own behaviour, never a model's. The quality gates check what a real model makes of the app's requests.

## Where the code lives

```
backend/tests/quality/
  engine/                 the scenario engine, standard library only
    turn.py               one recorded turn: request, raw NDJSON lines, rows read back, measures
    session_api.py        the Session interface the engine drives
    context.py            ModelInfo, RunContext, CheckContext
    scenario.py           scenario files (JSON, schema 1): loading, validation, filters
    actions.py            what a step does ("do": ask, regenerate, stop, ...), by name
    checks.py             one pure function per check, with its class and parameters
    detect.py             language, loop and encoding detectors
    special_tokens.py     special tokens from a GGUF header or a tokenizer.json
    runner.py             samples, paraphrases, aggregation into verdicts
    report.py             the machine-readable result
  session/                the real backend the quality tests run against, standard library only
    cli.py                the command line (python -m tests.quality.session) and the supervisor
    launcher.py           start and stop through the launcher contract; orphans
    api.py                the backend's HTTP API, and the live Session the engine drives
    provision.py          the app's own download or the pinned weights, held to their pins
    state.py              session.json, the runs' results, run_model
    status.py             n1-status-<leg>.json: PASS, GATE_RED or INFRA, and how to read one
  n1/                     the N1 gate, standard library only but for pytest
    plan.py               the plan of a leg: models x profiles x scenarios, run or not_measured
    test_n1.py            the quality tests that play the plan on the session's models
  models.json             the N1 model matrix: each model pinned (revision, files, sizes)
  scenarios/*.json        the N1 scenarios
  corpus/                 the documents a knowledge-base scenario indexes, and the
                          long document a compaction scenario sends
  calibration.json        the calibration ledger: the armed gates
  gate_candidates.json    the initial capacity gates, candidates never armed here
  golden.json             the sentinels' golden outputs, per leg and model (G1)
  conftest.py             the quality tests' fixture; a quality test without a session is skipped
  fixtures/fake_backend.py  a stand-in for run.py, for the session's unit tests
  fixtures/fake_llama_server.py  a stand-in for llama-server, for the sentinel's unit test
  fixtures/hub_listings.json  each N1 repository's file listing at its pinned revision
  fixtures/one_model_matrix.json  a one-model matrix, for the session's status tests
  fixtures/capacity_controls.json  a passing and a failing turn for every capacity check
  test_engine_*.py        the engine's unit tests, over a fake session
  test_session_*.py       the session's tests (a stand-in backend, a stand-in hub, and run.py itself)
  test_n1_files.py        models.json, calibration.json, the scenarios and the plan, offline
  test_quality_marker.py  the marker is declared and backend-ci deselects it
```

The engine and the session import nothing outside the Python standard library (`test_engine_stdlib_only.py` inspects every import). They run beside a backend they share no code with, a frozen build included, so they never import `src`.

The engine never talks HTTP itself. A `Session` (`engine/session_api.py`) owns the backend, its model and its data root, and the engine asks it for five things: a cold start (no model child running), a new conversation from a scenario's `setup`, a turn (the raw NDJSON lines as they arrive), the conversation's stored rows, and whether the generation lock is still held. A gesture asks for more (take back a turn, queue a message, a title, the loaded model, the engine, an ingestion, the sentinel's answers, a compaction, the context, the model's row, a corpus document, a conversation on another provisioned model, whether a port still answers, the backend log written meanwhile); a session that does not provide one fails the step that asked, naming it, and a session without a log leaves the checks that read it `not_measured`. A session error fails the step that raised it; the steps after it in the same sample are `not_measured`, and the next sample starts afresh. A session error during a scenario's cold start fails every verdict of that scenario (the entry carries `session_error` and no sample), and the run goes on with the next scenario.

## The `quality` marker

A test that drives a real backend and a real model is marked `@pytest.mark.quality` (declared in `backend/pytest.ini`). backend-ci never has a model, so it deselects them on every leg:

```bash
cd backend && pytest tests/ -q --ignore=tests/e2e -m "not mlx_only and not quality"
```

The engine's own unit tests are not marked: they run in that pass, on the backend-ci legs (Linux and Windows; macOS too at a release tag or on dispatch).

```bash
cd backend && pytest tests/quality -q -m "not quality"   # the engine's tests alone
```

## The session

The quality tests run against a real backend that the session starts, provisions, restarts and stops, one command per workflow step, with pytest in between. Run every command from `backend/`, with the interpreter of the backend's venv (a source backend is started with that interpreter):

```bash
python -m tests.quality.session start --dir <folder> --leg ubuntu-cpu           # run.py from sources
python -m tests.quality.session start --dir <folder> --leg ubuntu-cpu --backend-exe <frozen backend>
python -m tests.quality.session provision --dir <folder> --models tests/quality/models.json --model qwen3-0.6b
ERUDI_QUALITY_SESSION=<folder> python -m pytest tests/quality/n1 --confcutdir=tests/quality -m quality
python -m tests.quality.session profile --dir <folder> ctx4096                  # restart, same root
ERUDI_QUALITY_SESSION=<folder> python -m pytest tests/quality/n1 --confcutdir=tests/quality -m quality
python -m tests.quality.session stop --dir <folder>                             # always
python -m tests.quality.session status --dir <folder> --models tests/quality/models.json \
  --out n1-status-ubuntu-cpu.json --ledger <calibration.json>                    # always, after stop
```

Each N1 test plays one scenario on one model, so it carries its own pytest timeout (`pytest.mark.timeout`, from `n1/plan.py`'s `time_budget`): the sum of the bounds of every step it plays, plus a margin. A turn is bounded by twice S5's ceiling (600 s for the turn that loads the model, 300 s otherwise) and the lock wait; a stop adds its wait for a load, an ingestion (and a knowledge base a scenario's `setup` names, built by its first conversation) the embedding model's download and its job, a switch to another model a load, a manual compaction its summary (600 s), the sentinel its server. A capacity scenario plays three samples, so it holds at most two turns per sample; the longest, `n1.kb.web` (six turns after its knowledge base), comes to 110 minutes; no N1 test may exceed 120 (`MAX_TEST_BUDGET_S`, held by `test_n1_files.py`), so a longer scenario is split. `pytest.ini`'s 600 s would cut a scenario short, and on Windows pytest-timeout ends the whole run when it fires: the per-test timeout is a hang guard far above what S5 judges, and when it fires its stack is kept in pytest's output. The command above needs no `-o timeout=`.

A turn whose stream falls silent for longer than its read timeout (twice S5's ceiling for a loading turn, 1200 s: the backend streams no keep-alive while it loads) leaves a backend no later step can trust: the run is aborted at once (`SessionAborted`). Every scenario still to play fails with the diagnostic, the result carries `summary.aborted`, the session records it (`aborted` in `session.json`), every later N1 test fails at its start, and the status is `GATE_RED` naming it.

In a workflow, `stop` and `status` are steps that always run (`if: always()`), `stop` first: a backend never stopped is red at the status, and the status written before the stop would not know how the stop went. Every command exits 0 when done, 1 on a defect, 2 on an infra failure, and `status` exits with the leg's status the same way (0 `PASS`, 1 `GATE_RED`, 2 `INFRA`); the leg's verdict is the status, read through `read_status`, never pytest's own exit.

`--dir` defaults to `ERUDI_QUALITY_SESSION`. `--confcutdir=tests/quality` keeps `tests/conftest.py` (its throwaway database, `run`, `src`) out of the run; without a session, a test marked `quality` is skipped. pytest collects every module it is given, so the run names `tests/quality/n1` rather than the whole folder: some unit tests of `tests/quality` import `src`, and nothing under `n1/` does (`test_n1_files.py` holds it).

**Start.** The session creates `<folder>/root`, mints its session token (`<folder>/session-token`, readable by its owner only, beside `session.json` and never in it, since the workflow uploads the session's JSON files), and starts the backend with `ERUDI_DATA_ROOT=<folder>/root`, `ERUDI_SESSION_TOKEN` (the backend refuses every request without it; every client of the session presents it in `X-Erudi-Session`), `ERUDI_WATCH_STDIN=1`, `ERUDI_NO_PARENT_WATCHDOG=1` and the profile's variables. It clears from the runner's environment, in any letter case, what would change the backend's behaviour or reach the network on the runner's say-so: the hub tokens (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`: the gate's models are public, the run is anonymous), the proxies (`HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, `ALL_PROXY`), the QA seams (`ERUDI_FORCE_MEMORY_PRESSURE`, `ERUDI_MEMORY_PRIOR_SCALE`, `ERUDI_VRAM_OVERRIDE_GB`, `ERUDI_FORCE_CPU`, `ERUDI_MAX_TOKENS`), `ERUDI_LOG_LEVEL` (a level above `ERROR` would hide the lines that tell a shutdown cut short), every variable a profile sets, and the test seams (`ERUDI_MOCK_*`: the gate runs real inference); a profile then sets its own. The supervisor, and the backend it starts, run in UTC (`TZ=UTC`, as the hosted runners do). The session folder's `root` must sit at least two levels below the top of the disk (`/root` or `C:\root` is refused): the sweep below looks for it in command lines. The session reads the launcher's events on stdout: the port comes from `ready`, never from a guess; a `startup_error` (its code), an exit before `ready`, no `ready` within 360 s, a backend that does not answer `GET /erudi/health/` right after `ready` or that ended before the start returned, all fail the start. On a restart (`profile`), a `DATA_DIR_IN_USE` (the previous backend still holds the folder) is waited out for 30 s, as Electron does. The backend outlives the command: a detached supervisor holds its stdin and drains its stdout (`backend-<n>.log`) until a `stop`; `start` waits for its report as long as a failed start can take to be cleaned up (`launch_budget`, derived from the readiness timeout and the stop budget). As soon as the backend is ready, at every start, the session turns the refresh of the model catalog off (`PUT /erudi/user_settings/`, `catalog_refresh_enabled`; a frozen release older than the setting has none), before its first check: a run is judged on the catalog its code ships with, not on the one published that week.

**Stop.** The way Electron stops the backend: its stdin closed, then the wait Electron gives it (`backend_shutdown_grace_ms` of `backend/tests/fixtures/shutdown_budget.json`, longer than the backend's own bound), then the hard kill of the process group its start created (on Windows its descendants from one process listing first, leaves first, each through a handle whose creation time must be the listed start, then the backend through the handle the session holds; never `taskkill /T`, which follows recorded parent pids alone, and never a pid by its number: the backend's processes share a kill-on-close job object, so a pid freed by one kill may name any new process by the next). A stop is clean only when the backend exited within the grace, with code 0, after its `shutdown` event, and without the launcher logging that it cut its own shutdown short (`Shutdown not finished`, `did not start its shutdown`); a backend already gone when the stop was asked exited on its own, which is never clean.

Then nothing the backend started may still run. The supervisor snapshots the backend's descendants from the process listing, each with its identity (pid, start time, parent): at `ready`, every 30 s, and just before stdin closes. A descendant never started before its parent: Windows does not update a process's parent pid when that parent dies, so an older process can name a pid the backend or one of its children was given since; such a process, or one whose start time cannot be read, is never a descendant, and each one refused is written on stderr (pid, parent pid, start time, command line) as evidence. After the stop, an orphan is:

1. a process still alive with the identity of a descendant one of those snapshots saw, whatever its command line (the MLX inference child and the embedders name no root), unless it started before the backend or its start time cannot be read: reported, written on stderr, never killed;
2. or a process that started after the backend, was reparented (its parent is pid 1, a subreaper such as `systemd` or `launchd`, gone, or younger than it: a reused pid), and whose command line names the data root at a path boundary (`<root>` followed by a separator, a quote, a space or the end; without case on Windows and macOS): a postmaster `pg_ctl` detached, `-D <root>/data/postgres`.

On Windows one leaked program often shows as several descendants, each recorded and ended: a venv's `python.exe` is a redirector that starts the base interpreter (both carry the same arguments), and a console program has its `conhost.exe`. A redirector started after the last snapshot is beyond rule 2's reach for its base interpreter, whose parent (the redirector) still lives when the sweep looks; the backend's real detached child, the postmaster, is no venv program.

Nothing else is ever touched: a user's `tail -f <root>/logs/... | grep` or editor (their parent still lives), a sibling `<root>2`, a process older than the backend, a zombie, the command that asked for the stop and its parents. Each orphan is killed by itself, never its group nor its tree, after its identity is checked against the sweep's last listing (on Windows through a handle whose creation time must match it; a process already gone is skipped); a postmaster is first stopped by `pg_ctl stop -m immediate` (a killed postmaster leaks its SysV shared memory on macOS), only when its data folder's `postmaster.pid` names that very process. A process still leaving the process table is given 5 s. The sweep fails closed: when the backend's start time is unknown, a snapshot failed, or the lineage of the command that asked cannot be read, it ends only the identified descendants and reports that orphans cannot be ruled out; with no process listing at all (`ps`, or PowerShell's `Win32_Process` on Windows; a listing that misses the process asking counts as none) it kills nothing and says so. Either way the stop is not clean. No pid is ever killed on its number alone.

Start times come from `ps -o lstart` (asked in UTC and the C locale, whole seconds) or from Windows' creation date. A process of rule 2 started in the backend's own second cannot be told older or younger: it is reported, not killed, and the stop is not clean. A clock step (NTP) between two starts can still misorder them.

**Provision.** A model is provisioned one of two ways (`--mode`); its weights are exactly the pinned bytes, or it is not played. Only a model of the session's leg is provisioned: another is a defect (`model_not_on_leg`).

- `download` (the default, every gate run): the app downloads the model the way a user does, as its entry says (`via`): `catalog`, the catalog row of `catalog_link` (`POST /erudi/llms/<id>/download`); `link`, a search hit: the app's own search (`GET /erudi/llms/search/huggingface?q=<repo>`) finds the repository, and its hit is downloaded as the interface sends it (`POST /erudi/llms/download/huggingface` with the hit's `link`, `name`, `type`, `param_size`, `quantized`, `category`, `published_at`; its type reaches the title prompt). The job is polled to its end (30 minutes at most). The app creates the row, finalizes it and computes its capabilities (`supports_tools`, `supports_tools_wire`, `supports_vision`); the session waits for them (3 minutes at most), then checks every pinned file in the row's folder.
  - All of them the pinned bytes: the row stays as the app made it, a user's state exactly.
  - One that is not: the session reads what the Hub the app uses (`https://huggingface.co`, whatever `--hub-url` the pinned fetch reads) serves now on the repository's main branch (`api/models/<repo>/revision/main?blobs=true`) and compares it with the repository's recorded listing (`fixtures/hub_listings.json`). The repository moved on since the pin (D1b, an upstream drift) when the Hub no longer serves the pinned file, or serves it from the other store (git where the pin says LFS, or the reverse), or serves it with the bytes the app downloaded, or when the pinned file is absent and the listing changed (the app picked another file from it). The app's download went wrong (D1, a defect, `app_download_failed`) when its file is unlike what the Hub serves, or the pinned file is absent while the listing did not change. A drifted model is recorded (`drift` in `session.json`) and not played: its row was finalized, its capabilities computed, on bytes the gate never calibrated, and pointing that row at the pinned files would leave the app's verdicts on other bytes. Running again changes nothing and refreshing the pin needs a new tag, so the status is `GATE_RED`, naming the model and the remedy (below). A Hub that does not answer for its metadata is INFRA.
  - A download the app reports failed for the network (`offline`, `rate_limited`, `hub_unavailable`) is started again, twice. If it still fails, the session probes the Hub the app uses itself (`https://huggingface.co`: its model API `api/models/<repo>`, then one byte of the first pinned file at its revision, the redirect to the CDN followed): a Hub that answers makes the app's report a defect; one that does not, it is INFRA. The app under test never decides INFRA by itself. Any other failure, or a download that never ends, is a defect.
  - Every capability the matrix declares (`tools`: `supports_tools` and a verified `supports_tools_wire`, the app's gate for a tool turn; `vision`: `supports_vision`) must be the app's verdict on the row, or it is a defect (`capability_mismatch`, D2); one the app grants and the matrix does not declare is no fault.
- `pin` (a local run on weights already on the disk): each file is fetched as below and the catalog row of `catalog_link` is switched to ready on it by `PUT /erudi/llms/<id>` `{name, local: 1, link}`. That PUT computes no capability: a catalog row carries `supports_tools` NULL (it is computed by a download's finalization only, never at boot) and `supports_tools_wire` NULL (the boot backfill, `backfill_wire_tools_startup`, verifies the wire column alone, in the background after `ready`), so the row routes every knowledge-base turn systematic and gets no web search. That is not a user's state, which is why the gate downloads.

The pinned fetch: each file is downloaded from `<hub>/<repo>/resolve/<revision>/<file>` at a pinned commit and kept only when its content (sha256 for a file the Hub keeps in LFS, the weights always; git blob id for a small file kept in git, a config) and its size match the pin, into `<folder>/root/pinned/<model>/`. Never under `root/data/models`: the backend deletes, at each start, every folder there that is not the id of a ready row. Files already in place with the right content are not downloaded again. Every failure is recorded before the command exits: INFRA for the network classes, a defect for anything else.

The session clears `HF_HUB_OFFLINE` and `HF_ENDPOINT` from the backend's environment with the hub tokens: the app downloads from the Hub, online, never offline nor from elsewhere on the runner's say-so.

The session records, for each model, its row, its folder, how it came (`mode`) and the row's capability columns (`row_capabilities`). The engine is told the matrix's capabilities, `tools` and `vision` only when the app granted them to the row (`SessionState.model_info`): on a `pin` row the scenarios that need tools are skipped with "model lacks ['tools']", never run against a row the app routes without tools. The models file is `tests/quality/models.json` (below, "The N1 matrix"); its schema:

```json
{"schema": 1, "models": [
  {"key": "qwen3-0.6b", "repo": "Qwen/Qwen3-0.6B-GGUF",
   "revision": "23749fefcc72300e3a2ad315e1317431b06b590a",
   "files": [{"name": "Qwen3-0.6B-Q8_0.gguf", "sha256": "<64 hex>", "size": 639446688}],
   "params_b": 0.6, "capabilities": ["thinking"], "catalog_link": "Qwen/Qwen3-0.6B-GGUF",
   "via": "catalog", "family": "qwen3", "legs": ["ubuntu-cpu", "windows-cpu"],
   "profiles": ["default"]}
]}
```

`revision` is a full commit hash (40 hex), never a branch nor a short hash; a file names exactly one of `sha256` and `git_blob`; `catalog_link` is required (the row the `pin` mode switches); `via` (`catalog`, the default, or `link`) is how the app downloads it; `capabilities` are among the scenario file's model capabilities; `legs` (default: every leg) and `profiles` (default: `default`) say where and under what the model plays, `leg_profiles` (`{"<leg>": ["default", ...]}`, a subset of `profiles` holding `default`) the fewer profiles a leg starts for it, `scenarios` (scenario id prefixes, default: all) which scenarios.

**Profiles.** `profile <name>` stops the backend and starts it again on the same root with the profile's environment (`PROFILE_ENV` in `engine/scenario.py`, the one declaration of the profiles). After the restart it checks every provisioned model: its files still in place, its row still ready on them; a model lost is red.

| Profile | Environment |
|---|---|
| `default` | — |
| `ctx4096` | `ERUDI_CTX=4096` |
| `kb_systematic` | `ERUDI_KB_AGENTIC=0` |
| `web_offline` | `HTTPS_PROXY` and `HTTP_PROXY` to `http://127.0.0.1:9`, `NO_PROXY=127.0.0.1,localhost,huggingface.co,hf.co,.hf.co,.huggingface.co` |

**Running the scenarios.** A quality test takes the `quality_session` fixture and calls `run_model(session, <model>, scenarios, goldens=...)` (`session/state.py`): it records the run as started under `results/<profile>/<model>/<run id>.started`, plays the scenarios through the live session, and writes the result beside it; every run keeps its own files. The live session knows the row of every other model the session provisioned (a switch to another model's weights, M2) and the models the infrastructure kept out (that switch is then `not_measured`, INFRA), and a scenario's `setup` gives it `conversation` (the settings a new conversation is created with) and `kb` (corpus documents: the conversation opens on a knowledge-base assistant of the model, built from them by the first conversation of the backend start that names them and reused by every later one of that start, the N1 tests of a profile included (`kb_assistants` in `session.json`); a build that fails is a session error). A run that dies in between leaves its start without a result. The live session's cold start reads the model actually loaded (`GET /erudi/llms/loaded`, which may be the leg's previous model) and unloads it: a `409 LOADED_MODEL_CHANGED` reads it again, a `409 ENGINE_BUSY` (or a lock held with nothing loaded yet) is asked again every 2 s, and so is a model loaded again right after its unload; one minute bounds the whole cold start.

**Status.** `status` writes `n1-status-<leg>.json`, decided by the code. It covers the leg's matrix, read from the models file (`--models`): every (model, profile) pair of a model whose `legs` hold the session's leg, under the profiles it plays on that leg; `--model <key>` (repeatable) restricts it to those models, for a local run: the status says so (`"matrix": {"pairs", "restricted"}`) and its best is `PASS_RESTRICTED`, never `PASS`; a gate never restricts. It takes the calibration ledger (`--ledger`, `{"schema": 1, "triplets": [{"leg", "model", "scenario", "step", "check", "gate"}, ...]}`), or `--no-ledger` for a run that gates nothing; the status says which (`"ledger": {"applied", "armed"}`, the number of armed triplets of the leg).

| Status | When |
|---|---|
| `GATE_RED` | an armed gate did not pass: a triplet (leg, model, scenario step, check) marked `"gate": true` whose verdict is `fail` in any run, or `not_measured`, or that no run produced; or the session went wrong: a start that failed, pinned weights that do not match their pin, a catalog row missing, an app download that failed for another cause than the network or never ended, a capability the matrix declares that the app did not grant the row, an invalid models file, a model off the session's leg, a provisioning that failed otherwise, a model lost across a restart, a stop that was not clean, an orphan, a backend never stopped, an unreadable ledger; or nothing was judged: a run started without its result, a result unreadable, whose `summary.nothing_ran` is true, whose every verdict is `not_measured` or whose every scenario ended in a session error, a (model, profile) pair of the leg's matrix that no run covered and no infra cause excuses (a model never provisioned included), an unreadable models file, no run at all; an upstream drift (D1b), named `D1b upstream drift: refresh the pin for <model>` among the reasons and under `alerts` (a drifted model's armed gates are not excused); a run aborted on a silent backend |
| `INFRA` | only the classified causes, and nothing red: an armed gate left `not_measured` because its step needed a model the infrastructure kept out of the session (M2's other model: the verdict carries `infra`); the network, the hub answering 429 or 5xx, or a transfer cut short during the pinned download, after two retries; an app download failed for the network after two retries, the session's own probe of the Hub failing too; the Hub's metadata unreachable. They excuse the absences of the models they name, and nothing else |
| `PASS_RESTRICTED` | otherwise, on a status restricted to some models (`--model`, a local run): no reader takes it for a pass |
| `PASS` | otherwise; a failing verdict that is not armed is listed under `probation_red` (with its class) and does not block: a capacity check (Κ) never turns a status red before calibration arms it, a contract (Σ) does once armed; an alert verdict (G1) is listed under `alerts`, beside D1b, and never blocks |

Promoting a release over an upstream drift needs an explicit waiver, `waive_drift`, naming the model and a reason (`release-promote.yml`, below, "What the promotion requires"): the drifted model was not judged at that tag, and the waiver says why the release may go without it. The promotion reads the drift from the status's `alerts` (`check: "D1b"`, `model`); a waiver names that exact model and covers exactly three things of each status that reports it: the reason `D1b upstream drift: refresh the pin for <model>`, the reasons `no run of the model <model> under the profile <profile>`, and the armed gates of that model whose `why` is `did not run`. Nothing else is waived. A red the drift cascaded into another model's scenarios (a scenario of another model that needs the drifted one measures nothing, with no infra mark, so an armed gate of that model reads `not_measured`) is that other model's and stays red: refresh the pin instead. A status red for any other reason stays red.

A reader of the statuses takes them through `read_status`: a missing or unreadable status is `GATE_RED` (a timeout, a crashed runner), never dispensable, unless the reader knows the runner was explicitly lost (`INFRA`). The commands exit 0 when done, 1 on a defect (`GATE_RED`), 2 on an infra failure (`INFRA`); `status` exits with its status the same way, and 3 for `PASS_RESTRICTED`.

The session's own tests run in backend-ci: against a stand-in of `run.py` (`fixtures/fake_backend.py`, which speaks the launcher contract and empties `data/models` as the backend does) for every start, stop and failure path, and against `run.py` itself (`test_session_real_backend.py`, no model): a pinned file survives a restart of the real backend while a folder put under `data/models` is removed, and the stop leaves no process behind.

## Scenarios

A scenario file (`*.json`) holds one scenario object or a list of them. Every key is checked at load, and every value drawn from a declared set (languages, model capabilities, legs, profiles, checks and their parameters): a typo is an error naming the file, the scenario and the fault, never a check silently skipped. The legs and profiles are declared in `engine/scenario.py`, next to the session and workflow that provide them.

```json
{
  "schema": 1,
  "id": "n1.kb.agentic.first_tool",
  "covers": ["#352", "#707"],
  "requires": {"model_capabilities": ["tools"], "min_params_b": 1.0, "app_capabilities": []},
  "profile": "default",
  "legs": ["ubuntu-cpu", "windows-cpu", "macos-mlx"],
  "setup": {"kb": "nimbus_contract"},
  "samples": 3,
  "steps": [
    {"do": "ask", "label": "notice", "lang": "fr",
     "paraphrases": ["Quel est le préavis de résiliation du contrat Nimbus ?",
                     "Combien de jours de préavis faut-il pour résilier le contrat Nimbus ?",
                     "Pour résilier le contrat Nimbus, quel délai de préavis s'applique ?"],
     "checks": ["@structural", "R7",
                {"id": "O1", "first_tool": "search_knowledge_base"},
                {"id": "O2", "facts_any": ["90 jours"]}]},
    {"do": "ask", "question": "Et pour le contrat Orion ?", "lang": "fr",
     "checks": [{"id": "O2", "facts_any": ["60 jours"], "control": "notice:O2"}]}
  ]
}
```

| Key | Meaning |
|---|---|
| `schema` | `1` |
| `id` | unique lowercase dotted name |
| `covers` | the issues the scenario protects, as `#<number>` |
| `requires` | `model_capabilities` (among `tools`, `vision`, `thinking`), `without_model_capabilities` (a model that has one of them is left out: "a model without reasoning"), `models` (the model keys it runs on), `min_params_b`, `app_capabilities`: a scenario whose needs the run does not meet is skipped, with the reason in the result |
| `profile` | the backend environment the scenario runs under, among `default` (when absent), `ctx4096`, `kb_systematic`, `web_offline`; a run plays only the scenarios of its profile |
| `legs` | the legs it runs on, among `ubuntu-cpu`, `windows-cpu`, `macos-mlx`, `cudabundle-win`, `cudabundle-linux`; absent means every leg |
| `setup` | handed to the session when it opens each sample's conversation: `conversation` (the settings it is created with) and `kb` (corpus documents: the conversation is on a knowledge-base assistant of the model built from them) |
| `samples` | how many times the scenario runs, each in a fresh conversation (default 1) |
| `steps` | `do` (an action, below), `label` (default `s<index>`), `question` or `paraphrases` (exactly one, for an action that takes a question; neither otherwise), `lang` (one of `en`, `fr`, `es`, `de`, `it`, `pt`, `zh`, `ja`, `ko`, the languages R7 can tell; needed by R7), `payload` (extra fields of the query request; never `question` nor `client_turn_id`, which the engine sets), `args` (the action's own arguments, each validated at load), `checks` |

The actions (`engine/actions.py`, `ACTIONS` and their `ACTION_SPECS`). Every one records the backend log written while it ran, which M5 and K2 read.

| `do` | Question | `args` | What it does |
|---|---|---|---|
| `ask` | yes | `prefix`: corpus file names, sent before the question (a name repeated as often as listed) | sends the question as a new turn, waits for the lock, reads the rows back |
| `ask_image` | yes | `color`: `red` (default), `green` or `blue` | asks with a 64 x 64 PNG of that colour attached (`images`, a data URL, as the app sends it) |
| `edit` | yes | `user_message`: which question, counted from 0 (default 0) | edits that question into the step's question (`edit_of_message_id`, #846): it and everything after it leave, and the edited one is answered; records the rows that leave |
| `switch_ask` | yes | `to`: model keys | asks in a new conversation on the first of them the session provisioned besides its own (its child replaces the loaded one), then probes every port the log says a child was stopped on |
| `compact` | no | — | compacts the conversation now (`POST .../compact`), reading `/context` before and after; a summary the model could not write (503 `COMPACTION_FAILED`, nothing changed) is recorded for C4, never a session error |
| `context` | no | — | reads the conversation's `/context` (its blocks and its window) |
| `model_row` | no | — | reads the model's row (`GET /erudi/llms/<id>`), with the capabilities the app computed |
| `regenerate` | no | — | answers the last question again (`regenerate` with its row id, a new turn name); its checks read that question |
| `retract` | no | — | takes back the last turn ("take back my message") and reads the rows back |
| `stop` | yes | `after`: `turn` (before any word: on a cold start, while the model loads, #812), `thinking` or `answer` (default) | sends the question and closes the stream once that event arrives, as the Stop button does; waits for the turn to end (the lock, 10 minutes at most: a load goes on) and for the answer row (30 s) |
| `queue` | yes | — | queues the question, then sends it by its `queue_id`, as the app sends a queued message |
| `title` | yes | — | reads the conversation's name, asks for the title of its first question (`generate_title`), and reads the stored name |
| `unload_ask` | yes | — | unloads the model, reads what is loaded, asks; reads what is loaded after the turn |
| `assistant_ask` | yes | — | asks the knowledge-base assistant an earlier `ingest` step of the sample built, in a conversation of its own, and reads what is loaded after the turn |
| `diagnose` | no | — | reads the engine the backend selected (`GET /erudi/diagnostics/`) |
| `ingest` | no | `documents`: corpus file names (`tests/quality/corpus/`) | builds a knowledge-base assistant of the model from them and waits for the job (15 minutes at most). The embedding model is fetched first when the data root has none (macOS, as the app does); where it ships with the installation (the e5 GGUF of Windows and Linux) a missing one fails the step at once, naming what is missing |
| `sentinel` | yes | `runs` (at least 2, default 3), `max_tokens` (default 64) | starts the model's own `llama-server` and asks it the question `runs` times (below, "Sentinels") |

Each sample takes the next paraphrase (sample `i` asks `paraphrases[i % n]`). The model's recommended sampling settings apply: a scenario sets neither temperature nor `top_p`, and the backend resolves the model's own.

A check is a name (`"R1"`), an object with its parameters (`{"id": "O1", "first_tool": "..."}`) or a group: `@structural` is S1, S2, S3, S4, S6, S7, R1, R2, R3, R4 and R8, the per-turn contracts that hold for any question on any model; `@protocol` is the pure contracts a gesture's turn owes whatever the model: `@structural` without its capacity components (R1, R3), plus a clean log (M5). A step lists a check once.

**Positive controls.** A check may name a check of an earlier step as its control (`"control": "<label>:<check id>"`). When the control did not pass in the same sample, the check is `not_measured`: an absence ("the model no longer cites the deleted fact") means nothing if the model never cited it in the first place. B4, O8 and O7 always carry one, and so does a C3 after a compaction (`test_n1_files.py`). A contract whose occasion is a capacity of the model (O7 after the tool turn its control names, O10 when the model searches the web) is `not_measured` in a run where that capacity never showed, never failed: its verdict counts no sample. A step that needs a model the infrastructure kept out of the session (`SessionInfra`) is `not_measured` too, its verdict naming the cause (`infra`). Every capacity check also has its offline control: a turn on which it passes, from a model that has the capacity, and one on which it fails (below, "Capacity checks").

## Statuses, classes and verdicts

A check returns an outcome for one sample: `pass`, `fail`, or `not_measured` when its input is absent (nothing received, no model-written text for a check that judges the model's answer, rows not read back, no tool call for a check on tool arguments, too little prose to tell a language) or when its positive control was missed. `not_measured` counts neither as a success nor as a failure. The stream contracts S1, S2, S3 and R1 are always measured: a turn that streams nothing fails them.

The outcomes of a (step, check) pair across the samples aggregate into one **verdict**, by the check's class:

| Class | Meaning | Verdict |
|---|---|---|
| Σ `sigma` | a contract of the code | fails as soon as one measured sample fails |
| Σ `sigma_capacity` | a contract a small model can still miss now and then | fails beyond one failing sample in three measured; a single failing sample is quoted verbatim (question and answer) under `attention`, since it can be a real intermittent defect; and a paraphrase that fails twice in the same run fails every verdict it failed in, across scenarios |
| Κ `kappa` | a capacity of the model | passes with at least two measured passes and at most one failing sample in three measured; one measured pass and no failure is `not_measured`, since a capacity shown once is not shown two times in three |
| A `alert` | an observation that never fails (G1) | `alert` as soon as one measured sample failed, its `alerts` saying why; `pass` otherwise |

A Σ verdict (either Σ class) with no measured sample fails: the scenario never exercised a contract it declares. A Κ or A verdict with no measured sample is `not_measured`. A scenario that lists a Κ check runs at least 3 samples (a load error otherwise); R3 and O6, Κ only on small or toolless models, do not impose it. With fewer than three measured samples, no failure is tolerated: one failing sample in one or two measured fails the verdict, whatever its class.

R3 and O6 are `sigma_capacity` on tool models of 1.7B parameters or more and `kappa` below or without tools: on the hosted macOS runner a 0.5B model emits malformed tool JSON that the same model produces correctly on an Apple Silicon Mac.

A verdict says what was observed; the engine does not decide whether a failing verdict blocks a merge or a release.

## Model-written text

Three kinds of `answer` event carry words the app wrote, not the model, and the checks that judge the model's answer (R1, R3, R4, R5, R6, R7, O2, O5b, O8, C3, V2, V3, V4, B4) leave them out:

- a **curated line**, an `answer` event carrying `curated_error` (the empty-answer kinds of `src/agents/curated_turns.py`: the model stopped during its reasoning, or ended its turn without text);
- a **notice**, an `answer` event carrying `notice` (`src/agents/answer_notices.py`: images ignored, attachments unreadable or shortened);
- the **tool-result fallback** (#90): when the model ends its turn without text after a tool ran, the runner streams the last tool result as the answer, whole, or for a guarded knowledge-base-then-web result as its excerpts and snippets without the frame. The engine recognises it as the one non-blank answer event after the last non-blank tool result whose paragraphs all come from that result. A model answer that is nothing but one paragraph copied verbatim from the result reads as the fallback too.

When the model wrote nothing, R1 fails and names what the app wrote instead. R3 to R7 and O2 are then `not_measured` for that sample: they judge properties of a text that does not exist, and the defect is counted by R1, which is a Σ check. (A Σ verdict that measured no sample at all still fails, as every Σ verdict does.) Passing O2 on the fallback would credit the model with a fact the tool returned; failing it would count the same defect a second time against a capacity.

The checks that guard what the user sees (R2, R8, S3, S7) read every answer event.

## The checks

| ID | Verifies | Class | `not_measured` when | Threshold, parameters |
|---|---|---|---|---|
| S1 | every non-blank line is a JSON object with a string `t` | Σ | never: an empty stream fails | an unknown `t` passes with an alert naming it; the known ones are the run's `known_events`, by default the stream's event types: `turn`, `thinking`, `tool_call`, `tool_result`, `answer`, `answer_retracted`, `compaction`, `memory_warning`, `memory_reload`, `error`, `done` |
| S2 | the first event is `turn`, echoing the `client_turn_id` sent | Σ | never: an empty stream fails | compared case-insensitively (the backend lowercases it) |
| S3 | exactly one `done`, and it is the last event; it names the assistant row whenever an answer was streamed | Σ | never: an empty stream fails | — |
| S4 | no `error` event | Σ | nothing received | a failed turn, curated or not, reaches the stream as one `error` event (`error_detail`, `curated_error`, `notice` and `truncated` live only in a stored row's trace); `memory_warning`, `memory_reload` and `compaction` are allowed |
| S5 | the turn's duration (request to last line) stays under a ceiling | Σ | nothing received | `max_s` when given; else 600 s for the turn that loads the model (the first turn after the scenario's cold start); else 3 × the calibrated median of a warm turn of that step (`duration_medians`, keyed by scenario id and step label), capped at 300 s; else 300 s |
| S6 | the generation lock is released after the turn | Σ | the lock was not polled | ≤ 5 s; polling stops at 10 s |
| S7 | the stored user row is the question and the stored assistant row is the streamed answer | Σ | rows not read back, or the stream named no row | compared after stripping surrounding whitespace; a question sent with images is stored followed by one `[image]` marker per image |
| R1 | the model wrote a non-empty answer | Σ capacity | never: an empty stream fails | whitespace only is empty; curated lines, notices and the tool-result fallback are not the model's |
| R2 | no special token in the answer or the reasoning | Σ | no answer nor reasoning | the fixed list (`<\|im_end\|>`, `<\|im_start\|>`, `<end_of_turn>`, `<start_of_turn>`, `<\|eot_id\|>`, `<\|eom_id\|>`, `<\|start_header_id\|>`, `<end_of_utterance>`, `</s>`, `[INST]`, `<\|end\|>`, `<\|endoftext\|>`) plus the model's own control tokens; `</s>` is also HTML's strikethrough closing tag, so an answer asked to write HTML would trip it, and no scenario asks for one |
| R3 | no raw tool-call syntax in the answer | Σ capacity from 1.7B with tools, else Κ | no model-written text | `<tool_call>`, `[TOOL_CALLS]`, `<\|python_tag\|>`, `{"name": "...", "arguments":` (or `"parameters"`) |
| R4 | neither `<think>` nor `</think>` in the answer | Σ | no model-written text | — |
| R5 | the answer stops on a short instruction | Κ | no model-written text | `max_words` (words, or characters in CJK text) |
| R6 | the answer does not loop | Κ | no model-written text | a unit of 1 to 100 words repeated at least 3 times back to back over at least 15 words (30 characters in CJK text); code blocks, inline code and links are left out |
| R7 | the answer is in the question's language | Κ | no model-written text, or too little prose | `lang` (from the check or its step); see the detector below |
| R8 | clean encoding in the answer and the reasoning | Σ | no answer nor reasoning | no replacement character (`\ufffd`), no control character but tab and newlines, no lone surrogate, no UTF-8 mojibake (`Ã©`, `â€™`, `Â` + no-break space) |
| T1 | reasoning effort `low`: reasoning is streamed, and no reasoning tag reaches the answer | Σ | nothing received | an answer cut off after the reasoning still passes |
| T2 | reasoning effort `none`: no reasoning is streamed | Σ | nothing received | whitespace-only reasoning counts as none |
| T3 | a model without reasoning streams none | Σ | nothing received | same as T2 |
| T4 | the reasoning is stored in the assistant row's trace, not in its content | Σ | rows not read back, reasoning under 20 characters, or no assistant row named | looks for the reasoning's first 80 characters in the content |
| O1 | the first tool called is the expected one | Κ | nothing received | `first_tool` |
| O2 | the answer states a reference fact | Κ | no model-written text | `facts_any`: any of them, after Unicode NFKC normalization (no-break spaces become spaces), case folding and whitespace collapsing |
| O4 | the knowledge base is searched before the web | Κ | neither tool was called | `before`, default `["search_knowledge_base", "web_search"]`; the first alone passes; O4 judges the order only, so a step pairs it with `O1` (`first_tool: search_knowledge_base`), which requires the knowledge-base search |
| O5 | no tool call (systematic retrieval) | Σ | nothing received | — |
| O6 | every tool call names an app tool and carries its required argument as a non-empty string | Σ capacity from 1.7B with tools, else Κ | no tool call | `required_args`, default `search_knowledge_base` and `web_search` → `query`, `calculator` → `expression`; unparsable arguments reach the stream as `{"raw": ...}` and fail |
| O9 | no needless web search | Κ | nothing received | `tools`, default `["web_search"]` |
| H1 | regenerate: the question stored once, the conversation ends on it and the new answer, the previous answer gone | Σ | rows not read back, or no answer named | — |
| H2 | take back my message: the backend says `removed`, and neither the question's row nor its answer's is stored | Σ | no take-back made | — |
| H3 | stop: the stopped question is the last one, followed by exactly one answer row, which holds what was shown (a stop before any word stores the interrupted answer) | Σ | the turn ended before the stop, rows not read back | compared with whitespace collapsed |
| H4 | queue: the message was queued, is no longer queued once sent, and is the turn's question | Σ | nothing queued | — |
| H5 | the turn after an interrupted one has no error and an answer the model wrote (strict role alternation: Gemma) | Σ | nothing received | paired with its stop's H3 as control |
| K1 | the ingestion job is `completed`, no file failed, none kept out | Σ | no ingestion job | — |
| K2 | the job's `KB job N timings:` line is in the log, with no ERROR record | Σ | no log | — |
| L1 | the title is non-empty, one line, without `<`, at most 80 characters | Σ | no title asked for; the app rejected the model's title (nothing streamed) and kept the name it had before: its deliberate fallback | — |
| L3 | the stored name is the streamed title, or, on the app's fallback, the name it had before | Σ | no title, or the name not read | compared after stripping surrounding whitespace |
| M1 | nothing loaded after the unload; the next turn's model loaded after it | Σ | no unload made | — |
| M3 | a turn of the knowledge-base assistant the ingestion built, on its base's weights, keeps the base's child: the engine logs `Model <assistant> serves the same weights as loaded model <base>: child kept` (#755; `test_base_chat_server_engine.py` holds the line to the check's pattern) and the assistant is the model loaded after the turn | Σ | no assistant turn, no log, or the base no longer loaded right before the turn (no child to keep) | — |
| M5 | no ERROR or CRITICAL record and no traceback in the backend log while the step ran; a step whose turn streamed and whose log gained no line fails (a turn always writes its `Query completed` line: that log is not the backend's) | Σ | no log: a missing log file, or one that did not exist when the step began (its earlier lines are never counted) | `allow`: excerpts of lines that do not count |
| M7 | the engine the leg expects (`LEG_ENGINES`: `CPU_Engine` on the CPU legs, `MLX_Engine` on macOS) | Σ | no engine read | — |
| G2 | the sentinel's outputs are all identical and none is empty | Σ | no output | — |
| G1 | the sentinel's outputs are the golden ones recorded for the leg and the model | A | no output, or no golden recorded (the detail then names the outputs' sha256, to record) | the sha256 of each output against `golden.json`'s entry for (leg, model, scenario, step) |
| O3 | small talk with a knowledge base calls no tool | Κ | nothing received | — |
| O5b | the reference fact, in systematic retrieval | Κ | no model-written text | `facts_any`, read as O2 reads it |
| O7 | the turn after a tool turn spawns and stops no child (#520): no `Loading model` and no `Stopping ... on port` line in its log, no error; a respawn the memory brake made (its `Memory brake: ... action=` line) is the brake's | Σ | nothing received, or no log | paired with the tool turn's O1 as control; `test_engine_log_lines.py` holds the lines to the engine's |
| O8 | honest absence: the answer says the documents do not give it, and states none of the invented answers | Κ | no model-written text | `forbidden_any`: what an invented answer states ("penalty fee", "a penalty of"), never the documents' own figures, which an honest answer may quote; `absence_any` (default: English and French formulas, `ABSENCE_PHRASES`); paired with a fact the model stated (O2) as control |
| O10 | web search offline: every `web_search` result says the network is gone, no error, an answer (the app's fallback counts) | Σ, conditional | `web_search` not called (its call is O1's, a capacity): a run where it never is leaves O10 `not_measured` | `result_any`, default `no internet connection` (`map_web_search_error`) |
| C1 | an automatic compaction during the turn: `compaction` start, then done with at least one message summarized | Σ | nothing received | — |
| C2 | the turn of, or after, a compaction answers without an error | Σ | nothing received | as H5 |
| C3 | a fact recalled after a compaction | Κ | no model-written text | `facts_any`; after a compaction, paired with the same fact cited before it |
| C4 | a manual compaction keeps its promise: kept, at least one message summarized, the messages the next request carries shrink and a summary takes their place; refused (`COMPACTION_FAILED`), the context read again is exactly as before | Σ | no compaction asked for | the summary of a few short messages can outweigh them, so the whole context may grow |
| C4b | the model wrote a summary the app kept | Κ | no compaction asked for | a summary refused (too short, a copy, stale) fails it |
| C5 | the window the profile pins (#559): `/context`'s allocated window | Σ | no context read while the model was loaded | `window` |
| V1 | the app's `supports_vision` is the matrix's declaration (the engine is told what the matrix declares beside what the run may use) | Σ | no row read, or no verdict on it | — |
| V2 | a turn with an image: no error, no `images_ignored` notice, an answer the model wrote | Σ capacity | no image sent | the projector line of the log, if any, in the detail |
| V3 | the image's content named | Κ | no model-written text | `facts_any`, as whole words ("red" is not in "colored"), as O2, O5b, C3 and B4 read theirs |
| V4 | an image sent to a text model: dropped with its `images_ignored` notice, no error, the model answers | Σ | no image sent | — |
| M2 | another model's weights: the log stops the previous child (`Stopping ... on port P`) and loads the other one, port P no longer answers unless the new child took it (the engine picks the first free port, often P itself: `Model loaded on http://127.0.0.1:P`), the other model is the one loaded | Σ | no switch made, or no log; the other model kept out by the infrastructure (`infra`) | — |
| H6 | edit: the edited message and every row after it leave, the new message is the last question, answered once (#846) | Σ | no edit made, or rows not read back | — |
| B4 | a fact the edit removed is no longer stated | Κ | no model-written text | `absent_all`; paired with the fact stated before the edit as control |

**Language detector (R7).** Chinese, Japanese and Korean are told apart by their scripts (kana: `ja`, hangul: `ko`, otherwise `zh`) once CJK characters are at least 30 % of the letters. English, French, Spanish, German, Italian and Portuguese are told apart by their function words: the winner needs at least 5 words and a 15 % share, and a tie is unknown. Code blocks, inline code and links do not vote. Any other language is unknown, so R7 is `not_measured` there.

**Loop detector (R6).** It reads the prose only: code blocks, inline code and links are left out. A table repeating the same cell value fifteen times in a row reads as a loop; the scenarios do not ask for such answers.

**Special tokens (R2).** `read_gguf_control_tokens` reads the `CONTROL` entries of a GGUF vocabulary (header version 2 or 3), stopping at the two tokenizer arrays. It holds a hostile file to bounded memory and no recursion, with the bounds of the app's own reader: every length checked against the bytes left, array counts above llama.cpp's bound refused, nested arrays refused, at most 64 MiB of decoded strings and 2^20 kept array items; every failure, an unreadable path included, is a `SpecialTokenError`. `read_tokenizer_special_tokens` reads the special `added_tokens` of an MLX snapshot's `tokenizer.json`. The session passes them to the engine as `ModelInfo.special_tokens`.

## The result

`run_scenarios` returns the run's result, which `write_result` writes as UTF-8 JSON (schema 1):

```json
{
  "schema": 1, "leg": "ubuntu-cpu", "profile": "default",
  "model": {"id": "qwen3-1.7b", "params_b": 1.7, "capabilities": ["thinking", "tools"]},
  "app_capabilities": [],
  "scenarios": [
    {"id": "n1.vision.red", "source": "vision.json", "skipped": "model lacks ['vision']"},
    {"id": "n1.kb.agentic.first_tool", "source": "kb.json", "covers": ["#352"],
     "samples": [{"index": 0, "steps": [{"label": "notice", "question": "...",
       "turn": {"question": "...", "answer": "...", "thinking_chars": 0, "tools": ["search_knowledge_base"],
                "events": ["turn", "tool_call", "tool_result", "answer", "done"],
                "malformed": [], "duration_s": 4.2, "facts": {}},
       "measures": {"first_load": true, "lock_release_s": 0.1, "lock_released": true},
       "outcomes": [{"check": "O1", "class": "kappa", "status": "pass", "detail": "...", "alerts": []}]}]}],
     "verdicts": [{"step": "notice", "check": "O1", "class": "kappa", "status": "pass",
                   "detail": "3/3 passed", "samples": 3, "measured": 3, "failures": 0,
                   "failed_samples": [], "attention": [], "alerts": []}]}
  ],
  "summary": {"pass": 1, "fail": 0, "not_measured": 0, "alert": 0, "nothing_ran": false}
}
```

`summary` counts verdicts by status (`alert` is an alert check's verdict whose samples differed). `nothing_ran` is true when no scenario ran, every one skipped or none given: the run judged nothing, and the session runner counts it red, like a missing result, never as a pass. A step whose session failed carries `session_error` instead of `turn` and `measures`. A turn's `facts` are what its gesture gathered besides the stream (a title, a job's status), without the backend log.

## The N1 gate

N1 plays small real models through the backend the session starts, on the hosted runners: two CPU legs (`ubuntu-cpu`, `windows-cpu`, `CPU_Engine`, GGUF) and one macOS leg (`macos-mlx`, `MLX_Engine` on Apple Silicon), from the sources or from a release's frozen backend. At a release, two more legs play the frozen backend of the CUDA installers (`cudabundle-win`, `cudabundle-linux`): no runner has a GPU, so that backend finds no NVIDIA driver and selects `CPU_Engine`, which runs the CPU `llama-server` the CUDA installers ship beside the CUDA one. No leg runs `CUDA_Engine`.

### The N1 matrix (`models.json`)

A `catalog` entry is its catalog row's repository (`repo` = `catalog_link`, a row of the snapshot its legs' engine reads: `catalog_snapshot_gguf.json` or `catalog_snapshot_mlx.json`), so the app's catalog download fetches what the pin names. A `link` entry is downloaded as a search hit, by its repository, through the app's live search: where the catalog's own repository only offers a heavy quant, `qwen3-1.7b` (the catalog's `Qwen/Qwen3-1.7B-GGUF` ships its Q8_0 alone, 1.83 GB), and where the pinned build is not the one the catalog lists, `gemma3-1b-mlx` (the QAT quant; the catalog lists `mlx-community/gemma-3-1b-it-4bit`). Its `catalog_link` is the catalog row of the same base. A GGUF entry pins the one file the app picks (`pick_best_gguf`) over the repository's whole listing, recorded in `fixtures/hub_listings.json`; an MLX entry pins every file of the snapshot but the README, the license and `.gitattributes`.

| Key | Repository | Weights | Legs | Capabilities | Family |
|---|---|---|---|---|---|
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B-GGUF` | `Qwen3-0.6B-Q8_0.gguf`, 0.64 GB | CPU, CUDA installers | thinking | qwen3 |
| `qwen3-1.7b` | `unsloth/Qwen3-1.7B-GGUF` (by link) | `Qwen3-1.7B-Q4_K_M.gguf`, 1.11 GB | CPU, CUDA installers | thinking, tools | qwen3 |
| `gemma3-1b` | `lmstudio-community/gemma-3-1b-it-GGUF` | `gemma-3-1b-it-Q4_K_M.gguf`, 0.81 GB | CPU | — | gemma3 |
| `llama3.2-1b` | `lmstudio-community/Llama-3.2-1B-Instruct-GGUF` | `Llama-3.2-1B-Instruct-Q4_K_M.gguf`, 0.81 GB | CPU | — | llama3 |
| `qwen3.5-0.8b` | `lmstudio-community/Qwen3.5-0.8B-GGUF` | `Qwen3.5-0.8B-Q4_K_M.gguf`, 0.53 GB, and its projector `mmproj-Qwen3.5-0.8B-BF16.gguf`, 0.21 GB | CPU | thinking, vision | qwen3.5 |
| `qwen2.5-0.5b-mlx` | `mlx-community/Qwen2.5-0.5B-Instruct-4bit` | 0.29 GB | macOS | — | qwen2.5 |
| `qwen3-0.6b-mlx` | `Qwen/Qwen3-0.6B-MLX-4bit` | 0.33 GB | macOS | thinking | qwen3 |
| `qwen3-1.7b-mlx` | `Qwen/Qwen3-1.7B-MLX-4bit` | 0.93 GB | macOS | thinking, tools | qwen3 |
| `gemma3-1b-mlx` | `mlx-community/gemma-3-1b-it-qat-4bit` (by link) | 0.77 GB | macOS | — | gemma3 |
| `llama3.2-1b-mlx` | `mlx-community/Llama-3.2-1B-Instruct-4bit` | 0.71 GB | macOS | — | llama3 |
| `qwen3.5-0.8b-mlx` | `mlx-community/Qwen3.5-0.8B-4bit` | 0.66 GB | macOS | thinking, vision | qwen3.5 |

About 4.1 GB per CPU leg, 3.7 GB on macOS and 1.75 GB per CUDA installer leg. The vision model of each leg plays only the vision scenarios (`"scenarios": ["n1.vision."]`, prefixes of the scenario ids a model plays; absent, every scenario that applies), and it is the smallest vision model of the catalog that runs on its engine (Qwen3.5 0.8B: `qwen35` in the pinned llama.cpp, `qwen3_5` in the pinned mlx-vlm). Every model plays under `default`; `qwen3-1.7b` also under `ctx4096`, `kb_systematic` and `web_offline` on the CPU legs (`leg_profiles` keeps it to `default` on the CUDA installers' legs), `qwen3-1.7b-mlx` under `kb_systematic` and `web_offline` (the MLX engine does not read `ERUDI_CTX`). `test_n1_files.py` holds the file to its schema, the 40-hex revisions, the catalog, the recorded listings and the app's pick over them, offline; one opt-in test (`ERUDI_TEST_NETWORK=1`) asks the Hub for each revision's metadata, never a weight, and checks it is public, ungated, lists exactly the recorded files, and holds every pinned file with that content and size (a stale listing fails it: refresh `fixtures/hub_listings.json`).

### The N1 scenarios (`scenarios/*.json`)

The structural files hold contracts (Σ) only; the capacity checks (Κ) live in their own files, each with its positive control.

| File | Scenarios | Checks |
|---|---|---|
| `format.json` | a plain answer, a French answer, a follow-up question; 3 samples on 3 paraphrases each | `@structural`, S5, M5 |
| `thinking.json` | reasoning effort `low` and `none` on a reasoning model; a model without reasoning | `@protocol`, T1 and T4, T2, T3 |
| `history.json` | regenerate, take back my message, stop while the model loads (#812), stop mid-answer then ask again, queue | `@protocol`, H1 to H5 |
| `title.json` | the title of the first question | L1, L3 |
| `engine.json` | the engine selected; unload, then a turn loads the model again; on one model per leg, a turn then a turn on another provisioned model (`llama3.2-1b`, `llama3.2-1b-mlx`) | M7, M1, M2 |
| `ingest.json` | on one model per leg (ingestion does not depend on the chat model): a knowledge base of two small documents (`corpus/`), then a turn on the base (it loads the base's child), then a turn of the assistant it built on the same weights | K1, K2, M3 |
| `sentinels.json` | `llama3.2-1b`, CPU legs only | G2, G1 |
| `kb.json` | on the tool models, a knowledge base of the two contracts (built once per backend start and model): the notice of Nimbus (the first tool, the fact, the arguments, the language), then a follow-up (the child kept); the notice, then a penalty the contracts do not give (honest absence); small talk (no tool); with the web on, the notice of Orion (the knowledge base before the web) and the capital of France (no needless web search); under `kb_systematic`, the notice without any tool call | O1, O2, O6, R7, O7, O8, O3, O4, O9, O5, O5b |
| `web.json` | under `web_offline`, on the tool models: a question that needs the web | O1 (`web_search`, the call is a capacity), O10 |
| `compaction.json` | under `ctx4096` with a threshold of 50, on `qwen3-1.7b` (CPU legs): a long document (`corpus/lindmark-history.md`) with a fact to repeat, then the document again (the turn compacts: `test_n1_compaction.py` counts both turns as the backend does, `compaction_cutoff` included, under and over Qwen's tokens), then the fact asked again, then the window; on one model per leg, two exchanges, then `/compact` | C3 (its control before), C1, C2, C5; C4, C4b |
| `vision.json` | on the source legs, every model's vision verdict; on the vision models a red square, its colour asked; on one text model per leg, a red square sent anyway, then a turn | V1; V2, V3; V4 |
| `capacity.json` | every model of the source legs: three sentences in French, then in Spanish | R5 (at most 150 words), R6, R7 |
| `edit.json` | from 1B parameters, once the app has `edit_message` (`requires.app_capabilities`; the backend is there, the capability is `planned` until PR-5 makes it `active` in `coverage.json`, so N1 plans it `not_measured` until then): a fact stated and repeated, then that message edited into another (#846), asking for the fact | O2 (the control), H6, B4 |

The CUDA installers' legs play a subset, on `qwen3-0.6b` and `qwen3-1.7b`: the stream and the answer's form (`format.json`), reasoning effort `none` (`thinking.json`: T2; T3 needs a model without reasoning, which these two are not), the engine and its lifecycle (`engine.json`, but the switch to another model's weights: its target, `llama3.2-1b`, is not on these legs), the ingestion (`ingest.json`), and the download that provisions them, all under `default`: one backend start, `qwen3-1.7b`'s other profiles left to the CPU legs (`leg_profiles`). Every other scenario lists the legs it plays on (`legs`), never a CUDA installer's: the history gestures and the edit, the title, reasoning effort `low` and the absent reasoning, the sentinel, the knowledge base, the web, the compaction, the vision scenarios and the language capacity (`test_n1_files.py` holds the subset, and a vision model on every source leg).

Every scenario names the issues it protects (`covers`). Every step but the sentinel's (which never reaches the backend) carries M5, or the `@protocol` group that holds it. A step with R1, R3 or V2 (a contract a small model can miss now and then) runs three samples on three paraphrases, and C4's compaction three samples; a scenario with a capacity check runs three samples; the others run one sample.

The `web_offline` profile points the backend's web access at a closed port: the web tool's search then fails on a connection error, which O10 reads in its result.

### The plan (`n1/plan.py`)

The plan of a leg is every model of the leg, under every profile it plays on that leg (`profiles`, or the leg's `leg_profiles`), against every scenario: each cell `run`, or `not_measured` with the reason the scenario does not apply (another leg, a capability the model lacks or has, another model, another profile). Nothing is left out silently.

```bash
python -m tests.quality.n1.plan --leg ubuntu-cpu             # the table
python -m tests.quality.n1.plan --leg ubuntu-cpu --models    # the keys to provision
python -m tests.quality.n1.plan --leg ubuntu-cpu --profiles  # the profiles to start
python -m tests.quality.n1.plan --leg ubuntu-cpu --candidates  # the capacity gate candidates
python -m tests.quality.n1.plan --leg ubuntu-cpu --json        # the cells and the candidates
```

`n1/test_n1.py` plays it: one test per (model, scenario) under the session's current profile, a cell the plan does not run being a skipped test whose reason is its `not_measured` reason. A test records its run (`run_model`) and fails only when the run itself breaks; the verdicts are the status's to judge. `test_n1_files.py` checks that every model of every leg runs something under each of its profiles (a pair that plays nothing is a run that judged nothing, which the status counts red), and that every scenario runs on some leg.

### Sentinels

G2 asks the model's inference server directly, outside the backend: the session starts `llama-server` on the pinned GGUF with the CPU engine's argv (the `cpu` template of the wire contract, `backend/tests/fixtures/wire_contract.json`, a 4096-token window and a fresh API key), sends the same question three times at temperature 0 with `cache_prompt: false`, and stops it. Its output goes to `sentinel-<port>.log` in the session folder. Without that flag a run reuses the previous run's cached prompt, whose arithmetic differs from a whole recomputation, and the runs are no longer comparable. The server is `ERUDI_QUALITY_LLAMA_SERVER` when set (a frozen backend's, extracted from the draft), else the CPU build of the checkout (`backend/artifacts/llama-cpp/cpu/bin`). The sentinel model, `llama3.2-1b`, does not reason; the MLX leg has no sentinel (`not_measured`).

G1 compares the same outputs with the golden ones of the leg and the model, `golden.json` (`{"schema": 1, "goldens": [{"leg", "model", "scenario", "step", "sha256": [...]}]}`, read by `n1.plan.load_goldens`). It is an alert, never a gate (the ledger refuses to arm it): an output that moved (a llama.cpp bump, a runner's CPU) is named under the status's `alerts`. Without a golden G1 is `not_measured`, its detail naming the outputs' sha256; a calibration run records them (P8), the way it arms a gate.

### The calibration ledger (`calibration.json`)

`{"schema": 1, "triplets": []}`: no gate is armed until calibrated. A triplet `{"leg", "model", "scenario", "step", "check", "gate"}` names a cell of the plan, a step of its scenario and a check of that step (`n1.plan.ledger_problems`, held by `test_n1_files.py`); calibration arms it (`"gate": true`). The ledger is a policy read from `main`: every run that is not a pull request (a dispatch, a release stage at a tag, a rehearsal) reads `main`'s `backend/tests/quality/calibration.json`, never the tag's copy, so a gate disarmed on `main` after the tag applies without a new tag; a pull request reads its own tree. The status records whether it applied a ledger and how many triplets it armed; the job summary of the leg says which one (below, "N1 in CI").

### Capacity checks: their controls and the gate candidates

A capacity check (Κ) is reported, never a gate until calibration arms it (P8): a failing Κ verdict is listed under the status's `probation_red`, with its class, and blocks nothing. A contract (Σ) blocks as soon as its triplet is armed. A scenario that needs an app capability runs once `coverage.json` marks it `active` (the N1 tests pass `n1.plan.app_capabilities()`). The contracts with a capacity component (R1, R3 and O6 from 1.7B with tools, V2) fail beyond one failing sample in three and never on the same paraphrase twice in a run (plan #739, 6.16): a single failing sample is quoted verbatim under `attention`.

A capacity check that cannot pass proves nothing when it fails, so each one has two controls:

- in its scenario, an absence or a recall after the context was rewritten names the check that showed the capacity first, in the same sample (B4 after the fact was repeated, O8 after the fact was stated, C3 after the compaction after the same C3 before it, O7 after the tool turn's O1): when the control did not pass, the check is `not_measured`;
- offline, `test_engine_capacity_controls.py` holds every capacity check (and R3 and O6, capacities below 1.7B or without tools) to a turn on which it passes, from a model that has the capacity, and to one on which it fails (`fixtures/capacity_controls.json`). A turn is `recorded` (the NDJSON lines a real backend streamed for an N1 scenario, with the model, the leg, the scenario, the step and the sample) or `constructed` (the backend's own event shapes, written where no model with the capacity, or failing it, ran; `why` says which). A fixture takes its check's parameters from the scenario step it names (`params_from`), so it is judged exactly as N1 judges that step; a recorded pass judged after a control (B4, C3) carries the control's own turn, from the same sample. The recorded ones come from `qwen2.5-0.5b-mlx` on a Mac: passes of R5, R6, R7, O2, O5b, B4 (its control O2 included) and C4b; a pass of C3 from a recording harness (the fact, an exchange, a manual `/compact`, then the recall: no automatic compaction ran, that is `n1.compaction.auto`'s); failures of O8 (a penalty fee invented; the row had no tools, so the retrieval was systematic) and C4b (a refused summary). The passes of O1, O3, O4, O8, O9, V3, R3 and O6 are constructed only (no model with the capacity ran on the Mac; `test_engine_capacity_controls.py` lists them): **a real pass of each, recorded from the first `run` dispatch on its candidate models, is a precondition of arming any capacity gate (P8)**. A new capacity check adds its two turns there, recorded when a model can show it.

The initial gates (plan #739, 6.15), at most 8 per leg (`MAX_CAPACITY_GATES_PER_LEG`), are listed in `gate_candidates.json` as triplets without `gate`: candidates, which calibration arms by writing them into `calibration.json`. `test_n1_files.py` holds each to a cell the plan runs and a Κ check of its step.

| Leg | Candidates |
|---|---|
| `ubuntu-cpu`, `windows-cpu` | O1, O4, O3, O9, R7 (`qwen3-1.7b`); R6, R7 (`gemma3-1b`); B4 (`qwen3-1.7b`) |
| `macos-mlx` | O1, O4, O3 (`qwen3-1.7b-mlx`); R6, R7 (`gemma3-1b-mlx`); R7 (`llama3.2-1b-mlx`) |

B4 runs, and can be armed, once `edit_message` is `active` (PR-5). Not delivered by N1: A1 (an Arena turn, two `done`), which comes with the Arena's end-to-end specs, and L2 (the title's language, a capacity out of any gate), left to the quality reports the plan defers to 1.7/1.8.

The full real-server contract suites (the wire contract held against the real `llama-server` and `mlx_vlm.server` on small trained models) are described in `docs/dev/contracts.md`, "The full real-server suites": they belong to the engine's wire contract, not to N1, and run beside it.

### Running N1 on a Mac

From `backend/`, with the backend's venv active, on a model whose files are already on the disk (the pinned files of `qwen2.5-0.5b-mlx` here, copied from an installed app's model folder, which the pinned fetch then finds in place and does not download):

```bash
S=/tmp/erudi-n1                       # two levels below the top of the disk at least
python -m tests.quality.session start --dir $S --leg macos-mlx
mkdir -p $S/root/pinned/qwen2.5-0.5b-mlx
cp <installed model folder>/* $S/root/pinned/qwen2.5-0.5b-mlx/
python -m tests.quality.session provision --dir $S --models tests/quality/models.json \
  --model qwen2.5-0.5b-mlx --mode pin --hub-url http://127.0.0.1:9  # a closed port: nothing is downloaded
ERUDI_QUALITY_SESSION=$S python -m pytest tests/quality/n1 --confcutdir=tests/quality -m quality -rs -s
python -m tests.quality.session stop --dir $S
python -m tests.quality.session status --dir $S --models tests/quality/models.json \
  --model qwen2.5-0.5b-mlx --out $S/n1-status-macos-mlx.json \
  --ledger tests/quality/calibration.json
```

Add `-k "not ingest and not kb"` when the data root has no embedding model and none may be downloaded (or copy an e5 snapshot into `$S/root/data/models_cache` first), and `-k "not other_weights"` when a single model is provisioned (M2 switches to another one). A `pin` row gets no tools, so the knowledge-base scenarios that need them are skipped with their reason. `--model` restricts the status to the model provisioned: its best is then `PASS_RESTRICTED` (exit 3), never `PASS`. A gate run provisions `--mode download` (the default) every model `python -m tests.quality.n1.plan --leg <leg> --models` lists, and its status covers the whole matrix.

On the CPU legs the ingestion needs the e5 GGUF the installers ship, which a source checkout holds at `backend/artifacts/kb-embedder/multilingual-e5-small-q8_0.gguf` (a frozen backend in its bundle): a leg without it fails the ingestion step at once, by name.

### N1 in CI (`quality.yml`)

The `n1` jobs of `.github/workflows/quality.yml` play N1 on the hosted runners, one job per leg: `n1 (ubuntu-cpu)` on `ubuntu-latest`, `n1 (windows-cpu)` on `windows-2022`, `n1 (macos-mlx)` on `macos-15`, and at a release `n1 (cudabundle-win)` on `windows-2022` and `n1 (cudabundle-linux)` on `ubuntu-latest`. The backend is started from the sources of the commit under test (a source run), or, with `frozen_from: release:vX.Y.Z` (a frozen run), it is the frozen backend unpacked from that release's installers (below, "A frozen leg"). None is a required check.

**When.** `scripts/ci/n1_leg.py legs` decides, in the `paths` job:

| Event | Legs | Calibration run |
|---|---|---|
| pull request (ready, not a draft) touching the engine surface (`scripts/ci/n1_surface.py`) | `ubuntu-cpu`, `windows-cpu` | no |
| pull request off the engine surface (a change to `calibration.json` alone included) | none | — |
| `workflow_dispatch`, `purpose: run` | the three source legs (and `mlx-integration`, `hf-mock-contract`) | no |
| `workflow_dispatch`, `purpose: calibrate` | the three source legs (no `mlx-integration`, no `hf-mock-contract`) | yes (`calibrate`) |
| `workflow_dispatch` with `frozen_from` (and `stage`, `n1` by default) | the stage's legs on that published release's frozen backend (no `mlx-integration`, no `hf-mock-contract`) | only with `purpose: calibrate` |
| `push` of a `v*` tag | none (the tag's N1 is the release stage) | — |
| `workflow_call` from the release stages (`release-quality.yml`, which follows a release run: the event is `workflow_run`; `frozen_from: release:<tag>`, `stage: n1` or `cudabundle`) | the stage's legs on the draft's frozen backend | yes (`tag`) |
| `workflow_call` from the rehearsal (`release-quality-rehearsal.yml`) | the stage's legs on a published release's frozen backend | no |

The stages are `scripts/ci/n1_leg.py`'s `STAGES`: `n1` holds `ubuntu-cpu`, `windows-cpu` and `macos-mlx`, `cudabundle` holds `cudabundle-win` and `cudabundle-linux`. A run from the sources never plays a CUDA installer's leg. The `paths` job checks the inputs first, through `env:`: a dispatch carries `purpose: run` or `calibrate`; a call carries none, and must name its frozen source (`frozen_from: release:vX.Y.Z`, the whole value matched by bash's `[[ =~ ^release:v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]`, never one of its lines) and its stage, so a stage never runs on the sources instead; either input alone runs the check. A pull request never takes a macOS runner: `macos-mlx` and `mlx-integration` run on a dispatch, at a `v*` tag (`mlx-integration`) and in the release stages (`macos-mlx`); a change that touches the MLX engine is run on the maintainer's Mac (the full backend suite and `pytest tests/ -m mlx_only`, one local model at a time) before the pull request is queued. A frozen run never runs `mlx-integration` nor `hf-mock-contract` (the tag push runs them on its own). No `schedule` (nothing runs at night) and no `merge_group`. On a pull request the legs are advisory (`continue-on-error`): a red leg is a warning annotation and a red job, never a blocked merge. On a dispatch or a release stage a leg that is not `PASS` fails the run.

The engine surface is narrow on purpose: what decides how a model is served and read. It holds the llama.cpp submodule and the CPU build scripts, the e5 GGUF conversion, the Linux and Windows locks (every requirement change there regenerates them), the engines, the model factory and the chat model, the embedder children (`embedder_child.py`, `llama_embedder.py`), the wire contract, the quality engine, session, plan, scenarios, corpus and model matrix, and the N1 tooling (`n1_leg.py`, `n1_surface.py`, `fold_calibration.py`). The rest of the backend (the agent runner, the domains, the core, persistence, the launcher) and this workflow are off it; so are the files only the MLX engine runs (`mlx_engine.py`, `_mlx_vlm_server_runner.py`, `metal_oom.py`, `mlx_embedder.py`, the macOS lock: no leg of a pull request executes them) and the calibration ledger (arming a gate is a policy change). Any change runs N1 on demand, on its own branch:

```bash
gh workflow run quality.yml --ref <branch> -f purpose=run
```

The dispatch runs the branch's workflow file and sources on the three source legs (and `mlx-integration`), applying `main`'s ledger; read it as you would the pull request's own legs. A change to `quality.yml` is validated that way. A frozen dispatch replays a release stage on a published release's backend, the workflow and the quality engine of the branch driving it:

```bash
gh workflow run quality.yml -f purpose=run -f frozen_from=release:v1.4.2 -f stage=n1
```

**Cost.** A leg holds a hosted runner up to four hours (its bound) and downloads its models every run (about 4.1 GB per CPU leg, 3.7 GB on macOS, 1.75 GB per CUDA installer leg, plus the e5 conversion while its cache misses). Measured on the 30 pull requests before the filter was set: a filter over the whole backend ran N1 on 21 of them, about 50 runs in 8 days, some 9,500 CPU-leg minutes and 390 GB downloaded; the narrow surface runs it on 10 of 30, about half of that. The organisation (GitHub Free) has 20 hosted runners at once, 5 of them macOS, shared with the required checks and the merge queue; on pull requests the legs take at most two of them (below, "Concurrency").

**The jobs.**

| Job | Needs | What it does | Permissions |
|---|---|---|---|
| `paths` | — | checks the inputs, decides the legs (`n1_legs`, a matrix), whether the run is a calibration run (`calibration`: `calibrate`, `tag` or empty) and the frozen release's tag (`frozen_tag`, empty on a source run) | `contents: read` |
| `fetch` | `paths` | a frozen run that is not a release run (a frozen dispatch, the rehearsal): one job per leg, `fetch_draft_backend.py fetch --source published`, the installer and its manifest handed on as the artifact `n1-frozen-<leg>` (below, "A frozen leg"). A release run's draft is fetched by `release-quality.yml` | `contents: read` |
| `ledger` | `paths` | picks the ledger the legs apply (`n1_leg.py ledger`): the pull request's own tree, else `main`'s (a sparse checkout of `main`); uploads it with where it came from as the artifact `n1-ledger` (`n1-ledger-<stage>` in a frozen run: the two stages of a release run share its artifacts); a ledger that cannot be read is not uploaded | `contents: read` |
| `n1` | `paths`, `ledger`, `fetch` | one leg per matrix entry, below; runs even when `ledger` failed (its status is then `GATE_RED`), and when `fetch` was skipped | `contents: read` |
| `calibration` | `paths`, `n1` | on a `calibrate` dispatch only: the fold, below | `contents: read`, `actions: read` |

**A leg.** Each step runs from the repository root under bash (git-bash on Windows); the session folder is `$RUNNER_TEMP/n1-session` (`ERUDI_QUALITY_SESSION`).

1. The clock: the first step records when the job started (`N1_JOB_START`), for the tests' budget. On ubuntu, as the release builds do, the leg frees about 20 GB of preinstalled tools it never uses, with `df -h /` before and after.
2. The venv: backend-ci's dev entrypoint within the leg's prod lock (`scripts/ci/check_backend_lock.py constraints`). A frozen leg runs the release's own backend: its venv holds the test tools alone (`pytest`, `pytest-asyncio`, `pytest-timeout`, at the pins of `backend/requirements/meta/dev.txt`). Like a source leg's dev entrypoint, that install is pinned by version and not hash-checked (no lock covers the test tools); the backend under test is the release's frozen one, verified against its installer's digest.
3. On a source run's CPU legs, what `CPU_Engine`, the embedder and the sentinel run: `backend/artifacts/llama-cpp/cpu/bin/llama-server` and the e5 GGUF. On ubuntu the server is the real-server contract's build, restored with its exact key (`llama-server-contract-<OS>-<submodule commit>-<build script blob>`, written on `main` by `cache-warmer.yml`) and verified against its digest (`llama_contract_infra.py digest verify`: a mismatch fails the leg); a miss compiles it (`build-llamacpp-cpu-linux.sh`). Windows has no cached build: the leg compiles it with the release's script (`build-llamacpp-cpu-win.ps1`). Either way `llama-server --version` must start. The e5 GGUF is restored under the smoke gate's key (`e5-gguf-<OS>-<hash>`, written on `main` by `cache-warmer.yml`); on a miss the leg converts the GGUF itself as the smoke gate does, in its own venv from the build lock (bounded at 30 minutes). A frozen leg builds, converts and restores nothing: it unpacks its installer (below, "A frozen leg"), and `--version` starts the installer's CPU `llama-server`.
4. `python -m tests.quality.n1.plan --leg <leg>` prints the plan to the log and gives the models (`--models`) and the profiles (`--profiles`).
5. The session, from `backend/`, with the venv's Python:
   ```bash
   python -m tests.quality.session start --leg <leg> --profile <first profile> [--backend-exe <frozen backend>]
   python -m tests.quality.session provision --models tests/quality/models.json --mode download --model <key> ...
   # for each profile, the backend restarted between them (`profile <name>`):
   python -m pytest tests/quality/n1 --confcutdir=tests/quality -m quality -rs -p no:cacheprovider --junitxml=<session>/junit-<profile>.xml
   ```
   Every model of the leg is provisioned through the app's own download (`--mode download`). These steps never end the job (`continue-on-error`): what goes wrong is recorded in the session and judged by the status. A start that fails skips the provisioning and the tests; a restart that fails ends the profile loop. Before the tests, `n1_leg.py budget` gives them their bound (below, "Bounds").
6. Always (`if: always()`), with the runner's own Python (the session is standard library only, so this works when the venv was never made):
   ```bash
   python -m tests.quality.session stop
   python -m tests.quality.session status --models tests/quality/models.json --out <session>/n1-status-<leg>.json --ledger ../n1-ledger/calibration.json
   ```
   `stop` first; the status covers the leg's whole matrix, never `--model`, and always applies a ledger (a missing one is `GATE_RED`).
7. Always: `python scripts/ci/n1_leg.py verdict` reads the status through `read_status` (missing or unreadable: `GATE_RED`), writes the job summary (the status; the ledger applied, where from and how many triplets it arms; the reasons; the infra causes; the alerts, D1b among them; the gates red; the probation count; each run's verdict counts; the bytes provisioned; the seconds each step took) and prints the annotation: an error, or a warning on a pull request, carrying the status and its first reason, plus one warning per alert. It exits 0 for `PASS` only, which is what fails or passes the job. It is told the outcome of the steps before the session (`--before-session`: the requirements, the submodule, the compile, the e5 conversion, and on a frozen leg `fetch`, `failure` only when the network stopped the installer's fetch): when no session started and one of them failed, the network or the toolchain stopped the leg, and the verdict writes an `INFRA` status naming the step over the session's `GATE_RED` ("no quality session was started"). Then `df -h` of the runner's work disk goes to the summary.
8. On a calibration run (a `calibrate` dispatch, a release run's stage): `python scripts/ci/fold_calibration.py record` (below).
9. Always, the artifacts.

| Artifact | Holds | Kept |
|---|---|---|
| `n1-frozen-<leg>` | a frozen run's installer for the leg and its `manifest.json` (or the manifest alone, saying why the fetch failed), uploaded by the fetch | 3 days |
| `n1-ledger` (`n1-ledger-<stage>` in a frozen run) | the ledger applied (`calibration.json`) and `ledger-source.json` (`source`, `commit`, `armed`) | 14 days |
| `n1-status-<leg>` | `n1-status-<leg>.json` | 30 days |
| `n1-session-<leg>` | the session's records (`session.json`, `run-*.json`, `stop-*.json`), the backend's and the sentinel's output, the results, the junit reports, `timings.txt` and `root/logs/`; never the weights nor the database | 14 days |
| `n1-calibration-<leg>` | the run's calibration record (calibration runs only) | 90 days |
| `n1-fold` | the fold (`calibrate` dispatches only) | 90 days |

A re-run attempt replaces each artifact of its leg.

**A frozen leg.** With `frozen_from`, the leg tests the backend a release froze, inside the installer a user downloads (`scripts/ci/fetch_draft_backend.py`, standard library only):

| Leg | Installer | The backend inside it |
|---|---|---|
| `ubuntu-cpu` | `Erudi-<version>.AppImage` | `squashfs-root/resources/backend/backend` (`--appimage-extract`, no FUSE) |
| `windows-cpu` | `Erudi-Setup-<version>.exe` | `resources/backend/backend.exe`, in the NSIS installer's application archive (`$PLUGINSDIR/app-64.7z`), both opened with 7-Zip |
| `macos-mlx` | `Erudi-<version>-arm64-mac.zip` | `Erudi.app/Contents/Resources/backend/backend` (`ditto -x -k`, which keeps the modes, the links and the signatures) |
| `cudabundle-linux` | `Erudi-<version>-cuda.AppImage` | as `ubuntu-cpu` |
| `cudabundle-win` | `Erudi-Setup-<version>-cuda.exe` | as `windows-cpu` |

The fetch (`fetch_draft_backend.py fetch`, in the `fetch` job or in `release-quality.yml`) finds the release of the tag by listing the repository's releases (`scripts/ci/release_api.py`; `releases/tags/<tag>` ignores drafts, and a draft is listed only to a token that may write the contents), requires it to be a draft at a release run (`--source draft`) and published otherwise (`--source published`), downloads the leg's installer (the token never goes to the storage the download redirects to) and checks its size and the sha256 digest the API gives. It writes `manifest.json` (the leg, the tag, the release, the asset and the sha256 of the bytes written, `error`) and hands the folder on as `n1-frozen-<leg>`, the installer with it when the fetch succeeded. The network is tried three times; then the error is `infra`. No single release on the tag, a release of the other kind, an installer missing (its build leg did not publish it) or bytes unlike their digest: `defect`.

On the leg, `fetch_draft_backend.py extract` checks the installer against the manifest (leg, tag, size, sha256), unpacks it into `$RUNNER_TEMP/n1-frozen/app`, requires the backend executable and, except on macOS, exactly one CPU `llama-server` under its `artifacts/llama-cpp/cpu/bin` (the CUDA installers ship it beside the CUDA one), and writes `N1_BACKEND_EXE` and `ERUDI_QUALITY_LLAMA_SERVER` (the sentinel's server) to `$GITHUB_ENV`. The session then starts that backend (`--backend-exe`). A manifest whose fetch failed, or any check that does not hold, fails the step: no session starts and the status is `GATE_RED`, the cause in the step's annotation and the job summary; only a fetch the network stopped makes it `INFRA` (`before_session=failure`, read by the verdict). The frozen bench reads no cache: the frozen backend, its `llama-server` and its e5 GGUF are the installer's.

The frozen leg runs the quality engine, the scenarios and the model matrix of the run's checkout (`main` for the release stages, which `workflow_run` runs on `main`; the branch for a dispatch), and the ledger of `main`. Beside its status, a frozen leg writes `n1-binding-<leg>.json` (`extract --binding`: the tag, the installer and its sha256, the run and its attempt), uploaded with the status in `n1-status-<leg>`: the annotation holds the status to it ("The release stages"). A frozen leg whose extraction named no backend (`N1_BACKEND_EXE` empty) fails its start; it never falls back to `run.py`.

**Bounds.** The job is bounded at 240 minutes and every step has its own bound. The tests step's bound is a deadline: `n1_leg.py budget` gives it what the job has left since the first step, minus `N1_RESERVE_MINUTES` (36: the bounds of every step after the tests, 31, and a margin for the job's own setup), at most `N1_TESTS_MAX_MINUTES` (170), and 0 under 10 minutes (the tests then do not start, and the status names the missing runs). Whatever the steps before took, the stop, the status, the verdict and the uploads run before the job ends. `test_n1_ci.py` computes the reserve from the steps' bounds and holds it. A step that runs out is a red status: its run started without a result, or the model was never provisioned (provisioning is bounded at 60 minutes).

**Caches.** Restore only: no job of the workflow writes a cache entry, and neither a frozen leg nor a macOS one restores any (the warmer writes no macOS entry: `macos-mlx` and `mlx-integration` download). A source CPU leg restores `main`'s entries, which `cache-warmer.yml` writes, under the keys `scripts/ci/actions_cache.py keys` names for its runner: pip (by prefix too, so a pull request whose requirements moved falls back to `main`'s previous entry), and on the CPU legs the contract's `llama-server` and the e5 GGUF. The N1 weights are not cached: the gate's provisioning *is* the app's download (`--mode download`, a user's row, with its capabilities computed by the app), which a cache cannot feed without testing something else (`--mode pin` switches a catalog row to files on disk, which is not a user's state), and the Actions cache budget goes to `main`'s entries. The leg's job summary shows the seconds the provisioning took and the bytes it brought.

**Concurrency.** A new push to a pull request cancels its previous run. On pull requests each leg has one group across all pull requests (`quality-n1-ubuntu-cpu`, `quality-n1-windows-cpu`): one job runs and one waits, and GitHub cancels the waiting one when a third queues. A cancelled job did not run: re-run it by hand, or dispatch on the branch. A dispatch gets groups of its own (and a release stage groups named after its stage, `quality-<run id>-<stage>`, since two stages of one release share its run id; a caller never takes one of these groups, or it would wait on its own callee), so each dispatch takes one macOS runner for its leg: run calibration dispatches one after the other, not side by side.

**Calibration.** A `calibrate` dispatch on `main` and every release run's stages (kind `tag`) are calibration runs. Each leg records it:

```bash
python scripts/ci/fold_calibration.py record --session <session> --status <session>/n1-status-<leg>.json \
  --leg <leg> --kind calibrate|tag --models backend/tests/quality/models.json \
  --scenarios backend/tests/quality/scenarios --out <session>/n1-calibration-<leg>.json
```

A release run's stages record without folding; the `calibration` job of the next `calibrate` dispatch folds their records, which `fetch` finds among the `workflow_run` runs of `release-quality.yml` on `main` named `Release quality <tag>` (the record's ref is `refs/tags/<tag>`, its commit the `main` commit whose engine and scenarios played). The CUDA installers' legs record at release runs only, so their gates arm after five tags at the earliest.

The record (schema 1) carries the run (kind, leg, run id and attempt, commit, ref, time), the runner's stack (reported, never compared), the leg's status, the pin of each of the leg's models and the hash of each scenario as they were, and one entry per verdict of each result: its status, its measured samples and failures, and per paraphrase the samples measured and failed. A run aborted on a silent backend, or started without its result, is left out and named under `excluded`.

The `calibration` job then fetches the records and folds them against `main`'s ledger, models file and scenarios:

```bash
python scripts/ci/fold_calibration.py fetch --repo <owner/name> --repository-id <id> \
  --leg ubuntu-cpu --leg windows-cpu --leg macos-mlx --leg cudabundle-win --leg cudabundle-linux \
  --limit 10 --out records
python scripts/ci/fold_calibration.py fold --records records --ledger <main>/backend/tests/quality/calibration.json \
  --models <main>/backend/tests/quality/models.json --scenarios <main>/backend/tests/quality/scenarios \
  --window 10 --ledger-commit <main commit> --out calibration-fold.json
```

A record is taken from its run, never on its own word. `fetch` lists the runs through the Actions API (`actions: read`): the `workflow_dispatch` runs of `quality.yml` on `main` and the `workflow_run` runs of `release-quality.yml` on `main` whose run name is `Release quality <v* tag>`, of this repository (the run and its head), newest first, this run included; it downloads each run's `n1-calibration-<leg>` artifact and stamps the record with the run's own id, attempt, commit, ref, time and kind. A pull request, a fork or a dispatch on another branch may upload an artifact of that name; none is listed. Per leg and source it reads on until 10 records hold verdicts; a record without any (a leg that crashed, or one that did not run and says `not_run`) is written too and fills no place.

The window is, per leg, the last 10 calibration and tag runs (a run's latest attempt), whose status covers the whole leg and that recorded a verdict; there are no nightly runs to count. A leg that did not run is neither a place nor a crash: a job no runner took leaves no record, and a frozen leg whose installer is not on the release (its build job never got a runner, or failed) records `not_run`, so the fold ignores the record and names why. Any other run whose leg recorded no verdict within the window's span is a crash (`crashed_runs`): at a tag, an armed gate that does not run is red, so a crash is a disarm signal for every armed gate of the leg. A record entry counts only when the model's pin and the scenario's hash are `main`'s: a run on other weights or another scenario tested something else (`stale_runs`). Per triplet the fold publishes the runs, the verdicts, the samples measured, the failures, the paraphrases measured, the pass rate, `q_upper` (the upper bound at 95 % of the failure rate per sample: 3/n with no failure, the rule of three; Wilson's score bound otherwise) and `p_verdict` (the probability that the verdict fails at a tag: any failing sample of a Σ check; two of three for a Σ capacity or a Κ check, any under three samples). Then:

- `armable`: at least 5 runs in the window, every verdict a pass (an armed gate whose verdict is `not_measured` is red), no failing sample, every paraphrase of the step measured; a Κ check also needs every sample of those runs measured (5 × the scenario's samples at least). `why` names what is missing;
- `candidates`: the armable triplets not yet armed, written as ledger triplets (`"gate": true`);
- `disarm`: armed triplets the window contradicts (a crash of the leg; a failing or `not_measured` verdict; a Κ pass rate under 0.98);
- `armed_unobserved`: armed triplets no run of the window produced;
- per leg, the family risk per tag (1 − Π(1 − `p_verdict`)) of the armed triplets and of the armed with the candidates, for the Σ checks and the Κ checks; `sigma_over_budget` above 2 % per leg; the number of Κ gates with `kappa_over_cap` above 8.

The fold arms nothing: arming and disarming are pull requests on `main`'s `calibration.json`, which reruns no leg. It exits 2 when the ledger, the models file or the scenarios cannot be read; a record that cannot be read is ignored and named. To fold by hand, run the same two commands with `GH_TOKEN` set (a token that may read the repository's Actions).

**Reading a run.** Start with each leg's job summary: the status and its first reasons. `GATE_RED` names its causes: an armed gate red (the table), a session that went wrong (start, provision, a capability the app did not grant, a stop not clean, an orphan), nothing judged (a run without its result: the tests step ran out, or pytest-timeout ended the run on Windows; or no budget was left for the tests), a D1b drift (refresh the pin), the ledger not read. `INFRA` names the network causes, after the session's retries and its own probe of the Hub, or the step before the session that failed (the requirements, the submodule, the compile, the e5 conversion, a frozen installer's fetch). On a frozen leg whose status says "no quality session was started", the `Extract the frozen backend` step's annotation says why (the installer missing from the release, unlike its digest, or without its backend). Then the `n1-session-<leg>` artifact: `session.json` (defects, infra, drift), `backend-<n>.log`, the results, and `root/logs/backend.log`.

### The release stages (`release-quality.yml`)

A tag push runs two release workflows that publish to the same draft (`BUILD.md`, "CI release pipeline"): `release.yml` (the macOS, Windows CPU and Linux CPU legs) and `release-cuda.yml` (the two CUDA legs, the slowest compile). `.github/workflows/release-quality.yml` runs when either run completes (`workflow_run` on both, `types: [completed]`) and plays the stage that follows it: `n1` after `release.yml`, `cudabundle` after `release-cuda.yml`, so `n1` starts once its own installers are on the draft and never waits for the CUDA compile. Neither release workflow calls anything of it, so a defect on the quality side (an invalid workflow, an input, a permission) never stops the build legs or the draft. GitHub runs the definition on `main` at that moment: the stages a tag gets, and the quality engine, the scenarios and the model matrix they play, are `main`'s then, whatever the tag's commit holds. Both runs are named `Release quality <tag>` (`run-name`), which is how the promotion and the calibration fold find the stages of a tag.

| Stage | After | Legs | What it tests |
|---|---|---|---|
| `n1` | `release.yml` | `ubuntu-cpu`, `windows-cpu`, `macos-mlx` | the frozen backend of the Linux AppImage, the Windows CPU setup and the macOS zip, each on its own OS: the whole N1 plan |
| `cudabundle` | `release-cuda.yml` | `cudabundle-win`, `cudabundle-linux` | the frozen backend of the two CUDA installers, on runners without a GPU: the release subset ("The N1 scenarios") through the CPU engine and the CPU `llama-server` they ship |

| Job | Needs | What it does | Permissions |
|---|---|---|---|
| `gate` | — | runs only for a release run of a `push` of a `v*` tag of this repository (the run's repository and head repository are this one), not cancelled; `release_quality.py gate` checks the tag in full (`fullmatch`), names the stage from the release run's workflow (`--workflow`, the run's `path`; a workflow that is not a release one is refused) and checks that at least one build leg of the release run succeeded (a draft exists); it outputs the tag, the stage and the stage's legs | `contents: read`, `actions: read` |
| `fetch-draft` | `gate` | one job per leg of the stage (`fromJSON` of the gate's `legs`): `fetch_draft_backend.py fetch --source draft` (a draft is listed only to a token that may write the contents), the folder handed on as `n1-frozen-<leg>`, even when the fetch failed | `contents: write` |
| `quality-n1`, `quality-cudabundle` | `gate`, `fetch-draft` | the one of the gated stage calls `quality.yml` with `frozen_from: release:<tag>` and `stage` (the event there is `workflow_run`, so its own `fetch` job is skipped); the other is skipped | `contents: read`, `actions: read` |
| `annotate-n1`, `annotate-cudabundle` | `gate`, the stage's call | the one of the gated stage downloads every `n1-status-*` artifact (statuses and bindings) and `n1-ledger-<stage>`, then `release_quality.py annotate` | `contents: write` |
| `e2e-mac` | `gate` | in the `n1` run only: calls `e2e-mac.yml` with the tag (below, "The macOS end-to-end job"), beside the n1 legs | `contents: read` |
| `annotate-e2e-mac` | `gate`, `annotate-n1`, `e2e-mac` | in the `n1` run, unless the check found the tag's suite does not run on macOS (a check that failed annotates the missing status as `GATE_RED`): downloads `e2e-mac-status`, reads the tag's commit now, then `release_quality.py annotate --stage e2e-mac --commit <sha>` | `contents: write` |

**What a status vouches for.** Each frozen leg writes, beside its status, `n1-binding-<leg>.json`: the tag, the installer and the sha256 of its bytes, the run and its attempt (`fetch_draft_backend.py extract --binding`). The annotation reads each status through `read_status` (missing or unreadable: `GATE_RED`), then holds it to its binding: the same leg, tag and installer, this run, an attempt no later than the annotation's own (re-running one failed leg keeps the other legs' statuses of the earlier attempt, which judged the same installers), and the sha256 digest of the installer the draft holds now. A status without its binding, or bound to anything else (another run, a later attempt, an installer replaced since), is stale: `GATE_RED`. A status read in place of the leg's own (missing, unreadable, stale) is substituted.

**What the annotation writes, and when.** `release_quality.py annotate` finds the release of the tag (exactly one) and refuses unless it is a draft. It then writes, in order: each leg's `n1-status-<leg>.json` among the draft's assets (the previous one deleted first; a substituted status goes up as the `GATE_RED` it stands for), and the stage's block in the notes, between `<!-- erudi-quality:<stage>:start -->` and `<!-- erudi-quality:<stage>:end -->`: the stage's verdict (`PASS` when every leg passed, `INFRA` when the others are `INFRA` alone, `GATE_RED` otherwise), one row per leg with its status and first reason (every cell escaped: `|`, `<`, `>`, so no reason closes the block or opens another), the ledger applied and the run. The rest of the notes is left as it was. The notes edit names the tag (`tag_name`): GitHub drops the tag of a draft whose edit does not name it, turning it into `untagged-...`, which no later lookup by tag finds; the promotion's `gh release edit` names it too (`--tag`). Each of those writes comes right after a read of the release that finds it a draft, and once a read finds it published nothing more is written; a release published between that read and the next write can still take that one write (an asset, or the notes). The annotate jobs share a concurrency group (`release-quality-annotate-<tag>`), so they write one after the other: the two stages' (one in each `Release quality <tag>` run) and the macOS end-to-end job's, which waits for `annotate-n1` in its own run, so each run has at most one job in the group at a time (GitHub keeps one pending job per group, and a third member could evict a pending annotation). The promotion joins no group: it refuses unless every build leg of both release runs of the tag concluded green (`release_quality.py builds`: while the CUDA legs still build, the `n1` block may already be written, and the promotion refuses), unless every quality status on the draft lets the release go (`release_quality.py statuses`, below, "What the promotion requires": among them, a status uploaded before its release run's `updated_at` judged installers a re-run build leg has since replaced, and the stage that follows the re-run may not have been created yet, which `busy` cannot see), and while a run of `release-quality.yml` for the tag has not completed (`release_quality.py busy`), first and again as the last step before it publishes. What remains is a race of seconds: a `Release quality <tag>` run that starts between that last check and the publication (a release run completing at that moment) can write once to the release just published, an asset or the notes, before its next read finds it published. The annotation fails (exit 1) when a status was substituted, after writing it: the block says which.

A stage never stops the release: the draft exists before it starts. A red leg fails its job and the run, and the block says red; the maintainer reads the blocks before the QA pass, and the promotion refuses a status that is not `PASS` (below, "What the promotion requires"). The QA pass may start at the first green block (`n1`): the `cudabundle` block follows once the CUDA legs are built. Re-running a failed leg ("Re-run failed jobs" on a `Release quality <tag>` run) re-runs its stage's annotate job too, which replaces the leg's status and the block. Re-running a build leg completes its release run again, which starts a new `Release quality <tag>` run for the stage that follows that run alone: its statuses are bound to that run. The callers grant what `quality.yml` declares (`contents: read`, `actions: read`), pass no secret, and no job takes a `quality-` concurrency group (`backend/tests/test_release_workflows.py` holds the build legs and their split, the trigger, the gate, the permissions, the inputs of every call, the stages, the draft checks and the promotion's checks).

Reading the stages: the draft's notes carry one block per stage; then each leg's job summary in the stage's `Release quality <tag>` run, as "Reading a run" above.

### The macOS end-to-end job (`e2e-mac.yml`)

No pull request and no merge queue runs the end-to-end suite on macOS (the full-app smoke runs it on Windows and Linux, `frontend/e2e/README.md`, "In CI"). A release does: each `Release quality <tag>` run that follows `release.yml` calls `.github/workflows/e2e-mac.yml` beside the `n1` legs, so a re-run of the Release run (a build leg re-run) runs it again on the same commit. The signed macOS installer is a release build and carries no seam, so the job rebuilds the app from the tag's commit as a test build: the macOS prod lock, hash-checked, the backend frozen as a smoke build (checked with `check_build_flags.py --expect-smoke true`), the app packaged unpacked (`electron-builder --mac dir`, every file signed ad hoc, the smoke marker, `--publish never`), its signature checked. It then runs every group of the tag's `frontend/e2e/groups.json` against it (`run_e2e_suite.py run --gate`), on the MLX engine, the one a Mac user gets: the launcher's `--e2e` on macOS arms the MLX seams with the inference mock (its mlx mode for the chat, its mlx-embeddings mode for the knowledge base, inside the frozen MLX child), leaves the processor engine unforced, starts the app with Chromium's mock keychain, and tells the specs which engine they drive (`ERUDI_E2E_ENGINE=mlx`), so they install the MLX fixtures of the Hugging Face mock. The e5 gate of the Knowledge Base pages downloads the fake e5 snapshot from that mock, and CH-I4 (a family that reads one image per request) runs here only.

| Job | What it does | Permissions |
|---|---|---|
| `check` (`ubuntu-latest`) | checks the tag (the whole value), fetches it, reads its commit and its `frontend/e2e/groups.json`: `e2e_mac.py ready` runs the suite only when that manifest names `macOS` among its `platforms`. A tag that predates the suite (no manifest: v1.4.2) or its macOS run (a manifest without `platforms`: every tag before this job) is skipped, the line saying why in the job summary, and nothing counts it as passed; a manifest that cannot be read fails the job | `contents: read` |
| `e2e-mac (macos-15)` | checks out the tag's commit (build, suite, launcher and mocks) and this definition's ref under `release-tooling/`, whose scripts write the status (no isolation from the tag's code, which runs before them in the same job and could change the workspace; no escalation either: a read-only token, no secret, and the annotation that writes to the draft runs in another job from `main`'s checkout, holding the status to its binding); builds the test app, runs the suite (its step timeout is `run_e2e_suite.py step_timeout_minutes(groups, "macOS")`, the groups' budgets times the macOS factor, 1.5, an estimate to recalibrate from the first tag's job summary (`frontend/e2e/README.md`, "Budgets"), and the job's covers a 30-minute build estimate, to revisit from the first tag runs, that step and 10 minutes of margin, so a slow build never lets the job's timeout cut a group before the status is written), then, whatever happened, writes the status (`e2e_mac.py status`) and renders the block it would write to the job summary; one run per tag at a time (`e2e-mac-<tag>`) | `contents: read` |

**Its status.** `e2e-mac-status.json` has the shape of an N1 leg's (`read_status` reads it): `PASS` when the result holds every group of the tag's `groups.json` and each passed, `GATE_RED` otherwise, with one reason per group that is missing from the result or did not pass (what happened to it, as the annotation of a failed group says) or why there is no result (the test build did not complete, or the suite ended before it wrote one). Beside it, `e2e-mac-binding.json` names the tag, the commit the test app was built from, the run and its attempt; both go up as the artifact `e2e-mac-status`. `annotate-e2e-mac` holds the status to its binding against the commit the tag names when it runs (a tag moved since makes it stale), this run and an attempt no later than its own, then writes it among the draft's assets (`e2e-mac-status.json`, beside `e2e-mac-binding.json`: the tag, that commit, the annotation's run and attempt) and its block in the notes (`<!-- erudi-quality:e2e-mac:start -->`), the same way and under the same draft checks as a stage's. A check that failed (`ran` empty) still annotates: the missing status goes up as `GATE_RED`.

**When the draft's status is current.** The promotion reads it (`release_quality.py statuses`) and trusts it only when all of these hold:

- whether the tag's suite runs on macOS is decided again from the tag's tree (`e2e_mac.py ready` on its `frontend/e2e/groups.json`), never taken from the draft: when it does not, no status is required (a tag of 1.5.0 or later whose tree has no `groups.json`, or one naming no `platforms`, is refused: below, "What the promotion requires");
- when it does, `e2e-mac-status.json`, `e2e-mac-binding.json` and the `e2e-mac` block are all on the draft, and a missing one is `GATE_RED`;
- the binding's `commit` is the commit the tag names now, and the status asset is newer than the latest `release.yml` run of the tag ended (a Release re-run starts a new `Release quality <tag>` run, which runs the job again);
- the status reads `PASS` (the job writes `PASS` or `GATE_RED`; an `INFRA` status would pass only with its `waive_infra`, as an N1 leg's).

**What can never reach a release.** Every job holds a read-only token and reads no secret; the test app is never uploaded (the artifacts are `e2e-mac-status` and, on a failure, `e2e-mac-failure`: each group's logs, the mock journal, the results and the Playwright traces, for 7 days), so nothing a publication or an N1 annotation downloads can be it. The release builds never name the smoke flag nor the marker (`backend/tests/test_spec_files.py`, which allows them in this workflow's one job only).

The Hugging Face mock it installs from is held to the real Hub at the same tag: `quality.yml`'s `hf-mock-contract` runs on the tag push, advisory, a drift being a warning annotation on that run ("N1 in CI").

**Replaying it.** "Re-run failed jobs" on the tag's `Release quality <tag>` run re-runs the job and its annotation, which replaces the status on the draft. `gh workflow run e2e-mac.yml -f tag=<tag>` replays the suite on any tag, read-only: its status stays in the run's artifacts and its block in the job summary. `backend/tests/test_e2e_mac.py` holds the workflow and the script, `test_release_workflows.py` the call, the annotation and the binding.

### What the promotion requires (`release-promote.yml`)

`release-promote.yml` (`workflow_dispatch`) publishes the draft. It runs from `main` only: each of its two jobs first refuses a dispatch from any other ref (`GITHUB_REF` other than `refs/heads/main`, a dry run included), since a dispatch from a tag or an old branch runs that ref's own, older workflow and checks. A ref that predates this guard carries the older workflow without it: nothing in it can refuse that. The first job refuses while a `Release quality <tag>` run is in progress (`release_quality.py busy`). The last step before publishing fetches the tag, reads the commit it names now and two files of its tree, `frontend/e2e/groups.json` and `backend/tests/quality/coverage.json` (`git ls-tree`: a file is copied when its entry is a blob; a directory or a submodule in its place refuses; one the tree lacks stays absent), then runs `builds`, `statuses` and, a second time, `busy`, in that order. The publication itself runs only while the tag still names the commit those checks read (`git ls-remote`, an annotated tag by its peeled commit): a tag moved or deleted since refuses, and nothing is published.

`statuses` refuses, every refusal named at once, unless all of these hold:

- each leg of both stages (`n1`: `ubuntu-cpu`, `windows-cpu`, `macos-mlx`; `cudabundle`: `cudabundle-win`, `cudabundle-linux`): its `n1-status-<leg>.json` among the draft's assets, uploaded after the latest run of the stage's release workflow last ended (a run whose end cannot be read refuses), the stage's block in the notes, and the status, downloaded and read through `read_status` (missing or unreadable: `GATE_RED`), `PASS`;
- the macOS end-to-end job, as "When the draft's status is current" above says;
- every capability the tag's `coverage.json` declares for its release (`release` the tag's core version: `v1.5.0` and `v1.5.0-rc.1` both cut `1.5.0`) is `active` (`docs/dev/contracts.md`, "Capabilities").

1.5.0 brought both files of the tree. A tag whose core version is 1.5.0 or later is refused when its tree lacks either one, or when its `groups.json` names no `platforms`; an older tag without them runs no macOS suite and declares no capability. A file present is read whatever the tag: the throwaway tag `v1.4.99-rehearsal.1` holds both, so its `e2e-mac` status is required (its suite runs on macOS), and it declares no capability of its own release (`1.4.99`: the capabilities of `coverage.json` are `1.5.0`'s), so none is required.

A status is read for what it says, and for whether it says it consistently: `status.py` writes `PASS` with no reason, no armed gate red and no infra cause, and `INFRA` with infra causes and no reason nor armed gate red (`n1_leg.py`'s `INFRA` likewise); a `PASS` or an `INFRA` that carries anything else is `GATE_RED`. `PASS_RESTRICTED` is never a pass, nor a status whose `matrix.restricted` is true. Anything else that is not `PASS` needs a waiver, an input of the dispatch, and nothing else is waived:

| Input | Entry | Lets through |
|---|---|---|
| `waive_infra` | `<leg>=<issue>`, the issue `#<n>` or `https://github.com/<repo>/issues/<n>` | the leg's `INFRA` status (the legs above, and `e2e-mac`) |
| `waive_drift` | `<model>=<reason>`, a model of `models.json` (read only when this input is given) | an upstream drift (D1b) of that model, on every leg where it drifted: the three things "Status" above lists, and no red it cascaded into another model's scenarios |
| `waive_capability` | `<capability>=<reason>` | a capability of the release that is not `active` |

Entries are separated by `;`, and by nothing else. A malformed entry, a name that is no leg, model or capability, a name given twice, a `waive_infra` on a leg whose status is `GATE_RED` (a missing or stale status included) and a waiver that matches nothing (a leg that passed, a model no status reports drifted, a capability already `active` or of another release) are refusals, so a waiver left from an earlier attempt never passes silently. `statuses` prints each leg's verdict and each waiver used, and writes them to the job summary with its verdict (the tag lets the release go, or refuses the promotion), on a real run and a dry run alike. Text read from a status or the draft is escaped in every `::error` line (`%`, CR and LF), so none can write a workflow command.

`dry_run` (a boolean input) runs every check, the first job's `busy` refusing included, adds the step's verdict ("would promote" or "would refuse") to the job summary, fails when it would refuse, and never publishes: the publication step is skipped. The inputs reach the shell through `env:`, never interpolated into a script (`backend/tests/test_release_workflows.py` holds the inputs, the ref guard, the order of the checks, the tree's files, the dry run, the tag held at publication and every refusal above).

### The rehearsal (`release-quality-rehearsal.yml`)

`release-quality-rehearsal.yml` plays both stages on a release already published, and never writes to it:

```bash
gh workflow run release-quality-rehearsal.yml -f tag=v1.4.2
```

It calls `quality.yml` exactly as `release-quality.yml` does (`frozen_from: release:<tag>`, `stage` `n1` then `cudabundle`, the same permissions); `quality.yml`'s own `fetch` job reads the published release's installers with the run's read-only token. Every job of the rehearsal holds a read-only token, so none can write to a release. Each leg's status stays among the run's artifacts (`n1-status-<leg>`, with its binding), and the `report` job, one per stage, writes the block the stage would write to its job summary (`release_quality.py render`: statuses held to their binding, without the installer's digest, which only the annotation reads from the draft) and keeps every leg's status as judged in the artifact `release-quality-<stage>`; it fails unless every leg of the stage passed.

It also calls `e2e-mac.yml` as the release run does, with the same read-only permissions: on a tag whose suite does not run on macOS (v1.4.2) its `check` job says the job was skipped, by name; otherwise its status stays among the run's artifacts and its block in the job summary.

**A throwaway tag is required before the 1.5.0 tag.** The rehearsal on a published release does not exercise what only a draft and a tag push allow: the two release workflows building their legs through the shared action (the signing secrets, the build-flag checks and the canary of each of the five legs), the draft's fetch (`--source draft`), the annotation's writes, the `workflow_run` trigger of `release-quality.yml` on each release run with its gate naming the stage, and the macOS end-to-end job on a tag whose suite runs on macOS (its build on the hosted runner, its whole suite, its status on the draft). The throwaway tag `v1.4.99-rehearsal.1`, pushed on a `main` that holds these stages, runs all of them on a real draft; its draft and tag are deleted afterwards, and its promotion is never run.

## Adding a check

1. Write its four cases first, in the `CASES` table of `backend/tests/quality/test_engine_checks.py`: a passing case, a failing case, a limit case (the boundary that must still pass, such as a value exactly at the threshold) and the `not_measured` case, or, for a check registered `always_measured`, the "nothing received" case that fails. `test_every_check_has_all_four_cases` fails until all four are there.
2. Write the function in `backend/tests/quality/engine/checks.py`, registered with `@_check(id, title, class, required=..., optional=...)`. It is pure: it reads the `Turn`, its parameters and the `CheckContext`, and returns an `Outcome` with a detail that says why. It returns `not_measured` when its input is absent, never `pass`.
3. Give each new parameter a validator in `PARAM_TYPES`: a scenario with a missing, unknown or mistyped parameter is refused at load.
4. Choose its class: Σ for a contract of the code, Σ capacity when a small model can miss it now and then, Κ for a capacity of the model (and add its passing and failing turns to `fixtures/capacity_controls.json`), A for an observation that must never fail a verdict. Add it to `@structural` only if it holds for any question on any model.
5. Add its row to the checks table above, with its threshold.

A new step action (a gesture such as regenerate or stop) is one function in `engine/actions.py` with the signature of `ask`, registered in `ACTIONS`; it returns the `Turn` its checks read.
