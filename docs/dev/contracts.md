# Contracts and registries

The backend tests hold the code against a few committed files that describe its
interfaces: the HTTP API, the event types of its streams, the database schema,
the capability plan and the wire format of the inference children. A change to one of these interfaces turns a test red
until the matching file changes in the same pull request. This page lists each
file, what turns it red, and how to update it when the change is intended.

All of them run in the normal backend-ci pass (`pytest tests/`), on every OS leg,
except the Hugging Face mock's contract against the real Hub, which needs the
network ([below](#hugging-face-mock-contract)).

| File | Holds | Test | Updated by |
|---|---|---|---|
| `backend/tests/quality/coverage.json` | the capability plan: each capability, its release, its state, the pull request that activates it, its scenarios | `test_capabilities_coverage.py` | hand |
| `backend/src/core/capabilities.py` | `APP_CAPABILITIES` (the active capabilities) and `EVENT_CAPABILITIES` (every event type) | `test_capabilities_coverage.py`, `test_event_registry.py` | hand |
| `docs/dev/chat-capabilities.md` | the capability plan, as a page | `test_capabilities_coverage.py` | `capabilities-doc` |
| `backend/tests/quality/api_surface.json` | every route, parameter and schema property, and the untyped responses, classified | `test_api_surface.py` | `api-surface`, then hand |
| `backend/tests/fixtures/db_schema.json` | the whole database schema | `test_db_schema_snapshot.py` | `db-schema` |
| `backend/tests/fixtures/wire_contract.json` | what the backend sends its inference children and reads back | `contract/test_wire_contract.py`, `contract/test_wire_field_reads.py` | `wire-contract` |
| `tools/inference-mock/CONTRACT` | the hash of the wire contract the inference mock implements | `contract/test_wire_contract.py` | hand |
| `backend/tests/fixtures/slash_commands.json` | the message box's own commands, whose names no skill may take | `test_skill_prompt.py`, `frontend/src/utils/slashCommands.test.js` | hand |
| `backend/tests/fixtures/shell_sentences.json` | every sentence key of a shell command's approval card, the counted ones, the places a command runs in | `test_shell_effects.py`, `frontend/src/utils/shellSentences.test.js` | hand |

The generated files come from one script, run from the repository root with the
backend's venv active (it imports the backend):

```bash
source backend/venv/bin/activate          # Windows: backend\venv\Scripts\activate
python scripts/dev/contract_snapshots.py capabilities-doc
python scripts/dev/contract_snapshots.py api-surface
python scripts/dev/contract_snapshots.py db-schema
python scripts/dev/contract_snapshots.py wire-contract
```

Each test's failure message names the command that fixes it.

## Capabilities

A capability is a user-visible behaviour a release promises, proven by
end-to-end scenarios (`CH-*`). `coverage.json` is the one machine source of the
plan; [Chat capabilities](chat-capabilities.md) is generated from it. The
registry is internal: the test suite is its only reader. `test_api_surface.py`
fails on a route named `capabilities` and on any module of `backend/src` that
imports `src.core.capabilities`, so nothing in the app (Diagnostics included)
can serve or show it.

- **Plan a capability**: add an entry to `coverage.json` with `"status": "planned"`,
  its `description`, `release`, `activated_by` (the pull request or requests) and
  `scenarios` (they may stay empty while planned). Then run
  `python scripts/dev/contract_snapshots.py capabilities-doc`.
- **Activate it**: in the pull request that delivers it, set `"status": "active"`,
  list its scenarios (an active capability without one is refused), add its name
  to `APP_CAPABILITIES` in `backend/src/core/capabilities.py`, and regenerate the
  page. `APP_CAPABILITIES` and the active entries of `coverage.json` are compared
  both ways.

## API routes, parameters and properties

`api_surface.json` has four flat sections, each entry classified `"base"` or
with the capability it belongs to:

- `routes`: `"<METHOD> <path>"` for every route the app serves, OpenAPI schema
  or not;
- `parameters`: `"<METHOD> <path> <in>:<name>"`;
- `properties`: `"<Schema>.<property>"` for every request and response model of
  the OpenAPI schema;
- `untyped_responses`: `"<METHOD> <path>"` for every operation whose 2xx
  response names no model (a plain `dict` with no `response_model`, a stream).

After adding, renaming or removing a route, a parameter or a model property, run
`python scripts/dev/contract_snapshots.py api-surface`. It keeps the existing
classifications, drops what the app no longer has and writes each new entry as
`null`; set each one to `"base"` or to the name of a capability of
`coverage.json`. The test stays red while an entry is `null`, and while the
file is not laid out exactly as the generator writes it.

The properties of an untyped response are not in the OpenAPI schema, so the
test cannot see them; the list of untyped operations is frozen instead. A new
untyped route, or a typed route that loses its `response_model` (whose
properties would otherwise leave the file unnoticed when another route shares
the model), is a new entry and turns the test red. A typed response is what
puts its properties under the guard.

The guard holds names only: a property whose type changes, or a `Literal` that
gains or loses a value, keeps its entry and goes through unseen.

## Stream and trace events

Every event of the conversations' NDJSON stream, and of the trace
stored with an answer, carries its type under `"t"`. `EVENT_CAPABILITIES` in
`backend/src/core/capabilities.py` maps each type to `"base"` or to its
capability.

`test_event_registry.py` reads `backend/src` and finds every place a type is
written: a dict literal with a `"t"` key, `dict(t=...)`, `.update(t=...)`,
`.setdefault("t", ...)` and `event["t"] = ...`. It resolves string literals,
module-level string constants (`COMPACTION_EVENT = "compaction"`, imported or
not) and conditional expressions whose two branches resolve
(`"thinking" if inside else "answer"`). A name the enclosing function binds, a
parameter or an assignment, is never resolved, even when it shadows a module
constant. To add an event type, emit it in one of these forms and add it to
`EVENT_CAPABILITIES`; a type that is no longer emitted leaves the map. The test
does not see `dict([("t", ...)])` or an event written as raw JSON text.

Any other expression (a call, an attribute, a local name) is a dynamic site and
turns the test red. `DYNAMIC_EVENT_SITES` in `backend/tests/test_event_registry.py`
is empty: a site that cannot be written statically is listed there
(`<path>:<function>:<expression>`, with the types it can produce) only together
with a test that runs it and checks that the types it emits are among those.

The launcher's lifecycle events, keyed `"event"` (`starting`, `phase`, `ready`,
`shutdown`, `startup_error`, `engine_notice`, `catalog_updated`), are outside this
registry: they are held by `test_events.py`, `test_launcher.py`, `test_catalog_refresh.py` and the frontend's
`main.*.test.js` suites that parse them.

## Database schema

The database has three tenants: the business tables (Alembic, see
[Database migrations](db-migrations.md)), the LangGraph checkpointer tables
(created by `AsyncPostgresSaver.setup`) and `rag.kb_chunks` (created by
`init_kb_store` through langchain-postgres). `db_schema.json` is the schema the
backend builds on a fresh cluster along its boot path, read from the
PostgreSQL catalog: every table of the `public` and `rag` schemas with its
columns, constraints, indexes and triggers, and the installed extensions. It is
read under an empty search path, so every name in it is schema-qualified
(`public.knowledge_base`, `public.vector(384)`).

Any change to it, a new migration or a library upgrade that alters its own
tables, turns `test_db_schema_snapshot.py` red with the list of differences.
When the change is intended, run
`python scripts/dev/contract_snapshots.py db-schema` (it boots a throwaway
cluster in a temporary folder) and commit the new snapshot with the change.

What the chunks store in their JSON metadata is a contract too: retrieval reads
`token_count` from `langchain_metadata`, held by
`test_kb_vector_store.py::TestTokenCounts::test_stored_metadata_carries_the_token_count`.

## Engine wire contract

The end-to-end suites replace each inference child with a double: the
inference mock (`tools/inference-mock/mock_server.py`) for `llama-server`,
`mlx_vlm.server` and the MLX embedding child, the embedding double
(`backend/tests/fixtures/fake_llama_embedding_server.py`) for the embedding
`llama-server`. `wire_contract.json` is what the doubles must implement, and
it is generated from the backend's own code by `scripts/dev/wire_contract.py`.
The N1 sentinel (`docs/dev/quality-gates.md`, "Sentinels") also starts a real
`llama-server` with the `cpu` argv of its `spawn` section, so a change of that
argv reaches the sentinel in the same change:

| Section | Holds | Built by |
|---|---|---|
| `spawn` | the argv and the environment changes of each child, per variant; the MLX children also list the `--erudi-*` flags the seam appends | the spawn code with the process start replaced by a recorder: `BaseLlamaCppEngine._full_spawn_argv` and `_build_spawn_env` of the CPU and CUDA engines, `CUDA_Engine._correct_fit_margin` (`--list-devices`), `llama_embedder.spawn`, `MLX_Engine._spawn_child`, `mlx_embedder.spawn`, `src.seams.mlx.erudi_flags` |
| `endpoints` | each route the backend calls on each server | every HTTP call (`requests` and `httpx` verbs, `.request(...)`, a `Session` or `Client` they built) in every module of `backend/src/engines`, `ingestion` and `agents`, plus `POST /v1/chat/completions` of the chat client |
| `kwargs` | the sampling names each engine family renames (`repetition_penalty` to `repeat_penalty` on llama.cpp), nests (`enable_thinking` into `chat_template_kwargs`) or adds (`seed` on MLX) | `_translate_payload_kwargs` of `CPU_Engine` and `MLX_Engine` |
| `requests` | every body the backend sends, by server, as it sends it: the chat turn (every sampling field, a reasoning effort, a tool), the request that follows a command that showed an image (`shown-image`: the tool's result, then a user message that holds the image), the title and the compaction's summary of each engine family (`summary`, a text transcript; `summary-images`, the content parts of a summary that reads an image: the transcript naming it `[image 1]` on its message's line, then the image), the readiness ping, the MLX barrier, prefix-cache reset and settings PATCH, the embedding probe and batch | the real code (`build_chat_model`'s client, `middleware.show_images`, `runner.summary_request` sent by the summary's client, `_probe_ready`, `MLX_Engine._send_barrier`, `_reset_prefix_cache`, `_apply_max_kv_size`, `embedder_child._probe_ready` and `embed_texts`) run against a local socket that records each request |
| `reads` | the fields the backend reads in the answers: the stream chunks, `/props` (with `chat_template_caps.supports_reasoning_effort`, read by the reasoning lever), `/v1/settings`, `/v1/embeddings`, the context-overflow error | an AST walk of the functions listed in `FIELD_READERS` |

Machine and random values are placeholders (`<model>`, `<alias>`, `<port>`,
`<api-key>`, `<ctx>`, `<seed>`, `<llama-server>`, ...), so the file is the
same on every OS. A machine path is replaced in every form the backend can
write it (`str` with either separator, `as_posix`, without the drive,
JSON-escaped: `path_forms`), in argv tokens, environment values and body
strings alike; `test_wire_contract.py` generates the request bodies with
Windows and with POSIX paths and compares both with the committed file. The
values the MLX runner computes from the model
(`--erudi-*`) are `<value>`: their names are the contract. The chat spawn
variants (`cpu`, `cpu-unsized`, `cpu-vision`, `cuda`, `cuda-unsized`,
`cuda-vision`) come from `SPAWN_VARIANTS`; `test_wire_contract.py` lists, by
AST, the names `_full_spawn_argv` and each engine's `_build_spawn_argv` branch
on, and fails when an engine's variants do not take one both ways.

`ERUDI_MOCK_CONTROL_DIR` is not in the contract: the backend never reads it,
it is the mock's own interface to the test harness (holds and journal), and
`test_inference_mock.py` covers it.

### The field reads fail closed

The AST walk follows the decoded JSON through each designated function and
records every `x.get("k")` and `x["k"]` on it as a path
(`choices[].delta.reasoning`). It resolves keys that are literals, module
constants or a loop over a module tuple, conditional expressions, `or`,
comprehensions, `sorted(..., key=lambda ...)`, comparisons and the builtins
that read nothing (`isinstance`, `int`, `len`, ...). Any other use of a value
read from the JSON is an error naming its form: handed to a function that is
not designated, a walrus, an `in` test, `.items()` or any other method, an
attribute, `dict(...)`, `{**x}`, `next(iter(...))`, `min`/`max`, a nested
function or lambda, tuple unpacking, `match`. A value that leaves the
function (returned, stored in a handle, passed to a method of a local) must
match one of the reader's declared `escapes`, each naming where it goes: a
scalar the caller uses as is, or the designated reader that reads on
(`_read_props` stores `chat_template_caps` in the handle;
`reasoning_lever.model_reasoning_lever` reads it). An escape the function no
longer takes is an error too. A designated function called with a value of
the JSON is followed, in its own module if it lives in another one
(`_convert_chunk_to_generation_chunk` hands the chunk to
`extract_reasoning_delta`).

Every function of `backend/src/engines`, `ingestion` and `agents` that decodes
JSON (`.json()`, `json.loads`, `json.load`) or receives langchain_openai's raw
chunks (`_convert_chunk_to_generation_chunk`) must be in `FIELD_READERS`, or
in `NOT_WIRE_DECODERS` with what it decodes instead (a config file on disk,
the model's tool arguments); `test_wire_field_reads.py` fails on one that is
neither, and on an entry of `NOT_WIRE_DECODERS` that no longer decodes. What
`langchain_openai` reads itself (`content`, `tool_calls`, `finish_reason`,
`usage`) is outside `backend/src` and outside the walk: the real-server suites
cover it.

### The suites

- `contract/test_mock_contract.py` (every leg): every argv of the contract
  starts the double in its mode, and the mock's flag tables are exactly the
  contract's flags (it accepts no flag a real spawn never passes); every route
  answers the body the contract records for it, with the key, and refuses
  without it (`/health` of llama-server excepted); every recorded body gets
  the answer its caller expects; every field the backend reads is in what the
  mock answers, the overflow error included (`[MOCK:error=overflow]`, read by
  the backend's own client and `parse_context_overflow`).
- `contract/test_real_llama_contract.py` (backend-ci's ubuntu leg, in its own
  step): the real `llama-server`, compiled from the pinned submodule, whose
  `--version` must name the commit the submodule is at, on a GGUF the suite
  generates from the submodule's `ggml-vocab-gpt-2.gguf` (random `gpt2`
  weights, Qwen2.5's template, an output layer that always answers `"`).
  Every llama.cpp argv of the contract starts it (the chat variants but the
  vision ones, for which no projector is generated; the embedding child with
  its key in `LLAMA_API_KEY`; `--list-devices`); `/health` is public and every
  other route needs the key; `/props` carries every field read, and
  `CPU_Engine._read_props` takes its window and template from it; every field
  the mock streams, the real server streams; every body the contract records
  for llama-server (chat turn, title, summary, ping, embedding probe and
  batch; not the two that carry an image, which need a projector) is
  answered, the embeddings with every field read; a prompt over the window is
  the overflow `parse_context_overflow` reads, with every field of
  `chat-error-body`.
- `test_inference_mock.py` (every leg): the mock's own behaviour, and the argv
  each engine builds starting it.

The `kwargs` section cannot be observed on a server: neither the mock nor
llama-server's OpenAI route reports the sampling it applied (`/slots`, which
would, is off by `--no-slots`). It is held by the generator, and by
`test_mock_contract.py`, which checks that the wire names it promises are the
ones the recorded bodies carry; those bodies are answered by the mock and by
the real server.

A reasoning stream and a grammar-constrained tool call need a trained model: a
model with random weights writes no reasoning marker, and llama-server's Qwen
tool grammar is lazy (it constrains a call only once the model opens one, so
`tool_choice: required` does not force a call). The full real-server suites
own both (below).

### The full real-server suites

The mock suite's assertions, under the same test ids, against the real servers
on small trained models, one suite per server:

- `contract/test_real_llama_server_contract.py`: `llama-server` with the CPU
  engine's argv on the pinned `qwen3-0.6b` GGUF (a reasoning model, the N1
  matrix's pin), and the embedding child with its argv and its key in
  `LLAMA_API_KEY` on the e5 Q8_0 GGUF the installers ship. Shared: every route
  answers with the key and refuses without it (`/health` excepted), every
  recorded body is answered, `/props` carries every field read, the stream
  carries every field read (`reasoning_content` included), the over-window
  error is the one `parse_context_overflow` reads. Beside them: the reasoning
  stays out of the content, and the `cpu-vision` argv (`--mmproj`) starts the
  server on the pinned vision GGUF and its projector (`qwen3.5-0.8b`) and
  answers a turn with an image, then `shown-image`.
- `contract/test_real_mlx_server_contract.py` (Apple Silicon):
  `mlx_vlm.server` started the way the engine starts it (`run_mlx_vlm_server`
  in a spawned process) on the contract's argv: the chat child on the pinned
  `qwen3-0.6b-mlx`, the embedding child on the e5 snapshot. Shared: every route
  (`/health` keyed, `/v1/cache/reset`, `/v1/settings` read and patched,
  `/v1/chat/completions`, `/v1/embeddings`) answers with the key and refuses
  without it, every recorded body is answered, the settings and the
  embeddings carry every field read (384 dimensions), the stream carries both
  reasoning fields. `/props` is llama-server's and is never asked.

Both suites also report how many of three tool calls the server parsed
(`tool_calls_parsed` in the junit properties, a warning below three): whether
a small model calls a tool is a capacity, N1's to judge (O1, O6), never a
failure of the wire contract.

`_real_servers.SHARED_IDS` lists, per server, the mock suite's ids each suite
carries; `contract/test_real_server_suites.py` (every leg, offline) holds the
list to the mock suite and to each real suite, and the mock suite's server
assertions to the union of both lists (its own, on flags, argv modes, the
embedding double and the `kwargs` section, stay the mock's).

They are not quality tests nor `mlx_only` ones: backend-ci and the MLX
integration job collect and skip them. A suite runs when its variables are
set, all of them (some set is a failure naming the missing ones, a path that
does not exist a failure), on the runner of its server: `llama-server` on
ubuntu and windows, `mlx_vlm.server` on macOS.

| Variable | What |
|---|---|
| `ERUDI_REAL_LLAMA_SERVER` | the `llama-server` binary (the CPU build of the checkout, or a frozen backend's) |
| `ERUDI_REAL_LLAMA_MODEL` | the chat GGUF, `qwen3-0.6b` pinned |
| `ERUDI_REAL_LLAMA_EMBEDDING_MODEL` | the e5 Q8_0 GGUF, built by `scripts/dev/backend/build_e5_gguf.py` |
| `ERUDI_REAL_LLAMA_VISION_MODEL`, `ERUDI_REAL_LLAMA_MMPROJ` | the vision GGUF and its projector, `qwen3.5-0.8b` pinned |
| `ERUDI_REAL_SUITES_REQUIRED` | `1`: a suite whose variables are all unset fails instead of skipping (a workflow that means to run them sets it) |
| `ERUDI_REAL_MLX_MODEL` | the chat snapshot, `qwen3-0.6b-mlx` pinned |
| `ERUDI_REAL_MLX_EMBEDDING_MODEL` | the e5 snapshot, `intfloat/multilingual-e5-small` at the revision every knowledge base is embedded with |

A workflow fetches the pinned models and sets the variables in two steps (the
command prints one `NAME=value` per line, exit 1 on a pin that does not match,
2 on a network failure):

```bash
cd backend
python -m tests.contract.real_servers fetch --server mlx --dir <folder> >> "$GITHUB_ENV"
python -m tests.contract.real_servers fetch --server llama --dir <folder> \
  --llama-server <llama-server> --e5-gguf <multilingual-e5-small-q8_0.gguf> >> "$GITHUB_ENV"
python -m pytest tests/contract/test_real_mlx_server_contract.py -q    # or the llama one
```

backend-ci never sets these variables; a run on a developer's machine sets
them by hand, on models already on the disk.

### When the contract turns red

A change to a spawn, a route, a sampling name, a request body or a field read
turns `test_wire_contract.py` red. Run
`python scripts/dev/contract_snapshots.py wire-contract`, bring the doubles in
line (`tools/inference-mock/mock_server.py`, its README, the embedding
double) until `test_mock_contract.py` passes, then write the hash the command
printed into `tools/inference-mock/CONTRACT`: the mock declares the contract it
implements, and `test_wire_contract.py` stays red while the declaration and
the contract differ. The hash is the sha256 of the contract's canonical JSON
(sorted keys, no whitespace), so line endings do not change it.

### The real server in CI

The real server matters when llama.cpp is bumped or when the exchange code
changes (`wire_contract.json` is then regenerated), so backend-ci's ubuntu
leg runs this suite only when the change touches one of its inputs
(`INPUT_PATHS` of `scripts/ci/llama_contract_infra.py`): the submodule pin
(`backend/forks/llama-cpp`), `backend/tests/fixtures/wire_contract.json` and
its generator `scripts/dev/wire_contract.py`, `test_real_llama_contract.py`
and its helpers `_real_llama.py` and `_wire.py`, the inference mock the test
runs against the real server (`tools/inference-mock/mock_server.py`,
`backend/tests/_inference_mock.py`),
`scripts/dev/backend/build-llamacpp-cpu-linux.sh`, the script itself,
`.github/workflows/backend-ci.yml` and `.github/workflows/cache-warmer.yml`. The
`inputs-changed` command compares `HEAD` with the base (the pull request's
base or the merge group's base, fetched with `--depth 1` when the checkout
lacks it); a push to `main` runs no ubuntu leg, the merge queue having tested
that tree. A release tag (`v*`, which
backend-ci runs on) always runs it: that run is the systematic real-server
contract run. `release.yml` does not wait on it, so the maintainer reads the
tag's backend-ci run before promoting the draft
(`docs/dev/release-qa-checklist.md`). The changed paths come from
`git diff --name-only --no-renames --ignore-submodules=none`, so a pin bump is
never hidden by a `.gitmodules` `ignore` setting; the stderr of a failed git
call is printed in the step's log. A base that is missing, all zeros (a new
branch) or cannot be fetched runs it too: doubt never skips. When it does not
run, the job summary carries one line saying the contract was not needed.

When it runs, the leg fetches the llama.cpp submodule (`--depth 1`, three
tries, the step fails after the third), restores the CPU `llama-server` from
the Actions cache (key `llama-server-contract-Linux-<submodule commit>-<blob of
build-llamacpp-cpu-linux.sh>`, named by `scripts/ci/actions_cache.py keys`),
checks a restored binary against the sha256 stored beside it (a mismatch fails
the job), or compiles it with that script on a miss (about 6 minutes on a
hosted runner), and runs the suite with `ERUDI_LLAMA_CONTRACT_SERVER` pointing
at it. Only `cache-warmer.yml` writes the entry: on every push to `main` whose
key `main` does not hold yet (a pin or build script change, or an evicted
entry), it compiles the server, checks it starts (`--version`), records its
digest (`llama_contract_infra.py digest write`) and saves both. A pull request,
the merge queue or a tag restores it and never writes one, so a pull request
that bumps the submodule compiles the server. The warmer workflow is one of
the contract's inputs: it builds the binary the runs restore.

A miss is never a skip, and a failure is a failure: no step is skipped for
infrastructure, and a submodule that cannot be fetched fails the job. A server
given without its submodule (the vocabulary missing) or built from another
commit fails the suite by name. The Windows and macOS legs skip the suite (the
variable is unset). The job is bounded at 90 minutes, and each of the
contract's steps has its own bound.

To run it locally, point the variable at a compiled server; from a worktree
whose submodule is not initialised, `ERUDI_LLAMA_CONTRACT_SOURCE` names a
checkout of the pinned llama.cpp (the server's `--version` must name the
commit it is at):

```bash
cd backend
ERUDI_LLAMA_CONTRACT_SERVER=artifacts/llama-cpp/cpu/bin/llama-server \
  pytest tests/contract/test_real_llama_contract.py -rs
```

## Hugging Face mock contract

The end-to-end suite downloads its models from the Hugging Face mock
(`tools/inference-mock/hf_mock_server.py`, its README's "The Hugging Face
mock") instead of the Hub. Three tests hold it:

| Test | Holds | Runs |
|---|---|---|
| `test_hf_mock.py` | the mock's routes, pagination, ranges, `ETag`, 429, holds, journal, strict 404, and the repositories `frontend/e2e/helpers/hfFixtures.js` names | backend-ci |
| `test_hf_endpoint.py` | every Hub entry point of the backend (the search, the download, its cancel, a 429, the sampling hints, the e5 snapshot) sends its requests to `HF_ENDPOINT`: run in a fresh interpreter, every non-loopback name resolution refused, no route the mock does not know | backend-ci |
| `contract/test_hf_mock_contract.py` | the mock answers the same calls as the real Hub with the same shapes: every JSON key it sends is the Hub's with the same type, the headers `huggingface_hub` reads are there in the same form, and `huggingface_hub` reads the same fields from both | `quality.yml`, job `hf-mock-contract` (below) |

The contract is marked `network` and opt-in: it talks to the real Hub,
anonymously, about `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (metadata, headers, one
10-byte range of a text file; never weights). The `hf-mock-contract` job of
`quality.yml` runs it on Ubuntu at every release tag, on dispatch, and on a
pull request whose diff adds or removes a line naming `huggingface_hub` in
`backend/requirements/` or changes the mock, its contract test or
`scripts/ci/hf_surface.py` (which decides). It is advisory: a failure is a
warning annotation and a line in the job summary, never a red check, and the
job never runs in the merge queue nor at night.

When it fails, read which call drifted. A Hub that changed a shape the app
reads: update the mock (and its unit tests) to the Hub's new answer in the
pull request that meets it. A `huggingface_hub` upgrade that calls a route the
mock does not serve shows first in `test_hf_endpoint.py` (an `unknown_route`
in the journal), in backend-ci. Locally:

```bash
cd backend
ERUDI_TEST_NETWORK=1 pytest tests/contract/test_hf_mock_contract.py -m network -rs
```

