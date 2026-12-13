# Contracts and registries

The backend tests hold the code against a few committed files that describe its
interfaces: the HTTP API, the event types of its streams, the database schema,
the capability plan and the wire format of the inference children. A change to one of these interfaces turns a test red
until the matching file changes in the same pull request. This page lists each
file, what turns it red, and how to update it when the change is intended.

All of them run in the normal backend-ci pass (`pytest tests/`), on every OS leg.

| File | Holds | Test | Updated by |
|---|---|---|---|
| `backend/tests/quality/coverage.json` | the capability plan: each capability, its release, its state, the pull request that activates it, its scenarios | `test_capabilities_coverage.py` | hand |
| `backend/src/core/capabilities.py` | `APP_CAPABILITIES` (the active capabilities) and `EVENT_CAPABILITIES` (every event type) | `test_capabilities_coverage.py`, `test_event_registry.py` | hand |
| `docs/dev/chat-capabilities.md` | the capability plan, as a page | `test_capabilities_coverage.py` | `capabilities-doc` |
| `backend/tests/quality/api_surface.json` | every route, parameter and schema property, and the untyped responses, classified | `test_api_surface.py` | `api-surface`, then hand |
| `backend/tests/fixtures/db_schema.json` | the whole database schema | `test_db_schema_snapshot.py` | `db-schema` |
| `backend/tests/fixtures/wire_contract.json` | what the backend sends its inference children and reads back | `contract/test_wire_contract.py`, `contract/test_wire_field_reads.py` | `wire-contract` |
| `tools/inference-mock/CONTRACT` | the hash of the wire contract the inference mock implements | `contract/test_wire_contract.py` | hand |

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

Every event of the conversation and Arena NDJSON streams, and of the trace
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
`shutdown`, `startup_error`, `engine_notice`), are outside this registry: they
are held by `test_events.py`, `test_launcher.py` and the frontend's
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
it is generated from the backend's own code by `scripts/dev/wire_contract.py`:

| Section | Holds | Built by |
|---|---|---|
| `spawn` | the argv and the environment changes of each child, per variant (`cpu`, `cpu-unsized`, `cpu-vision`, `cuda`, `cuda-unsized`, `mlx`); the MLX children also list the `--erudi-*` flags the seam appends | the spawn code with the process start replaced by a recorder: `BaseLlamaCppEngine._full_spawn_argv` and `_build_spawn_env` of the CPU and CUDA engines, `CUDA_Engine._correct_fit_margin` (`--list-devices`), `llama_embedder.spawn`, `MLX_Engine._spawn_child`, `mlx_embedder.spawn`, `src.seams.mlx.erudi_flags` |
| `endpoints` | each route the backend calls on each server | the `requests.<verb>(f"{base}/route")` calls of `base_chat_server_engine.py`, `base_llama_cpp_engine.py`, `mlx_engine.py` and `embedder_child.py`, plus `POST /v1/chat/completions` of the chat client |
| `kwargs` | the sampling names each engine family renames (`repetition_penalty` to `repeat_penalty` on llama.cpp), nests or adds (`seed` on MLX) | `_translate_payload_kwargs` of `CPU_Engine` and `MLX_Engine` |
| `requests` | the fields and JSON types of the chat-completions bodies: a chat turn (every sampling field, a reasoning effort, a tool) and a title, per engine family | the client `build_chat_model` builds, streaming to a local socket that records the body |
| `reads` | the fields the backend reads in the answers: the stream chunks, `/props`, `/v1/settings`, `/v1/embeddings`, the context-overflow error | an AST walk of the parsing functions listed in `FIELD_READERS` |

Machine values are placeholders (`<model>`, `<port>`, `<api-key>`, `<ctx>`,
`<llama-server>`, ...), so the file is the same on every OS. The values the
MLX runner computes from the model (`--erudi-*`) are `<value>`: their names are
the contract.

The AST walk follows the decoded JSON through each designated function and
records every `x.get("k")` and `x["k"]` on it as a path
(`choices[].delta.reasoning`); a key it cannot resolve to a literal or a
module constant is an error. A function of `backend/src/engines`,
`backend/src/ingestion` or `backend/src/agents` that decodes an answer with
`.json()` and is not listed in `FIELD_READERS` turns
`test_wire_field_reads.py` red. What `langchain_openai` reads itself
(`content`, `tool_calls`, `finish_reason`, `usage`) is outside `backend/src`
and outside the walk: the real-server suites cover it.

Three suites hold the doubles and the real server to the contract:

- `contract/test_mock_contract.py` (every leg): every argv of the contract
  starts the double in its mode, and the mock's flag tables are exactly the
  contract's flags (it accepts no flag a real spawn never passes); every route
  answers with the key and refuses without it (`/health` of llama-server
  excepted); every body is answered; every field the backend reads is in what
  the mock answers.
- `contract/test_real_llama_contract.py` (backend-ci's ubuntu leg, in its own
  step): the real `llama-server`, compiled from the pinned submodule, on a
  GGUF the suite generates from the submodule's `ggml-vocab-gpt-2.gguf`
  (random `gpt2` weights, Qwen2.5's template, an output layer that always
  answers `"`). The engine's argv is the contract's; `/health` is public and
  every other route needs the key; `/props` carries every field read, and
  `CPU_Engine._read_props` takes its window and template from it; every field
  the mock streams, the real server streams; the backend's client streams a
  chat turn and a title; a prompt over the window is the overflow
  `parse_context_overflow` reads. A reasoning stream and a tool call need a
  trained model: the quality layer's full real-server suites assert them.
- `test_inference_mock.py` (every leg): the mock's own behaviour, and the
  argv each engine builds starting it.

**When the contract turns red.** A change to a spawn, a route, a sampling
name, a request body or a field read turns `test_wire_contract.py` red. Run
`python scripts/dev/contract_snapshots.py wire-contract`, bring the doubles in
line (`tools/inference-mock/mock_server.py`, its README, the embedding
double) until `test_mock_contract.py` passes, then write the hash the command
printed into `tools/inference-mock/CONTRACT`: the mock declares the contract it
implements, and `test_wire_contract.py` stays red while the declaration and
the contract differ. The hash is the sha256 of the contract's canonical JSON
(sorted keys, no whitespace), so line endings do not change it.

**The real server in CI.** backend-ci's ubuntu leg fetches the llama.cpp
submodule on every run (`--depth 1`, three tries), restores the CPU
`llama-server` from the Actions cache (key: the submodule's commit from
`git ls-tree` and the hash of `build-llamacpp-cpu-linux.sh`) or compiles it
with that script on a miss (about 6 minutes on a hosted runner), and runs the
suite with `ERUDI_LLAMA_CONTRACT_SERVER` pointing at it. A miss is never a
skip. A submodule fetch that fails three times is the one infrastructure
skip: the contract step is skipped and `scripts/ci/llama_contract_infra.py`
annotates it (`INFRA`), then asks the Actions API for the last run whose
ubuntu job passed the step `Real llama-server contract`, and fails the job
when that run is more than seven days old or missing. A server given without
its submodule (the vocabulary missing) fails the suite by name. The Windows
and macOS legs skip the suite (the variable is unset).

To run it locally, point the variable at a compiled server; from a worktree
whose submodule is not initialised, `ERUDI_LLAMA_CONTRACT_SOURCE` names a
checkout of the pinned llama.cpp:

```bash
cd backend
ERUDI_LLAMA_CONTRACT_SERVER=artifacts/llama-cpp/cpu/bin/llama-server \
  pytest tests/contract/test_real_llama_contract.py -rs
```
