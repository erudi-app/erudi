# Engines Architecture

`backend/src/engines/` holds every inference engine. All three run an
OpenAI-compatible HTTP server in a child process and stream from it over SSE.

## Hierarchy

```text
BaseEngine
└── BaseChatServerEngine        ← shared: port pick, /health + chat-ping probe,
    │                             atexit storage, last-used stamp, kwarg
    │                             translation (ChatOpenAI reads the SSE stream)
    ├── MLX_Engine               (mp.Process + mlx_vlm.server, ports 27300-27399)
    └── BaseLlamaCppEngine      ← shared CPU/CUDA: Popen, llama-server resolution,
        │                         GGUF picker, `repetition_penalty → repeat_penalty`
        ├── CPU_Engine           (Popen + llama-server CPU, -ngl 0, ports 27200-27299;
        │                         sizes -c itself, binds the llama.cpp memory brake)
        └── CUDA_Engine          (Popen + llama-server CUDA, -ngl -1 with fit, 27200-27299;
                                  sizes -c against the VRAM, binds the brake, which only a
                                  Windows VRAM spill drives on a full offload, and on
                                  Windows a notify-only eviction gauge)
```

Concrete engines implement only the four hooks that are genuinely backend-specific:

| Hook | CPU / CUDA | MLX |
|---|---|---|
| `_spawn_child` | `subprocess.Popen` | `multiprocessing.Process(target=run_mlx_vlm_server, ...)` |
| `_terminate_process` | process-group / job-object teardown | child process terminate |
| `_proc_is_alive` | `Popen.poll()` | `Process.is_alive()` |
| `_resolve_model_artifact` | pick a `.gguf` in the model directory | resolve the MLX repo directory |

The llama.cpp subclasses additionally implement `_build_spawn_argv` and
`_build_spawn_env` (CUDA prepends the CUDA toolkit `bin/` to `PATH` so the runtime DLLs
resolve, and pins the GPU it sized the window on with `CUDA_VISIBLE_DEVICES`; CPU hides
every GPU with `CUDA_VISIBLE_DEVICES=-1`).

`multiprocessing.Process` is required for MLX because a PyInstaller frozen build has no
Python interpreter at `sys.executable` to pass `-m` to; `mp.spawn` (configured in
`backend/run.py`) re-executes the binary in child mode. CPU and CUDA can use `Popen`
because the `llama-server` binary is bundled at
`backend/artifacts/llama-cpp/<cpu|cuda>/bin/`.

## Engine selection

```python
from src.engines.base_engine import BaseEngine
from src.core import config

# Auto-select the engine CLASS (not an instance — engines expose only
# classmethods; instantiation is intentionally blocked).
config.LLM_Engine = BaseEngine.get_engine()
```

`BaseEngine.get_engine()` (`base_engine.py`) dispatches at startup:

- macOS ARM (`platform.system() == "Darwin"` and `"arm" in platform.machine()`) → `MLX_Engine`
- Windows/Linux with `pynvml.nvmlDeviceGetCount() > 0` → `CUDA_Engine`
- otherwise → `CPU_Engine`

`ERUDI_FORCE_CPU=1` bypasses GPU detection entirely.

Detection runs before the migrations, so it cannot read the database. The lifespan
finishes the job later, once the schema is at head: `apply_inference_backend_preference()`
replaces `CUDA_Engine` with `CPU_Engine` when `user_settings.inference_backend` is `cpu`
(safe only because both share `FORMAT_TAG = "gguf"` — the catalog reconciled under one is
identical under the other), and `emit_engine_notice(app)` then runs the CUDA pre-flight on
whichever engine won. `ERUDI_FORCE_CPU` wins over the preference. A preference that
cannot be read keeps the detected engine and logs one `WARNING`; the boot goes on. See
`src/engines/cuda_compatibility.py` for the floors and
[Hardware Detection](../../guides/hardware.md) for the compatibility matrix.

A crash that gets past the pre-flight is classified where it happens:
`BaseChatServerEngine._probe_ready` matches the dead child's captured tail against the
strings ggml prints and raises `EngineException(engine_code=...)`, which the runner and
the conversation service carry to the chat stream's error event as `code` + `raw`.

## Model specifications

| Engine | Hardware | Model format | Server | Child launch | Ports |
|---|---|---|---|---|---|
| MLX | Apple Silicon | MLX repos (`mlx-community/*`) | `mlx_vlm.server` | `mp.Process` | 27300-27399 |
| CUDA | NVIDIA GPU | GGUF | `llama-server` (CUDA build) | `subprocess.Popen` | 27200-27299 |
| CPU | Windows / Linux CPU | GGUF | `llama-server` (CPU build) | `subprocess.Popen` | 27200-27299 |

The backend's own HTTP server binds 27182-27199, below both pools, so the three local
servers never contend for a port.

One more child exists on every platform and is **not an engine**: the Knowledge Base
embedding child (#594), on its own slice, 27400-27499. On Apple Silicon it is a second
`mlx_vlm.server` started with only `--embedding-model` (the local e5 snapshot); on
Windows and Linux it is the bundled **CPU** `llama-server --embedding` serving the e5
Q8_0 GGUF that ships inside the installers (`artifacts/kb-embedder/`, produced by
`scripts/dev/backend/build_e5_gguf.py` — see BUILD.md), with the spike-measured flags
`-c/-b/-ub 512 --pooling mean -np 1 --poll 0 -ngl 0` and its per-spawn key passed
through `LLAMA_API_KEY` in the child's environment, never argv. It never enters the
engine class state, gauges, memory brakes or the Settings idle delay; its lifecycle —
per-spawn API key, `/health` + 1-input `/v1/embeddings` probe, ingestion lease, fixed
5-minute idle release — lives in `src/ingestion/embedder_child.py` (manager) with one
platform adapter each in `src/ingestion/mlx_embedder.py` and
`src/ingestion/llama_embedder.py`.

On a CUDA install the embedding child runs the CPU binary under
`CUDA_VISIBLE_DEVICES=-1` and `-ngl 0`, so it never appears as a CUDA compute process,
and the CUDA gauges (the spill brake signal, the eviction/`gpu_contention` notice) read
the pid of the chat handle (`CUDA_Engine._model`) alone — the embedder is structurally
outside them, and `tests/test_llama_embedder.py` holds that exclusion. llama-server
refuses an input past its 512-token window (HTTP 500, the whole batch), so every input
is bounded Erudi-side first (`chunking.truncate_to_tokens`, whose frozen tokenizer the
GGUF tokenizes identically to).

Two deliberate touch points with the rest of the system. First, crash containment:
both MLX children (chat and embedding) watch their parent and exit if the backend dies
without its orderly stops (the `os._exit` deadline paths and a `kill -9` run no atexit);
the llama-server children (embedding and chat) have no parent watch. On Windows the
backend's kill-on-close Job Object takes them down with a crashed backend. Their orderly
stop reaches each one's whole process tree: `child_stop.start_child` starts a
`llama-server` child suspended, puts it in a kill-on-close job object of its own
(`windows_job.ChildJob`, nested in the backend's) and only then resumes it, and
`child_stop.stop_child_tree` terminates that job and waits, within the usual stop bounds,
until every member is gone. A process the child started (a venv's `python.exe` runs the
base interpreter as its own child, which is how the end-to-end doubles start) cannot
outlive the stop holding the child's log or pipe (#910). A job Windows refuses costs only
that (one `WARNING` per process): the child runs, and its stop reaches it alone; a job
Windows refuses to terminate makes that one stop reach the child alone (one `WARNING`).
Anything that fails between the start and the resume kills the child, so none is left
suspended. A test that replaces `subprocess.Popen` gets no job for its double's pid
(`backend/tests/conftest.py`), so only real children meet kernel32. On Linux a
backend killed outright leaves them running until Electron's process-group kill or
their own idle exit; `PR_SET_PDEATHSIG` is no fix, because it fires on the death of the
thread that spawned the child, and the spawn runs on a threadpool worker that expires
after a few idle seconds. Second, the MLX memory brake, when it acts under CRITICAL
pressure, first asks the manager to release an idle, unleased child
(`embedder_child.release_now`) — ~1.2 GB back for a ~5 s respawn on the next KB use,
before it shrinks or unloads the chat model. The CPU/CUDA brakes never govern the
embedding child (its llama-server footprint is ~280 MB, released by its own fixed
idle). See `docs/guides/knowledge_base.md`.

## llama-server slots and prompt cache

`BaseLlamaCppEngine._full_spawn_argv` builds the exact argv `_spawn_child` hands to
`Popen`: the engine's own argv (`_build_spawn_argv`), the vision projector, then the same
flags for every `llama-server` it spawns (CPU and CUDA alike): `--api-key` (minted per
spawn), `--no-slots`, `--no-webui`, `-np 1`, `--cache-ram 0` and `--no-cache-idle-slots`.
The command it starts comes from `_spawn_program`: `[llama-server]`, or, in a smoke build
under the inference-mock seam, the prefix of `ERUDI_MOCK_INFERENCE_ARGV` (see
[Inference-mock seams](#inference-mock-seams)).

`-np 1 --cache-ram 0 --no-cache-idle-slots` makes the child hold **one conversation's KV at a time**, like the MLX
engine's single-conversation prefix cache (next sections). The upstream defaults are four
slots and `--cache-ram 8192`, a host-RAM cache of past prompts' full KV state of up to 8 GiB
that nothing in Erudi counts: each distinct long conversation added roughly its KV size to
the child's memory (about 1.3 GiB for a 12.5k-token conversation on a small model) and could
push the machine into swap. With one slot and no prompt cache:

- the follow-up of the **current** conversation still reuses its prefix inside the slot;
- going back to an **older** conversation re-reads its history once (a longer first answer);
- the child's memory no longer grows with each distinct conversation. `-np 1` turns
  unified KV off; with one sequence the slot's window is the whole `n_ctx`
  (`n_ctx_seq = n_ctx / 1`), so the window and `/props` `n_ctx` are unchanged; the
  sliding-window cache of models such as Gemma 2/3 shrinks, since it no longer reserves room
  for four sequences. `--no-cache-idle-slots` makes explicit that idle slots are not cached
  (llama-server otherwise warns at every spawn that this needs the RAM cache and disables it).

The single slot is why a conversation's first turn — the only turn that generates a title —
streams that title *before* its chat request, the two held as one job on the renderer's
engine slot (`frontend/src/shared/turns/turnStore.js`): a title run after the turn would
overwrite the conversation's KV in the slot and the second message would re-read the whole
conversation.

## llama-server threads

Neither llama.cpp engine passes `--threads`, on a load or a brake respawn: llama-server's
own default (`common_cpu_get_num_math` in `common/common.cpp`) counts the physical cores —
on Windows through `GetLogicalProcessorInformationEx`, the performance cores only on a
hybrid Intel CPU under Linux, the P-cores on macOS — and drives the CPU engine and the
layers fit leaves on the processor on CUDA. Every logical CPU (SMT included) stalls
llama.cpp's thread barrier as soon as another app wants a slice: #661 measured 0.66
tokens/s at 16 threads on an 8-core / 16-thread Ryzen 7 7700 with a browser and two
launchers idle, against 17.3 at 8. A user who sets `LLAMA_ARG_THREADS` in the
environment Erudi starts from overrides the default: the child inherits it.

## Context windows

Two numbers describe "the window", and they must never be confused:

- the **declared ceiling** — `BaseEngine.max_context_tokens()`: what configuration
  imposes on every spawn (`ERUDI_CTX` when the user pinned one, `None` otherwise). It
  exists before any model is loaded and never depends on which model is.
- the **allocated window** — `BaseEngine.effective_context_tokens()`: what the currently
  loaded child actually runs with, read from the live engine handle
  (`context_tokens`). It exists only while a child is up, differs per model *and* per
  machine or memory state, and is therefore never stored in the database. Everything
  that budgets or warns against "the window" (compaction thresholds, the first-token
  watchdog ceiling, the model-info display) reads this one.

The two engine families resolve the allocated window through **genuinely different
mechanisms**, each kept inside its own engine:

|  | llama-server (CPU / CUDA) | mlx_vlm.server (MLX) |
|---|---|---|
| KV allocation | **Fixed upfront**: the whole window's KV cache is allocated (and touched) at load — a ggml architectural fact (static graphs, fixed-shape tensors), linear in the window size | **Native lazy growth**: nothing allocated upfront, the cache grows with the conversation |
| Window resolution | **CPU: sized by Erudi at spawn** — `-c = min(trained window, what 0.75 × RAM affords)`, folded with the memory brake's cap ([below](#the-window-on-the-cpu-engine)). **CUDA: sized by Erudi at spawn for a full offload** — `-c = min(trained window, what min(0.9 × VRAM, VRAM free at load) − 1 GiB affords)`, with `-ngl -1` so llama.cpp's fit places the layers ([below](#the-window-on-the-cuda-engine)). **Fallback (a GGUF header the engine cannot read or model, a CUDA floor that does not fit): fit at load** — with no `-c`, the server itself resolves the window to the model's trained window and *continuously reduces* it against measured free memory, down to a 4096 floor, logging `context size reduced from X to Y` (`--fit`, ON by default in the pinned b10883) | **Preflight bound at spawn, lowered by memory after load**: the engine reads the trained window from the local artifact's `config.json` (`read_local_generation_hints`) and passes it as `--max-kv-size` — a validator, not a rotating cache. Once the child is up and its base footprint measured, a memory ceiling below the trained window lowers that bound live (see below), down to a 4096 floor; under memory pressure the memory brake moves it again |
| `ERUDI_CTX` set | Passed verbatim as `-c`; llama-server honours an explicit `-c` unchanged ("no change"), and the memory brake of either llama.cpp engine never resizes it | Not read — the bound always comes from the artifact |
| Overflow behaviour | Honest 400 carrying `n_prompt_tokens` and `n_ctx` | Honest 400 naming the exact budget (`prompt + max generation` vs `MAX_KV_SIZE`); *without* the bound, an oversized prompt would return 200 with silently degenerate output |
| How the allocated window is known | **Read back after boot**: `_read_server_properties` (called by `_start_server` right after the probe) does one bounded `GET /props` and stamps `default_generation_settings.n_ctx`, `chat_template_caps` and `chat_template` on the handle | **Known at spawn, rewritten when memory binds**: the bound just passed *is* the window; `_read_server_properties` measures the child's base footprint and, when memory binds, stamps the memory bound as the window |
| No derivable window | Cannot happen — the server always resolves one | No `--max-kv-size` (today's unbounded behaviour, one WARNING); a number is never invented |

Either way, a `/props` failure or a missing window degrades (one WARNING) and the model
still loads: a llama-server spawned with `-c` keeps the window it was given as
`context_tokens`, any other child gets `context_tokens = None`, which consumers treat as
"window unknown". A `/props` window other than the `-c` passed is one WARNING. A
stopped child clears `context_tokens` on its handle: a dead child holds no KV memory,
so its allocated window dies with it.

### The memory bound (MLX)

The window a conversation plans against is the **working window**,
`min(allocated window, memory ceiling)` (`src/engines/working_window.py`); the memory
ceiling is the conversation token count at which the child's predicted footprint
reaches the memory budget (`MemoryBudget.tokens_at_ceiling`, Apple Silicon only). When
the model's window is the smaller of the two, nothing below runs. When the memory
ceiling is smaller, the MLX child itself must refuse what memory cannot hold, and two
facts make that cheap: the ceiling is constant for the life of a child (its inputs — the
measured base, the working-set total, the model's shape and the prior — do not move while
it runs), and mlx_vlm re-reads `max_kv_size` on every request (a live setting, outside
the fingerprint that triggers a model reload). So `_read_server_properties`, right after
measuring the base footprint and before anything but the readiness ping reached the
child, computes `kv_bound(trained window, min(ceiling, brake cap))` — the ceiling (or the
smaller cap a [memory brake](#the-memory-brake-mlx) reload carried), never below 4096 (the
floor `--fit` applies on llama.cpp) and never above the trained window — and sends it
through `PATCH /v1/settings` (`{"max_kv_size": bound}`, the per-spawn API key as a
Bearer token, 2 s timeout). The same applier (`_apply_memory_bound`) runs again whenever
the memory brake moves its cap, so the bound is not constant for the life of a child: it
follows `min(ceiling, cap)`, and once memory no longer binds it sends the trained window
back and no memory bound is recorded (a child spawned without a trained window cannot be
given its unbounded window back: it keeps its last bound, no longer reported as a memory
bound). When the answer does not confirm it — an error status, a
timeout (which can fire after the child applied the change), an unreadable or unexpected
body — one `GET /v1/settings` with the same key and timeout reads the child's live
`max_kv_size` back, and the handle follows what the child really enforces. Once the
child enforces the bound, it becomes the handle's `context_tokens`,
so every consumer of the allocated window (the model-info card, the first-token
watchdog, the preflight retry, compaction) follows it unchanged, exactly as with a
window `--fit` reduced, and `memory_bound_tokens()` reports it (the amber notice, the overflow copy and a compaction marker's `memory` reason read it); `backend.log` carries
`[MLX_Engine] Window bounded by memory: trained=..., ceiling=..., bound=...` at load (with
`, brake_cap=...` when a brake reload carried a cap). A trained window
already at or below the floor needs no request: the child enforces it since its spawn,
and it is recorded as the memory bound all the same. The prefix-cache pool stays sized on
the trained window (it fills lazily), and a child spawned without a trained window waits
3660 s per token (the first-token watchdog's absolute maximum plus 60 s), so it outlives
any ceiling a memory bound can give the parent.

The bound is the ceiling, which already reserves the output budget's 512-token floor, and
the child counts `prompt + max_tokens` against it: those 512 tokens are counted twice,
which keeps the child on the safe side and its bound equal to the window the output
budget plans against. Only the memory brake re-applies it during the child's life. Where
it cannot be applied, the child keeps the window it runs with and no new bound is recorded
— at load, no amber memory notice can then fire for that child: a working-set total that
only resolves after the load, a `PATCH` the child did not apply (or whose read-back
failed), an unreadable base footprint, unreadable static facts. Each failure is one record — a WARNING naming the
HTTP status or the exception's class name, never the key or a response body; an
unreadable base is the base measurement's own WARNING when it raised, otherwise one INFO
line. A lost answer the read-back settles in the child's favour is one WARNING too, and
the bound is recorded. A failure there never fails the load. A stopped MLX child clears
the trained window and the memory bound with `context_tokens` (`MLX_Engine`'s own
`_stop_server_if_running`; on the CPU engine a stopped child has no allocated window, and
`memory_bound_tokens()` answers `None` with it).

### The MLX child's buffer cache

MLX keeps freed GPU buffers in a pool for reuse (its buffer cache). Its default limit is
its memory limit, 1.5 x the device's recommended working set, so in practice nothing
bounds it in the child. The child sets
`mx.set_cache_limit(MLX_BUFFER_CACHE_LIMIT_BYTES)`, which is 0
(`_mlx_vlm_server_runner.py`), after redirecting its output and before importing the
server, so a freed buffer goes back to the system at once. Measured on an M4 16 GB with the
prefix cache reset after each request, against MLX's default: no measurable speed cost
(Qwen3-4B, a ~6k-token prompt: 24.0 s to the first token and ~29 tok/s either way), a peak
lower by 1.25-1.8 GiB on a long prefill (Qwen3-4B 7.19 to 5.37 GiB), and a footprint at
rest lower by 0.7-0.85 GiB once the conversation's prefix cache is reset (Qwen3-4B 4.37 to
3.53 GiB). A bound was chosen over a clear at idle because it also lowers the peak. If
`mlx.core` or `set_cache_limit` is unavailable, the child logs one WARNING and starts with
MLX's default.

### The memory brake (MLX)

The MLX child's memory grows with the conversation, so when macOS comes under memory
pressure the engine gives some of it back. The control law is a pure module
(`src/engines/memory_brake.py`, table-tested); `MLX_Engine.brake_point(point)` reads
the sensors, applies it and executes the decision. It never raises: a failure is one
WARNING with the exception's class name, and the sample is lost.

**Safe points only, never during a generation.** `turn_start` runs before the turn
resolves its model, and only when the loaded child is the one that turn will use
(`loaded_child_for(llm_id)`, a check with no side effect); a shrink there applies to
that very turn. `turn_end` runs once per turn right after the memory window closes —
the turns that recover from an error too. `idle`
runs from `_pressure_monitor`, a background task started next to the idle-cleanup
monitor: every 60 s (`BRAKE_IDLE_INTERVAL_S`), under the generation lock, only with a
loaded live child. Every sample runs through `run_reset_shielded`, like a prefix-cache
reset, so the next lock holder drains it; at shutdown the lifespan stops the monitor,
awaits it, and drains any pending reset before it stops the child. An idle sample is
skipped within 55 s of the previous sample or of the end of the last turn (the monitor's
period is the 60 s interval itself, so a tick a few seconds early is not skipped).

**Sensors.** The system pressure level (`kern.memorystatus_vm_pressure_level`: 1 calm,
2 warning, 4 critical — never `kern.memorystatus_level`), the system's swap-outs during
the turn (`turn_end` only; 64 MiB of them count as a warning), the child's footprint
above its base, the size of the last turn's largest request (`last_request_tokens`,
written when the memory window closes: the measured size, else the estimate of the call
in flight for a turn that was abandoned or recovered from an error before any usage
arrived; a turn with neither keeps the previous value; a missing footprint SPI changes
nothing) with the compaction threshold of the conversation that sent it
(`last_request_threshold`, written with it: none for a child no turn has
measured yet, which means the default 80 %; an idle sample judges the last measured pair),
and the child's share of the memory total. An unreadable pressure level turns
the brake off, with one WARNING per backend process.

**Pressure episodes.** Every action is bounded per episode, not per sample: an episode
opens at the first non-calm sample and ends after 2 calm samples in a row.

| Action | When | What it does |
|---|---|---|
| Shrink | One per episode under warning, one more once critical; never two without a turn between them; only when the last turn's largest request reaches the compaction trigger of the shrunk window, at the threshold of the conversation that sent it (the next turn then compacts and frees its KV) | The brake's cap becomes `max(4096, 0.75 × working window)`, and the child enforces `min(ceiling, cap)` (`PATCH /v1/settings`) |
| Release | Idle under critical pressure, idle under warning once the user has been away 180 s (`WARNING_RELEASE_IDLE_S`: a reader keeps the prefix cache), `turn_end` under critical pressure; never `turn_start`; only when it would give back 256 MiB or more beyond what the last release left | `POST /v1/cache/reset`, then a non-streamed 1-token request; both barriers it may send are bounded by 30 s. The prefix owner is kept |
| Unload | Idle only: critical at two consecutive idle samples with no turn between them (a calm or warning idle sample in between starts over), only for a child holding 5 % or more of the memory total; or, under warning as under critical, a release whose request got no answer within its bound — 30 s for a barrier, 5 s for the prefix-cache reset (`release_timed_out`). Either way at most once per episode and never within 600 s of a brake reload | The idle reap's path, under the lock the monitor holds |
| Grow | Outside an episode, every 3 calm samples | One step back up (`cap / 0.75`), never back to 90 % of the window that hurt while it is remembered (forgotten after 10 calm samples); the cap is dropped once growth reaches the window without brake |

**Why a release is a reset and a request.** Measured under MLX's default buffer cache, before the child bounded it (see above), on the streamed path every
conversation turn takes (Qwen2.5-0.5B, a 22.9k-token streamed turn, prefix cache on): the
child went from a 0.727 GiB base to 1.833 GiB; the prefix-cache reset alone left it at
1.832 GiB (mlx_vlm's `APCManager.clear` drops the blocks without clearing MLX's buffer
cache, and its streamed path never clears it); a non-streamed 1-token request after it
brought it to about 1.05 GiB, because mlx_vlm's non-streamed chat handler calls
`mx.clear_cache()` after every generation. That clear runs before the answer is sent,
but the footprint the kernel reports follows a moment later, so the engine reads what
the release left, at idle, as the lowest footprint over a bounded 2 s window
(`RELEASE_SETTLE_S`), and at `turn_end` as one read (the turn's last events must not
wait); about 0.33 GiB stays (measured under the default cache, not re-measured with the bound, which makes the request the fallback for a child whose bound failed to apply), and it never triggers another release. A release whose reset
or barrier failed records nothing: the next eligible sample tries again, and no
`external` notice is drawn from it. A **read timeout** is the exception, at an idle
sample: when the abandon barrier, the reset or the release barrier gets no answer within
its bound (30 s for the barriers, 5 s for the reset), the child is swapped out — answering
one token touches every layer, so every further request pages the weights back in, under
the very pressure the release was for. The law (`memory_brake.release_timed_out`, decided
before the release is sent) turns that release into an unload, under warning as under
critical, unless the episode already took its unload or a brake reload is within its
600 s grace; the share of the memory total is not asked, the release having already found
256 MiB to give back. The carry and the next message's reload notice are the unload's own.
A timeout at `turn_end`, or any other failure, stays a failed release.

**Notices.** A shrink sets the notice `acted` (the conversation is now summarized
earlier); pressure the conversation does not cause — what a release would give back is
under 256 MiB and no useful shrink is left — sets `external`, never over `acted`, and
never on a child a brake reload seeded before its episode ends. A release alone sets
none: the user loses nothing visible. A stateful turn end consumes the notice
(`consume_brake_notice`); the runner turns it into a `memory_warning` event (see
[Conversations](../../guides/conversations.md)).

**The carry.** An unload records `_brake_reload` on the engine — the model's alias
(`erudi-<llm id>`), its resolved artifact path, the cap, the window that hurt, the
episode (level, shrinks, the unload itself) and the time. The next spawn of the same
artifact within 30 minutes (`BRAKE_RELOAD_TTL_S`) is seeded with it before anything else
in `_read_server_properties` — matched by the artifact path, since two model rows can
share one artifact (a base and its KB assistant, #755) — so it loads with the reduced
window, takes no second unload in the same episode and no extra shrink. Any successful
spawn, an idle reap, a manual unload and the shutdown forget the record;
`brake_reload_pending(llm_id, link)` lets the runner announce the reload (`memory_reload`
with `reason: "memory"`) before it resolves the model, for the id the record names or for
a sibling id whose `link` holds the record's artifact.

**The idle and manual reloads.** The idle reap (`BaseEngine._cleanup_tick`) and the
settings window's Unload button (`BaseEngine.unload`, behind `POST /erudi/llms/loaded/unload`) both
go through `_unload_and_record`, which leaves
`_idle_unload = {"model_id": ..., "model_path": ..., "reason": "idle" | "manual"}`
(the unloaded artifact's path beside the id, like the brake's record: two model rows can
share one artifact, #755) after `cleanup()` returns;
`cleanup()` itself clears it, so a delete, the shutdown and the brake's unload never leave
one. `unload` runs under `try_generation_guard`: busy (an answer, a reload, a brake sample or
the idle check holds the lock, or a turn waits for it, for more than 2 s) it raises
`EngineBusyException` (409) and changes nothing; with nothing loaded it is a no-op; when the
loaded model is not the `llm_id` the button named it raises `LoadedModelChangedException` (409)
and unloads nothing; `try_generation_guard` then stamps neither `_last_used` nor
`_generation_ended_at`, so the loaded model's idle clock and CUDA's contention settle stay as they
were. `_unload_and_record` runs `cleanup()` in a thread task waited through
`wait_shielded`, like a prefix-cache reset: a cancelled caller keeps the lock until the thread is
done, the record is written, then the cancellation is raised. Being the
same `cleanup()` as the idle reap, a manual unload on llama.cpp keeps the per-artifact window
memory, so the next load keeps a recent brake reduction exactly as after an idle unload. A
model switch does not call `cleanup()`: what keeps it from reading as an unload is that
`take_idle_reload` drops a record found while a model is loaded. The runner calls
`take_idle_reload(llm.id, llm.link)` when no brake reload is pending, always consuming the
record before it resolves the model (a turn cancelled before the load loses the notice); it
returns the record's reason once, while nothing is loaded, for the unloaded model or for a
sibling whose link holds the unloaded artifact, else None. The turn
yields `{"t": "memory_reload", "reason": <that reason>}` only when the caller passes
`announce_idle_reload=True`, which the conversation service does for a conversation that
already has messages (a new one shows its first-reply hint). A turn announces at most one
reload.

**Logs.** A shrink, a grow and a release are one INFO line each,
`[MLX_Engine] Memory brake: point=..., level=..., action=..., window=A->B, excess_mib=...`
(a release quotes the excess before and after); an unload is one WARNING, the app having
degraded on its own (see [Logging](../../logging.md)); an unload after a release that timed
out says so (`...; release timed out; the model reloads at the next message`) and is the
timeout's only record. A reset or a barrier that fails otherwise is its own WARNING (one
sent by a release — the abandon barrier, the reset, the barrier — says the memory release
is incomplete) and no brake line follows. A shrink or a grow the child did not apply is the applier's WARNING alone,
and the brake forgets the decision (cap, episode count, notice) as if it never happened.

### Reading the GGUF header

Everything the llama.cpp engines take from a GGUF lives in its header: the shape
(`gguf_memory.read_shape`, `read_sizing_inputs`), the tensor sizes the CUDA engine
classifies a placement with (`read_tensor_bytes`, summed over every part of a split
family), and the chat template with the vocabulary entries at the bos and eos ids
(`gguf_chat_template.load_gguf_chat_template`, the capability probes). All of them read
it through `src/engines/gguf_header.py`, which walks the format itself (GGUF v2 and v3,
little-endian): it keeps the scalars, the strings and the arrays of at most 4096 items
(the per-layer lists), and steps over the longer ones — the tokenizer's tokens, scores,
token types and merges — without building them, in O(1) for fixed-size items and by
their length prefixes for strings. `gguf.GGUFReader` builds numpy views for every
element of those arrays: on Gemma 3 270M (262,144 tokens) one of its passes took 3.5 s
and a transient 675 MiB on an M4, where the header reader takes about 15 ms and 4 MiB.

What a damaged or hostile file can cost is bounded in memory, not in time. Every length
is checked against the bytes left in the file and every count against what those bytes
can hold, so no read and no allocation is sized by a declared number alone; the strings
decoded together stay under 64 MiB and the items of the kept arrays together under
1,048,576, so the objects built stay small whatever the file holds. Past a bound the
read is a `GgufHeaderError`. The time is bounded by the file's size only: string arrays
are walked by their length prefixes and the KV pairs and tensor infos one by one, so a
file made of millions of tiny entries costs a loop proportional to its size. Version 1, a
big-endian file, nested arrays, more than four dimensions and a tensor name of 64 bytes
or more are refused, as llama.cpp's own reader refuses them. A failure to resolve the bos
or eos entry (a token array that is not strings, an id outside it) leaves that token empty
and keeps the rest of the header. The file is memory-mapped for the read and closed before the read returns, on success and on
failure: an open handle locks a file on Windows and would keep the model from being
deleted.

`read_header` caches the result per (resolved path, device, inode, size, `mtime_ns`) —
the inode catches another file moved over the path with the same size and time — at most
32 file versions: a load, the out-of-memory retry, a brake respawn, a reload, the template probes
and the `/context` gauge read a file once while it does not change, and a symlinked
Hugging Face snapshot shares its blob's entry. A per-file lock makes two concurrent
readers of the same file (a detached load and the gauge) parse it once; readers of other
files do not wait. A failure is not cached. The `gguf` package is imported lazily, for
its GGML type table only (`gguf_header.tensor_n_bytes`, used by `read_tensor_bytes` on
the CUDA engine); the shape and the template need no package, and the macOS build does
not ship it.

### The window on the CPU engine

`llama-server` allocates (and touches) the KV cache of its whole window at load, so the
window it is given is what the child costs for its whole life. The CPU engine chooses it
itself (`CPU_Engine._prepare_spawn_context`, `src/engines/gguf_memory.py`) rather than
leaving it to `--fit`, which sizes against total RAM minus 1 GiB on macOS and Linux and
against the free RAM of the moment on Windows:

```
budget = 0.75 × physical RAM − weights − 256 MiB
window = min(trained window, budget / (KV bytes per token + 1 KiB))
```

rounded down to 256 tokens, never under the 4096 floor (a model whose floor does not fit
still loads at the floor: the catalog is never gated on RAM), and folded with the memory
brake's cap for the model (`min(window, cap)`, [below](#the-memory-brake-cpu)). It is
passed as `-c`; `/props` reads it back.

- **Physical RAM** is `psutil.virtual_memory().total` (`memory_pressure.effective_total_ram_bytes`),
  bounded on Linux by our own cgroup's `memory.max` when it is finite (a container; a
  desktop's `max` is ignored, and so are ancestor cgroups). The 0.75 does not subtract
  the app's other processes (backend, embeddings, Postgres, Electron).
- **Weights** are the GGUF on disk (every part of a split family) plus the `mmproj` file
  when the engine loads one. One weights copy is the right term whether the build repacks
  or not: the CPU build repacks the weights of Erudi's preferred quants into anonymous
  memory (measured: 603.90 MiB for a 601 MiB Q8_0, 762.55 MiB for a 763 MiB Q4_K_M, with
  `CPU_REPACK`), after which the mapped file pages go cold; an unrepacked model keeps its
  mapped pages resident instead.
- **KV bytes per token** come from the GGUF's KV header ([read by Erudi's own
  reader](#reading-the-gguf-header)): `Σ over layers (key_length + value_length) ×
  kv_heads[layer] × 2 B` (f16 cache). Measured on the pinned b10883 with one slot, the
  `KV buffer size` llama-server prints is exactly `n_ctx ×` that number (Qwen3-0.6B
  114,688 B/token: 896.00 MiB at 8192 tokens, 3584.00 MiB at 32768; Llama-3.2-1B
  32,768 B/token: 256.00 / 2048.00 MiB at 8192 / 65536). A hybrid architecture's
  recurrent layers declare 0 KV heads and count 0.
- **1 KiB per token** is the Flash-Attention compute buffer: one f16 buffer of
  `n_ctx × n_ubatch` (the default `n_ubatch` is 512), measured exactly on both bench
  models (34.01 → 58.01 MiB over 24,576 tokens, 72.01 → 128.01 MiB over 57,344), and
  independent of the thread count. Its intercept (26 MiB at embedding 1024, 64 MiB at
  2048) is budgeted at 256 MiB for wider models. The argv keeps `flash_attn = auto`,
  which resolves to the FA path on the pinned build; without FA the buffer costs about
  34 KiB per token (290 → 1106 MiB over the same 24,576 tokens).
- **Shapes the formula does not model.** MLA (DeepSeek lineage, `kv_lora_rank`) is
  refused: no `-c`, llama-server's fit sizes it. A sliding window (Gemma lineage) keeps
  the full-attention formula, an over-estimate — such a model gets a smaller window than
  would fit (Gemma-3-4B on 16 GiB: about 66-71k tokens of its 131k) and its window is
  never reported as memory-bound, even when memory does bind it. The cut is reported apart:
  `cut_by_estimate` (`SpawnWindow` and `VramWindow`, stamped on the handle as
  `spawn_cut_by_estimate`) is `affordable < trained` for such a shape and a window the brake's cap
  did not shrink (a cap under the static window, the out-of-memory retry's floor included, clears
  it; a respawn recomputes it from the static window), and `/context` words it as
  the estimate's cut with no amber notice; `memory_bound` keeps driving the brake, the compaction
  reason and the overflow message. A GGUF whose header
  cannot be read is one WARNING and no `-c`.

When the budget, not the trained window, binds (and the shape is not a sliding window),
the window is the child's memory bound: `memory_bound_tokens()` reports it, and the amber
`bound` notice quotes the child's allocation at load — KV and compute for the window
plus the weights (`memory_bound_footprint_bytes`). These constants are tied to the pinned
llama.cpp (its `n_ubatch` default, the f16 KV, the FA graph, the repack set): a
submodule bump re-measures them (`llama-server -lv 5 -np 1 --cache-ram 0` at two `-c`
values: the `KV buffer size`, `compute buffer size`, `flash_attn` and `CPU_REPACK`
lines), and the shipped Windows (OpenBLAS) and Linux builds confirm them in QA.

**The post-load check.** Right after `/props`, the child's anonymous memory —
`phys_footprint` on macOS, `Anonymous:` + `Swap:` of `/proc/<pid>/smaps_rollup` on Linux,
the private commit on Windows; all exclude clean file-backed mappings — is compared with
the prediction: `window × (KV bytes per token + 1 KiB) + 64 MiB` (the measured intercept)
`+ one weights copy`, times 1.1 plus 256 MiB. Above it is one WARNING naming both numbers
(`llama-server allocated more than the window budget predicted`), never an action. It
catches a gross mis-prediction, and a fallback to non-FA attention whenever its cost
(`window × ~33 KiB`) clears the headroom — reliably for a big window (a 131k window adds
about 4.3 GiB) or small weights, not for a short window on a heavy model (the 25 % of RAM
the budget leaves covers that case). It is skipped, with one DEBUG line, when a vision
projector is loaded: the encoder's compute buffer is not modelled.

### The memory brake (CPU)

`llama-server` cannot give memory back while it runs: nothing frees without a restart
with a smaller `-c`, and a smaller `-c` always frees. So the CPU engine's brake keeps the
MLX brake's safe points, pacing, episodes, unload and notices, and replaces the release
and the useful-shrink test with a **respawn in place**. The law is
`memory_brake.llama_step`; `BaseLlamaCppEngine._llama_brake_point` executes it and
`CPU_Engine` binds it (`brake_point`, `begin_memory_window`, `memory_bound_tokens`, the
respawn-aware `brake_reload_pending`). `CUDA_Engine` binds the same law over the Windows
VRAM spill alone ([below](#the-memory-brake-cuda)).

**Sensors** (`src/engines/memory_pressure.py`, one provider per OS; every Linux and
Windows threshold is a starting value to calibrate on real machines):

| | Pressure level (1/2/4) | Paging counter (the damage) | Anonymous memory (unload share, post-load check) |
|---|---|---|---|
| macOS | `kern.memorystatus_vm_pressure_level` | swap-outs × 16 KiB | `phys_footprint` |
| Linux | PSI: the system's `/proc/pressure/memory` — our cgroup's `memory.pressure` only inside a real container (finite `memory.max`: a desktop's systemd scope counts only our own stalls, and an idle `llama-server` never stalls). Warning at 10 % of `some` stall, critical at 5 % of `full`, on the fraction since the previous sample when 5 s or more passed, else on `avg10`. Without PSI: swap-out ≥ 8 MiB/s or major faults ≥ 200/s warn, swap-out ≥ 64 MiB/s is critical | swap-out bytes (`psutil`); without swap, major faults × the page size (file pages read back from disk) | `Anonymous:` + `Swap:` of `/proc/<pid>/smaps_rollup` |
| Windows | Commit charge `1 − ullAvailPageFile / ullTotalPageFile` (`GlobalMemoryStatusEx`): warning at 85 %, critical at 93 % | `\Memory\Pages Output/sec` read raw through PDH by its English name (× 4 KiB) | private commit |

An unreadable level turns the brake off with one WARNING naming why; a missing paging
counter (PDH denied) is one WARNING too, and the level then decides alone.
`ERUDI_FORCE_MEMORY_PRESSURE=warning|critical` (QA only) forces the level and paging
evidence on every RAM sample, which only the CPU engine takes (the CUDA engine reads no
RAM sensor, so these values do nothing there; its seam values are
`vram-warning|vram-critical`: see [below](#the-memory-brake-cuda)).

**The rules**, per pressure episode:

| Action | When | What it does |
|---|---|---|
| Shrink | One per episode under warning — with at least 8 MiB of paging since the previous sample, when the machine counts paging — one more once critical; never two without a turn between them; only when the window's KV is 10 % of RAM or more | The cap becomes `0.75 × min(window, cap)`, rounded down to a multiple of 256, never under 4096; state only until a respawn applies it |
| Respawn | The cap is below the allocated window, and: critical, at any safe point; or warning, at an idle sample once the user has been away 120 s (two ticks: a reader between messages pays no re-prefill) and less than the idle reap minus `LLAMA_REAP_MARGIN_S` (120 s; 180 s at the default five-minute delay, unbounded when the delay is Never): a child about to be reaped is not worth a reload, the window memory applies the cap at its next spawn. At most one per turn: a `turn_start` respawn is not repeated at the same turn's end; the next turn or an idle sample re-arms it | The same model restarts in place with `-c = min(budget window, cap)` |
| Unload | Idle only: critical at two consecutive idle samples with no turn between them, at most once per episode, never within 600 s of a brake reload (a respawn sets no such grace), only for a child holding 5 % or more of RAM | The idle reap's path; the episode goes to `_brake_reload` |
| Grow | Outside an episode, every 3 calm samples (the MLX rule) | State only: never a respawn. The larger window applies at the next spawn of the model |

A window KV under 10 % of RAM means the pressure is not ours: the notice is `external`
(never over `acted`, never on a child a brake reload seeded), and nothing shrinks. A
respawn that applies a shrink sets `acted` (a shrink deferred to an idle respawn is said
only once applied); a warning shrink held back for want of paging sets no notice at all.
A cap the episode never applied (pressure ended before a respawn) is dropped when the
episode ends, with nothing said; the window that hurt is kept.

**Caps are multiples of 256.** llama.cpp pads the window it allocates up to a multiple of
256 (`GGML_PAD(n_ctx, 256)` in `llama-context.cpp`; `/props` reports the padded
value), so every cap the brake sets — a shrink, a grow, the cap folded into `-c` — is
rounded down to a multiple of 256 (never under 4096), and the law compares the allocated
window with the padded cap: an unpadded cap would stay below the window its own respawn
allocates and respawn again at every turn. A `-c` the user pins off that grid
(`ERUDI_CTX=8000`) is compared padded too (8192), so it draws no mismatch WARNING.

**The emergency unload is intended.** Under lasting critical pressure while the user is
away, a respawn is followed by an unload: a critical `turn_end` respawns the child
smaller, the first idle tick arms the unload (no second shrink without a turn), and the
second unloads it; an idle respawn is followed by the unload at the very next tick. The
next message reloads the model with the reduced window. With `ERUDI_CTX` pinned nothing is resized and
no `acted` notice is drawn; the unload still applies.

**The respawn.** Under the generation lock (the sample runs shielded, like every brake
sample), the engine stops the child, picks a port and starts the same GGUF with the
brake's cap handed to the spawn context (`_start_server(..., brake_cap=)`, never left to
the window memory), so the new `-c` is the reduced window.
`_model_id`, the tokenizer and the idle clock are kept (the idle reap still sees an
abandoned child); the brake state is carried whole — episode, cap, notice, the
critical-unload clock — with no reload grace. One INFO line,
`[CPU_Engine] Memory brake: point=..., level=..., action=shrink+respawn, window=A->B, footprint_mib=...`.
A warm reload answers in 1-2 s, during which the transient peak is about two weights
copies (the old file pages, reclaimable, and the new repacked copy); at `turn_end` the
turn's last events wait for it. The respawn's readiness probe is bounded by 30 s
(`LLAMA_RESPAWN_PROBE_TIMEOUT_S`, passed to `_start_server` → `_probe_ready` for this
spawn only). **Degraded chain under critical pressure:** critical pressure usually evicts
the page cache, a big model may reload from disk and miss the 30 s; the respawn then
fails like an unload — the child is stopped, the engine state cleared, the episode
recorded in `_brake_reload` — with one WARNING (`action=respawn-failed (...)`; the model
reloads at the next message), which under critical pressure frees the most; the next
message shows the reload state and spawns with the reduced window, and a second failure
surfaces as the load error it is.

**The reload state.** A respawn marks the new child (`brake_respawned`): a respawn at
`turn_start` is said in that same turn (the runner yields `memory_reload` before it
resolves the model, unless the turn already announced a reload); one at `turn_end` or
idle is said by the next turn, through `brake_reload_pending`. The turn's
`begin_memory_window` consumes the mark.

**Three carries.** The live state crosses a respawn whole (`BrakeState.respawned`). An
unload carries the episode to the next spawn of the same model (`_brake_reload`, 30
minutes, forgotten by any successful spawn, a reap and the shutdown). And every change
of the cap or of the window that hurt is written through to a per-artifact **window
memory** (`_window_memory`, keyed by the resolved artifact path — two model rows can
share one artifact, #755 — 30 minutes from its last write, checked at
every read; an entry whose cap and faulty window are both gone is deleted). Every spawn
of the artifact — a brake reload, a swap back, a reap's reload, a crash respawn — reads it:
the cap folds into `-c` and seeds the brake (an unload's record seeds first). A reap
forgets the unload's record, never the window memory, so growth never returns to 90 % of
the window that hurt while it is remembered, whatever reloads happen.

### The window on the CUDA engine

`CUDA_Engine` sizes `-c` itself, for a **full offload**, against the memory of the GPU it
selects (`_prepare_spawn_context`, `src/engines/cuda_memory.py`):

```
ceiling = min(0.9 × VRAM total, VRAM free at load) − 1 GiB
budget  = ceiling − weights − 256 MiB (compute intercept) − 512 MiB (CUDA context)
window  = min(trained window, budget / (KV bytes per token + compute slope))
```

rounded down to 256 tokens and folded with the brake's cap, like the CPU window. The KV
bytes per token, the weights (GGUF and mmproj on disk) and the shapes the formula refuses
(MLA) or over-estimates (a sliding window, never reported memory-bound) are the CPU
engine's (`gguf_memory`). The window is passed with `-ngl -1 -fitt 1024`.

- **The free VRAM of the load** is read through NVML (`nvmlDeviceGetMemoryInfo`, v2 when the
  binding and the driver have it) on the selected GPU — the largest card the child may
  see. Sizing on 0.9 × total alone would leave llama.cpp's fit dropping layers on any
  desktop that holds 1-3 GiB of VRAM; sizing on the free of the moment means the window
  may differ from one load to the next. A brake respawn never re-reads it (below).
- **The 1 GiB margin** (`CUDA_FREE_MARGIN_BYTES`) is room for the CUDA pool, which grows
  during a generation; an allocation that fails there aborts the child mid-turn
  (`CUDA_CHECK` → `ggml_cuda_error`), which surfaces as the curated child-death error,
  and the next load sizes against the new free memory. The brake never acts
  mid-generation; the margin is what keeps that abort rare.
- **The compute slope** is the Flash-Attention KQ mask, 1 KiB per token, when FA is
  proven for the model — the static mirror of the b10883 CUDA kernel gate
  (`fattn.cu`): equal K and V head sizes in {40, 64, 72, 80, 96, 112, 128, 256}, no
  ALiBi. Otherwise the non-FA attention scores, `n_ubatch (512) × n_head_max × 4 B` per
  token. When llama.cpp disables FA anyway (its `Flash Attention not supported, set to
  disabled` WARN in the child's output, scanned after the probe) one WARNING says the
  window was sized on the wrong slope.
- **The RAM ceiling does not bind** a full offload: the KV and the compute buffer live on
  the device, the host keeps clean mapped file pages, the fixed CUDA runtime and pinned
  buffers. RAM pressure does not drive its brake either ([below](#the-memory-brake-cuda)).
- **`ERUDI_VRAM_OVERRIDE_GB`** (QA only) stands in for the free VRAM of the sizing; the
  total is then the larger of the override and the real total. It never invents a GPU (NVML
  failed or saw none: it is ignored), and an empty value is unset.
- Every CUDA constant that is not measured on the pinned build (the CUDA context, the
  compute terms, the margins, the spill tiers, the classification tolerance) is a
  starting value calibrated in QA on a Windows CUDA machine and a Linux+NVIDIA one. The
  healthy Shared GPU memory level is derived from #661's Windows measurements.

**Division of labour with fit.** Erudi fixes the window: fit never changes an explicit
`-c`, and the brake's cap, the window memory, `/context` and the compaction threshold all
read it. Fit fixes the layers: `-ngl -1` is "auto" only while fit is on (at the model
level a negative value means ALL layers, `llama.h:320`), and fit measures the free
memory (`cudaMemGetInfo`) with the margin Erudi hands it (`-fitt`), so an optimistic
estimate yields a partial offload instead of a dead child.

**fit's margin on Windows.** Under WDDM `cudaMemGetInfo` reports the process's budget,
not the card's free memory: #661 read 15172 MiB on a 16 GB card with or without another
app's 10.85 GiB (NVML: 3561 MiB), so fit kept every layer and a 40960 window on a card
with 3.6 GB left, and the child thrashed. On every Windows spawn where fit places the
layers on one GPU without a window Erudi sized for a full offload — the 4096 floor does
not fit, a GGUF not modelled (MLA) or not read, `ERUDI_CTX` pinned —
`CUDA_Engine._correct_fit_margin` runs the same `llama-server` with `--list-devices`
just before the spawn, in the child's exact environment (its `CUDA_VISIBLE_DEVICES`
pin, its `PATH`), and reads `CUDA0: <name> (<total> MiB, <free> MiB free)` — the very
figure fit plans with. The margin becomes `1024 + max(0, CUDA free − NVML free)`
(`cuda_memory.fit_target_mib`, NVML's being the free memory the spawn context was sized
against, so `ERUDI_VRAM_OVERRIDE_GB` feeds it): fit then plans on NVML's figure and
places the layers, a multimodal projector and MoE experts as it always does. #661's
hog-first load gets `-fitt 12635`; a calm desktop about `-fitt 1166` (today's margin).
One INFO, `fit's margin set from the free memory CUDA reports: cuda_free_mib=...,
nvml_free_mib=..., fit_target_mib=...`. When `--list-devices` fails, times out (10 s,
`LIST_DEVICES_TIMEOUT_S`) or prints no `CUDA0` line, the margin assumes the most CUDA
can report, the card's total — `1024 + (total − NVML free)` — with one WARNING. The
sized full offload and the `-ngl -2` brake respawn keep `-fitt 1024`: Erudi sized
their window from NVML. Linux keeps `-fitt 1024` everywhere: there `cudaMemGetInfo` is
the card's real free memory.

**The spawn matrix.**

| Case | Arguments | Brake |
|---|---|---|
| Sized load | `-c W -ngl -1 -fitt 1024` | On (`window_sized`), pending the placement below |
| Brake respawn (Windows only: a spill is what drives it) | `-c min(static window, max(4096, cap)) -ngl -2 -fitt 1024`: nothing re-read; fit cannot change an explicit `-ngl` and keeps every layer on the device, where WDDM spills instead of failing | On, its state carried |
| `ERUDI_CTX` pinned | `-c ERUDI_CTX -ngl -1 -fitt 1024`; on Windows `-fitt 1024 + max(0, CUDA free − NVML free)` | Sampled, never resized; off (one INFO) when the allocated window stays unknown (`ERUDI_CTX=0` lets llama-server pick it, and `/props` failed) |
| Floor unfit, MLA, GGUF unreadable | No `-c`, `-ngl -1 -fitt 1024`, on Windows `-fitt 1024 + max(0, CUDA free − NVML free)`: fit sizes the window and places the layers (one WARNING) | Off (`window_sized=False`): never sampled |
| NVML unreadable | No `-c`, `-ngl -1 -fitt 1024`: fit sizes the window and places the layers on its own figures (one WARNING) | Off |
| The user's `CUDA_VISIBLE_DEVICES` names several GPUs | No `-c`, `-ngl -1 -fitt 1024`: llama.cpp splits the layers across the cards, which a one-card sizing and measurement cannot model (one INFO) | Off |
| NVML sees no GPU | No `-c`, `-ngl 0` (one WARNING) | Off |

A brake respawn reuses the live handle's static window folded with the cap, so a series
of respawns is deterministic and never reads the free VRAM a game left; it never falls
to the fallback shape. A fresh sizing — and a fresh free reading — happens only at a
load: a reap's reload, a swap back, the reload after an unload. On Linux the window is
sized at spawn and never resized while the child runs: there is no spill to react to,
and RAM pressure does not drive the CUDA brake (below), so the brake there has no signal
and never acts.

**One GPU.** The child sees one GPU, pinned by its NVML UUID
(`CUDA_VISIBLE_DEVICES=GPU-<uuid>`), immune to ordering differences between NVML and the
CUDA runtime. A `CUDA_VISIBLE_DEVICES` the user set is never overridden: the selection is
restricted to the devices it names (UUIDs by prefix, integers as NVML indexes); an
empty value counts as unset (`backend/.env.example` lists the variable empty). When it
names several devices the window is not sized and the brake is off (the matrix above).

**Out of memory at load.** When a sized load dies with `CUDA_OUT_OF_MEMORY`, the engine
retries once at the 4096 floor (one WARNING, which says the failed allocation may be the
host's pinned memory: `cudaHostAlloc` prints the same); a second failure is the curated
load error. A fit-sized, pinned or respawned child is not retried.

**The placement.** Right after `/props`, before the brake is seeded, the engine
classifies what fit did. "Partial" means some KV is not on the device — layers lost:
that is what breaks the VRAM attribution. llama.cpp's own `offloaded N/M layers to GPU`
line decides when it reaches the child's output (it is an INFO line, hidden at the
default verbosity). Otherwise the child's device bytes — NVML's per-process memory on
Linux, `Dedicated + (Shared − the healthy level)` on Windows (the level is defined
[below](#the-memory-brake-cuda)), so a spill at load does not read as partial — are
compared with a floor of what a full offload certainly holds: the weights
without `token_embd.weight` (the input embedding stays on the CPU) and without the MoE
expert tensors, plus the KV the child really allocates (for a sliding-window model the
exact mix of full and sliding layers when the GGUF carries the layer pattern, nothing
when it does not). Partial means more than one layer's worth (net of 64 MiB) is missing;
compute, the CUDA context and the pool are not counted, so a thin missing layer can hide
behind them. An MoE whose experts fit moved to system memory keeps every layer and its
KV on the device: it is a full offload, the brake stays on and its weights are partly in
RAM. Models whose later layers share the KV of earlier ones (Gemma 3n,
`attention.shared_kv_layers`) are not modelled: the KV is over-counted, in the safe
direction — such a child may be classified partial and run brake-off. A partial child runs brake-off (one INFO naming the signal); the window memory keeps
its cap, so the brake re-arms at the next load. No signal at all (Windows without PDH)
is assumed full.

A child whose window Erudi did not size (floor unfit, MLA or unreadable header,
several visible GPUs, or a window unknown after `/props`) is never classified, yet its
load still leaves a placement line: the `offloaded N/M` line when it reached the output
(`on the processor only` when N is 0, `partly on the GPU` when N < M, else `full
offload`), otherwise the child's device bytes (`signal=bytes, measured_mib=…`, with no
full or partial verdict, since there is no window to model a floor from; on Windows with
the window unknown, the dedicated VRAM alone), otherwise one DEBUG. The brake is off for such a child
whatever the line says.

**The post-load device check.** On a full child, its device bytes above
`1.1 × (KV + compute + CUDA context + weights) + 256 MiB` are one WARNING — a
mis-calibrated constant or a Flash-Attention mis-prediction. Skipped with a vision
projector. The CPU engine's host-memory check is skipped for a child with GPU layers
(one DEBUG line).

### The memory brake (CUDA)

`CUDA_Engine` binds the CPU engine's hooks and runs the same law,
`memory_brake.llama_step`, unchanged, over one sensor: the Windows VRAM spill. RAM
pressure never drives it — no shrink, no respawn, no unload, no notice — and the CUDA
path reads no RAM sensor (`read_pressure`, the child's anonymous memory, the machine's
RAM), neither at load nor at any sample. On a full offload the weights are mapped and
evictable, the KV and the compute buffer are on the card, and the host keeps the fixed
CUDA runtime and about 1 KiB of pinned buffer per window token: a smaller window or an
unload gives almost nothing back to the RAM. (Under WDDM the child's private commit even
counts its GPU allocations — #661 read 9053 MiB for a child holding 8383 MiB of
dedicated VRAM — so it is no measure of what an unload would free.)

**The spill.** On Windows, WDDM satisfies an allocation that does not fit from system RAM
(the driver's "CUDA Sysmem Fallback Policy", on by default since driver 536.40): the
child keeps running, very slowly. NVML has no per-process memory under WDDM, so
`memory_pressure.read_vram` reads PDH's
`\GPU Process Memory(pid_<pid>_luid_..._phys_<n>)\Shared Usage` and `Dedicated Usage`
(English names, gauges) on the adapter holding most of the child's dedicated memory —
the discrete GPU on an Optimus laptop.

A healthy child already holds Shared GPU memory: its pinned host buffers, a fixed part
plus the `CUDA_Host` compute buffer, which grows with the window. Its **healthy level**
(`cuda_memory.healthy_shared_bytes`) is `128 MiB + window × 1 KiB` with Flash Attention,
`128 MiB + window × 2 KiB` without. Whether Flash Attention runs is what llama.cpp logged
at context creation — its `Flash Attention enabled` INFO or its `Flash Attention not
supported, set to disabled` WARN, the last one in the child's output (fit's probe pass
creates a context too) — and, when neither line reached the output, the static proof for
the model; the engine stamps it on the handle at load, on Windows only. #661
measured 90 MiB at 8192 tokens, 106 MiB at 4096 and 130 MiB at 40960 — fixed parts of
78-99 MiB — and a `CUDA_Host` compute buffer of 11.51 MiB at 8192 tokens with Flash
Attention against 20.01 MiB with `-fa off`. The child's **baseline** is its reading right
after load, bounded by the healthy level — the healthy level itself when there is no
reading, never 0. A load reading above the healthy level is one WARNING at a load (the
budget was too large or the card crowded) and an INFO after a brake respawn. The spill
is the Shared Usage above the baseline: warning at 256 MiB, critical at 1 GiB
(`cuda_memory.spill_signals`).

| Level | KV share | Footprint share | Damage |
|---|---|---|---|
| The spill's tier | window × KV per token / VRAM | the child's dedicated + shared / VRAM | at warning or worse, the spill itself: our bytes in system RAM pay the PCIe bus on every token |

A calm spill is never damage (a stable small spill would otherwise count as a paging
burst at every turn end). While the gauge is unreadable (PDH refused, no instance for the
child) no sample acts; each such episode is one WARNING, "GPU spill gauge unreadable
(...); the memory brake is off while it stays unreadable", re-armed by the next reading
that succeeds.

**Linux** has no spill: an allocation that does not fit fails, so the window is sized to
fit at spawn. With RAM pressure out, the brake has no signal there: `brake_point`
returns before any sensor is read, so nothing ever acts and no `Memory brake` line is
written. The idle monitor still ticks; its samples return at once. Linux has no WDDM
eviction either: the eviction gauge below never reads anything there, and its 10 s task
is not started.

**The QA seam** (`ERUDI_FORCE_MEMORY_PRESSURE`, never set in normal use): `warning` and
`critical` act inside the RAM reading, which the CUDA engine never takes, so they do
nothing on CUDA. `vram-warning` and `vram-critical` force the Shared Usage `read_vram`
returns to the healthy level the engine passes (`healthy_bytes`, derived from the
child's window) plus the tier's threshold (256 MiB or 1 GiB; the dedicated VRAM stays
the real one). The baseline is stamped at that healthy level, so the spill sits exactly
at the tier at any window, and on Windows the spill path runs deterministically on a calm
machine: a shrink at the turn end and a `-ngl -2` respawn once the user is away
(warning), or a shrink and a respawn at the next turn boundary (critical), with the
`acted` notice and the reload state; at the 4096 floor no shrink is possible and two idle
criticals unload. The forced reading is also seen at load (the WARNING above the healthy
level, and possibly the device check's). `vram-contention` forces the eviction gauge
instead: the committed reading is the real Dedicated and Shared Usage plus 384 MiB, and
the card's free memory is taken as 0 (NVML is not read), so the `gpu_contention` notice
shows on a calm machine and stays while the seam is set; the spill gauge stays the real
one. On Linux the brake reads nothing, so the VRAM values do nothing there either.

A child whose window Erudi did not size (the fallback shape) or that loaded partly on the
GPU is never sampled by the brake: nothing — not even the unload — acts on it. Only the
eviction gauge below reads it.

**The eviction gauge (Windows, a notice only).** The spill gauge cannot see another app
taking the card. When a game or another CUDA app oversubscribes the VRAM, WDDM *evicts*
memory the child already holds — its Dedicated Usage drops, its Shared Usage does not
rise (#661 saw it fall) — and pages it back in for every token: answers slow down four
to ten times and no brake line is written. The evicted part is resident nowhere, so it
is the child's `\GPU Process Memory(...)\Total Committed` minus its `Dedicated Usage +
Shared Usage`, read from the same PDH query as a third, optional counter (a Windows
whose PDH refuses it reads Dedicated and Shared as before, says once at INFO that the
eviction goes unnoticed, and detects nothing; a collection that misses it — a failed
read, no instance for the child yet — is a missing reading like any other, silent). #661 measured that gap at exactly 0 on every
sample of a healthy child — full and partial offloads, across a respawn — and at 0.7
to 6.3 GiB under a 10 GiB hog. **Contention** (`cuda_memory.gpu_contention`) is at
least 256 MiB evicted (`CUDA_EVICTED_MIN_BYTES`) *and* NVML's free memory on the GPU
the child was pinned to below the evicted bytes: those pages cannot come back. Once
the other app is gone the gap stays until the next turn pages the child back in, but
the card has the room again: that reads as no contention.

The gauge samples every live child pinned to one GPU (`gpu_uuid`: not the
several-GPU, NVML-unreadable or no-GPU shapes), brake-off ones included, at a turn start
(after the brake's decision, on the child the turn uses — a respawned one if the brake
just respawned it) and at every idle sample, never at a turn end (the generation just
paged the child back in) and never within 15 s of one (`_contention_settle_s`, keyed on
`_generation_ended_at`, a `time.monotonic()` stamp the generation guard takes as it releases
the lock, so a wall-clock jump cannot stretch the delay; `_last_used`, the idle reap's
wall-clock stamp, is also taken at model resolution and load, inside the same guard): until WDDM
evicts the idle child again — 6 to 9 s after the turn under a 10 GiB hog in #661 — the
gap reads 0 and the contention would read as ended while the other app still holds the
card. A skipped sample leaves the cached reading as it is. While a contention holds, a
light task (`CUDA_Engine._contention_tick`, every 10 s, under the generation lock, never
during a turn nor within the settle delay of its end, though it queues on the lock during
the turn and gets it as the turn ends) samples the gauge alone — never `brake_point(idle)`, whose samples count toward
an unload — so its end is seen between turns. The reading is cached on the handle
(`gpu_contention`: `active`, `evicted_bytes`, `device_free_bytes`, `read_at`) and a brake
respawn carries it to the new child, on the same pinned GPU, until that child's first
reading replaces it; a missing reading (a respawned child has no PDH instance for about
6 s, NVML fails) leaves it unchanged, silently, and each transition is one INFO line, `GPU contention
started|ended: evicted_mib=..., device_free_mib=...`. It never acts on the child.

A stateful turn whose model the loaded child serves (`loaded_child_for`), and whose start finds the cached reading active (read right after the
turn_start sample, never sampled again for it) sends `memory_warning` with
`reason: "gpu_contention"` then, before the answer, and its end does not send it again;
otherwise a stateful turn end turns an active contention into that event, again at every
turn while it lasts; at the turn end a brake notice (`pressure`, `pressure_external`)
comes first, and `bound` is not evaluated after it. The notice's **Free the graphics
card** action is the user's unload (`POST /erudi/llms/loaded/unload`); the next load
sizes the model against the free memory of that moment. Nothing in the engine or the
brake acts on a contention.
`GET /erudi/hardware/gpu_contention/status` returns the cached reading (`active: null`,
unknown, and no numbers on every other engine and OS and without a live child: only a
reading with `active: false` drops the notice); it never reads a
sensor or takes the generation lock, and its `/status` suffix keeps its access line at
DEBUG. The conversation page polls it only while it shows that notice.

**Driver policy.** With the NVIDIA Control Panel's "Prefer No Sysmem Fallback", Windows
fails an allocation like Linux: a `-ngl -2` respawn under a VRAM hog fails instead of spilling, the
respawn degrades into the unload-shaped record (one WARNING), the next message reloads
with `-ngl -1`, fit likely places the model partly on the GPU, and the brake stays off
until a later load.

**fit's probe pass** (a no-alloc model and context build) runs on every spawn, brake
respawns included; it counts against the respawn's 30 s probe bound.

`BaseLlamaCppEngine._find_llama_server` looks for the engine's own flavour,
`artifacts/llama-cpp/cpu/bin` for `CPU_Engine` and `cuda/bin` for `CUDA_Engine`. The
installers ship every flavour their engines run: the CUDA installers (Windows and Linux)
carry both builds, so "Processor only" runs the CPU build, which loads no NVIDIA library.
When the engine's flavour is absent, the lookup falls back to the other one with a WARNING
(`llama-server not found at ...; falling back to the <flavour> build at ...`). That is a
development safety net, for a tree where only one flavour was compiled
(`setup-win-cuda.ps1` builds the CUDA one alone): a CUDA-built artifact runs CPU
inference, whereas the CPU artifact simply will not use the GPU. `CPU_Engine` starts its
child with `CUDA_VISIBLE_DEVICES=-1` (`_build_spawn_env`), whatever the user set, so even
that fallback initialises no device and reserves no VRAM; the mask is the child's alone,
and `CUDA_Engine` keeps its own pin.

When the model path is a directory, `BaseLlamaCppEngine` picks the GGUF file the way the
download chose it (`gguf_files.pick_model_gguf` over every `.gguf` beneath the folder, a quant
in a sub-folder included): quant tier (`gguf_files.QUANT_TIERS`: 4-bit class first, then 5-,
6-, 8- and 16-bit, 3-, 2- and 1-bit last), then name order, so a split loads from its first part;
never a projector, a draft, helper or adapter (`gguf_files.is_auxiliary_gguf`). The projector
(any `.gguf` with `mmproj` among its name's words) is chosen as the download chose it
(`pick_mmproj`: `F16` > `BF16` > `F32`) among the files of the model's own download folder
(`LLM_DIR/<id>`, sub-folders included), or of a model file's own folder elsewhere; never above it.

## Generation

Streaming does not go through the engine directly. The agent layer
(`backend/src/agents/runner.py`) talks to the child server through
`ChatOpenAI(base_url=...)` and wraps model resolution plus the whole token stream in
`BaseEngine.generation_guard()`:

```python
from src.core import config

async with config.LLM_Engine.generation_guard():
    ...  # resolve the model and stream the turn
```

The guard serializes concurrent requests on one asyncio lock so they cannot thrash the
single-model subprocess, and the idle-cleanup tick shares that same lock, so a model can
never be reaped mid-stream. On exit the idle clock restarts from the end of the
generation. Both take the lock through one helper, `_acquire_generation_lock`, which
first drains a prefix-cache reset an earlier holder left running (next section), and
counts every holder and waiter in the lock's own `demand` (raised before the acquire,
lowered in a `finally` on the same lock object and never below zero, so a request
cancelled while queued leaves nothing behind, and a holder of a lock recreated for another
event loop never touches the new lock's count).

An action that must not queue behind an answer — a manual compaction (`POST
/conversations/{id}/compact`) — takes `try_generation_guard()` instead. The engine is busy
while the lock is held or anyone waits for it: `locked()` alone reads free at the instant
asyncio hands a released lock to the next waiter, and that waiter must not be overtaken.
Busy is waited out for at most `GENERATION_BUSY_WAIT_S` (2 seconds, which absorbs the
sub-second holds of the pressure and eviction-gauge ticks), then refused with
`EngineBusyException` (409, "The model is busy; try again in a moment."). Otherwise it
behaves like `generation_guard`, except that on exit the idle clock restarts only when a
model is still loaded. The lock is not reentrant: nothing inside either guard may enter
the other.

### Patches in the MLX child

The `mlx_vlm.server` child (`src/engines/_mlx_vlm_server_runner.py`) monkeypatches the
pinned mlx-vlm 0.6.17 before the server starts, for defects the user would otherwise meet
head-on. The roster is `_IN_CHILD_PATCHES`:

| Patch | What it fixes | Needed until |
|---|---|---|
| `_patch_gemma3_tied_lm_head_quant` | quantized tied-embedding Gemma3 checkpoints load (#273) | no upstream fix |
| `_patch_turn_end_stop_tokens` | generation stops on the tokenizer's eos and on the named end-of-turn tokens it knows (`<end_of_turn>`, `<\|im_end\|>`, `<\|eot_id\|>`, `<\|END_RESPONSE\|>`, `<\|end\|>`); upstream stops on the config eos alone, so Llama 3, Yi, the Phi family, tiny-aya and Gemma stream that token and, for some, invented turns (#249, #721) | eos half: 0.7.0 (Neywa-Labs/mlx-vlm PR #2112); named tokens: not fixed in 0.8.0 |
| `_patch_json_tool_call_tolerance` | a tool call written with the doubled braces the Qwen2.5 template shows (`{{"name": ...}}`) parses; any other malformed call is still dropped (#721) | not fixed in 0.8.0 |
| `_patch_tool_call_escapes` | a tool call whose only fault is a backslash JSON does not know (a shell command's `\(`, `\$` or `\;`) parses, in the three parsers that read strict JSON (`_JSON_TOOL_PARSERS`: Qwen and Hermes, Mistral, Command). Command's own parser drops the backslash of every `\\|` before it reads the JSON, which loses a well-escaped `grep 'a\\|b'` and changes another: its JSON is read first | not checked on 0.8.0 |
| `_patch_unread_tool_calls` | a tool call cut before its end (no closing tag) or not readable reaches the client as one call with unreadable arguments, instead of an empty answer: the client never runs it, and tells the model | not checked on 0.8.0 |
| `_patch_silent_tool_calls` | a tool call being written sends an empty chunk every 5 seconds, up to the longest call the client runs (`TOOL_CALL_BEAT_CHARS`), so one that never closes still ends as a silence does: upstream keeps its text out of the stream until it is whole, and a model writing a long file in one was stopped after 120 seconds of silence, taken for a hang | not checked on 0.8.0 |
| `_patch_granite_decode_embedding_multiplier` | Granite, dense (`granite`: granite-3.3, 4.1) and MoE (`granitemoe`, reached by search or by link), applies its embedding multiplier while decoding too, not only at prefill (#721) | not fixed in 0.8.0 |
| `_patch_internlm2_output_head_sanitize` | InternLM2 checkpoints load their `output.*` head (#721) | not fixed in 0.8.0 |

`<|end|>` closes the turn of the Phi family (Phi-3, Phi-3-vision, Phi-4-mini-reasoning,
the last two with `<|endoftext|>` as their eos), but gpt-oss (Harmony) closes its
reasoning message with it and writes the answer after. So on a tokenizer that has the
Harmony `<|channel|>` token, `<|end|>` is never added, even when declared the eos. The child logs the stop set it uses (`Stop tokens: [...] (added [...])` in
`logs/mlx-child-<port>.log`). Every patch is version-guarded: when the mlx-vlm internals
it targets have moved, it does not apply, and the child's log records `<patch> did not
apply` instead of shipping the defect silently.

Quants the child cannot make chat at all are hidden by `MLX_Engine.KNOWN_BROKEN`, read by
`BaseEngine.is_runnable` (the catalog row is disabled, a download is refused). An entry
must be the exact link the catalog ships; the lookup ignores case, as Hugging Face
does for repo ids, so a by-link download in another case is refused too. Each entry carries its cause in a comment:
DeepSeek-VL v1 (cv2 excluded from the build, plus two mlx-vlm bugs), the Nemotron-Super
v1 quants, OLMo-2-1B (integer booleans in its `config.json`), internlm2-chat-1.8B (no
`tokenizer.json`, and protobuf is not in the macOS build) and functiongemma (not a
dialogue model).

## Prefix cache (MLX)

The `mlx_vlm.server` child keeps an Automatic Prefix Cache pool, sized from the window at
spawn. It holds **one conversation at a time**; the ownership lives on the engine handle
(`prefix_owner`) and is driven by five `BaseEngine` hooks that are no-ops everywhere but
`MLX_Engine` (the llama.cpp engines write nothing):

| Hook | Called by | MLX behaviour |
|---|---|---|
| `claim_prefix(owner)` | the runner, every turn (`conv:<id>`), after the model is resolved | Same owner: nothing. A freshly spawned child (`<fresh>`, empty pool): records the owner without a reset. Anything else: reset, then record the owner. |
| `on_history_rewritten()` | the compaction middleware, when it rewrote the history | Reset; the owner is kept. |
| `forget_prefix(owner)` | the runner, when a take-back removed a turn from the thread (`AgentRunner.aremove_turn`), outside the generation lock | When `owner` holds the cache: the owner becomes `<dirty>`, so the next claim resets it under the lock (a reset now could overlap another holder's request). No request to the child. |
| `note_stream_abandoned(handle)` | the `abandon_hook` the model factory binds to the handle at build time, called by the chat client when a stream did not end normally and by the runner when a turn, a title or a `/compact` ended abnormally | Sets `abandoned` on the handle the stream was built against, with the time of this abandon. |
| `note_stream_completed(handle, started_at)` | the chat client (`complete_hook`, bound at build time), when a stream ended normally — a call whose preflight rejection was retried and completed included | Clears `abandoned` when it was set before `started_at`, the time taken before the stream's request was sent. |

A reset is `POST /v1/cache/reset` with the child's Bearer key (5 s). A child without a
prefix cache answers `{"enabled": false}`, which counts as success. When the handle is
flagged `abandoned`, a **barrier** goes first: a one-token chat request, the readiness
ping's shape, bounded by the first-chunk ceiling. mlx-vlm's `clear()` pushes every block
back on the free list without guarding against a double push, and a request cancelled
during its last prefill step still releases its blocks after the cancellation. The
barrier's completion proves the cancelled request is settled **only because the child runs
one sequence at a time**: the runner sets `MLX_VLM_MAX_NUM_SEQS=1` in the child's
environment (`_mlx_vlm_server_runner._apply_child_runtime_env`). mlx-vlm's GPU loop admits
new requests before it drains cancellations, and its batch is unbounded by default, so a
wider batch would let the barrier share a step with the cancelled request and finish
first; with one sequence the barrier is admitted only once that request has left the
batch. The cap costs no concurrency — every request to the child is already serialized
behind the generation guard — but it does cost a wait right after an abandon: ANY request
sent then (not only the barrier: the next turn, a title, a summary call) waits for the
cancelled request to leave the batch, typically one prefill step. The same reasoning lets any
request stand for the barrier: a stream whose request was sent after the abandon was flagged
and that completed ran after the cancelled one, so it clears the flag
(`note_stream_completed`) and the next reset sends no barrier. A stream sent before the abandon
proves nothing (it may have been admitted ahead of the cancelled one) and leaves the flag; a
Stop before the first token therefore still puts the barrier before the next reset. A failed barrier or reset is one
WARNING and leaves the owner `<dirty>`, so the next claim retries; it never fails a turn.
Each performed reset logs `Prefix cache reset: reason=<conversation_change|compaction>`.

The reset is blocking HTTP, so it runs in a worker thread through `run_reset_shielded`
(`base_engine.py`), which waits for the thread whatever cancellation arrives: an
`asyncio.shield` loop absorbs a native `task.cancel()`, and an
`anyio.CancelScope(shield=True)` around it stops anyio from re-delivering a client
disconnect at every iteration. A compaction reset runs inside a LangGraph node task; the
runner consumes LangGraph from a child task (`src/agents/isolated_stream.py`) that a client
disconnect reaches as ONE native cancellation and that the runner awaits, shielded, before
leaving the guard — so the node, and the reset it waits on, finish inside the guard. As
defense in depth, the reset's task is also registered as `BaseEngine._pending_reset`, and
the next lock acquirer drains it before doing anything should a holder ever leave the
guard while a reset still runs. A reset that raised is logged once by the task's done
callback and never reaches the next holder.

A model load is the opposite case: it is never awaited shielded. The runner resolves its
model through `run_load_detached` (`base_engine.py`), so a turn, a title or a manual
compaction stopped while the child loads leaves at once and the load finishes in the
background as `BaseEngine._pending_load` (`build_chat_model` takes the model's id and weights
folder as a `ModelRef`, never its database row, which the stopped request's session no longer
holds when the load ends); the next lock acquirer settles it right after the
reset drain (`settle_pending_load`): it waits for a load of its own model (by id or weights
folder), stops a load of another one, and an unload or a delete of the loading model stops it.
The stop is a `threading.Event` the load's worker thread reads through a context variable
(`load_stop_requested`), so only that thread sees it. `CUDA_Engine._prepare_spawn_context`
checks it after each GGUF read (`read_sizing_inputs`, then the tensor table in `_load_facts`).
`BaseChatServerEngine` checks it before stopping the loaded
child, before spawning, at every poll of `_probe_ready` (ahead of the liveness check, so a child
killed by the stop is not an early crash), before the chat-ping, and once more in
`_start_server` after the chat-ping and the properties read, before the atexit handler is
registered; `_start_server` turns any failure that follows a stop into
`ModelLoadCancelledException` after terminating the child, and `get_model_and_tokenizer` then
leaves nothing loaded, so a stopped load never publishes a model. The exception carries no
`engine_code`, so no CUDA remedy is ever offered for a stopped load. Only `llama-server
--list-devices` (at most 10 s, Windows fit paths) runs to its end before the next check. The
maintenance ticks (`_cleanup_tick`, `_pressure_tick`, `CUDA_Engine._contention_tick`) skip their
sample while a load runs (`load_in_progress`) and take the lock with `settle_load=False`: a
tick never waits for a load while holding the lock.

## Memory lifecycle

`BaseEngine` keeps `_model`, `_tokenizer`, `_model_id` and `_last_used` as class
attributes shared across requests. The loaded child is keyed by `llm_id`, but one child
serves one set of weights: when another `llm` row names the same weights folder (a KB
assistant copies its base's `link`, #755), the live child is re-keyed to the asking id
instead of being stopped and respawned — `adopt_loaded_model(llm_id, link)`, called by
the runner at the start of every turn and of a manual compaction (under the generation
lock, before the id-keyed probes: the reload announcements, the `turn_start` brake
sample, the contention check), by `BaseEngine.unload` with the row's link (so the Unload
button works under either sibling's name), and by `get_model_and_tokenizer` (so switching
between a base and its assistant, in a conversation or between Arena panels, never pays a
respawn). The reverse holds too: an id is loaded only while the child runs that row's
weights. A re-bind or a model update points an assistant at another folder and keeps its id;
`serves_other_weights(link)` then answers True, the next turn un-keys the child
(`adopt_loaded_model`) and `get_model_and_tokenizer` replaces it. When the two folders cannot
be compared (no link, a side missing from the disk) the id is trusted, so a healthy child is
never reloaded for a path; the comparison is by device and inode, so a symlink or another case
of the same path is the same folder. Callers outside the generation lock never re-key; they read
`loaded_child_serves(llm_id, link)` (the `/context` gauge) or
`chat_template_caps(llm_id, link)` (the reasoning lever), which answer by id or by
weights — the window and the template capabilities belong to the artifact.
`GET /erudi/llms/loaded` names the model that last used the child; deleting an assistant
whose child is keyed to it re-keys the child to the surviving row sharing the weights
(the base first) instead of stopping it; the child's alias (`erudi-<first id>`) stays
what it was spawned with and is cosmetic. A cleanup monitor started in the FastAPI lifespan
(`core/api.py`, `start_cleanup_task()`) ticks every 30 seconds and unloads the model once
it has been idle for longer than `_max_idle_time` (`base_engine.py`): the Settings idle delay in
seconds, or None for Never, which `_should_cleanup` reads as "never reap". The lifespan applies
`user_settings.idle_unload_minutes` through `set_idle_unload_minutes` to the engine left after
the CUDA-to-CPU swap, before the monitor starts, and the settings PUT applies a change to the
same class at once. At the default five minutes the model goes about 300 to 330 seconds after
its last use; the brake's `reap_idle_s` is that same value (None with Never). A tick that finds nothing to reap returns before the lock, so it
never queues behind a generation; the idle check is repeated under the lock before any reap.
A generation in flight cannot be reaped because the idle tick (`_cleanup_tick`) takes the
same lock as `generation_guard`, through the same `_acquire_generation_lock`: it waits until
the generation releases the lock, by which point `_last_used` has been refreshed to the end
of that generation. On every engine a second monitor, `start_pressure_task()`, takes
the memory brake's idle samples every 60 seconds under the same lock (see
[The memory brake (MLX)](#the-memory-brake-mlx), [(CPU)](#the-memory-brake-cpu) and
[(CUDA)](#the-memory-brake-cuda)); it starts for an engine that overrides `brake_point`, and
on CUDA a child whose window Erudi did not size, or that loaded partly on the GPU, is never
sampled, nor is any child off Windows.

## Embeddings

Embeddings are **not** an engine. The Knowledge Base uses `ChildE5Embeddings`
(`backend/src/ingestion/embeddings.py`), a LangChain `Embeddings` implementation over a
dedicated embedding child process (`backend/src/ingestion/embedder_child.py`) serving
`intfloat/multilingual-e5-small` (384 dimensions): a second `mlx_vlm.server` on Apple Silicon,
the bundled CPU `llama-server --embedding` on Windows and Linux. The `passage: ` and `query: `
prefixes required by the e5 family are applied by `embed_documents` and `embed_query`
respectively and are mandatory. Vectors go to `rag.kb_chunks` through langchain-postgres'
`PGVectorStore`. See the [Knowledge Base guide](../../guides/knowledge_base.md).

## Error handling

Engines raise the structured exceptions from `src.core.exceptions`:

```python
from src.core.exceptions import EngineException, ModelLoadingException, GenerationException

raise ModelLoadingException(f"Failed to load {model_path}", trace=str(e))
```

`EngineException` (`LLM_ENGINE_FAILURE`) covers subprocess and server lifecycle failures,
`ModelLoadingException` covers load failures, and `GenerationException` covers failures
during a stream. See [Exception Handling](../exceptions.md).

## Building llama.cpp

The `llama-server` binary is never committed. `backend/forks/llama-cpp` is a git
submodule tracking `ggml-org/llama.cpp` directly, pinned to a release tag, so a
fresh clone needs:

```bash
git submodule update --init --recursive
```

A clone made before the submodule moved to upstream still has the old remote
recorded, and needs one extra command first:

```bash
git submodule sync --recursive
```

Bumping the pin is `git -C backend/forks/llama-cpp fetch --tags`, checking out
the tag, and committing the new pointer. Nothing is patched on top of upstream:
the build scripts pass every option they need on the cmake command line.

Then build for your platform, from the repository root:

```bash
# macOS Apple Silicon (local CPU engine, development convenience)
bash scripts/dev/backend/build-llamacpp-cpu-macos-silicon.sh

# Linux
bash scripts/dev/backend/build-llamacpp-cpu-linux.sh
bash scripts/dev/backend/build-llamacpp-cuda-linux.sh
```

```powershell
# Windows
.\scripts\dev\backend\build-llamacpp-cpu-win.ps1
.\scripts\dev\backend\build-llamacpp-cuda-win.ps1
```

The shipped CPU and CUDA engines target **Windows and Linux**. On macOS the shipped
engine is MLX; the macOS CPU build exists so the llama.cpp path can be exercised locally
on a Mac, not as a distribution target.

### What the macOS Apple Silicon script does

`scripts/dev/backend/build-llamacpp-cpu-macos-silicon.sh`:

1. Checks the toolchain (`clang` from the Xcode Command Line Tools, `curl`, `tar`).
2. Installs `cmake` into `backend/venv` — no global or Homebrew install.
3. Offers to delete a previous `backend/forks/llama-cpp/build-cpu` and
   `backend/artifacts/llama-cpp/cpu`.
4. Configures CMake for an arm64 CPU-only build. It deliberately does **not** set
   `CMAKE_OSX_ARCHITECTURES`, letting it default to the host arm64:

   | Flag | Why |
   |---|---|
   | `GGML_CPU=ON`, `GGML_NATIVE=ON` | let ggml pick the Apple M-series optimized kernels |
   | `LLAMA_USE_PREBUILT_UI=OFF` | no web UI is embedded: the engines run `llama-server --no-webui`, and the build never downloads llama.cpp's unpinned "latest" UI (every build script sets it) |
   | `GGML_ACCELERATE=ON` | link Apple's Accelerate framework for BLAS |
   | `GGML_BLAS=OFF` | no third-party BLAS |
   | `GGML_OPENMP=OFF` | AppleClang ships no libomp; skips a slow probe |
   | `GGML_METAL=OFF` | the CPU engine must not call Metal |
   | `GGML_CUDA/HIP/VULKAN/SYCL/RPC/WEBGPU=OFF` | CPU backend only |
   | `BUILD_SHARED_LIBS=ON` with `CMAKE_INSTALL_RPATH=@executable_path/../lib` | keeps the install tree self-contained |

5. Builds into `backend/forks/llama-cpp/build-cpu/` and installs into
   `backend/artifacts/llama-cpp/cpu/`.

Verify the result:

```bash
backend/artifacts/llama-cpp/cpu/bin/llama-cli -h
```

The other scripts follow the same shape with their platform's toolchain and flags.

### Build outputs are never committed

`backend/forks/llama-cpp/build-*/` and `backend/artifacts/llama-cpp/` are git-ignored.
Build outputs are environment-specific; CI rebuilds them per OS and bundles only the
artifact matching the target.

## Testing

Engine tests mock the child process rather than loading real models:

```bash
cd backend && pytest tests/test_engines.py -x
cd backend && pytest tests/ -m mlx_only      # MLX integration, Apple Silicon only
```

### Inference-mock seams

The end-to-end suite drives the packaged app without a model: a smoke build replaces the
inference and embedding children, the published model catalog and the system's credential store
with test doubles at five call sites, and keeps
everything around them real (port pick, probes, SSE parser, generation lock, persistence).
Each call site imports `src.seams` only inside `if smoke_build_enabled():`, the lock
compiled into the PYZ (`src/core/build_flags.py`, fail-closed); a release build keeps the
lock closed and carries no module of `src.seams` (see `BUILD.md`, "Smoke builds and release
builds").

| Variable | Call site | Effect |
|---|---|---|
| `ERUDI_MOCK_INFERENCE_ARGV` | `BaseLlamaCppEngine._spawn_program` | a JSON array replacing `[llama-server]` for the chat child, and for its `--list-devices` run on Windows (`CUDA_Engine._correct_fit_margin`); the binary is never looked up, and the rest of the argv is `_full_spawn_argv`'s, security flags included |
| `ERUDI_MOCK_MLX_SERVER` | `_mlx_vlm_server_runner._import_mlx_vlm_server_main` | the file `runpy` runs in the MLX chat child in place of `mlx_vlm.server`, after the stdio capture, the parent watch, the buffer-cache bound, the runtime environment and the in-child patches |
| `ERUDI_MOCK_MLX_EMBEDDER` | same, for an argv carrying `--embedding-model` | the file the MLX embedding child runs |
| `ERUDI_MOCK_EMBEDDER_ARGV` | `llama_embedder._server_command` | a JSON array replacing `[llama-server]` for the embedding child on Windows and Linux |
| `ERUDI_MOCK_CATALOG_URL` | `catalog_refresh.arm_catalog_seam`, before the boot reads its catalog | the address the [catalog refresh](../catalog-publication.md#how-the-app-reads-it) reads, `http://127.0.0.1:<port>/<path>` only (anything else fails the start); the test key of `src/seams/catalog.py` becomes the only one trusted |
| `ERUDI_MOCK_KEYRING` | `secret_store._choose`, at each call | the absolute path of a JSON file that holds the secrets, in plain text, in place of the [system's credential store](../../architecture.md#secrets) |

The MLX double gets the real argv (its `argv[0]` is the script's path), then the runner's
parameters as `--erudi-apc-num-blocks`, `--erudi-token-queue-timeout-s` and
`--erudi-watch-parent` (each left out when it is `None`), flags the real server never
sees. In the child the seam reports through `child_warning` only, into the child's
captured log. A llama prefix that is not a non-empty JSON array of non-empty strings fails
the spawn with an `EngineException` naming the variable.

The doubles are test tooling outside the backend. `tools/inference-mock/mock_server.py`
serves the first three variables: its mode follows the argv (`-m`: llama, `--model`: mlx,
`--embedding-model`: mlx-embeddings, `--list-devices` alone: the device list the CUDA
engine reads), and any flag the real spawn does not pass exits 2, so a change to a spawn
argv fails the mock's tests in the same pull request. What a turn answers is scripted by
`[MOCK:...]` directives in the user's message, read from the last `user` message that
carries one; holds stop a turn until the test releases it through
`ERUDI_MOCK_CONTROL_DIR`. `tools/inference-mock/README.md` documents the directives, the
reading rule, the holds and the GGUF/MLX fixture builders. The Windows/Linux embedding
double (`ERUDI_MOCK_EMBEDDER_ARGV`) is `backend/tests/fixtures/fake_llama_embedding_server.py`.
Both are held to the engine wire contract (`backend/tests/fixtures/wire_contract.json`,
generated from the spawn code, the chat client and the response parsers), and so is the
real `llama-server` on backend-ci's ubuntu leg: see
[Contracts and registries](../contracts.md#engine-wire-contract).

An armed seam (lock open, its variable set) needs `ERUDI_DATA_ROOT`: without it the seam
refuses, logs `inference mock refused: ERUDI_DATA_ROOT is not set, ignoring <variable>`,
and the real path runs. At boot the lifespan logs `inference mock active: <variables>`
(WARNING) when a seam is armed, `seam variable set but seam inactive: <variables>` (INFO)
when a variable is set while the lock is closed, and nothing when none is set
(`build_flags.seam_startup_record`). `tests/test_inference_seams.py` covers each call site
with the lock open and closed, and guards that every import of `src.seams` sits behind the
lock.

## See also

- [Architecture](../../architecture.md) — how engines fit into the backend
- [Engines Reference](../../reference/engines.md) — API documentation
- [Hardware guide](../../guides/hardware.md) — detection and performance scores
- [Backend Launcher](../../guides/backend-run.md) — ports and lifecycle events
