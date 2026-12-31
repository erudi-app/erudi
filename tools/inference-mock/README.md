# Inference mock

Test tooling for the end-to-end suite that drives the packaged app without a
model (`frontend/e2e/`; its README says how the app is started with the mocks). `mock_server.py` stands in for the inference children (`llama-server`,
`mlx_vlm.server`, the MLX embedding child); the two `make_fixture_*.py`
builders generate the tiny models the suites install. Nothing here ships in a
release.

The mock replaces the child process only. The backend, the engine, the port
pick, the two-stage probe, the SSE parser, the generation lock, persistence,
Electron and the renderer all run for real. The backend starts the mock
through its seams, which a release build does not carry
(`docs/dev/architecture/engines.md`, "Inference-mock seams").

| File | What it is |
|---|---|
| `mock_server.py` | the mock: llama, mlx and mlx-embeddings modes, `--list-devices` |
| `make_fixture_gguf.py` | four GGUF model folders (`template`, `no-template`, `mistral`, `vision`) |
| `make_fixture_mlx.py` | an MLX model snapshot (`text`, `vision`, `one-image`, `mistral`) |
| `CONTRACT` | the hash of the engine wire contract the mock implements |
| `hf_mock_server.py` | the Hugging Face mock: the Hub surface the app downloads from, served from these fixtures ([below](#the-hugging-face-mock)) |
| `provider_mock_server.py` | a provider of cloud models, in both protocols ([below](#the-provider-double)) |

Every file here uses the standard library only. A smoke build's MLX child runs
`mock_server.py` from the checkout with `runpy`, so the frozen backend
hidden-imports what this file imports (`backend/pyi_build_flags.py`,
`mock_sources`). Tests: `backend/tests/test_inference_mock.py`,
`backend/tests/test_inference_fixtures.py` and the contract suites of
`backend/tests/contract/`.

## Starting it

The seam variables (`backend/.env.example`) tell the backend what to start.
They are read in a source tree and in smoke builds, and an armed seam also
needs `ERUDI_DATA_ROOT`.

| Variable | Value | Mode |
|---|---|---|
| `ERUDI_MOCK_INFERENCE_ARGV` | `["<python>", "<repo>/tools/inference-mock/mock_server.py"]` | llama (CPU and CUDA engines) |
| `ERUDI_MOCK_MLX_SERVER` | `<repo>/tools/inference-mock/mock_server.py` | mlx (macOS chat child) |
| `ERUDI_MOCK_MLX_EMBEDDER` | `<repo>/tools/inference-mock/mock_server.py` | mlx-embeddings (macOS knowledge-base child) |
| `ERUDI_MOCK_EMBEDDER_ARGV` | `["<python>", "<repo>/backend/tests/fixtures/fake_llama_embedding_server.py"]` | the Windows/Linux embedding double (not this file) |
| `ERUDI_MOCK_CATALOG_URL` | `http://127.0.0.1:<port>/catalog` | the Hugging Face mock, for the published model catalog |
| `ERUDI_MOCK_KEYRING` | `<absolute path>.json` | no double: the file that holds the secrets in place of the system's credential store |
| `ERUDI_MOCK_CONTROL_DIR` | a directory | read by the mock alone: holds and journal |

The `<python>` of the two JSON arrays must have `tokenizers` installed if the
embedding double runs (the backend's venv does). The mock itself needs nothing
beyond the standard library.

A local run of the backend from source, with the chat child mocked:

```bash
cd backend && source venv/bin/activate
export ERUDI_DATA_ROOT=/tmp/erudi-mock-root
export ERUDI_MOCK_CONTROL_DIR=/tmp/erudi-mock-control
export ERUDI_MOCK_INFERENCE_ARGV="[\"$(which python)\", \"$(cd .. && pwd)/tools/inference-mock/mock_server.py\"]"
python run.py --port 27182
```

The mock on its own, against a generated fixture:

```bash
python tools/inference-mock/make_fixture_gguf.py /tmp/fixtures template
python tools/inference-mock/mock_server.py -m /tmp/fixtures/template/erudi-fixture-template-f16.gguf \
  --port 8080 --api-key secret --no-slots --no-webui
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Authorization: Bearer secret' \
  -d '{"stream": true, "messages": [{"role": "user", "content": "hi [MOCK:tokens=3]"}]}'
```

## Modes and the argv

The mode comes from the argv the seam passes on, which is the argv the real
server would get. Any flag the mode does not list exits 2, so a change to the
real spawn argv fails the mock's tests and the end-to-end run in the same pull
request. A flag given twice, a missing `--port`, a non-integer value or a host
other than `127.0.0.1` also exit 2, and so does an argv without what every
real spawn passes: `--api-key` in every mode, `--no-slots` and `--no-webui` in
llama mode.

| Mode | Chosen by | Flags it accepts | Built by |
|---|---|---|---|
| llama | `-m` | `-m --host --port --alias -c -ngl -fitt --jinja --mmproj --api-key --no-slots --no-webui -np --cache-ram --no-cache-idle-slots` | `BaseLlamaCppEngine._full_spawn_argv` |
| mlx | `--model` | `--model --host --port --log-level --enable-thinking --prefill-step-size --max-kv-size --api-key` and the runner's `--erudi-apc-num-blocks --erudi-token-queue-timeout-s --erudi-watch-parent` | `MLX_Engine._spawn_child`, `src/seams/mlx.py` |
| mlx-embeddings | `--embedding-model` | `--embedding-model --host --port --log-level --api-key` and the runner's `--erudi-watch-parent` | `mlx_embedder.spawn` |
| list-devices | `--list-devices`, alone | none | `CUDA_Engine._correct_fit_margin` (Windows) |

`--list-devices` prints llama-server's device list with one CUDA device
(`CUDA0: Erudi inference mock (8192 MiB, 8192 MiB free)`) and exits 0: under the
CUDA seam on Windows the engine runs it before every spawn whose layers fit
places.

The mock's own options are accepted in every mode. Through the seams only the
llama prefix can carry them:

| Option | Default | Effect |
|---|---|---|
| `--mock-loading-ms N` | 0 | llama mode answers 503 `Loading model` on every route for N ms after the start, as llama-server does while it loads |
| `--mock-hold-timeout-s S` | 90 | how long an unreleased hold waits before it cuts the connection |

Exit codes: 0 after SIGINT (the llama engines' polite stop; SIGTERM ends it
by the signal), 1 when the model the argv names cannot load (`-m` not a GGUF,
`--model` not a folder), as the real server fails, and 2 on an argv it does
not accept.

## Endpoints

| | llama | mlx | mlx-embeddings |
|---|---|---|---|
| `GET /health` | public | key required | key required |
| `POST /v1/chat/completions` | SSE or JSON | SSE or JSON; `model` required | |
| `GET /props` | window, template, template caps | | |
| `GET`/`PATCH /v1/settings` | | `max_kv_size` (`current`, `applied`) | |
| `POST /v1/cache/reset` | | 200 | |
| `POST /v1/embeddings` | | | `model` required |
| anything else | 404 | 404 | 404 |

The key is the `--api-key` of the argv, sent as `Authorization: Bearer <key>`;
without it the answer is 401. The argv requires a key, and a server without
one accepts no request at all.

`/v1/chat/completions` serves one request at a time, like llama-server with
`-np 1` and like mlx_vlm: a second request waits until the first has ended,
however it ended (answered, held then released, cut, or abandoned by its
client). A request whose client leaves while it waits is dropped. `/health`,
`/props` and the mlx control routes answer meanwhile.

`/props` reports `n_ctx` as llama-server allocates it: `-c` rounded up to a
multiple of 256, or the GGUF's trained window when no `-c` was passed. Its
`chat_template` is the GGUF's own (ChatML when it has none), and
`chat_template_caps` is read from the template's text.

The streams use HTTP/1.1 chunked transfer, as both real servers do, so a
connection cut before the last chunk is an error for the client, never a
normal end. A stream opens with an assistant `role` delta whose `content` is
`null`, as llama-server's does, and ends with a
`finish_reason` chunk (`stop` or `tool_calls`), the `usage` chunk when the
request asked for it (`stream_options.include_usage`), and `data: [DONE]`.
Reasoning streams in `delta.reasoning_content` (llama) or in both
`delta.reasoning_content` and `delta.reasoning` (mlx).

mlx-embeddings serves `backend/tests/fixtures/e5_reference_vectors.json`, the
vectors recorded from the real MLX child, for the texts it holds, and the
embedding double's deterministic vector otherwise. An input over e5's 512
tokens (specials included) fails the whole request with a 500. The real
`mlx_vlm` behaviour for such an input was never measured, and Erudi bounds
every input first.

## Directives

A spec scripts each turn in the text of the user's message:

```
[MOCK:name]
[MOCK:name=value]
```

A message may carry several directives, each name at most once. They stay in
the text the user sees: the mock reads them, nothing strips them.

| Directive | Effect |
|---|---|
| `[MOCK:tokens=N]` | the answer is N tokens: `tok1 tok2 ... tokN`, one SSE chunk each (default 8) |
| `[MOCK:delay=Nms]` | N milliseconds before each chunk |
| `[MOCK:think]` | streams a reasoning (`Mock reasoning before the answer.`, 5 chunks) before the answer |
| `[MOCK:error=oom]` | HTTP 500 `out of memory` before any stream; the real servers have no equivalent |
| `[MOCK:error=overflow]` | llama mode: HTTP 400 with llama-server's `exceed_context_size_error` (`{"error": {"code", "message", "type", "n_prompt_tokens", "n_ctx"}}`), `n_ctx` the window of `/props`, `n_prompt_tokens` the request's `usage` prompt or one past the window; mlx mode answers 400 (mlx_vlm reports an overflow as a text detail, which the mock does not reproduce) |
| `[MOCK:tool=<name>]` | the first hop calls tool `<name>`, which must be among the request's `tools` |
| `[MOCK:tool-hold=<token>]` | holds the tool hop on `<token>`, then calls `calculator` (or the `tool=` tool) |
| `[MOCK:narrate]` | the tool hop (`tool=` or `tool-hold=`, one of them required) writes `Mock narration before the call.` as content, 5 chunks, before its call: a model that says something before it calls a tool |
| `[MOCK:tool-loop]` | the tool hop (`tool=` or `tool-hold=`, one of them required) writes its call again and again, each under a new index, until the client leaves: a model that cannot stop calling |
| `[MOCK:answer-hold=<token>]` | holds the text hop on `<token>`, and every later text hop whose carrier is the same message |
| `[MOCK:echo-history]` | the answer is the request itself, serialized (below) |
| `[MOCK:echo-summary]` | a compaction whose pool holds this directive (written by the user, not echoed in an earlier summary) answers with the pool itself (its transcript names each image `[image N]` on its message's line), then each image part written `<image_url>` on its own line, in the order sent; no effect on a chat request |

An unknown name, a missing or malformed value, a repeated name, a tool the
request does not offer, or the same token for `tool-hold` and `answer-hold`
answers HTTP 400 naming the problem. A token is `[A-Za-z0-9_-]+`.

### The reading rule

The turn's message (the carrier) is the last `user` message of the request
that carries a `[MOCK:` directive. Only the request's body is read; the mock
keeps nothing between requests.

The rule follows a convention of the specs: **every user message a spec sends
carries at least one directive, except a message sent while the model answers
(a slipped message), which never carries one.** The structure alone cannot
tell a new turn that starts after a tool step (sent after a take-back, an edit
or a regenerate) from a hop that follows a slipped message. The directive can.

| Request | Carrier |
|---|---|
| `[q1, a(tool call), tool, q2⟨directive⟩]` | q2 |
| `[q1, a(tool call), tool, G]` (G slipped) | q1 |
| `[q1, a(tool call), tool, a"", G]` | q1 |
| `[q1, a(tool call), tool, G, a1, q2⟨directive⟩]` | q2 |
| `[q1, a(tool call), tool, a(interrupted), q2⟨directive⟩]` | q2 |

Directives are found by substring in the carrier's text (the text parts of a
multimodal message), so a knowledge-base block merged into the message or a
system prompt folded into it changes nothing. The summary a compaction leaves
in the history (a `user` message holding `Here is a summary of the
conversation to date:`) is never a carrier, and the note the backend adds
after a slipped message (from `[You have not answered my earlier messages
yet.`), which quotes the turn's messages, is never read. A request with no carrier gets the
default answer.

Three requests are recognised by their shape and never read for directives:

| Request | Recognised by | Answer |
|---|---|---|
| readiness ping, MLX barrier | `max_tokens: 1` and the one message `{"role": "user", "content": "ping"}`, exactly what `_probe_ready` and `_send_barrier` send | `ok` |
| title | one user message holding a title template's first line | `Mock Title` |
| compaction | one user message holding the summary template's first sentence (a string, or the text and image parts of a summary that reads images) | the pool with `[echo-summary]`, else a summary listing each line of the pool |

A chat turn whose output budget happens to be one token is still a turn.
`backend/tests/test_inference_mock.py` builds the ping, the barrier, the title
and the compaction prompts with the backend's own code.

An answer that reproduces the request (`echo-history`, `echo-summary`, the
default summary) writes every directive inert, as `[mock:...]`. An echo then
never scripts a later request: a directive a previous summary echoed is not a
directive in the next compaction's pool, and an echoed `[MOCK:echo-summary]`
does not outlive its compaction.

### Arity, without state

* A tool hop (`tool=` or `tool-hold`) is answered while no `tool` message
  follows the carrier in the request. Once one does, the hop answers in text.
  One tool call per turn.
* `answer-hold` holds the text hop only, never a tool hop, and it re-arms on
  every later text hop with the same carrier. A message slipped in after the
  answer (no directive) leaves the carrier unchanged, so the hop that answers
  it holds on the same token again: a spec releases each one.
* `error=oom` and `error=overflow` fail every request whose carrier carries them. Once a later
  message carries a directive, the old one is inert.
* The same request always gets the same answer: a regenerate replays its tool
  call (same id) and its holds.

A tool call's id is nine alphanumeric characters (the strict templates'
rule), derived from the request. Its arguments come from the tool's schema:
`expression` gets `6*7`, every other string the user's words (the paragraph
holding the directive, without the directives), numbers `1`, booleans `true`.
So `[MOCK:tool=bash]` runs the user's words as the shell's command:
`rm notes.txt [MOCK:tool=bash]` calls `bash` with `{"command": "rm notes.txt"}`,
which the backend runs for real (bashkit, on a mirror of the conversation's work
folder: `frontend/e2e/shell.spec.js`).

### Holds and the control directory

A hold stops a turn at a known point until the test lets it go.
`ERUDI_MOCK_CONTROL_DIR` names the directory both sides share. A hold without
it answers HTTP 500.

1. The mock sends the SSE headers and writes `held-<token>`: JSON with
   `pid`, `token` and `request`, an id that is new for every hold.
2. The test waits for `held-<token>` with a `request` it has not seen yet (a
   replayed token, after a regenerate, writes a new id: the test compares it,
   so an old hold is never mistaken for the new one), sends what it needs to
   send while the turn is held, and waits for each message to be mirrored by
   the app.
3. The test writes `release-<token>`. The mock consumes it (deletes it),
   removes `held-<token>` and streams the hop.

A hold ends in one of three ways:

* released: the hop streams;
* the client closed the connection (a Stop): `held-<token>` is removed and
  nothing is streamed. The mock polls the socket for an EOF while it holds and
  between chunks;
* timeout (90 s, `--mock-hold-timeout-s`): `held-<token>` is removed and the
  connection is reset. The headers are already sent, so the client reads a
  truncated stream (`httpx.ReadError`) and the turn ends in error: the user
  sees the generic error turn, and the backend log has one ERROR
  `Agent streaming failed: llm=<id> (<name>), thread_id=<id>` with that
  traceback, which a spec letting a hold expire allowlists. The 90 s stay well
  below Erudi's first-chunk watchdog floor (120 s, `FIRST_CHUNK_FLOOR_S`,
  counted from before the request), so a forgotten hold never ends as the
  watchdog's timeout turn instead; a test pins the margin.

On entry a hold deletes a `release-<token>` left from an earlier hold, so only
a release written after `held-<token>` frees it. A chat mock that starts
deletes every `held-*` and `release-*` file: a restarted mock holds nothing.
`held-<token>` is written whole (a temporary file renamed onto it). On Windows
a rename or a delete refused with `PermissionError` while the other side has
the file open is retried, 40 times 25 ms.

### The journal

With `ERUDI_MOCK_CONTROL_DIR` set, each mock process appends NDJSON records to
`journal-<mode>-<pid>.ndjson` in it, each in one write. A reader may find a
last line the mock is still writing, and skips it. Each record has `t` and
`event`:

| `event` | Fields |
|---|---|
| `spawn` | `mode`, `pid`, `port`, `argv` (the `--api-key` value replaced by `<redacted>`) |
| `request` | `path`, `body`, `plan` (`ping`, `title`, `summary`, `text`, `tool_call`, `error`, `oom`, `overflow`), `hold` |
| `response` | `plan`, `status`, and `text` or `message` |
| `hold` | `token`, `request`, `state` (`held`, `released`, `closed`, `timeout`) |
| `client_closed` | `plan`: the client closed the connection mid-stream (`queued`: while it waited for its turn) |
| `client_disconnected` | `cause`: a write found the connection gone |
| `handler_error` | `cause`: any other failure of the mock (its traceback goes to stderr) |
| `settings`, `cache_reset`, `embeddings` | the mlx routes |

Request bodies carry no key: the key travels in a header, which is never
written.

### `echo-history`

The answer is one line per message of the request, after a header and the
tool names:

```
[echo-history]
tools: calculator
#0 system: "be brief"
#1 user: "q1"
#2 assistant: "" tool_call=calculator {"expression": "6*7"} id=AbCdEf123
#3 tool id=AbCdEf123: "42"
#4 user: "q2 [mock:echo-history]"
```

Content is JSON-quoted, so a newline stays on its line. A multimodal message
shows its text parts quoted and its other parts as `<type>` (an image part
`<image_url>`), joined by ` + `.

### `usage`

Deterministic: the prompt counts `ceil(chars / 4) + 4` per message (its text)
plus `ceil(chars / 4)` of the JSON tool schemas, plus each image at the served
model's formula: in llama mode with a Qwen-VL projector (`--mmproj` whose
`clip.projector_type` is `qwen2vl_merger`, `qwen2.5vl_merger` or
`qwen3vl_merger`), llama.cpp's Qwen count on the size the image's PNG or JPEG
header gives (`ImageModel.tokens`: the image resized to a multiple of the patch
size times the merge size, 8 to 4096 cells, held to the backend's
`image_tokens.rule_from_mmproj` by `test_inference_mock.py`); any other model,
or an image of another format, counts 0. The completion counts the chunks
streamed (answer and reasoning), or `ceil(chars / 4)` of a tool call's name
and arguments.

### Images on a model that reads one image

In mlx mode, a snapshot whose `config.json` `model_type` is one mlx-vlm serves
one image per request (`SINGLE_IMAGE_MODEL_TYPES`, held to the installed
mlx-vlm's `SINGLE_IMAGE_ONLY_MODELS` by `test_inference_mock.py` where mlx-vlm
is installed) answers a request carrying more than one image part with
mlx-vlm's own 400: `Model <type> does not support multi-image chat. Please
only use 1 image.`

## Fixtures

```bash
python tools/inference-mock/make_fixture_gguf.py <out-dir> [variant ...]
python tools/inference-mock/make_fixture_mlx.py <out-dir> [text|vision|one-image|mistral]
```

Both write the same bytes on every run and every OS. Each model is under 1 MB
and its weights are zeros. The GGUF tensors are float16 (`general.file_type`
1) and the files say so (`-f16.gguf`): the download's file pick
(`pick_best_gguf`) knows `f16` and selects it without a warning.

| Fixture | Folder | Erudi reads it as |
|---|---|---|
| GGUF `template` | `erudi-fixture-template-f16.gguf`, Qwen2.5 (ChatML) template | tools and wire tools on, not strict, no vision |
| GGUF `no-template` | no `tokenizer.chat_template` | tools off |
| GGUF `mistral` | the Mistral v0.3 template | tools on; strict alternation (the runner inserts an empty assistant message between two user messages); tool-call ids of 9 characters |
| GGUF `vision` | the `template` model and `mmproj-erudi-fixture-vision-f16.gguf` (a `clip` GGUF: projector type `qwen2vl_merger`, patch size 14) | tools on, vision on; an image costs llama.cpp's Qwen2-VL count (one token per 28 x 28 cell, 8 to 4096), the family `gguf:qwen2vl_merger:grid:28:8:4096` |
| MLX `text` | `config.json`, `tokenizer.json`, `tokenizer_config.json`, `model.safetensors`, `README.md` | trained window 4096, tools on, mlx-vlm parser `json_tools`, no vision |
| MLX `vision` | the same snapshot, its `config.json` a Qwen2-VL (`model_type: qwen2_vl`, a `vision_config` with 14-pixel patches merged 2 x 2) | as `text`, vision on, every image of a request; an image costs what the GGUF `vision` projector's does (one token per 28 x 28 cell) |
| MLX `one-image` | the same snapshot, its `config.json` a LLaVA 1.6 (`model_type: llava_next`, a `vision_config` whose 4 heads divide its width, as the real config class requires) | as `text`, vision on; mlx-vlm serves it one image per request, so Erudi sends it the last image only and the mock refuses a second |
| MLX `mistral` | a `mistral` snapshot whose `tokenizer_config.json` carries the GGUF `mistral` template, its vocabulary the Mistral special tokens | tools on, mlx-vlm parser `mistral`; strict alternation and 9-character tool-call ids, as the GGUF `mistral` |

`make_fixture_mlx.build(out_dir, variant, size)` pads the weights to exactly
`size` bytes with one more zero tensor (`erudi.padding`), so the file stays a
valid safetensors: the slow MLX repository below.

Each GGUF is a `qwen2` header: 2 blocks, a 4096-token trained window, 64-wide
embeddings and 4 heads (2 KV heads). The CPU engine sizes its window from that
header and `/props` reports 4096. The projector's `clip.*` metadata picks the
image formula: `clip.projector_type` and `clip.vision.patch_size`.

## The Hugging Face mock

`hf_mock_server.py` stands in for the Hugging Face Hub. The end-to-end
launcher (`scripts/ci/launch_packaged_app.py --e2e`) starts one per app and
points `HF_ENDPOINT` at it: `huggingface_hub` reads that variable at import
(`constants.ENDPOINT`, the default of `HfApi` and `HfFileSystem`), so the
search, the model download, its cancel, the sampling hints and the macOS e5
snapshot all reach this server and nothing reaches the internet
(`backend/tests/test_hf_endpoint.py` runs each of those entry points in a fresh
interpreter with every non-loopback name resolution refused).

```bash
python tools/inference-mock/hf_mock_server.py --fixtures-dir /tmp/hf-fixtures \
  --port 0 --port-file /tmp/hf-port
```

| Option | Default | Effect |
|---|---|---|
| `--fixtures-dir DIR` | required | where the repositories are built at start |
| `--port N` | 0 | 0 binds a free port |
| `--port-file F` | | receives the port, written whole once the server listens |
| `--page-size N` | 50 | items per page of the search and the tree listing (`Link` to the next) |
| `--rate-limited-requests N` | 1 | how many GETs of the rate-limited weights answer 429 first |
| `--hold-timeout-s S` | 90 | how long a held transfer waits before its connection is cut |

An unknown flag exits 2.

### Repositories

Built at start from the fixture builders of this folder, deterministic: the
same bytes and the same 40-hex commit id on every run and every OS. Each GGUF
repository also holds a `README.md` card and a `.gitattributes`, as real ones
do.

| Repository | Holds | Behaviour |
|---|---|---|
| `erudi-e2e/Erudi-Fixture-Template-GGUF` | the `template` GGUF: the reference model the provisioning helper installs | |
| `erudi-e2e/Erudi-Fixture-Vision-GGUF` | the `vision` GGUF and its projector | |
| `erudi-e2e/Erudi-Fixture-NoTemplate-GGUF`, `-Mistral-GGUF` | the `no-template` and `mistral` GGUFs | |
| `erudi-e2e/Erudi-Fixture-RateLimited-GGUF` | the `template` model | the first `--rate-limited-requests` GETs of its weights on `/resolve` answer 429 (`Retry-After: 1`, `RateLimit: "resolvers";r=0;t=1`), then they are served |
| `erudi-e2e/Erudi-Fixture-Slow-GGUF` | the `template` model padded with zeros to 12 MiB | the first range of a transfer of its weights that does not start at byte 0 holds on the token `hf-slow` |
| `erudi-e2e/Erudi-Fixture-MLX` | the MLX `text` snapshot: the MLX engine's reference model | |
| `erudi-e2e/Erudi-Fixture-Vision-MLX` | the `vision` MLX snapshot | |
| `erudi-e2e/Erudi-Fixture-OneImage-MLX` | the `one-image` MLX snapshot | |
| `erudi-e2e/Erudi-Fixture-Mistral-MLX` | the `mistral` MLX snapshot | |
| `erudi-e2e/Erudi-Fixture-RateLimited-MLX` | the `text` snapshot | as `Erudi-Fixture-RateLimited-GGUF`, on its `model.safetensors` |
| `erudi-e2e/Erudi-Fixture-Slow-MLX` | the `text` snapshot, its weights padded to 12 MiB | as `Erudi-Fixture-Slow-GGUF`, on its `model.safetensors` |
| `intfloat/multilingual-e5-small` | a fake e5 snapshot: the seven files `embedding_model.REQUIRED_FILES` lists, small and recognisably fake | |

The slow model is three of fsspec's 4 MiB reads: the download reads its first
range (9 MiB, two reads, progress counted) and holds on the second, so a spec
sees a download in progress with a percentage between 0 and 100 and can
cancel it there. Its hold is the inference mock's protocol
([Holds and the control directory](#holds-and-the-control-directory)):
`held-hf-slow` written, `release-hf-slow` consumed; a client that leaves ends
the hold (`closed`), and the timeout cuts the connection.

* A transfer holds once: a range from byte 0 starts a transfer, its first
  range past byte 0 holds, any other range of it is served at once, and
  nothing holds after the release until the next transfer starts.
* While held, the answer's headers go out at once and one byte of the range
  every 2 s (`TRICKLE_INTERVAL_S`), the last byte waiting for the release:
  `huggingface_hub`'s 10 s read timeout never fires during a hold, however
  long a spec takes to release it.
* A hold that ends because its client left (a retry is coming) leaves a
  release written meanwhile in place: the retry of that range takes it. Any
  other hold deletes a release left from an earlier one on entry.

### Routes

| Route | Answer |
|---|---|
| `GET /api/models` | the search: `filter` (a tag, or the library), `search` (every word a substring of the id), `sort` (`downloads`, `likes`), `limit`, `expand`; `Link`-paginated with a `cursor` |
| `GET /api/models/<repo>[/revision/<rev>]` | the repository: every property, `siblings` with `blobId`, `size` and `lfs` under `blobs=true`, only `_id`, `id` and the expanded ones under `expand` |
| `GET /api/models/<repo>/tree/<rev>[/<path>]` | the listing (`recursive`), directories included, `Link`-paginated |
| `POST /api/models/<repo>/paths-info/<rev>` | the entries of the form's `paths` that exist |
| `GET /api/agent-harnesses` | an empty registry (`huggingface_hub` fetches it to name a coding agent) |
| `GET`/`HEAD /<repo>/resolve/<rev>/<path>` | 302 to `/cdn/<repo>/<sha256>` for an LFS file (`.gguf`, `.safetensors`, `.bin`, `.model`), 307 to `/api/resolve-cache/models/<repo>/<commit>/<path>` for any other, with `X-Repo-Commit`, `X-Linked-Etag`, `X-Linked-Size`, `Accept-Ranges` |
| `GET`/`HEAD /cdn/...`, `/api/resolve-cache/...` | the bytes, with `ETag`, `Content-Length` and a single `Range` (206 and `Content-Range`, 416 when unsatisfiable) |
| `GET /catalog/<file>` | not the Hub's: the GitHub release `catalog`, which the backend reads here under `ERUDI_MOCK_CATALOG_URL`. The file of that name in `<control dir>/catalog/`, or a 404 while a test published nothing; `publishCatalog` (`frontend/e2e/helpers/catalog.js`) signs one with the test key |

A revision is `main` or the commit. The Hub's errors: an unknown repository
is a 401 `Invalid username or password.`, an unknown revision a 404
`RevisionNotFound`, a missing file a 404 `EntryNotFound` with
`X-Repo-Commit`. Any other route is a 404 and an `unknown_route` journal
record: a request the mock does not serve is a gap the run must show.

Where it differs from the Hub, on purpose:

* its CDN is on its own host, so `huggingface_hub`'s HEAD follows an LFS
  redirect (on the Hub it stops at the 302, the CDN being another host) and
  the CDN route answers the same `X-Repo-Commit`, `X-Linked-*` headers;
* an unknown repository also carries `X-Error-Code: RepoNotFound`:
  `huggingface_hub` maps the Hub's bare 401 to `RepositoryNotFoundError` by
  matching an `https` URL, which a plain-`http` mock cannot;
* its 429 follows `huggingface_hub`'s parser (the Hub cannot be made to
  rate-limit on demand, so this one shape is not compared).

### Journal

With `ERUDI_MOCK_CONTROL_DIR` set, `journal-hf-<pid>.ndjson` in it holds one
record per event, each with `t`, `mock: "hf"` and `event`: `start` (`pid`,
`port`, each repository's commit), `request` (`method`, `path`, `query`,
`range`, `status`), `hold` (`token`, `request`, `state`: `held`, `released`,
`closed`, `timeout`), `unknown_route`, `client_disconnected`,
`handler_error`. Of the request headers only `Range` is recorded (never
`Authorization`), and a query value whose name looks like a credential
(`token`, `key`, `secret`, `signature`, `auth`, `password`) is written
`<redacted>`, in the journal and in the request lines the server prints to
`hf-mock.log`. `readJournal` reads it with the
inference mock's records; `hfRequests` (`frontend/e2e/helpers/hfFixtures.js`)
keeps its requests.

### Held to the Hub

`backend/tests/contract/test_hf_mock_contract.py` (marked `network`, opt-in
with `ERUDI_TEST_NETWORK=1`) sends the same calls to the real Hub,
anonymously, on `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (metadata and headers, one
10-byte range of a text file, never weights), and to the mock: every key the
mock answers is a key the Hub answers with the same type, the headers
`huggingface_hub` reads are there in the same form, and `huggingface_hub`
reads the same fields from both. `quality.yml` runs it at the release tag, on
pull requests that touch `huggingface_hub` in `backend/requirements/` or this
mock, and on dispatch, advisory. A change to how Erudi talks to the Hub, or a
`huggingface_hub` upgrade that calls a new route, updates this mock in the
same pull request (`backend/tests/test_hf_mock.py`, `test_hf_endpoint.py`).

## Keeping it true

The mock is held to the code it stands in for, in the same pull request as any
change to that code. The engine wire contract
(`backend/tests/fixtures/wire_contract.json`) is generated from the backend's
spawn code, chat client and response parsers; `CONTRACT` in this folder
declares the contract the mock implements (its hash), and
`backend/tests/contract/test_mock_contract.py` holds the mock and the
embedding double to it: the argv of every spawn, the routes, the request
bodies and every field the backend reads. When the contract changes, update
the mock until that suite passes, then the hash
([Contracts and registries](../../docs/dev/contracts.md#engine-wire-contract)).
Besides:

* a new or renamed flag in a spawn argv: the mode's flag table in
  `mock_server.py` (it holds exactly the contract's flags);
* a change to the title or summary templates, or to the summary message:
  `TITLE_MARKERS`, `SUMMARY_SIGNAL`, `SUMMARY_POOL_MARKER`,
  `SUMMARY_MESSAGE_PREFIX` (the tests build the prompts with the backend's
  code);
* a change to how the note after a slipped message opens
  (`mid_turn.PENDING_NOTE_OPENING`): the constant of that name here and in
  `frontend/e2e/helpers/conversation.js` (a test holds both to the backend's);
* a new import in `mock_server.py` or in the embedding double: nothing to do,
  the smoke build collects it.

What it does not mimic:

* mlx_vlm's `max_kv_size` preflight: an oversized request answers 400 on the
  real server, never here;
* `chat_template_caps`: read from the template's text by substring (`tools`,
  `tool_calls`, `reasoning_effort`), where llama.cpp runs the template
  symbolically;
* `/props` without `-c`: the GGUF's trained window, where llama-server's fit
  would size it against free memory;
* llama-server's log lines (the CUDA device lines of a load, the Flash
  Attention probe, fit's placement): the CUDA engine reads them from the
  child's output, so under the mock a CUDA spawn finds no offload line (it
  falls back to the process's device memory reading) and no Flash Attention
  line;
* several tool calls in one hop; image parts beyond their position in
  `echo-history` and `echo-summary`; an image's cost on any projector but a
  Qwen-VL one, and on an MLX model; and `/slots`, `/tokenize` or any route
  Erudi does not call.

## The provider double

`provider_mock_server.py` stands in for a cloud provider
(`docs/guides/providers.md`). No seam is involved: it is an ordinary server the
app is given the address of, as a user would type it. The end-to-end spec starts
it (`frontend/e2e/helpers/providerMock.js`), and so do the backend tests
(`backend/tests/_provider_mock.py`).

```bash
python tools/inference-mock/provider_mock_server.py --port-file /tmp/provider.port \
  --journal /tmp/provider.ndjson
```

| | Base URL | Routes |
|---|---|---|
| OpenAI-compatible | `http://127.0.0.1:<port>/v1` | `/models`, `/chat/completions`, `/responses` |
| Anthropic-compatible | `http://127.0.0.1:<port>/anthropic` | `/v1/models`, `/v1/messages` |

It takes one key, `KEY`, or none with `--no-key`. It refuses what the services
refuse: an unknown field, sampling settings and thinking blocks on the Anthropic
side, messages that do not alternate, a tool result without its call. Its models
each have a character (`mock-strict` refuses the optional fields, `mock-reasoner`
wants its reasoning back, `mock-blind` reads no image). `/responses` wants the
encrypted reasoning of a call back with its result, and refuses the effort
`none`; with `openai_rules` set, chat completions refuse tools to a model that
reasons, as OpenAI's do. The last user message
steers the answer with `[CLOUD:...]`; the list is at the top of the file. The
journal holds every request, one JSON object per line.

It follows the public documentation of both APIs, not recordings: no test runs
against a real provider.

## The MCP server double

`mcp_server.py` stands for the MCP servers a user connects: a local one, on its input and
output, or an online one (`--http PORT`, `http://127.0.0.1:PORT/mcp`), with a key (`--key`) or a
sign-in (`--oauth`: it is then its own authorization server, and says yes at once). Standard
library only. It is not a seam: the app starts it, or reaches it, from the form of its Settings
like any other server.

Its tools cover what a server may declare (read-only, not destructive, destructive, nothing) and
what may go wrong (an error, a late answer, a long one, a crash), and its options the servers that
misbehave: a banner on its output, no exit when its input closes, a process of its own, a refusal
to start, a session it forgets, a list of tools that changes while it runs (`--state`). The file's
docstring lists them. `--calls FILE` journals every call it receives.

Used by `backend/tests/test_mcp_stdio.py`, `test_mcp_connection.py`, `test_mcp_real_backend.py`
and `frontend/e2e/mcp.spec.js`.
