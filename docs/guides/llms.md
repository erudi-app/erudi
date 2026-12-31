---
title: LLMs
description: The model catalog, the download flow, installed models, deletion and rebinding, and the idle unload.
---

# LLMs

Erudi runs open-weight models locally. It **never converts or quantizes weights on the machine**: it
downloads pre-built artefacts in the format the active engine can load, and refuses anything else.
Everything in this page is served under `/erudi/llms` on `127.0.0.1:27182`.

## Engine format

Each engine declares the Hugging Face library tag of the artefacts it loads, `FORMAT_TAG`:

| Engine | Platform | `FORMAT_TAG` |
|--------|----------|--------------|
| `MLX_Engine` | macOS on Apple Silicon | `mlx` |
| `CUDA_Engine`, `CPU_Engine` (both via `BaseLlamaCppEngine`) | Windows / Linux | `gguf` |

The tag is the single gate: the bundled catalog, the live Hugging Face search and the by-link
download check are all filtered on it. See the [engines notes](../dev/architecture/engines.md) for
what runs underneath, including the llama.cpp builds.

## The catalog

The remote catalog (rows with `local = 0`) starts from **build-time snapshots bundled with the app**,
one per engine format, and follows the published one:

- `backend/src/database/catalog_snapshot_mlx.json`
- `backend/src/database/catalog_snapshot_gguf.json`

A weekly workflow builds the catalog of both formats and publishes it, signed; the maintainer
refreshes these files from it when preparing a release (see
[Catalog publication](../dev/catalog-publication.md)).

At every boot, `startup_populate_database` reconciles the catalog against the newest one on this
computer: the snapshot for the active engine, or the last published catalog the app saved. This is a
zero-network operation, so a fresh install has a full browsable catalog on its first boot, offline.

While the app runs, a background task looks for a newer published catalog, ten seconds after the
start, then once a day (sooner while GitHub is out of reach), unless **Refresh the model catalog** is off in Settings
(`user_settings.catalog_refresh_enabled`). A newer one is applied by the same reconcile: rows are
matched by `link` and keep their ids, new ones are added, those the catalog no longer lists leave.
Installed models (`local = 1`), downloads in progress (`local = 2`) and the models of a
[cloud provider](providers.md) (`local = 3`, which the routes of this guide list for the assistants made from one only) are never touched. An open
Models page reads its lists again when the user looks at another window, never under their pointer.
See [How the app reads it](../dev/catalog-publication.md#how-the-app-reads-it).

Every catalog row is a pre-built quant that the active engine can load, so `runnable` is true by
construction; the only exception is a quant known to crash on load for this engine
(`BaseEngine.is_runnable`). For the `gguf` format the snapshot build also reads each candidate
repo's file listing and keeps a repo only when the downloader selects a loadable file from it (see
[The format gate](#the-format-gate)): when several repos quantize the same base model, the
resolver takes the best-ranked one that passes. A row's size is the bytes of the files a download
fetches, or an estimate when Hugging Face does not answer. A row whose download weighs under
0.15 GB per billion parameters (about 1.2 bits a weight, lighter than any quant the engines load)
measured an adapter, a draft or a patch, never the model: the snapshot build leaves it out and lists
it in one INFO line.

### What the catalog holds

The catalog holds the publishers' models the discovery finds in the Hub listings of the
foundation publishers (`Database_Seeder.FOUNDATION_ORGS`): there is no hand-maintained list of
model names. A community quant or fine-tune is not in it; the
[Hugging Face search](#searching) finds it.

For each publisher, `Model_Seeder.discover_instruct_models` lists the repositories of the chat
pipelines (`text-generation`, `image-text-to-text`, `any-to-any`), the most downloaded then the
newest, with one quota for text (14 of the most downloaded) and one for vision (8). One more
listing, of all the publisher's repositories, finds the releases those miss, with quotas of their
own (16 for text and 16 for vision of the most downloaded, more than one publisher fills, so that
its next release has room): those that state no pipeline (Mistral states none on its open releases;
their `config.json` then says whether they take images, and without a readable one it stays
unknown), and those the Hub does not label as chat models. All of them go through the same rules:

- **A chat release only**: the Hub's `conversational` tag, or a name that says so (`-Instruct`,
  `-it`, `-chat`). A release with neither (DeepSeek V3.2 and V4, Qwen4, Mistral Small 4) is one when
  it ships the format of a conversation: a chat template, a Python encoder in its place
  (`encoding_dsv4.py`) or a `SYSTEM_PROMPT.txt`. The listing says so, no file is read. It must also
  generate text, be named as a chat model (no guard, no speech model, no prover, none of NVIDIA's
  Cosmos), finetune no other publisher's model (`tmax-9b`, made from Qwen's) and not be a pretrain:
  named as one (`-Base`, `-pt`), or beside a chat release of the same name (`Llama-3.2-1B` beside
  `Llama-3.2-1B-Instruct`). A template alone proves nothing there: a pretrain may carry its
  sibling's.
- **Not a build of another model.** A repository declares what it was quantized, merged or adapted
  from. It stays when each declared parent is its own publisher's pretrain
  (`Ministral-3-8B-Base-2512` for `Ministral-3-8B-Instruct-2512`, which ships in FP8;
  `SmolLM2-1.7B` for `SmolLM2-1.7B-Instruct`) or the same model under a name that only adds a format
  (`Ergo-bf16` for `Ergo`). It is left out when a parent is a chat release (`-4GB`, `-ExecuTorch`,
  `-1.58bit`) or another publisher's model.
- **One row per model**, the repository whose name states no format whatever the downloads:
  `Ministral-3-8B-Instruct-2512`, not its `-BF16`.

The catalog is built whole or not at all. The build's Hub client retries a timeout, a lost
connection, a `429` and a server error, on every request (`config.catalog_hf_api`); a listing
that still fails, fails the build (`CatalogListingError`), which would else lack the publisher's
releases.

### Catalog facts

Each catalog row carries `catalog_facts`, a JSON object built with the catalog
(`backend/src/database/catalog_facts.py`, called by the snapshot build) and served as is on
`LLMResponse.catalog_facts`.

| Key | Source | Meaning |
|-----|--------|---------|
| `base_repo` | the base repository id | What the other facts describe |
| `family` | the org and a name check | One of the 15 retained families (`Qwen`, `DeepSeek`, `GLM`, `Kimi`, `MiniMax`, `Mistral`, `Gemma`, `Llama`, `Amazon Ergo`, `Meta Muse`, `NVIDIA Nemotron`, `IBM Granite`, `gpt-oss`, `Tencent Hy`, `Xiaomi MiMo`), or `null` |
| `line` | the name | What one version counter counts: `deepseek-v` and `deepseek-r`, `mistral` and `ministral`, `gemma` and `medgemma` are separate lines, and so is a language variant (`gemma-jpn` for `gemma-2-2b-jpn-it`) |
| `kind` | the name | `general` (the family's chat lineup, thinking and instruct checkpoints alike) or a specialised kind: `coder`, `vision`, `distill`, `guard` (reward models included), `translation`, `task` (`chart2csv`), `medical`, `function`, `agent` (embodied models included), `pretrained`, `embedding`, `speech`, `media`, `math`, `diffusion`, `lab` (a research lab's side release: `Nemotron-Labs-*`) |
| `generation` | the name | `{"version": [3, 5], "date": 2507, "preview": false}`: the version, the release suffix (`YYMM` or `MMDD`, one format per line) and whether it is a preview or an experimental release (`-preview`, `-Exp`); `null` when the name states no version the rules read: a version is never guessed, so `gpt-oss-20b`, the first `medgemma-4b-it`, `Hunyuan-7B-Instruct`, `Kimi-VL-A3B-Instruct` or `Nemotron-Labs-Cascade-3-30B-A3B` carry none (about 16 % of the retained-family rows) and read `none` |
| `size_b` | the name | The size the name states, in billions (`E4B` reads 4, `30B-A3B` reads 30) |
| `params_total_b` | `safetensors.total` of the base | **Total** parameters in billions, never the active count a mixture-of-experts name states (`Llama-4-Scout-17B-16E` holds about 108.6) |
| `moe` | `config.json` (the quant's when the base is gated) | `true` for a mixture of experts (an expert count above 1), `false` for dense; without a readable config, `true` only when the name states experts (`-A3B`, `-16E`, `8x7B`), else `null` |
| `multimodal` | the base's pipeline, else its `config.json` | Image input (`image-text-to-text`, `any-to-any`, or a vision tower in the config); `null` when neither says |
| `thinking` | the name | A thinking-only checkpoint (`-Thinking`, `-Reasoning`, the R1 and Z1 lines, Magistral) |
| `lineup` | `line`, `kind`, `moe` | `qwen:general:dense`: what an update never leaves |
| `release_date` | the base's `created_at` | ISO-8601 |
| `downloads`, `likes` | the base's `model_info` | As Hugging Face counts them when the catalog is built |
| `benchmarks` | the base's model card | `{"card_sha256": "...", "context": {"single_size": false, "undated_sibling": false}, "values": {"MMLU-Pro": 82.5, ...}}`: the benchmark values the ranking uses, read from the official card, with the sha256 of that card and the publisher context it was read with; `null` when the row is outside the ranking (not a `general` model of a retained family) or its card could not be fetched. See [Benchmark ranking](#benchmark-ranking) |
| `ranking` | the league | `{"position": 1, "rating": 1287, "points": 22.75, "rounds": 29}`: the row's place in the league of its catalog (1 = the strongest; equal strengths share a position), its rating, the round points it won and the rounds it played; `null` when it is not ranked |

A family is the org **and** a name check: NVIDIA's Cosmos, Google's T5 or Tencent's 3D models
carry no family. The catalog build discovers the chat models of 25 foundation orgs
(`Database_Seeder.FOUNDATION_ORGS`), among them `moonshotai` (Kimi), `MiniMaxAI`, `Amazon-FMR`
(Ergo), `meta-models` (Muse), `tencent` (Hy, Hunyuan) and `XiaomiMiMo`. A gated base repository
(Llama, some Gemma) hides its `config.json` from the anonymous build, so its `moe` reads from an
MLX quant's config, or stays `null` when the quant is a GGUF repository and the name states no
experts.

The name facts (`family`, `line`, `kind`, `generation`, `size_b`, `thinking`, `lineup`) are stored
for the Models page; the update rule does not read them back but derives them again from
`base_repo` with the code that runs, on the installed row and on every candidate alike, so a
snapshot built by older code never mixes two derivations in one verdict.

### Benchmark ranking

The catalog ranks the `general` base models of the 15 retained families by the benchmarks their
**official model cards** publish. There is no score file in the repository and no size proxy:
`backend/src/database/catalog_ranking.py` reads every card when the snapshot is built, and the
ranking is stored in each row's `catalog_facts` (`benchmarks`, `ranking`), so it reaches the app
with the catalog and is served on `LLMResponse.catalog_facts`.

**Reading a card** (`backend/src/database/benchmark_reader.py`). The reader takes the card's
README tables (markdown and HTML) and the `model-index` entries named after the card's model, and
reads `.eval_results` files only to cross-check them: those files have carried a with-tools score
filed as the plain benchmark, values read off a chart and third-party additions, so they are never
ranked. Whatever is not plainly the model's own score is a hole, never a guess:

- **Whose score.** A value belongs to the card's model only through the column (or, in a transposed
  table, the row) whose header names that model: same family, generation, size, tier and variant.
  A competitor, another size, another dated checkpoint or a header with a word the reader does not
  know is never read. Every heading above the table counts, not the nearest alone: a base,
  pretrained, vision, audio or safety one excludes it (DeepSeek-V3 files its base checkpoint under
  "Base Model > Standard Benchmarks"), and so does a note next to the table saying it scores base
  models. A card whose repository name puts a date where the version goes
  (`Magistral-Small-2509`) is read through its title ("Magistral Small 1.2").
- **The publisher context.** The complete list of the publisher's repositories says whether a
  generation has a single size (a size-less header then names the model) and whether the model has
  an undated sibling (a dateless header then names that sibling). When the list fails or lacks the
  model, the strict answers stand: several sizes, an undated sibling.
- **Which reading.** The plain column, else the thinking one, else the non-thinking one; an effort
  column ("(max)", "High") only when it is the only one. A score from several runs or agents
  ("heavy", an agent swarm, best of N, `pass@8`) is never ranked.
- **Tools.** A score helped by tools, search or browsing is never ranked, whether the row, the
  column or a note around the table says so: GLM-4-32B-0414 publishes SimpleQA in a plain column and
  writes below it that the models had search tools. A note reaches the benchmarks or the category
  it names, or the whole table when it names none and stands next to it. On the benchmarks that
  cannot be run without tools or an environment (`NEEDS_TOOLS` in the vocabulary: SWE-bench,
  Terminal-Bench, BFCL, Tau, BrowseComp, MCP-Atlas...), such a mention changes nothing.
- **Which number.** One exact number. A cell with two values, a range, a bound (`<1`) or an
  approximation (`~70`) is a hole, and so is a value outside its kind's range (a percentage outside
  0-100, an Elo under 100). A table written on a 0-1 scale is multiplied by 100; a value at or
  below 1 beside larger ones is a hole, unless it carries a `%`.
- **Which metric.** An unversioned name the vocabulary would only assume (a bare "GPQA" for GPQA
  Diamond, a bare "LiveCodeBench" for v6) is refused. IFEval is its strict prompt-level accuracy
  when the card states it; an average is another metric. Two different values for one benchmark are
  a hole.

Publishers still measure with their own settings (harness, token budget, number of runs, HLE on its
text-only subset or in full), which no reading corrects.

**The vocabulary** (`backend/src/database/benchmark_vocab.py`) names the benchmarks the ranking
counts, each with one of seven capabilities: reasoning and knowledge, instruction following, maths,
code, languages, tools and agents, long context. A name it does not know is read but never ranked,
and the run summary lists it; adding it is a reviewed code change.

**The league.** A model is ranked with values on at least 3 capabilities or at least 5 benchmarks.
Every ranked model plays every other one. A match has one round per capability where both
published at least one common benchmark; the round is worth 1 point, shared by the share of those
benchmarks each one wins (a tie counts half). A benchmark only one of them published counts neither
for nor against. The strengths are fitted by Bradley-Terry on the round points, with a half-point
draw against an average opponent for every model, so one that played few rounds does not run away;
the rating is `1000 + 400 log10(strength)` and the position orders the strengths, equal ones sharing
a position (1, 2, 2, 4). The league runs over one catalog, so the MLX and GGUF snapshots each carry
their own positions.

**The publication guard.** The build compares the new catalog with the snapshot it replaces, the
file on disk, and, on a regression, writes nothing and fails (`CatalogGuardBlocked`). In the weekly
workflow that file is the last published catalog, or the bundled one before the first publication,
and a build that fails publishes nothing. Each reason has a code:

| Code | Blocks when |
|---|---|
| `card-values` | A card whose sha256 and publisher context did not change gives another value, or loses one: the reader is deterministic, so the reader regressed |
| `ranked-values` | Among the models ranked before and still in the catalog, the ranked values fall below 90 % |
| `ranked-lost` | More than 10 % or more than 3 of those models lose their rank, newly ranked models hiding none of them. A model whose row is there but is no longer read as one to rank counts |
| `ranked-gone` | More than 20 % of the ranked models left the catalog |
| `family-<name>` | A family keeps no ranked model while the card of one that lost its rank did not change |
| `rows` | The rows fall below 85 % of what they were |
| `publisher-<type>` | A publisher that had five rows or more keeps less than 40 % of them |
| `size`, `date`, `hints`, `sampling`, `lineup` | The share of the rows that carry a download size, a publication date or facts read from the repository falls below 95 % of what it was; sampling settings or a lineup, below 80 % |
| `repeated-links` | Two rows have the same link |
| `unreadable-reference` | The snapshot on disk cannot be read. A snapshot without any ranking has none to compare, only its rows |

The floors come from the snapshots committed from June to December 2026, whose worst steps are beside
them in `backend/src/database/catalog_guard.py` and `catalog_ranking.py`. The rows and their content
are checked because the build never fails on a Hub that answers badly: a listing that fails leaves
its rows out, a file that cannot be read leaves its field empty.

A few models leaving the catalog are its normal rotation, and a value an unchanged card gains comes
from a grown vocabulary: both are noted, neither blocks. A card the Hub did not serve is a hole for
the run, weighed by those thresholds.

A correction of the reader removes values from unchanged cards, which blocks by design. The
maintainer reads the reasons, then lifts those that are right by naming their codes, each with why,
which is logged and written in the run summary. Any other reason still blocks. In the workflow it is
the `accept_regression` input, or by hand:

```bash
cd backend
python -m src.database.catalog_snapshot --format gguf \
  --accept-regression "gguf/card-values: DeepSeek-V3 loses its base scores"
```

Every build logs a summary: the cards not read and why, the publishers that could not be listed, the
cards read without a ranked value, the unknown benchmark names by frequency, the aliases refused,
the benchmark tables where no column names the model, the ambiguous ones (two columns naming it),
the `.eval_results` disagreements and the guard's verdict. `--summary <file>` also appends it to a
file as markdown, blocked or not: the workflow gives it the job summary.

**Ranking again without rebuilding.** After a change of the reader, the vocabulary or the league,
the cards are read and the league played over the snapshot on disk, whose rows stay as they are (a
few minutes, for either format on any computer):

```bash
cd backend
python -m src.database.catalog_snapshot --format mlx --ranking-only
python -m src.database.catalog_snapshot --format gguf --ranking-only
```

The cards are read without a token, even when one is configured, so every machine reads the same. A
gated repository's README is still served (its weights are not).

### Tools and reasoning before a download

`generation_hints.supports_thinking` and `generation_hints.supports_tools` say what the model's chat
template does, read when the catalog is built from the template the sampling capture already fetches
(the base repository's, else the quant's; no request of its own). Tools are probed the way an installed
model is: the template is rendered with and without a tool, and a difference is a yes. `null` means no
template could be read or rendered, which the page shows as nothing at all. They serve the
recommendation's line on the Models page only; a turn relies on `supports_tools` and
`supports_tools_wire`, probed on the files after the download.

### Publication date

`LLMResponse.published_at` (and `published_at` on each Hugging Face search hit) is an ISO-8601
date, or `null` when it is unknown. Cards print it as "Published <month year>" in the interface
language, and print nothing for `null`. It is computed at response time from the `Created:` line of
the row's stored `model_metadata`, so there is no column and no network call at render time. The
card shows when the **publisher** released the model, never a quant's upload date, and the date is
the creation of the base repository on Hugging Face, which can precede the public release.

- A catalog row holds its base repo's creation date.
- A Hugging Face search hit carries a date only when it is itself a base (no `base_model:` tag);
  a quant hit carries `null`, since resolving its base would cost a Hub call per hit.
- A by-link download sends the hit's `published_at` in `HFDownloadRequest`, and the placeholder row
  stores it as a `Created:` line, so the installed card keeps the date.

A by-link download also sends the hit's `param_size`, which the row stores. Its metadata has no
`Parameters:` line, so the installed card writes the count from `param_size` the way the search card
does (`frontend/src/utils/paramCount.js`: `3.8B`, `270M`). Each detail of an installed card shows
only when it is known: such a row has no last-update line, since a search hit carries none.

A row whose metadata has no `Created:` line, such as a snapshot entry built before the date was
resolved, shows no date; the next snapshot regeneration fills it in.

### Hardware-aware ordering

`GET /erudi/hardware/app_startup` returns the machine's recommended model-size window, in billions of
parameters:

```bash
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/hardware/app_startup
```

```json
{
  "backend_type": "mlx",
  "global_inference_score": 92.0,
  "global_inference_label": "Excellent",
  "raw_inference_score": 72.0,
  "recommended_param_min": 3.5,
  "recommended_param_max": 7.0,
  "largest_model_gb": 9.3
}
```

`recommended_param_range` (`backend/src/domains/hardware/services.py`) derives the window from real
usable memory at 4-bit, capped by a memory-bandwidth comfort floor. The frontend scores each model
against that window (ideal / good / tight / heavy, `fitForCatalogModel` in
`frontend/src/utils/hardwareFit.js`). A model **runs on this computer** when it is ideal or good
and the engine can load it. See [Hardware Detection](hardware.md) for the rest of the hardware
surface.

### The Models page

From top to bottom (`frontend/src/pages/LandingPage.jsx`, the selection and the orders in
`frontend/src/utils/modelsPage.js`), a section with nothing to show being absent:

1. **The computer**: its memory and its recommended window.
2. **Your models**: one row per installed model, with its facts, its [update state](#installed-models)
   and its actions; about six rows, then the list scrolls.
3. **The recommendations**: the first three of the catalog's [ranking](#benchmark-ranking) among the
   models that run on this computer and are not installed. A model outside the ranking is never
   recommended.
4. **The search** over Hugging Face, the only one of the page, with the catalog's domains (`category`,
   catalog rows) as chips under the box. Its results, or the models of the domain clicked, show
   under the box in place of the models of the moment until they are closed.
5. **The models of the moment**: the publishers' main lineup (`catalog_facts.family` set, `kind`
   `general`, no preview) released within the twelve months before the catalog's newest such release,
   without the recommendations. The window follows the catalog's dates, not today's, so a computer
   that stays offline keeps its section.

Every list of cards comes four a page and puts what runs on this computer first: newest to oldest for
a domain and the models of the moment, by fit or by the chosen sort for a search (by fit: the largest
first among what runs comfortably, the smallest first above it).

A list that cannot be read says so in its place, with **Try again** (the installed models and the
catalog are read separately, and a failure is logged); a list already on screen stays.

The gauge of a card reads the same limits: **May be slow** above the window (the tight tier),
**Needs more memory** only when the weights are over `largest_model_gb` (the heavy tier).

Downloading a model of the tight or heavy tier asks a question of its own (`downloadWarning` in
`modelsPage.js`, shown by `ConfirmationModal`). The window's top is the smaller of a memory limit and
a speed limit, so the question depends on which one the model is over:

- **too big**: its weights are over `largest_model_gb`. The dialog states the memory it needs (its
  download size, else the estimate) against the computer's, or the graphics card's on the CUDA engine,
  and what may happen. A model that is under the total all the same gets no total: the system and the
  context take the difference.
- **slow**: it loads, above the size that runs comfortably. The dialog says that alone.
- **not assessed**: the hardware evaluation has not answered, or failed. The dialog states the size the
  model needs, for every model whose size is known.

Each names the first recommendation when there is one, and the plain question is left to the models
that run here. **Cancel** is the highlighted button and has the focus; **Download anyway**
downloads.

## Downloading a model

Two routes start a download; both create a placeholder row (`local = 2`), a `DownloadJob`, and run
the transfer in a background task.

**From the catalog, by id:**

```bash
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/57/download
```

```json
{
  "job_id": 123,
  "remote_model_id": "57",
  "remote_model_link": "lmstudio-community/Qwen3-4B-MLX-4bit",
  "status": "pending",
  "progress": 0.0,
  "total_bytes": 0.0,
  "created_at": "2026-09-03T09:04:11.882Z"
}
```

**From a Hugging Face repo id, by link** — used for results of the live search, which are never
persisted into the catalog:

```bash
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/download/huggingface \
  -H 'Content-Type: application/json' \
  -d '{
        "link": "lmstudio-community/Qwen3-4B-MLX-4bit",
        "name": "Qwen3 4B",
        "param_size": 4.0,
        "quantized": true,
        "category": "general"
      }'
```

`HFDownloadRequest` fields: `link` (required, an `owner/name` Hugging Face repo id: each part
letters, digits, `_`, `.` and `-`, starting and ending with a letter, digit or `_`; anything else,
a URL or a newline included, is refused with `422`), `name`, `type`, `param_size`, `quantized`
(default `true`), `category` (default `general`), `published_at` (ISO date of the hit, optional).

The placeholder row's `model_metadata` starts with a `Model ID: <link>` line, followed by a
`Created:` line when `published_at` reads as a date.

Either way, the placeholder's `model_metadata` ends with a `Source Repo: <repo>` line naming the
repository the weights are downloaded from (`remote_model_link`: the catalog row's quant, or the
repo id given by link). Once the download is installed the row's `link` is its local folder, so
these lines are what name its Hugging Face repositories (see [Installed models](#installed-models)).

### The format gate

Before any byte is transferred, `_assert_repo_has_engine_artifact` lists the repo's files and refuses
a repo that ships nothing this engine can run:

- llama.cpp engines: at least one text-model `.gguf` file must be present (`mmproj-*.gguf` vision
  projectors do not count).
- MLX: the repo must be tagged `mlx` or declare it as its `library_name`.

Otherwise the request fails with an `InvalidInputException` explaining that Erudi only downloads
pre-built artefacts and does not convert weights locally.

On llama.cpp engines the download takes one quant: `pick_best_gguf` picks it
(`backend/src/engines/gguf_files.py`, the rule the engine also loads by), and every part comes
along when it ships as a llama.cpp split (`<name>-00001-of-00003.gguf`, each part a complete GGUF
file). The pick reads every path of the repository, a quant in a sub-folder of its own included
(`UD-Q4_K_M/<name>-00001-of-00002.gguf`; the download keeps that layout), by quant tier on
the file name (`QUANT_TIERS`): the 4-bit class first, whatever a quanter's prefix or suffix
(`Q4_K_M`, then `UD-Q4_K_XL`, `Q4_K_S`, `Q4_0`, `IQ4_NL`, `MXFP4`...), then 5-, 6- and 8-bit,
then 16-bit, and a 3-, 2- or 1-bit quant only when nothing heavier is offered; then name order, so
a split is named by its first part. A vision model's projector is one file, the one the engine
loads (`pick_mmproj`: `F16`, else `BF16`, else `F32`, else the first by name). A projector is a file with
`mmproj` among the words of its name (`mmproj-F16.gguf`, `<name>-mmproj-f16.gguf`,
`<name>.BF16-mmproj.gguf`), and it is never taken as the model; nor is `<name>-Vision-<precision>.gguf`
beside another model file. Never the model either: a draft, helper or adapter shipped beside the
weights (they carry the preferred quant names, and a 240 MB draft used to win over a 35 GB model):
`mtp` or `draft` as the first word of the file name or as a folder (`MTP/`, `drafts/`), and
`dflash`, `dspark` (numbered too), `imatrix`, `lora`, `patch`, or a control vector anywhere in the
name or its folders. In the middle of a name, `MTP` and `DRAFT` mark a full model (one carrying its
MTP layers, a draft model published as a model) and are kept; at an equal quant the plain
checkpoint comes before its MTP-carrying twin. An ARM repack of Q4_0 (`Q4_0_4_4`, `Q4_0_4_8`,
`Q4_0_8_8`), which current llama.cpp refuses, is never taken. The size a catalog row or a search hit shows is the bytes of that
same selection. A split whose listing misses a part is refused before any transfer. Weights cut into raw
byte pieces (`<name>-chunk-001-of-018.gguf`, `<name>.gguf.part1of2`, `<name>.gguf.a`,
`<name>.gguf-split-a`) are never selected: only the first piece carries a GGUF header, and nothing
loads them until they are joined into one file, which Erudi does not do. A repo whose only GGUF
weights are such pieces is refused with a message saying so.

### On a flaky network

The files of a download go through `HfFileSystem`, the `.safetensors` shards of an MLX model side
by side in threads. huggingface_hub retries a request that meets a network error (connection,
timeout, cut-off read) up to 5 times. Its HTTP client is one object shared by every Hub request in
the process: the files of a download, the catalog's metadata calls, the Hugging Face search, the
sampling hints, the embedding model's download. A connection error closes that client and the retry
goes out on a new one (a timeout or a cut-off read is retried on the same client). Erudi's client
(`src/core/hf_http.py`, installed by `src/core/config.py` before any Hub request) hands a request
another thread had already started on the closed client to the live one, so one request's retry
never fails a concurrent one. The same client caps a server's `Retry-After` or `RateLimit` reset at
330 seconds per retry, above the Hub's own 300-second rate-limit window, so only an absurd wait is
shortened. A download whose retries run out fails with "you appear to be offline - check your
connection and retry" (the embedding model's download with its own no-connection message; both
decide through `is_offline_error`): an environmental failure, which Diagnostics leaves out of its
recent errors and its badge (see [logging](../logging.md)). If huggingface_hub's own client
settings cannot be read at start, the backend logs one WARNING and keeps huggingface_hub's client
as it is.

### What happens on completion

1. The downloaded directory is validated by the active engine (`validate_local_artifact`). On
   failure, the artefacts are removed and the job is marked `failed` — a model never reaches
   `local = 1` without passing this gate.
2. The capabilities are read: `supports_tools`, `supports_tools_wire` (does the engine's server
   actually parse this model's tool calls — this is what gates agentic Knowledge Base turns) and
   `supports_vision`. The read has 120 seconds; one that fails or is stuck leaves them unset
   (`null` = unknown, which every consumer treats conservatively) and the download completes all the
   same. The interface shows "finalizing" meanwhile.
3. The row flips to `local = 1`, the real on-disk size is measured into `artifact_size_bytes`, and
   the job is marked `completed`: the interface reads the row at that moment, once.
4. Then, best effort, the sampling defaults are captured from the base repo's `generation_config` or
   model card, alongside the model's context window. On llama.cpp engines that window comes from the
   GGUF metadata Hugging Face exposes for the downloaded repo — the value the `.gguf` file itself
   declares, which is the one the inference server reads; elsewhere it comes from `config.json`.

### Polling and cancelling

```bash
# one job
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/downloads/123/status

# the most recent job still active in the last 60 seconds (single-download UI)
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/downloads/status

# cancel
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/downloads/123/cancel
```

`status` is one of `pending`, `running`, `completed`, `failed`, `cancelled`. Polling a `failed` or
`cancelled` job also cleans up: the placeholder row is deleted and the temporary files removed.
`cancelled` is final: the download stops, says so in one INFO line, and never turns the job
`failed`. The cancel commits at once (the job reads `cancelled`, the placeholder model is
gone), so a status poll meanwhile finds nothing left to clean. The transfer sees the cancel
at its next chunk; the cancel deletes the partial files once every transfer of the job has
stopped (Windows refuses to delete a file still open), waiting up to 10 seconds, and a
transfer slower than that deletes them itself when it stops, after the cancel has answered.
Once every file is transferred the download is being installed and a cancel is refused
with `409`: the job then ends `completed`, or `failed` if the integrity gate rejects the
files. A cancel of a job that ended meanwhile is refused (`400`) and touches nothing. A
cancel that lands before the download task started leaves the job `cancelled` and nothing
is downloaded: the task registers its transfer, then claims its job only while it is still
`pending`. A cancel that finds no transfer cancels a `pending` job only; if the task has
claimed it meanwhile, the cancel finds its transfer and stops it like any other. A
`running` job whose task is gone cannot be cancelled (`400`): the next start resolves it.
A cancel logs nothing above INFO. While the engine switch waits for a download being
installed, its control says so ("Waiting for the download to finish installing…").

Quitting the app is not a cancel: the backend interrupts the download, leaves the job
`running` and its partial files on disk, and the next start resolves them (the job ends
`failed` with "Download interrupted due to application shutdown" and the code
`interrupted`, and the files are removed, unless the transfer had already completed). The
cleanup logs one INFO line saying the download was interrupted; the integrity-check WARNING
is kept for a download whose transfer had reached 100 % yet whose files fail the engine's
check.

### Download failures

A `failed` job carries two fields: `error_message`, the English text of the failure, for
`backend.log` and Diagnostics; and `error_code`, a stable code the download widget turns into
a sentence in the interface language (`downloads:errors.codes.*`,
`frontend/src/utils/downloadErrors.js`). The widget never shows `error_message`. The code is
read off the exception where the failure is recorded (`download_error_code` in
`src/domains/llms/download_errors.py`): a refusal Erudi raises itself is marked with its code at
the raise site, a failure from below is recognised from its type, on the exception or on its
explicit `__cause__` chain (`raise ... from`). The implicit `__context__` is never followed: a
defect raised while another error was being handled is a defect. If the classification itself
raises, the job is still marked `failed`, with `unexpected` and one WARNING. The job's ERROR
record names the code (`Download job N failed (code=offline) for LLM ...`), and so do the
renderer's records of it: the codes that are the environment's doing (`offline`, `disk_full`,
`gated`, `not_found`, `rate_limited`, `hub_unavailable`, `interrupted`,
`ENVIRONMENTAL_DOWNLOAD_CODES`) never count on the bug badge (see
[Logging](../logging.md)). A download refused before any byte for what the user asked for
(`not_runnable`, `no_engine_artifact`, `raw_gguf_chunks`, `incomplete_split`,
`unsafe_file_name`, `REFUSED_DOWNLOAD_CODES`, mirrored in `frontend/src/utils/downloadErrors.js`)
fails its job the same way, and every record of it is INFO without a traceback (`Download job N
refused (code=not_runnable) for LLM ...`, and the renderer's `Download job N refused`), like a 4xx the client asked for. `unsafe_file_name`
(`HOSTILE_DOWNLOAD_CODES`) is the exception: a hostile-input signal, its records are WARNING,
which Diagnostics shows and the bug counter does not count.

| `error_code` | When |
|--------------|------|
| `offline` | No network reaches the Hub: `OFFLINE_DOWNLOAD_MESSAGE`, or one of `hf_http.NETWORK_ERRORS` |
| `disk_full` | An `OSError` with `ENOSPC`, or `EDQUOT` (a quota), while writing the files |
| `gated` | The repository needs an account (`GatedRepoError`, HTTP 401/403) |
| `not_found` | The repository or a file of it does not exist or is private (`RepositoryNotFoundError`, `EntryNotFoundError`, HTTP 404); the Hub also answers 401 for such a repository, which keeps this code and an English message saying it was not found |
| `rate_limited` | HTTP 429 once huggingface_hub's own retries are spent |
| `hub_unavailable` | Any other HTTP 5xx from the Hub |
| `interrupted` | The app quit during the transfer (written by the next start's cleanup) |
| `no_engine_artifact` | The repository ships nothing this engine runs |
| `raw_gguf_chunks` | The GGUF weights are raw byte pieces only |
| `incomplete_split` | The listing misses a part of the chosen split quant |
| `unsafe_file_name` | A listed file name would land outside the model folder |
| `not_runnable` | The quant is known not to run on this engine |
| `integrity_failed` | The files arrived but the engine's integrity gate refused them |
| `unexpected` | Anything else; the job's ERROR record carries the traceback |

A cancelled job is not a failure and carries no code. A job that failed before codes were
stored has `error_code: null`, and the widget shows its generic sentence for it, as it does
for a code it does not know.

## Searching

Two different searches:

```bash
# the local catalog, by name (case-insensitive partial match)
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" 'http://127.0.0.1:27182/erudi/llms/search?name=qwen'

# live Hugging Face, in the active engine's format, chat/vision models only
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" 'http://127.0.0.1:27182/erudi/llms/search/huggingface?q=uncensored&limit=30'
```

Hugging Face hits (`HFSearchResult`: `link`, `name`, `param_size`, `category`, `downloads`, `likes`,
`gated`, `pipeline_tag`, `quantized`, `published_at`, `artifact_size_bytes`) are ephemeral. Download
a chosen one through `POST /llms/download/huggingface`. When Hugging Face cannot be asked (no
connection, an outage, too many requests), the answer is a 503 `HUGGINGFACE_API_ERROR` and the page says
that Hugging Face could not be reached, never that nothing matches.

`artifact_size_bytes` is the size a download of the hit installs, measured the way a catalog row's
is: after the hits are filtered, the search asks Hugging Face for each one's file listing
(`model_info(files_metadata=True)`) and sums the files the downloader would fetch, so for a GGUF
repo holding several quantizations it is the one quantization picked, not the whole repo. Those
requests are bounded so the search still answers quickly:

- at most four at once, one per hit (so at most `limit`), each without retry;
- one budget of 4 seconds for the whole batch; a request not sent by then is not sent;
- the first `429` from Hugging Face stops every request still to send for that search, and no
  search sends a size request for a cooldown after it: 60 seconds, or longer when the response's
  `Retry-After` or `RateLimit` header announces a later reset;
- a measured size is kept in memory for an hour (256 repos at most), so the same search typed again
  sends no size request for the hits already measured (the search itself still goes out);
- the requests run on daemon threads, so one still on the wire when the app quits does not hold the
  backend's exit.

On Windows and Linux (GGUF), a repo from which the downloader selects no loadable GGUF (only raw
byte pieces, only an `mmproj`, a split missing a part) carries `null`: the download refuses it, so
no size is shown as measured for it.

A hit whose size could not be read (timeout, rate limit, cooldown, a gated repo without a token, any
other failure) carries `null`, and its card shows the `~` estimate from `param_size`, as before;
the search itself never fails because of a size. Each search writes one `INFO` line to
`backend.log`,
`HF search sizes: enriched=<measured>/<hits> elapsed_ms=<ms> stopped_on_429=<True|False> cooldown=<True|False>`
(`cooldown=True`: an earlier `429`'s cooldown kept every size request from going out), plus a
`WARNING` when Hugging Face rate-limited the batch or when requests failed.

## Installed models

```bash
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/local
```

`local` encodes the state: `0` remote, `1` installed and ready, `2` downloading. Beyond the stored
columns, `LLMResponse` computes six fields at read time (no database column, so they self-heal):

| Field | Meaning |
|-------|---------|
| `runnable` | Can the active engine run this catalog entry |
| `supports_vision` | Image input, read from the artefact (`mmproj` projector for llama.cpp, `config.json` for MLX); `null` until downloaded |
| `weights_available` | Do the weights still exist on disk — `false` marks an orphaned KB assistant |
| `sampling_defaults` | Resolved per-model temperature, `top_p`, repetition penalty, the fallback `max_tokens` and the `max_tokens_cap` it is clamped to (both only matter when the engine cannot report its window — see [Output budget](conversations.md#output-budget)), plus the `source` that produced them |
| `context_window` | The model's trained context window in tokens (`generation_hints.context_length`); `null` when unknown |
| `allocated_context_window` | The window the engine's loaded child actually runs with; non-null only for the currently loaded model, resolved live and never persisted (see [Context windows](../dev/architecture/engines.md#context-windows)) |

`GET /erudi/llms/local` adds `update` to each row (`LocalLLMResponse`), computed by the backend
(`backend/src/domains/llms/updates.py`, rule in `catalog_facts.update_target`):

```json
{
  "state": "available",
  "target": {
    "llm_id": 57,
    "name": "Qwen3.5 4B",
    "base_repo": "Qwen/Qwen3.5-4B",
    "release_date": "2026-02-24T10:12:03+00:00",
    "artifact_size_bytes": 3383086320,
    "params_b": 4.0
  }
}
```

| `state` | When |
|---------|------|
| `available` | A catalog row of the active engine format is a newer generation of the same family, line, kind and architecture, fits this computer and lies within x0.75 to x2 of the installed size; `target` names it (`llm_id` is the catalog row the by-id download takes) |
| `up_to_date` | The catalog lists the model's line, and no newer release of its family, line and kind |
| `no_fit` | Newer releases exist, but none of the same architecture, with the installed model's image input and of a close size, fits this computer |
| `none` | The newer release is already installed with its weights, a line no catalog row with facts lists (a snapshot built before the facts reads `none` everywhere), outside the retained families (a community quant or fine-tune: its `Model ID:` names another org), a generation the name does not state, an installed size nobody knows, an architecture nobody could read while newer releases exist, a KB assistant (its base carries the state), or no hardware profile yet |

The rule, in order:

- **Same lineup.** Family, line and kind are equal; a `vision` model may also move to a `general`
  model that is itself multimodal. A distill only follows a newer distill, a coder a newer coder.
- **Same architecture.** A dense model never moves to a mixture of experts, nor the reverse; a row
  whose architecture is unknown is never a target.
- **Same capabilities.** A model with image input never moves to one without it (nor to one whose
  image input is unknown).
- **Newer.** A release created before the installed model is never newer, whatever the names say.
  Else a higher version is newer. Within one version, two checkpoints with the same release
  suffix are one release (`-Instruct-2507` and `-Thinking-2507`), except that a final release
  follows its preview (`Hy3-preview` updates to `Hy3`); otherwise the creation dates decide when
  both are known, since an `MMDD` suffix carries no year (`DeepSeek-V3-1017` of 2025 predates a
  `-0115` of 2026), else the suffixes do. Creation times compare in UTC. Nemotron-4 (2024) is a line of its own,
  never compared with Nemotron 3 and 3.5.
- **Never a preview** nor an experimental release as the target.
- **Size window** x0.75 to x2 of the installed model's size, compared on the size the name states,
  or on the total parameters when the name gives an active count (`17B-16E`) or none. Measured on
  the hand-checked cases (`backend/tests/test_catalog_facts.py`): x0.5 offered a 4B model a 2B one.
- **Fits this computer**: the ideal or good tier of the Models page, that is the measured download
  size (else the total parameters) within 1.12 x the recommended maximum of
  `recommended_param_range`: the number `fitForCatalogModel` judges on the card, with the same
  constants (`backend/tests/test_catalog_facts.py` reads them in `hardwareFit.js`).
- **The newest generation that has a candidate wins**; within it the closest size (sizes within
  about 15 % tie, the larger wins), then the checkpoint matching the default reasoning effort
  (`none` prefers the one that does not think, `high` and `xhigh` the one that does, `low` and
  `medium` state no preference), then the most downloaded.

The installed row is known by the `base_repo` of its own `catalog_facts`, else by its `Model ID:`
line. Its facts are copied from the catalog row at download, by id, or by link when the fetched
repository is a catalog row's own. Its architecture, total parameters, image input and release date
are its own facts, else those of the catalog row of the same base repository; image input neither of
them states is read from the model's files, so an update never takes it away. A model whose
architecture is still unknown gets it at startup (`backfill_local_catalog_facts`): the catalog row
lends its facts, or, when the catalog no longer lists that base, the weights on disk tell it
(`config.json` of an MLX folder, the expert count of the GGUF header the engine loads, the first
part of a split; a header that names no architecture is unknown), else a name that states experts.
Weights that read dense under a name that states experts stay unknown. A row nobody could tell
records the reader version that tried (`architecture_read_by`), so later starts do not read its
weights again; the backfill logs only when it completed a row. The same backfill completes a row whose copied facts lack the
architecture: on Windows and Linux a gated base (Llama) hides its `config.json` and its GGUF quant
has none, so the catalog row reads `moe: null` (never a target there) while the installed row
learns it from its own weights. A rebuild that cannot read a config keeps the architecture the
previous catalog knew for that base. If the rule fails, `/llms/local` still serves the list, every
row reading `none` (one WARNING per process).

Consequences of the rule: `Mistral-7B-Instruct-v0.3` reads `up_to_date` (Ministral is another
line); `DeepSeek-R1` never points to a V model; a dense model whose only successors are mixtures of
experts (`granite-4.0-h-small` is the reverse case) reads `no_fit`; the reasoning setting only
breaks ties, so `Kimi-K2-Instruct` is offered a newer thinking-only checkpoint of its size even
when the default reasoning is `none`.

The Models page marks a catalog or search card as installed (its button reads "Installed" and
offers no second download) when it shares a Hugging Face repository with an installed row
(`modelRepoKeys` and `isInstalledIn` in `frontend/src/utils/modelCatalog.js`, compared
case-insensitively). Each side answers to several repositories:

- an installed row: its `Model ID:` line (a catalog download copies its catalog row's: the base
  repository; a by-link download
  writes the repository it fetched) and its `Source Repo:` line (the repository its weights came
  from);
- a catalog card: its `Model ID:` line and its `link` (the quant a download fetches);
- a search hit: its `link`.

So a curated base installed from the catalog marks its catalog card and the search card of the
quant it downloaded, and a quant downloaded by link marks its search card and the catalog card that
downloads that quant. A KB assistant carries a copy of its base's metadata, so its base's cards
read installed too. A row whose weights are gone (`weights_available` is `false`: an orphaned KB
assistant, a model folder removed by hand) marks no card, so the download that brings the weights
back stays offered. A model installed before the `Model ID:` line of by-link downloads and the
`Source Repo:` line were written carries neither of them, and is not backfilled.

KB assistants are ordinary rows flagged with `is_attached_to_kb` and a `kb_id`. They carry a **copy**
of their base model's `link`, so they share the weights on disk.

## Updating a model

An update downloads the release the [Update state](#installed-models) names, moves everything that
used the old model to it, then deletes the old model, unless the user asked to keep it. Both models
are on the disk meanwhile, and nothing of the old one changes until the new one is installed and
checked. `src/domains/llms/model_update.py` holds the preview and the start, `update_steps.py` the
database steps, `update_runner.py` their place among the turns.

`GET /erudi/llms/{llm_id}/update` is the confirmation's content:

```json
{
  "llm_id": 42,
  "name": "Qwen3 4B",
  "target": {
    "llm_id": 7,
    "name": "Qwen3.5 4B",
    "base_repo": "Qwen/Qwen3.5-4B",
    "release_date": "2026-03-02T00:00:00+00:00",
    "artifact_size_bytes": 2600000000
  },
  "to_download": true,
  "size_difference_bytes": 300000000,
  "conversation_count": 7,
  "assistant_count": 1,
  "assistant_conversation_count": 2,
  "disk_free_bytes": 120000000000,
  "disk_required_bytes": 3673741824,
  "enough_disk": true
}
```

`disk_required_bytes` is the download plus 1 GiB, which the database and the system keep to write
in. A size or a free space that cannot be read is `null` and refuses nothing. `to_download` is
`false` when the new model is already installed and only the move is left (`move_failed`, below).

```bash
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/42/update \
  -H 'Content-Type: application/json' \
  -d '{"target_base_repo": "Qwen/Qwen3.5-4B", "keep_old": false}'
```

The backend computes the target again and compares it with the one confirmed: a catalog refresh can
change it in between. The release is named by its base repository, since a refresh can change row
ids. A refused start is a **409** whose `error.detail.reason` is one of:

| `reason` | When | Also in `detail` |
|----------|------|------------------|
| `updating` | An update that replaces this model, or that installed it, is under way. The preview, a delete of either model and a re-bind onto either answer it too | `downloading` (a cancel can still end it), `job_id` |
| `no_update` | No newer release to download: none, none that fits, already installed, or a KB assistant (its base carries the update). The preview answers it too | |
| `target_changed` | The release is no longer the one confirmed | `preview`, the new preview |
| `download_running` | Another download is pending or running | |
| `disk_full` | Less than `disk_required_bytes` free | `disk_free_bytes`, `disk_required_bytes` |

The answer is an ordinary download job, [polled and cancelled](#polling-and-cancelling) like any
other. Its `update` field (`null` on an ordinary download) says how far the update is:
`{"old_llm_id": 42, "keep_old": false, "state": "pending", "error_code": null}`.

| `state` | Meaning |
|---------|---------|
| `pending` | Nothing of the old model changed. The job reads `completed` before the move, while the new model is checked |
| `moved` | Conversations and assistants are on the new model; the old one goes once nothing uses it |
| `done` | Over. `old_llm_id` is `null` once the old model is deleted |
| `not_applied` | Over. Nothing moved and the old model is as it was: the download failed or was cancelled (the job says which), or `error_code` says why |

The update is over in `done` and `not_applied`, and as soon as there is an `error_code`:

| `error_code` | With | Meaning |
|--------------|------|---------|
| `new_model_unusable` | `not_applied` | The files downloaded could not load: a missing or empty part, an unreadable header, an architecture mlx-vlm does not ship |
| `loses_images` | `not_applied` | The old model reads images, the files downloaded do not |
| `loses_tools` | `not_applied` | The engine parses the old model's tool calls, not the new one's |
| `new_model_missing` | `not_applied` | The new model was removed meanwhile |
| `move_failed` | `not_applied` | The move failed after its retries, or a capability of the old model could not be read on the new one. The old model reads `available` again: starting the update once more finishes it with nothing to download |
| `delete_failed` | `moved` | The old model could not be deleted after the retries. The user can delete it; the next start tries again |

**In the window**, the **Update** button of the installed model's row reads the preview and asks
(`UpdateModelModal`); what the preview does not know is left out of its sentences. A `target_changed`
or a `disk_full` at the start asks again with the new facts, any other refusal is said and the list
read again. `useUpdateFollowUp` then polls the job from the download to the end of the update, and the
row and the download widget say the step, with a Cancel during the download. Only the backend's answers
move it on: a poll without an answer is tried again (after 2 s, then up to 15 s apart), and a cancel
that could not be sent says so and changes nothing. The updates under way are kept in the window's
storage, so a reload, or the next launch, takes them up and says how they ended.

An update does not start while a model downloads (`download_running`), but `POST /llms/{id}/download`
accepts a download while an update runs: both go on. The one widget shows, in this order
(`widgetOrder` in `utils/downloadWidget.js`): what stopped and waits for the user, the latest first;
what downloads, the first started first; the last steps of an update; what ended as asked. Each other
one has a line in the panel, which a click brings to the front.

Each step bumps `completionCount` of the download context: every page that lists the models
reads them again, and every conversation on screen its model and its settings
(`useConversationThread`, for the conversation page and each Arena panel alike). A panel goes on in the
same conversation; what the user set on it stays, except a value the backend replaced, since they
picked no other model. A page that held the old model (the home page's pick, the Knowledge Base form)
moves to the new one (`modelSuccessors.js`).

**The checks** read files and load nothing (`assert_complete_artifact` of the engine): every weights
file the index names and every part of a split one, present and not empty; on MLX, an architecture
the installed mlx-vlm ships; on llama.cpp, a header Erudi's reader reads. Whether llama.cpp knows
the architecture that header names is only told by a load.

**The move** is one transaction, under the engine's generation lock:

- the old model's conversations go to the new one, without counting as activity: the history keeps
  its order. A temperature, a top-p or a length limit still at the old model's recommendation takes
  the new model's; one the user set stays. When the old model is kept, ephemeral conversations stay
  on it, so an open Arena panel runs the model it names;
- its KB assistants take the new model's weights and descriptive fields, as a
  [re-bind](#rebinding-an-orphaned-assistant) does, and keep their ids, names and conversations;
- the values saved for the old model with `/config global` that say how the user works (effort,
  compaction threshold, web search, instructions) are saved for the new one. The saved temperature
  and top-p are not: they were set against the old model;
- an approval card asked under the old model is refused, as on a model switch.

**The deletion** waits for the turns, titles and compactions already open, which may still load the
old weights, then for the generation lock; it interrupts nobody. Conversations opened on the old
model in the meantime move first, and their turns are waited for in turn. The loaded old model is
unloaded before its files go.

**An interruption** is resolved from the job by the next start (`finish_updates_at_start`): a
download that did not finish is dropped like any other, a complete one is checked and moved, and an
old model whose deletion was still due is deleted. A step that fails is tried again after 1, 5 and
30 seconds, then given up with its `error_code` and one ERROR; at the start it is tried once.

## Deleting a model with dependents

`DELETE /erudi/llms/{id}` is permanent, and refuses to run while the model is downloading (400) or
while an update still needs it (409, `detail.reason` is `updating`), as the model it replaces or as
the one it just installed.

Deleting a **KB assistant** is a direct 200: its weights belong to its base model and are left
untouched, its `KnowledgeBase` is deleted, and cascades sweep its documents and `rag.kb_chunks`.

Deleting a **base model that has dependent assistants** is guarded. Without the opt-in, it returns
**409** carrying the dependents payload:

```bash
curl -X DELETE -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/42
```

```json
{
  "success": false,
  "error": {
    "type": "STATE_CONFLICT",
    "message": "Base model 'Qwen3 4B' has 2 dependent KB assistant(s). Retry with orphan_dependents=true to delete it anyway; the assistants remain and can be rebound to another base.",
    "detail": {
      "assistants": [
        { "id": 108, "name": "Financial Reports", "kb_id": 7, "conversation_count": 3 },
        { "id": 111, "name": "Support Handbook", "kb_id": 8, "conversation_count": 0 }
      ],
      "own_conversation_count": 5,
      "total_conversation_count": 8
    }
  }
}
```

(Every error `message` is returned with a support-contact sentence appended by
`AppBaseException`; it is elided above for readability.)

The same payload is available up front:

```bash
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/42/dependents
```

To proceed anyway:

```bash
curl -X DELETE -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" 'http://127.0.0.1:27182/erudi/llms/42?orphan_dependents=true'
```

The base is deleted, the assistants **remain** with a dangling link (`weights_available` becomes
`false`), and every conversation bound to the base has its `llm_id` nulled server-side rather than
being deleted.

A delete that goes through first unloads the resident model it would strand. For a base model
that is the loaded model whether it was loaded under the base's own id or under a dependent
assistant's, since the engine matches the weights folder the child runs on
(`BaseEngine.serves_artifact_under`). Deleting an assistant keeps the files, so it strands no
child: a child keyed to the assistant is re-keyed to the surviving row that shares the weights
(the base first) and stays loaded; it is unloaded only when no such row remains. A refused
delete (409) unloads nothing.

### Rebinding an orphaned assistant

```bash
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/108/rebind \
  -H 'Content-Type: application/json' \
  -d '{"new_base_llm_id": 57}'
```

This re-copies where the new base runs (its `link`, or its provider and the provider's id for it) and
its descriptive fields onto the assistant, keeping the assistant's own name, description and KB
wiring. The target must be a non-assistant model: a local one whose weights exist on disk and that no
update is about to delete, or one of a [cloud provider](providers.md); anything else returns 409.
A child loaded for the assistant on its former weights is not reused: a loaded model is the one
whose weights it runs.

## Route list

Regenerated from `backend/src/domains/llms/endpoints.py`.

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/erudi/llms/` | Every model, local and remote |
| `GET` | `/erudi/llms/local` | Installed models (`local = 1`) and the assistants made from a cloud model (`local = 3`, with their `provider`), each with its Update state |
| `GET` | `/erudi/llms/remote` | Catalog entries (`local = 0`) |
| `GET` | `/erudi/llms/search?name=` | Search the catalog by name |
| `GET` | `/erudi/llms/search/huggingface?q=&limit=` | Live Hugging Face search in the engine's format |
| `GET` | `/erudi/llms/loaded` | The model in memory (`{"llm_id", "name"}`), or `null` |
| `POST` | `/erudi/llms/loaded/unload` | Unload the model named in the body (`{"llm_id": ...}`) now: `204` (also when nothing is loaded), `409` while busy or when another model is loaded |
| `GET` | `/erudi/llms/{llm_id}` | One model |
| `GET` | `/erudi/llms/{llm_id}/dependents` | KB assistants and conversation counts a delete would affect |
| `GET` | `/erudi/llms/{llm_id}/conversation_defaults` | The values a new conversation on the model starts from, with their source |
| `PUT` | `/erudi/llms/{llm_id}/conversation_defaults` | Save or clear values for the model (`/config global`) — see [Conversation defaults per model](conversations.md#conversation-defaults-per-model) |
| `PUT` | `/erudi/llms/{llm_id}` | Update metadata (`LLMCreate` body) |
| `DELETE` | `/erudi/llms/{llm_id}?orphan_dependents=` | Delete, guarded by the dependents check |
| `POST` | `/erudi/llms/{assistant_id}/rebind` | Re-point an orphaned KB assistant (`{"new_base_llm_id": ...}`) |
| `POST` | `/erudi/llms/{llm_id}/download` | Download a catalog entry (no body) |
| `GET` | `/erudi/llms/{llm_id}/update` | What updating the model would do — see [Updating a model](#updating-a-model) |
| `POST` | `/erudi/llms/{llm_id}/update` | Start its update (`{"target_base_repo": ..., "keep_old": false}`) |
| `POST` | `/erudi/llms/download/huggingface` | Download by repo id (`HFDownloadRequest`) |
| `POST` | `/erudi/llms/downloads/{job_id}/cancel` | Cancel a running download |
| `GET` | `/erudi/llms/downloads/{job_id}/status` | Poll one download job |
| `GET` | `/erudi/llms/downloads/status` | Most recent job active in the last 60 s |

The two `loaded` routes are declared before every `/{llm_id}` route, which would otherwise read
`loaded` as an id. There is no training route.

## Memory and the idle unload

Only **one model is resident at a time**. `BaseEngine` keeps `_model`, `_tokenizer`, `_model_id` and
`_last_used` as class attributes shared across requests, guarded by a lock, and a background monitor
started in the FastAPI lifespan (`start_cleanup_task`) ticks every 30 seconds and calls `cleanup()`
when the model has been idle longer than `_max_idle_time` (`backend/src/engines/base_engine.py`).

`_max_idle_time` is the Settings card **Unload the model when idle**: 5, 15, 30 or 60 minutes, or
**Never** (`user_settings.idle_unload_minutes`, `0` for Never, 5 by default). At the default an idle
model is released about 300 to 330 seconds after its last use; with Never it stays loaded however
long it is unused. The lifespan applies the stored delay to the engine that runs, after the
CUDA-to-CPU swap, and `PUT /erudi/user_settings/` applies a change at once, without a relaunch
(`BaseEngine.set_idle_unload_minutes`). It governs the chat model only: the knowledge-base embedding
model, once used, stays loaded until the backend stops. Nothing shorter than five minutes is offered, because the memory
brake's idle timings are calibrated against a reap at five minutes or later; with Never the brake
still acts when the computer runs short of memory.

The conversation settings window's Model section (opened from the settings icon of a
conversation's header and of the home page's model line) shows a small red **Unload <model>** button while a model is loaded, naming it whichever conversation
loaded it (`GET /erudi/llms/loaded`, which checks that the inference child is alive, read when the
window opens, when an answer starts streaming, once a turn has completed, when the conversation's
model changes, and after an unload). Pressing it calls `POST /erudi/llms/loaded/unload` with the
`llm_id` it names, which runs `BaseEngine.unload` under `try_generation_guard`: while an answer, a reload, a memory-brake sample or the idle check
holds the engine (waited out for at most 2 seconds) it answers 409 "The model is busy; try again in
a moment." and nothing is interrupted; when another model is loaded than the one named it answers
409 "Another model is loaded now." and nothing is unloaded, not even the loaded model's idle clock
restarted (the button then names the loaded model) — a model sharing the loaded one's weights (a
KB assistant and its base) is not "another model": its id unloads the child too;
otherwise the model goes through the same `cleanup()` as an idle unload, so on llama.cpp a window
the memory brake reduced recently stays reduced at the next load. The cleanup thread is shielded: a
request cancelled meanwhile keeps the lock until the thread is done, the record is written, then the
cancellation is raised.

The next request reloads an unloaded model, which costs the usual load time; the next turn of an
existing conversation says why it reloads (`memory_reload` with `reason: "idle"` after the idle
delay, `"manual"` after the Unload button; a new conversation shows its usual first-reply hint).
Switching to another model swaps the resident one — unless the two rows share one weights
folder (a Knowledge Base assistant and its base model): one inference child serves one set
of weights, so switching between them, in a conversation or between Arena panels, re-keys
the running child instead of restarting it, and `GET /erudi/llms/loaded` then names the
model that last used it. The Unload button works under either name.

Do not instantiate engines. Call class methods on the result of `BaseEngine.get_engine()`; the
selected engine is also available as `src.core.config.LLM_Engine`.

## Related pages

- [Knowledge Base](knowledge_base.md) — turning an installed model into a KB assistant.
- [Conversations](conversations.md) — using an installed model in a chat.
- [Hardware Detection](hardware.md) — the scores and the recommended size window.
- [API reference](../reference/llms.md) — generated from the docstrings.
