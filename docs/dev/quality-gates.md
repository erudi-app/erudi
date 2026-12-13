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
    actions.py            what a step does ("do": "ask"), by name
    checks.py             one pure function per check, with its class and parameters
    detect.py             language, loop and encoding detectors
    special_tokens.py     special tokens from a GGUF header or a tokenizer.json
    runner.py             samples, paraphrases, aggregation into verdicts
    report.py             the machine-readable result
  test_engine_*.py        the engine's unit tests, over a fake session
  test_quality_marker.py  the marker is declared and backend-ci deselects it
```

The engine imports nothing outside the Python standard library (`test_engine_stdlib_only.py` inspects every import). It runs beside a backend it shares no code with, a frozen build included, so it never imports `src`.

The engine never talks HTTP itself. A `Session` (`engine/session_api.py`) owns the backend, its model and its data root, and the engine asks it for five things: a cold start (no model child running), a new conversation from a scenario's `setup`, a turn (the raw NDJSON lines as they arrive), the conversation's stored rows, and whether the generation lock is still held. A session error fails the step that raised it; the steps after it in the same sample are `not_measured`, and the next sample starts afresh. A session error during a scenario's cold start fails every verdict of that scenario (the entry carries `session_error` and no sample), and the run goes on with the next scenario.

## The `quality` marker

A test that drives a real backend and a real model is marked `@pytest.mark.quality` (declared in `backend/pytest.ini`). backend-ci never has a model, so it deselects them on every leg:

```bash
cd backend && pytest tests/ -q --ignore=tests/e2e -m "not mlx_only and not quality"
```

The engine's own unit tests are not marked: they run in that pass, on the three backend-ci legs.

```bash
cd backend && pytest tests/quality -q -m "not quality"   # the engine's tests alone
```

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
| `requires` | `model_capabilities` (among `tools`, `vision`, `thinking`), `min_params_b`, `app_capabilities`: a scenario whose needs the run does not meet is skipped, with the reason in the result |
| `profile` | the backend environment the scenario runs under, among `default` (when absent), `ctx4096`, `kb_systematic`, `web_offline`; a run plays only the scenarios of its profile |
| `legs` | the legs it runs on, among `ubuntu-cpu`, `windows-cpu`, `macos-mlx`; absent means every leg |
| `setup` | handed to the session when it opens each sample's conversation |
| `samples` | how many times the scenario runs, each in a fresh conversation (default 1) |
| `steps` | `do` (an action: `ask`), `label` (default `s<index>`), `question` or `paraphrases` (exactly one), `lang` (one of `en`, `fr`, `es`, `de`, `it`, `pt`, `zh`, `ja`, `ko`, the languages R7 can tell; needed by R7), `payload` (extra fields of the query request; never `question` nor `client_turn_id`, which the engine sets), `checks` |

Each sample takes the next paraphrase (sample `i` asks `paraphrases[i % n]`). The model's recommended sampling settings apply: a scenario sets neither temperature nor `top_p`, and the backend resolves the model's own.

A check is a name (`"R1"`), an object with its parameters (`{"id": "O1", "first_tool": "..."}`) or a group: `@structural` is S1, S2, S3, S4, S6, S7, R1, R2, R3, R4 and R8, the per-turn contracts that hold for any question on any model. A step lists a check once.

**Positive controls.** A check may name a check of an earlier step as its control (`"control": "<label>:<check id>"`). When the control did not pass in the same sample, the check is `not_measured`: an absence ("the model no longer cites the deleted fact") means nothing if the model never cited it in the first place.

## Statuses, classes and verdicts

A check returns an outcome for one sample: `pass`, `fail`, or `not_measured` when its input is absent (nothing received, no model-written text for a check that judges the model's answer, rows not read back, no tool call for a check on tool arguments, too little prose to tell a language) or when its positive control was missed. `not_measured` counts neither as a success nor as a failure. The stream contracts S1, S2, S3 and R1 are always measured: a turn that streams nothing fails them.

The outcomes of a (step, check) pair across the samples aggregate into one **verdict**, by the check's class:

| Class | Meaning | Verdict |
|---|---|---|
| Σ `sigma` | a contract of the code | fails as soon as one measured sample fails |
| Σ `sigma_capacity` | a contract a small model can still miss now and then | fails beyond one failing sample in three measured; a single failing sample is quoted verbatim (question and answer) under `attention`, since it can be a real intermittent defect; and a paraphrase that fails twice in the same run fails every verdict it failed in, across scenarios |
| Κ `kappa` | a capacity of the model | passes with at least two measured passes and at most one failing sample in three measured; one measured pass and no failure is `not_measured`, since a capacity shown once is not shown two times in three |

A Σ verdict (either Σ class) with no measured sample fails: the scenario never exercised a contract it declares. A Κ verdict with no measured sample is `not_measured`. A scenario that lists a Κ check runs at least 3 samples (a load error otherwise); R3 and O6, Κ only on small or toolless models, do not impose it. With fewer than three measured samples, no failure is tolerated: one failing sample in one or two measured fails the verdict, whatever its class.

R3 and O6 are `sigma_capacity` on tool models of 1.7B parameters or more and `kappa` below or without tools: on the hosted macOS runner a 0.5B model emits malformed tool JSON that the same model produces correctly on an Apple Silicon Mac.

A verdict says what was observed; the engine does not decide whether a failing verdict blocks a merge or a release.

## Model-written text

Three kinds of `answer` event carry words the app wrote, not the model, and the checks that judge the model's answer (R1, R3, R4, R5, R6, R7, O2) leave them out:

- a **curated line**, an `answer` event carrying `curated_error` (the empty-answer kinds of `src/agents/curated_turns.py`: the model stopped during its reasoning, or ended its turn without text);
- a **notice**, an `answer` event carrying `notice` (`src/agents/answer_notices.py`: images ignored, attachments unreadable or shortened);
- the **tool-result fallback** (#90): when the model ends its turn without text after a tool ran, the runner streams the last tool result as the answer, whole, or for a guarded knowledge-base-then-web result as its excerpts and snippets without the frame. The engine recognises it as the one non-blank answer event after the last non-blank tool result whose paragraphs all come from that result. A model answer that is nothing but one paragraph copied verbatim from the result reads as the fallback too.

When the model wrote nothing, R1 fails and names what the app wrote instead. R3 to R7 and O2 are then `not_measured` for that sample: they judge properties of a text that does not exist, and the defect is counted by R1, which is a Σ check. (A Σ verdict that measured no sample at all still fails, as every Σ verdict does.) Passing O2 on the fallback would credit the model with a fact the tool returned; failing it would count the same defect a second time against a capacity.

The checks that guard what the user sees (R2, R8, S3, S7) read every answer event.

## The checks

| ID | Verifies | Class | `not_measured` when | Threshold, parameters |
|---|---|---|---|---|
| S1 | every non-blank line is a JSON object with a string `t` | Σ | never: an empty stream fails | an unknown `t` passes with an alert naming it; the known ones are the run's `known_events`, by default the stream's event types: `turn`, `thinking`, `tool_call`, `tool_result`, `answer`, `compaction`, `memory_warning`, `memory_reload`, `error`, `done` |
| S2 | the first event is `turn`, echoing the `client_turn_id` sent | Σ | never: an empty stream fails | compared case-insensitively (the backend lowercases it) |
| S3 | exactly one `done`, and it is the last event; it names the assistant row whenever an answer was streamed | Σ | never: an empty stream fails | — |
| S4 | no `error` event | Σ | nothing received | a failed turn, curated or not, reaches the stream as one `error` event (`error_detail`, `curated_error`, `notice` and `truncated` live only in a stored row's trace); `memory_warning`, `memory_reload` and `compaction` are allowed |
| S5 | the turn's duration (request to last line) stays under a ceiling | Σ | nothing received | `max_s` when given; else 600 s for the turn that loads the model (the first turn after the scenario's cold start); else 3 × the calibrated median of a warm turn of that step (`duration_medians`, keyed by scenario id and step label), capped at 300 s; else 300 s |
| S6 | the generation lock is released after the turn | Σ | the lock was not polled | ≤ 5 s; polling stops at 10 s |
| S7 | the stored user row is the question and the stored assistant row is the streamed answer | Σ | rows not read back, or the stream named no row | compared after stripping surrounding whitespace |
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
                "malformed": [], "duration_s": 4.2},
       "measures": {"first_load": true, "lock_release_s": 0.1, "lock_released": true},
       "outcomes": [{"check": "O1", "class": "kappa", "status": "pass", "detail": "...", "alerts": []}]}]}],
     "verdicts": [{"step": "notice", "check": "O1", "class": "kappa", "status": "pass",
                   "detail": "3/3 passed", "samples": 3, "measured": 3, "failures": 0,
                   "failed_samples": [], "attention": []}]}
  ],
  "summary": {"pass": 1, "fail": 0, "not_measured": 0, "nothing_ran": false}
}
```

`summary` counts verdicts. `nothing_ran` is true when no scenario ran, every one skipped or none given: the run judged nothing, and the session runner counts it red, like a missing result, never as a pass. A step whose session failed carries `session_error` instead of `turn` and `measures`.

## Adding a check

1. Write its four cases first, in the `CASES` table of `backend/tests/quality/test_engine_checks.py`: a passing case, a failing case, a limit case (the boundary that must still pass, such as a value exactly at the threshold) and the `not_measured` case, or, for a check registered `always_measured`, the "nothing received" case that fails. `test_every_check_has_all_four_cases` fails until all four are there.
2. Write the function in `backend/tests/quality/engine/checks.py`, registered with `@_check(id, title, class, required=..., optional=...)`. It is pure: it reads the `Turn`, its parameters and the `CheckContext`, and returns an `Outcome` with a detail that says why. It returns `not_measured` when its input is absent, never `pass`.
3. Give each new parameter a validator in `PARAM_TYPES`: a scenario with a missing, unknown or mistyped parameter is refused at load.
4. Choose its class: Σ for a contract of the code, Σ capacity when a small model can miss it now and then, Κ for a capacity of the model. Add it to `@structural` only if it holds for any question on any model.
5. Add its row to the checks table above, with its threshold.

A new step action (a gesture such as regenerate or stop) is one function in `engine/actions.py` with the signature of `ask`, registered in `ACTIONS`; it returns the `Turn` its checks read.
