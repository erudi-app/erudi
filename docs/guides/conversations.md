---
title: Conversations
description: Creating conversations, the NDJSON streaming contract, and how conversation state is kept.
---

# Conversations

A conversation binds one installed model to a thread of messages and a set of generation parameters.
Answers are produced by a LangChain agent whose state lives in a LangGraph checkpointer; the
`messages` table keeps the full history for display.

All routes are mounted under `/erudi/conversations` on `127.0.0.1:27182`.

## Creating a conversation

```bash
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/ \
  -H 'Content-Type: application/json' \
  -d '{"llm_id": 57}'
```

`ConversationCreate` has one required field, `llm_id`. Everything else is optional and, when left
out, is resolved for that model rather than hard-coded. The first value that exists wins:

| Field | Type | When omitted |
|-------|------|--------------|
| `llm_id` | int | required |
| `temperature` | float, 0.0–2.0 | saved for the model, else the model's recommendation (`sampling_defaults`), else 0.2 |
| `top_p` | float, 0.0–1.0 | saved for the model, else the model's recommendation, else 0.95 |
| `max_tokens` | int, 1–32768 | resolved from the model's own defaults — see [Output budget](#output-budget) |
| `custom_prompt` | string, no character cap | saved for the model, else empty |
| `web_search_enabled` | bool | saved for the model, else the global default from `GET /erudi/user_settings/` |
| `reasoning_effort` | `none` \| `low` \| `medium` \| `high` \| `xhigh` | saved for the model, else the global default from `GET /erudi/user_settings/` |
| `compaction_threshold` | int, 50–90 in steps of 5 (percent) | saved for the model, else the global default from `GET /erudi/user_settings/` — see [compaction](#how-conversation-state-is-kept) |
| `ephemeral` | bool | `false` — see [Ephemeral conversations](#ephemeral-conversations); set at creation only |

"Saved for the model" is what `/config global` stored with `PUT
/erudi/llms/{id}/conversation_defaults` (see [Conversation defaults per
model](#conversation-defaults-per-model)). Without a settings row (a fresh database) the global
defaults are `medium`, off and 80. An explicit value always wins, an empty `custom_prompt` included.

There is no `name` field: the conversation is created as `"New Conversation"` and renamed later.
Once created, the conversation **owns** its values — a later change to the model's saved values,
to the model's defaults, to the global web-search setting, to the global reasoning effort or to the
global compaction threshold never retro-affects it.

The response (`ConversationResponse`) carries `id`, `llm_id`, `name`, `created_at`,
`last_message_time`, `temperature`, `top_p`, `max_tokens`, `custom_prompt`, `web_search_enabled`,
`reasoning_effort`, `compaction_threshold`, `ephemeral`.
`llm_id` is nullable: deleting the bound model nulls it server-side and the conversation survives,
unbound, until it is pointed at another model.

## Ephemeral conversations

A conversation created with `"ephemeral": true` is deleted when the user leaves it. In the app, the
home page has a private-browsing **ghost** icon at its top right, off by default (its tooltip:
"This conversation is deleted when you leave it."); clicked, it turns green and a discreet line
under the greeting says "Ephemeral conversation: nothing will be kept"; a second click turns it
off. It applies to the conversation the next message creates. The flag is a column of the conversation (`conversations.ephemeral`, `NOT
NULL`, `false` by default) and never changes afterwards: `PATCH` ignores it.

What differs from a regular conversation:

- **Never found again.** `GET /erudi/conversations/` and `GET /erudi/conversations/search` leave it
  out, so the sidebar never lists it, and the count of conversations a model shows before its
  deletion does not include it. `GET /erudi/conversations/{id}` still reads it: the open page needs
  it.
- **A badge.** The conversation header shows an **Ephemeral** badge, whose tooltip says the same
  thing as the ghost icon and that the conversation is not in the history.
- **No title.** The page asks for none, and `generate_title` streams nothing and stores nothing for
  it; the stored name stays `New Conversation`.
- **No export.** The "+" menu offers no **Export as Markdown**; `/export` typed exports nothing and
  a notice says the conversation is deleted when it is left, and `conversationExport.js` refuses an
  ephemeral conversation before anything reaches the main process.

**Leaving deletes it.** Leaving is the conversation id of the route changing (another conversation,
the home page, any other page) or the window closing or reloading (`pagehide`; on
macOS closing the window does not quit the app). `EphemeralConversationGuard`
(`frontend/src/components/`, mounted once inside the router in `App.jsx`) watches the route, not a
page unmounting (the conversation page stays mounted from one conversation to the next), and the
`pagehide` event, and calls `leaveConversation` (`frontend/src/utils/ephemeralConversations.js`).
It drops the conversation from the renderer's turn store (`dropConversation`,
`frontend/src/shared/turns/turnStore.js`, which owns every answer streaming and every queued
message — an ephemeral conversation never answers in the background), then sends
`DELETE /erudi/conversations/{id}` without asking; on `pagehide` the request
is sent with `keepalive` so it outlives the page. The abandoned answer is neither an error record nor
a red bubble. A conversation is deleted once, whatever the route does next, and a regular
conversation is never touched. A window reloaded on an ephemeral conversation then finds it gone and
says the conversation cannot be read.

The delete removes the row, its messages, its checkpointer thread and its pasted images (see
[Delete](#delete)), and deletes its work folder for good ([The agent's shell](shell.md); a
regular conversation's goes to the Trash). It waits for the turn in flight: the renderer's abort reaches the backend as a
disconnect, possibly after the DELETE, and the turn persists its partial answer in its `finally`,
after the generation lock is released. Each turn, title, manual compaction and take-back is
registered as work on its conversation from its first statement to its last write
(`backend/src/domains/conversations/turns.py`); the delete marks the conversation as closing, waits
for that work to end, and only then deletes. While it closes, a new turn is refused (`error` then
`done`, nothing written), a title is skipped, `/compact` and a take-back are a 404, and `GET
/erudi/conversations/{id}` is a 404 as for a deleted conversation (a page navigated back to during the
wait does not reload it). Nothing can therefore write a row or a thread after the delete.

What the renderer cannot delete, the backend does (`backend/src/domains/conversations/ephemeral.py`):

- **When the app quits**, the lifespan deletes every ephemeral conversation before it closes the
  checkpointer (for at most `SHUTDOWN_PURGE_SECONDS`, 10 s). The Electron main process waits longer
  than the backend's whole bounded shutdown before it kills it
  (`frontend/src/utils/backendShutdown.js`), but a purge past its bound, or a backend that is
  killed (the machine shutting down), leaves the rest: the sweep of the next start is the
  guarantee.
- **At the next start** (a crash, a force-quit, a killed backend), once the checkpointer is open
  and before the first request, every ephemeral conversation left over is deleted, then every
  checkpointer thread whose conversation no longer exists: a delete interrupted between the rows
  and the thread leaves one, and once the row is gone nothing tells whether the conversation was
  ephemeral. Such a thread is never read again and would be handed to a later conversation that got
  the same id, so every one goes.

Each sweep writes one `INFO` line with its count (`Ephemeral conversations purged at startup: N`,
`Orphan conversation threads purged at startup: N`, `Ephemeral conversations purged at shutdown:
N`).

What the flag does not cover: the model's own memory while it stays loaded, the backend log (which
records each question at `INFO`, see [privacy](../privacy.md)), and whatever the operating system
keeps. The interface says what happens and nothing more.

## Asking a question

`POST /erudi/conversations/{id}/query` streams the turn as **NDJSON** (`application/x-ndjson`): one
JSON object per line, no SSE framing.

```bash
curl -N -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is the capital of France?"}'
```

```
{"t": "turn", "user_message_id": 311, "client_turn_id": null}
{"t": "thinking", "text": "The user asks for a capital city."}
{"t": "answer", "text": "The capital of France"}
{"t": "answer", "text": " is Paris."}
{"t": "done", "user_message_id": 311, "assistant_message_id": 312}
```

Request body (`ConversationQuery`):

| Field | Type | Purpose |
|-------|------|---------|
| `question` | string | required, except with `regenerate` (left out or empty) |
| `images` | list of strings | base64 data-URL images attached to the question (vision models), the original files' bytes: the model reads a copy at half their width and height (see [What the model reads of an image](#what-the-model-reads-of-an-image)) |
| `image_paths` | list of strings | local paths parallel to `images`, empty string when unavailable |
| `attachments` | list of strings | local paths of documents, or of folders of documents, attached to this question |
| `temperature`, `top_p`, `custom_prompt` | optional | per-turn overrides of the conversation's settings; left out, the conversation's stored value applies (an explicit empty `custom_prompt` runs the turn without instructions) |
| `max_new_tokens` | optional | accepted and ignored — see [Output budget](#output-budget) |
| `client_turn_id` | optional string | the client's name for this turn: a UUID it generates, in the canonical 8-4-4-4-12 hexadecimal form, either case (anything else is a 422); it is kept in lowercase. It names one turn of its conversation: a name already used there is a **409** (`STATE_CONFLICT`, `detail: {"reason": "turn_id_reused"}`) and nothing is written. Kept on the user row (`messages.client_turn_id`, unique per conversation) and used as the id of the question's `HumanMessage` in the checkpointer thread, so an operation on the turn after it ended finds it by identity: in the table always, in the thread once the agent has started (see [Persistence of a turn](#persistence-of-a-turn)). Left out, the row has none and the thread's question gets a generated UUID |
| `regenerate` | optional boolean | `true`: answer a message again, as a new turn named by `client_turn_id` (then required, and new): the message and everything after it — later messages included — leave both stores. The request carries no question, images or attachments (any of them is a 422): the backend rebuilds the message from its stored row. See [Regenerate the answer](#regenerate-the-answer) |
| `regenerate_user_message_id` | integer, with `regenerate` | the row id of the message whose answer the user asked to regenerate — the answer's source message, any user row below the summarized-zone boundary (required with `regenerate`, a 422 without it) |
| `edit_of_message_id` | optional integer | edit the user row of this id: it and everything after it — later questions included — leave both stores, and this request's content (question, images, documents, like a normal send) takes its place as the new turn named by `client_turn_id` (then required, and new). Exclusive with `regenerate` and `queue_id` (422). See [Edit a message](#edit-a-message) |
| `queue_id` | optional string | the queued message this query sends (see [Queued messages](#queued-messages)), in the same UUID form. Its queue row is deleted in the transaction that writes the question, so the message is never both queued and sent; a `queue_id` that names no message queued in this conversation (sent already, put back by the settle, deleted, never queued) is a **409** (`STATE_CONFLICT`, `detail: {"reason": "queue_item_gone"}`) and nothing is written. The question keeps `client_turn_id` as its name |

`backend.log` records the values each turn runs with, overrides included, in one line:
`Turn settings: conversation=<id>, model=<llm_id>, effort=<level>, temperature=<t>, top_p=<p>,
threshold=<percent>, web_search_toggle=<True|False>, custom_prompt_chars=<n>` (the instructions'
length, never their text). `web_search_toggle` is the conversation's switch: the `web_search` tool
rides the turn only when the model's tool calls also work on the engine (see
[Web search](#web-search)).

### Output budget

How long an answer may get is not a setting. There is no Max Tokens control, and neither
`max_new_tokens` on a turn nor `max_tokens` on the conversation decides it in normal operation.

The reason is what the parameter actually does: it is a server-side cut the model never sees. It
cannot make an answer shorter or more focused — it can only end one mid-sentence. A number chosen
in advance is therefore either too small (a truncated answer) or irrelevant, and the model itself
stops when it is done.

So every model call gets its budget computed from the window it is running in:

```
max_tokens = max(512, window − prompt − margin)      margin = max(256, 10 % of the estimated part)
```

The window is the working window the loaded model runs with (see
[Context window](llms.md) and the working window below); the prompt is the whole request as it is
about to be sent — system prompt, knowledge-base block, history, and the tool schemas the call
carries — so a long conversation leaves a smaller budget than a fresh one, and each hop of a
tool-calling turn is budgeted again against its own longer history. The margin covers what the
estimate still cannot see, such as the chat template's own tokens; it applies to the estimated part
of the prompt only, never to the answers counted exactly (below).

There is no fixed ceiling above that: the window is the ceiling.

The prompt in that formula is counted in **real tokens** without tokenizing anything in the
backend, **message by message** (`backend/src/agents/token_accounting.py`): one ratio measured on
a request of one composition is wrong on a request of another (short English turns measure about
0.85, a long paste after them needs 1.0–1.2). Every call asks the server for its usage; the last
streamed chunk then carries the exact prompt size, and the client stamps that chunk with its own
`chars / 4` estimate of the same request, so `ratio = real prompt tokens / estimate` (clamped to
0.8–6; the knowledge-base block a request carried is taken out of both sides, since the next
request no longer carries it, and so are its images — their stored costs from the prompt size,
the estimator's 85 tokens each from the estimate, see [What an image
costs](#what-an-image-costs) — so the ratio is the text's; a request that carried a new image
measures no ratio, its usage measures the image instead). Then, for the request about to be
sent:

- the messages that were inside the last measured request — the latest request of the current
  turn, else the last turn's first request — cost `chars / 4 × ratio`;
- an answer the server generated (without reasoning) costs exactly its `output_tokens`; with
  reasoning, only the text the history replays is weighed;
- everything new — the question, a paste, a tool result of this turn, the knowledge-base block, a
  summary — costs `chars / 4` × the **script weight** of its own text: digits one token each when
  the loaded model's tokenizer splits numbers digit by digit (read once from the model's
  `tokenizer.json`, Qwen-style) and about a third of a token otherwise (Llama 3-style groups of
  three, and whenever the tokenizer is unknown or the engine is llama.cpp), Chinese, Japanese and
  Korean characters 0.65 token each, other non-Latin letters 0.4 token each, everything else
  `chars / 4`;
- the system prompt and the tool schemas cost the measured ratio, or their own script weight
  when nothing is measured yet (the first turn);
- each image the request carries costs what it costs the loaded model (see [What an image
  costs](#what-an-image-costs)), whatever rule weighs the text of its message.

The script weights are constants that depend on the tokenizer: on a model whose tokenizer splits
more finely (Japanese kana, a small vocabulary, Devanagari or Thai) the new text can be
under-counted until it has been sent once. This applies on every engine, llama.cpp included.

`llama-server` trims its own generation against what is actually left of the window.
`mlx_vlm.server` checks `prompt + budget ≤ window` against the real tokenised prompt before
generating and rejects the whole call otherwise. Where the ratio lags — the first turn in another
script, the first turn after a model swap — that rejection carries its own cure: it names the
exact prompt count. So the call is retried once, with a budget built from that number instead of
an estimate. Nothing is lost — the rejection arrives before any generation — and the turn then
answers normally. The retry checks the **allocated** window only — on Apple Silicon, the memory
bound the child enforces when memory binds. A prompt that fills the window on its own is not retried: no budget makes it fit, and it is
reported as a genuine overflow with the real numbers (see [When the prompt no longer fits the
context window](#when-the-prompt-no-longer-fits-the-context-window)). The compaction summary call
is never retried this way (see below).

Two values still matter at the edges:

- `Conversation.max_tokens` (and the model's `sampling_defaults.max_tokens`, clamped to
  `max_tokens_cap`) is the **fallback**: what a turn runs with when the engine cannot report the
  window it loaded with. The column is kept and resolved at creation; nothing writes it from the
  interface.
- `ERUDI_MAX_TOKENS` pins the budget for every call and wins over all of the above. It is a QA and
  development escape hatch, documented in `backend/.env.example`.

`max_new_tokens` stays on the request schema so an older client gets an answer instead of a 422.

### Attached documents

`attachments` carries filesystem paths, not bytes: the backend runs on the same machine as the
files, so nothing is uploaded. Each path is read through the same `DocumentReader` the Knowledge
Base uses (`.pdf`, `.docx`, `.xlsx`, `.csv`, `.txt`, `.md`), and a path that names a directory is
walked - the folder itself and one level below it, hidden entries skipped - for those extensions.
Up to 50 files are read per question. Each file is first copied into the conversation's own
folder, and read there.

The extracted text is injected into the user turn ahead of the question, one delimited block per
file:

```
[Attached file: report.pdf]
Revenue grew steadily during the first quarter.
[End of attached file]

What does it say?
```

The total is capped at 6 000 tokens per question (`ATTACHMENT_TOKEN_BUDGET` in
`src/utils/attachment_utils.py`), counted as the compaction counter counts: `chars / 4` × the
text's own script weight (an ASCII digit one token, a Chinese, Japanese or Korean character one
token), never under 1.2. That is about 20 000 characters of Latin prose and about 14 000 of short
lines dense in numbers. The counter is an estimate, not the model's tokenizer: on digit-dense
French lines it reads about 30 % under what a digit-splitting tokenizer such as Qwen's spends, on
English prose about 50 % over. A file that overflows the remaining budget keeps its longest head
within it and ends with `[truncated: file too large to include fully]`.

The files then **follow the window of the loaded model**, which is known only once the model is up: the
[memory brake](../dev/architecture/engines.md#the-memory-brake-mlx) may have shrunk it since the last turn. Right after the load the runner asks for
the turn's request in that window (`fit`, `services._fitted_message`): when what the question carries,
beside the system prompt, the tools, the images and what a compaction always keeps (a summary and the
last answer, `result_room.history_kept`, read from the thread), leaves less than an eighth of the window (1,024
tokens at least) for the answer, its files are shortened to what is left. A file that is cut anyway
also leaves a model with the shell the room to read one part more (`result_room.attachments_room`), up
to half of what is left. A file that was whole until then is named in a notice of its own. The turn is
refused with the "this message alone" wording (see
[When the prompt no longer fits](#when-the-prompt-no-longer-fits-the-context-window)) only when the
words themselves do not fit.

What the prompt sizes on the window — the [MCP servers' tools](mcp.md), the lists of skills and memories —
is planned again at the same moment when the window is not the one it was planned for (a model that was
not loaded). So is a turn resumed after a card, whose paused step keeps the tools it calls
(`services._with_paused_tools`): a smaller window may leave out the one just allowed.

On a turn that carries the [shell](shell.md), a block cut short also says how long the file is and
the command that reads on, from the page (a PDF) or the line where it stopped, and the block of a
type the reader does not know says where the file is, for `cat` (the first five files, then one
line for the others):

```
[truncated: file too large to include fully]
[41 pages in all. Read on with bash: doc "/erudi/attachments/report.pdf" 12-]
[End of attached file]
```

#### The copy a conversation keeps

Every document and image a message carries is copied into
`<home>/conversations/<workdir_id>/attachments` (`src/domains/conversations/attachments.py`) when
the message is sent, slipped into an answer, edited, or regenerated if it had no copy yet. The
message names its copy: the markers and the record below hold the copy's path, so a file you move,
change or delete afterwards takes nothing away from the conversation, on the screen, for a
regenerate or for the agent. A queued message is copied when it is sent; one put back in the conversation
after a restart, without an answer, names the originals until it is regenerated.

- **How.** A clone on APFS, else a copy; never a hard link, which would follow your later edits. It
  is read-only. A clone whose size, beginning or end is not the original's is thrown away and the
  bytes are copied. An image is written from the bytes the model is sent.
- **Pasted images** are one file: once the message is written, the one in `pasted-images/` goes,
  unless another message or a queued one still names it, and only when the copy is on the disk for good (`fsync`).
- **Bounds.** 200 MB a file, 1 GB a conversation, and 1 GB must stay free on the disk. Past one of them,
  or when the disk refuses, the question goes on from the original, whose path the message then
  keeps, and the notice `attachments_not_kept` says why.
- **Names.** The original's, composed (NFC), without control characters nor the ones Windows or a
  quoted word of the shell mind (replaced by `_`) nor square brackets (by round ones), 100 characters at most. The same file sent again is the
  copy already there; another content under the same name gets a number (`report-2.pdf`).
- **When it goes.** With the conversation. And when you **send a message from the message box**: a copy no
  message or queued message names any more (its message was taken back, or edited without it) is
  deleted before the agent runs. No other turn deletes any, neither a regenerate, an edit, a queued
  message that leaves by itself nor an answer resumed after a card: the message box may hold the
  message taken back, and the copy may be all that is left of the file.

When a summary absorbs the messages that carried them, the names of the conversation's attachments (20 at most,
then their count) are written after it, in the thread's summary message: only those a message still
names, never those of one taken back. For a turn whose model has the shell, each stands as the exact
command that reads it again (`doc /erudi/attachments/report.pdf`, `look` for an image when the model
sees them; `documents.reading_command`), since nothing else of the thread says where it is; without
the shell, by its name alone. They are not part of the summary the interface shows, and the next
summary does not read them: it gets the ones of its own time.

A file that cannot be read never fails the turn: its block says so in the model's view, and the
answer opens with an italic notice naming the file and why - unsupported type, missing file, no
extractable text (Erudi bundles no OCR tier, so images and scanned PDFs land here), or an extractor
failure. Truncated files are named in a second notice of their own, and images the model cannot see
in a notice before both.

Each notice (`src/agents/answer_notices.py`) is one `answer` event carrying
`notice: {"kind", "params"}`, its English line in italics, followed by a blank line:

| Kind | `params` | Notice |
|------|----------|--------|
| `images_ignored` | — | The turn carries images and the model is not positively vision-capable |
| `attachments_unreadable` | `files`: `[{"name", "reason"}]`, `reason` a key of `attachment_utils.REASON_TEXT`: `missing`, `unsupported`, `pending_vision`, `empty`, `unreadable`, `failed`, `empty_folder`, `too_large` (see [the reader's bounds](knowledge_base.md#supported-formats)), `too_many` (no `name`, with `limit`, the file cap); optional `more` | Files the reader could not turn into text |
| `attachments_truncated` | `files`: the names; optional `more` | Files shortened to fit the budget, or the window of the loaded model |
| `attachments_not_kept` | `files`: `[{"name", "reason"}]`, `reason` one of `too_large`, `conversation_full`, `disk_full`, `no_access`, `not_saved`; optional `more` | Files and images the conversation keeps no copy of |

`files` names at most the first 20 files (`NOTICE_FILES_SHOWN`); `more` counts the others, said
"and 3 more". The model never sees a notice: it is added to the answer the database stores, not to
the conversation's state (the checkpointer holds the model's own answer only). The English line is what the message content stores, what an older interface shows;
the trace keeps `{"t": "notice", "kind", "params"}` per notice, pinned like an `error_detail`. The
renderer rebuilds the English line from its `en` catalog, which says exactly what the backend writes
(`backend/tests/fixtures/answer_notices.json` holds both sides to the same lines), finds it in the
content, and shows `chat:notices.<kind>` in the interface language in its place
(`frontend/src/utils/answerNotices.js`): the file names joined as a list of that language, each
reason from `common:fileReasons.<reason>`, live, after a reload, after a language switch, in an
Arena panel and in the Markdown export. A message stored before notices carried their kind, a kind
or a reason the interface has no key for, or content that no longer holds the line shows as stored.
A new kind is one entry of `NOTICE_KINDS`, `chat:notices.<kind>` in the four locales and a case of
the fixture.

Both marker paths are percent-encoded when stored — `%` as `%25`, then `]` as `%5D` — so a path
holding a closing bracket cannot end its own marker; the renderer decodes them in
`frontend/src/utils/messageContent.js`.

What the conversation *stores* is only a `[file_path:/abs/path]` marker per attachment, next to the
`[image_path:...]` markers images use. The extracted text rides the live turn and is never persisted
as message content, so a reloaded conversation shows which documents a turn carried without dragging
their contents through history forever. The content is for display: a marker-like text the user
typed in the question reads like a marker there. What the question really carried is recorded
apart, in the row's `messages.attachments`: `{"question": <the words as typed>, "image_paths":
[...], "attachments": [...]}` — one image path per image (`""` for an image sent without a file),
and the documents a folder was expanded into, as the markers show them. A [regenerate](#regenerate-the-answer)
sends the question again from that record, and the pasted images a row's removal deletes are its
recorded ones, never a path a typed text names.

The composer judges an image by its content, never by its name or declared type: before a file is
attached, its first bytes must be a PNG, JPEG, WebP, GIF or BMP signature
(`frontend/src/utils/imageSignature.js`, the check the reader below shares) and the browser must
decode it (`createImageBitmap`). When several files are picked, the ones that fail the check never take a slot from the others, and the
message names the budget first when verified images were left out. A text file renamed `.png` is refused with "That image could not be
read", with no thumbnail, and the data URL carries the type the bytes announce. Should an image the
model cannot decode reach it anyway, the data URL its error quotes is reduced to
`data:<mime>;base64,<N chars>` in the turn's Details, in `backend.log` and in the MLX child's log.

A reloaded conversation shows its images again by reading each `[image_path:...]` file through the
Electron main process (`fs:readImageAsDataURL`, `frontend/src/utils/imageReader.js`). The reader
takes any folder, since an image may have been attached from anywhere on the disk, but only an image:
the extension of the real path (symlinks resolved) must be one the composer accepts (PNG, JPEG, WebP,
GIF, BMP), the file is opened once (without following a symlink, where the system allows it) and
that handle must be a regular file of at most 20 MB, the composer's own limit
(`frontend/src/utils/imageLimits.js`), whose first bytes are one of those formats' signatures; the
MIME type is taken from those bytes. Pasting writes only those five formats. A refused file shows "Image not shown" with the reason where the
image was; a file that is gone shows the plain image placeholder. A pasted image is written to
`pasted-images/` in the data folder until its message is sent, then kept with the conversation;
an image pasted before pasted images moved into the data folder stays where it is.

#### What the model reads of an image

The model never reads the image the thread shows. Every image a turn sends goes through
`build_user_message` (`src/utils/model_images.py`), the one place an image becomes model input — a send and a [regenerate](#regenerate-the-answer) alike — which replaces it by a copy:

- each side divided by 2, rounded down, never under 1 pixel (a 4000 × 3000 photo is read at
  2000 × 1500, a quarter of its pixels), the same factor for every model, with no target size and
  no token cap;
- turned upright first by its EXIF orientation, so a phone photo taken in portrait is not read on its
  side; the copy carries no metadata (no EXIF, no colour profile);
- in its own format: a JPEG stays a JPEG (quality 85), a PNG stays a PNG with its transparency (the
  colour and the alpha are resampled apart, so a transparent pixel keeps its colour for an engine
  that drops the alpha), a 16-bit grey PNG stays 16-bit. A BMP is sent as a PNG, losslessly (the
  cloud providers read no BMP). A GIF sends its first frame, and a WebP is sent as a PNG, losslessly: a GIF's
  256-colour palette cannot hold the resampled colours without a second, lossy step, and
  llama-server decodes images with stb_image, which reads no WebP. A multi-picture JPEG (what many
  phones write) sends its first picture as a JPEG.

The copy is made from the original every time the image is sent, and never written anywhere: the
thread, a reload and the composer show the image as it was sent ([the copy the conversation
keeps](#the-copy-a-conversation-keeps)), a picked file stays byte for byte as it was, and an image is never reduced twice. The
copy is deterministic (one resampling filter, Lanczos, and fixed encoder settings): the same original
gives the same bytes each time, so a regenerate or a message taken back and sent again sends what the
first send sent, and llama.cpp's image cache, keyed on those bytes, still holds. To make the copy the
backend decodes the whole image in memory — a JPEG straight at half its size, any other format at
full size, so a very large PNG costs about a gigabyte of memory for that moment. What Pillow cannot
read — a broken or truncated file, more pixels than its decompression-bomb limit (about 179
megapixels) — goes to the model as it came, with one `WARNING` (`Image not reduced ...`, with
Pillow's reason) in `backend.log`. Gemma 3 reads every image at 896 × 896 whatever its size, so the copy saves it no token
and costs it detail; a 48-megapixel photo is still about 12 megapixels after the copy, and a 5K
screenshot (5120 × 2880, 14.7 megapixels) about 3.7.

#### What an image costs

An image weighs in the context window what the model's own processor makes of it, and that
depends on the model far more than on the image (`src/engines/image_tokens.py`):

| Model | A 12-megapixel phone photo (read at 2000 × 1500) | Rule |
|---|---:|---|
| Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5 and later on Apple Silicon | 2,914 (Qwen3-VL, Qwen3.5), 3,834 (Qwen2.5-VL) | one token per 32 × 32 (28 × 28 for Qwen2.5-VL) cell of the image resized between the processor's pixel bounds |
| The Qwen family on Windows and Linux (llama.cpp) | 2,961 (Qwen3-VL), 3,834 (Qwen2.5-VL) | the same cells, bounded to 8–4,096 tokens by llama.cpp |
| Gemma 4 on Windows and Linux | 1,064 | 48 × 48 cells, 70–1,120 tokens |
| Pixtral, Mistral Small 3.x | 3,120 (Pixtral 12B), 2,352 (Mistral Small 3.1) | cells under the longest edge, one break token per row |
| Gemma 3 | 256 | fixed, whatever the image |
| Any other model (GLM-4V included) | 2,048 | a deliberate over-estimate: compaction comes a little early, never late |

The rule is read from the loaded model's own files, never from its name: an Apple Silicon model's
`config.json`, `preprocessor_config.json` and `processor_config.json`, a Windows or Linux model's
vision projector (`mmproj-*.gguf`, its header). The model type (or the projector type) picks the
formula and the configuration fills it in, with mlx-vlm's defaults for a missing setting; the
Apple Silicon formulas are held to mlx-vlm's own functions by the test suite. GLM-4V counts as
any other model: its processors (transformers and mlx-vlm) size an image their own way, which
nothing checks here. A file that cannot be read gives the 2,048 fallback with one `WARNING`
(`image token rule unreadable for ...`) in `backend.log`. The fallback is the model's own: a cost
measured under one model without a formula is never read as measured by another.

Each user message stores what its images cost, one entry per image, in the conversation's thread
(`additional_kwargs["erudi_image_costs"]`: the sha256 of the copy the model reads, its size, the
rule it was computed for, the count, and whether a server measured it); it never reaches the
request body. The count starts as the formula, computed when the message is sent, and the
server corrects it: the call's usage, less the text at the conversation's last measured ratio and
the images already measured, goes to the new images in proportion to their formula, each kept
within half and twice its formula (`src/agents/image_costs.py`), and the message is written back
with the measured counts. The first measurement of a conversation has no measured text ratio yet:
its text counts at its own script weight, which misses the chat template's tokens and the system
prompt and tool schemas around it, so that first measurement leans high, within the twice-the-formula
bound, until a request without a new image measures the text ratio. A request whose images were all measured measures the text's ratio with
their costs taken out of both sides (see [Output budget](#output-budget)). When the conversation
changes model, every image is recomputed by the new model's formula (a Gemma's 256 is never read
under a Qwen) and measured again by its next request. `backend.log` records each measurement at
`DEBUG` (`Image cost measured: family=... formula=... measured=...`).

What is not sent costs nothing: an image the model does not receive counts as its `[image]`
marker — every image of a model that is not positively vision-capable, and every image but the
last on a model that reads one image per request (see
[How long an image stays](#how-long-an-image-stays)). Every consumer of a request's size reads
these costs: the compaction trigger, keep and summary bound, the refusal of a message too long on
its own, the output budget, the [context panel](#context-usage) and the amber memory warning, the
wording of an overflow, and the first-token watchdog — which also gives the vision encoder its time
before the prefill starts.
The encoder reads patches, not tokens (a Qwen token is 2 × 2 patches, a Gemma 3 image 4,096
patches pooled into 256 tokens, a Gemma 4 token 3 × 3): 0.01 s per patch (half the speed a CPU
measured on a Qwen image, like the prefill rate), never less per image than the flat 1,024
tokens of prefill the watchdog granted every image before costs were known, and on top of the
window's ceiling too, so a turn that re-encodes its images is never ended at its first token.
Messages sent before costs were stored have their images' headers read in a worker thread,
never on the event loop.

#### How long an image stays

An image stays in the conversation until a summary absorbs it. A vision model is sent every image
of the thread at every later request, each on the message it came with, so a question two turns
later about the first photo is answered from the photo itself; an image leaves the requests only
with its message, when a [compaction](#how-conversation-state-is-kept) summarizes the part of the
conversation that holds it. The window is protected by the counting above: images weigh their real
cost, so the conversation compacts when they fill it.

Some families read one image per request: their server raises on a second one. These are the
model types mlx-vlm lists in its `SINGLE_IMAGE_ONLY_MODELS` (Llama 3.2 Vision, LLaVA 1.6,
PaliGemma, among others), read from the installed mlx-vlm against the model's `config.json`
(`MLX_Engine.model_reads_one_image`), never from a list of Erudi's own, and decided once per model
folder until its `config.json` changes; a configuration it cannot read, or an mlx-vlm it cannot
import, is one `WARNING` (`single-image detection unavailable for ...`) for that model, which is
then sent every image. llama.cpp reads every image. Such a model is sent the last image of the conversation only
(`_LastImageOnlyMiddleware`, `backend/src/agents/middleware.py`): every other image, the second
image of a message included, goes as its `[image]` marker in its place, and counts as that marker.
The thread keeps every image, so a conversation moved to a model that reads them all sends them all
again.

The summary that absorbs a part of the conversation reads its images when the loaded model is
positively vision-capable: the summary request is then one user message whose text is the
transcript, where the line of each message names each of its images by its number (`[image 1]`,
`[image 2]`, ...) in its place, followed by the images in that order (`summary_request`,
`backend/src/agents/runner.py`), and the summary prompt asks for one sentence per image, attached to
the user message whose line carries its number. The numbers tie each image to its message on every
engine: mlx-vlm reads the text of the parts and puts every image of a message in one block, so an
image's place among the parts would not. A model that reads one image per request
reads the last image of that part only. Any other model — a text-only one, a conversation moved
from a vision model to a text-only one (the thread still holds the images) — reads every image as
the `[image]` mention of its message and is not asked about images: no image part ever reaches a
server that cannot read it, so the compaction cannot fail on one. When the part is over the
summary's budget, its oldest images become their `[image]` mention first, one at a time, until it
fits (their real costs counted); only once every image is a mention is the text cut by fair share
(see [How conversation state is kept](#how-conversation-state-is-kept)), and the cut keeps each mention. A request that
still carries an image pays the prompt's image instruction out of the summary's budget. The prompt
keeps each `[image]` mention as it is: past the budget, an image has no sentence of its own, and
the answers that described it are what the summary keeps of it.

### Event types

| `t` | Payload | Meaning |
|-----|---------|---------|
| `turn` | `user_message_id`, `client_turn_id` (lowercase, or `null`); `resumed: true` on a resumed turn | The question is persisted: its row id, and the `client_turn_id` the request carried (`null` without one). The first event of every turn that wrote its question; a turn refused or failed before that has none. A turn resumed from an approval card's answer writes no question and carries the paused turn's question id. Not the model speaking: the renderer keeps its typing indicator and first-reply hint up |
| `answer` | `text`; optional `curated_error` or `notice` | A chunk of the answer, streamed. The curated line of a turn that ended without an answer (see below) carries `curated_error`; a notice opening the answer (images ignored, an attachment unreadable or shortened, see [Attached documents](#attached-documents)) carries `notice` |
| `answer_retracted` | `text` | On a turn that offers the model tools: the answer text the current model step streamed was narration, because the step called a tool (see [Narration before a tool call](#narration-before-a-tool-call)). `text` is exactly that text, always the end of the answer streamed so far: remove it from the answer and append it to the reasoning, at this point. Sent right before the step's `tool_call`. Never persisted: the stored answer is without it and the trace holds it as a `thinking` event |
| `thinking` | `text` | A chunk of the model's reasoning (see below) |
| `tool_call` | `name`, `args`; optional `permission` | The agent called a tool (`search_knowledge_base`, `web_search`, `calculator`). `permission` names a call the permissions decided without a card: `never_ask` or `auto` (its rule said Ask and the mode let it run), `refused_by_rule` (its rule said Refuse: it never ran) |
| `approval_request` | `approval_id`, `mode`, `calls`: `[{tool_call_id, tool, tool_key, kind, args, explanation: {key, params}}]` | A step of the answer holds calls the rules ask about: the turn pauses on this card, and `done` follows. Persisted in the trace (pinned). See [Permissions of the tools](permissions.md) |
| `approval_decision` | `approval_id`, `decision` (`allowed`, `refused`, `interrupted`), `by` (`user`, `stop`, `model_change`, `mode_change`, `compaction`, `new_message`, `quit`, `superseded`), `scope` (`once`, `conversation`, `always`, or `null`), `reason` | How a card was answered: the first event of a resumed turn after `turn`, or appended to the paused answer's trace when a gesture or the next start settled it. Persisted in the trace (pinned) |
| `tool_result` | `name`, `text` | What that tool returned |
| `mcp_unavailable` | `servers`: `[{server, state}]` | The MCP servers this conversation has on that are not connected: the answer goes on without their tools ([External tools](mcp.md#when-a-server-does-not-answer)). Kept in the trace, shown as one line above the answer |
| `compaction` | `phase`; with `phase: "done"`: `summarized`, `reason`, `summary`, `kept_from` | Earlier messages are summarized (see [compaction](#what-the-thread-shows-of-a-compaction)). `phase: "start"`: the summary call is about to run; never persisted. `phase: "done"`: the history was rewritten — `summarized` = the user messages and answers summarized (tool calls, tool results and the previous summary not counted), `reason` = `"memory"` (the computer's memory bounds the window) or `"length"`, `summary` = the summary text, `kept_from` (automatic compactions only) = the `client_turn_id` of the first user message the compaction **kept** — the [summarized-zone boundary](#edit-a-message): that message and everything after it stay editable, regenerable and retractable. Omitted when no kept user message has an id; a marker stored by 1.4.x, and a `/compact` separator, carry none and freeze everything above the marker row. A summary that could not be written or was rejected rewrites nothing and sends no `done`. Persisted in the turn's trace. Several per turn are possible: one before each model call that needs it |
| `user_injected` | `items`: `[{queue_id, user_message_id, content, notices}]` | Messages sent while this answer is written slipped into it at a tool boundary (see [Messages that slip into the answer](#messages-that-slip-into-the-answer)): each one is a user row already committed (`user_message_id`, `content` its stored content, markers included), with the `{kind, params}` of what the model did not get from it (`notices`, stored in its row's trace too). One event per boundary that took some. Not the model speaking. Never persisted: the rows are the record |
| `memory_reload` | `reason` (`"memory"`, `"idle"` or `"manual"`) | Why this turn reloads the model, which picks the renderer's copy. `reason: "memory"`: the memory brake unloaded the model (or, on the llama.cpp engines, restarted it with a smaller window) while the computer's memory was under pressure, and this turn reloads it or re-reads the conversation (see below). `reason: "idle"` (any engine): the model was unloaded after the Settings idle delay without use, and this turn reloads it; the copy names no duration. `reason: "manual"` (any engine): the user unloaded it with the settings window's Unload button ("You unloaded the model; reloading it…"). The idle and manual reasons only reach a conversation that already has messages (a new one shows its first-reply hint); a model switch never sends the event, and a turn announces at most one reload. Sent before anything else the model produces; never persisted |
| `memory_warning` | `reason`, `footprint_bytes` (`bound` only) | At the end of a turn, at most one, by precedence (and `gpu_contention` also at the start of a turn, see below): a brake notice, then `gpu_contention`, then `bound`. `reason: "pressure"`: the computer's memory is under pressure and the memory brake shrank the window, so the conversation will be summarized sooner. `reason: "pressure_external"`: the computer's memory is under pressure from other apps and this conversation uses little of it. `reason: "gpu_contention"` (the CUDA engine on Windows): another app is taking the graphics card's memory from the model, so answers are slower; sent at the start of a turn when the contention is already detected (then not again at that turn's end) and otherwise at the turn end, at every turn while it lasts; the notice offers **Free the graphics card**, which unloads the model, and the renderer polls `GET /hardware/gpu_contention/status` to drop the notice once it ends (see below). `reason: "bound"`: the computer's memory bounds the model's window and, even after compacting, the next request would fill 85 % of the working window (see below); `footprint_bytes` = the loaded model and the projected conversation together, the size the notice quotes |
| `error` | `text`; optional `code`, `raw`, `detail`, `request_id`, `curated`, `curated_error`, `refused` | The turn failed. `text` is the red message: the generic apology, or a curated sentence in English (a prompt that does not fit, a model that did not start answering in time or went silent mid-answer). A generic failure carries `detail` (the cleaned cause, see [Errors](#when-a-turn-fails)) and `request_id`; a curated one carries `curated: true`, `curated_error` (`{"kind", "params", "text"}`, what the renderer translates it from) and no detail, except `metal_out_of_memory`, which keeps its `detail` and `request_id`. `code`/`raw` are the engine's typed cause (CUDA remedies). `refused: "turn_id_reused"`: the turn was refused before anything was written, its `client_turn_id` already naming a turn of the conversation (see [Persistence of a turn](#persistence-of-a-turn)); `refused: "queue_item_gone"`: likewise, its `queue_id` naming no message queued in the conversation any more (see [Queued messages](#queued-messages)); `refused: "nothing_to_regenerate"`, `"summarized_zone"`, `"turn_in_progress"` or `"history_unclear"`: a [regenerate](#regenerate-the-answer) was refused and wrote nothing; `refused: "nothing_to_edit"`, `"summarized_zone"`, `"turn_in_progress"` or `"history_unclear"`: an [edit](#edit-a-message) was refused and wrote nothing; `refused: "approval_not_pending"`: the stream of a card's answer found the card already answered by another gesture and changed nothing (see [Permissions of the tools](permissions.md)); `refused: "turn_in_progress"` on a new message: an approval card or an open step waits while earlier work still runs on the conversation, and nothing was written; `done` follows with both ids `null`. Text streamed before the failure stays in the answer; the error event follows it |
| `done` | `user_message_id`, `assistant_message_id` | Terminal event, always sent, including after an `error`: the ids of the turn's question and answer rows, each `null` when that row was not written (a turn refused while its conversation is deleted, a question that could not be saved) |

`done` is also the refetch signal: the assistant message is committed to the database *before* it is
emitted, so a client that refetches on `done` never races the insert. A turn the client leaves
(Stop, a closed window) sends no `done`: the stream is gone, and the turn persists what it has on
its own (see [Persistence of a turn](#persistence-of-a-turn)).

Non-ASCII text is `\uXXXX`-escaped on the wire (`json.dumps` defaults) and decoded by `JSON.parse`.

### Where `thinking` comes from

The inference server extracts each model family's chain-of-thought markers itself and streams the
reasoning in a dedicated field of its OpenAI chunks — llama-server (default `--reasoning-format
auto`) sends `delta.reasoning_content`, mlx_vlm.server sends `delta.reasoning`. Erudi's chat client
(`Erudi_Chat_OpenAI`, `backend/src/agents/chat_model.py`) carries that field through LangChain, and
the runner emits it as `thinking` events. The server-side parser also handles the cases inline tag
matching gets wrong: the thinking block a chat template reopens after every tool call, and a block
cut by the token budget before its closing tag.

For families whose markers the server parser does not know, the runner's `ThinkSplitter`
(`backend/src/agents/think_splitter.py`) stays as a fallback on the content channel: inline
`<think>...</think>` that slips through still becomes `thinking` events instead of leaking into the
answer.

### Narration before a tool call

On a turn that offers the model tools, the text a model step writes before it calls a tool is not
the answer: small local models often guess first (an invented figure, at length), then call
`search_knowledge_base`, then answer from what it returned. Every step's text streams live as
`answer` events all the same, so an answer appears word by word on every turn. When the step's
first tool call arrives, the runner sends one `answer_retracted` event carrying exactly the text
that step streamed, then the `tool_call`; whatever that step writes after its call streams as
`thinking`. The renderer moves the retracted text from the answer bubble into the reasoning strip,
which opens again when the answer is left empty. A step that ends without a tool call is the answer
and is never retracted. The conversation stores the answer without the retracted text and the text
as a `thinking` event of the trace, at its place, so a reload shows what the live turn ended with.
Retracted text never counts as the model's answer: a turn whose last step writes nothing after a
tool ran is asked for its answer again (#90, below).

### A model that cannot stop calling tools

Tools run when the model's completion ends, and some models never end it: Qwen2.5 14B writes a valid
`web_search` call, then the same calls again and again. The chat client bounds the tool calls of one
completion while they stream (`backend/src/agents/tool_call_bound.py`). It stops reading, and closes
the request so the server stops generating, on a call already made in the completion (same tool, same
arguments whatever the case and spacing), on a sixth call, or on arguments past 4,000 characters. The
shell's `bash`, whose command holds the file it writes, gets 20,000 characters, or a third of the
model's window when that is less (`argument_bound`). The complete calls received before the cut run,
and the turn goes on with their results. mlx_vlm.server reports its calls once the generation is
over: the excess ones are dropped and nothing is cut.

**A tool call that is not whole never runs**, whatever ends it: the bound, the token cap or the
window, a stream that breaks, a Stop, the model itself. LangChain would close its arguments into a
runnable call, and a command cut in the middle of a path, or of the file it writes, would run. When a
completion has no whole call to run, the model is asked again, once per run of the turn: the same
request, whose last message ends with a line saying that its call was cut or could not be read, that
nothing of it ran, and, with the shell, to write a long file with several smaller commands
(`_AskAgainMiddleware`, `backend/src/agents/middleware.py`). Neither that line nor the cut call joins
the thread. A second call that is not whole ends the turn on `tool_call_cut`. mlx_vlm.server says
nothing of a call it could not read: the child is patched to report one (`_patch_unread_tool_calls`).

A shell command is full of backslashes (`find . \( -name x \)`, `{} \;`), which JSON wants doubled and
which small models write as they are. A call whose only fault is such a backslash is read
(`backend/src/core/json_escapes.py`); valid JSON is never touched. In that second reading a backslash
JSON does not know is itself, and so is the one of `\b`, `\f` and `\/`: a command holds a word boundary
or sed's escaped slash, never a backspace. `\n`, `\t`, `\r`, `\\`, `\"` and `\uXXXX` keep JSON's meaning.
`\'` is read as the model means it in bash: a plain quote inside double quotes and for a pair that
opens a word (`rm \'my file\'`), else bash's own (`'it'\''s'`). mlx_vlm.server drops such a call before
the client sees it, so its parsers are patched in the child (`_patch_tool_call_escapes`);
llama-server's tool grammar only lets a model write the escapes JSON knows, and the client repairs
what reaches it all the same.

An answer that opens with a tool call written as text, naming a tool the turn offers, is read as that
call: closed by `</tool_call>` (`{"name": "web_search", ...}</tool_call>`, the request then closed),
or ending the completion when the model stops right after it. Only an answer that opens with
`{"name"` (after blanks and the token Qwen2.5 writes for `<tool_call>`) is held back while the client
waits to see which it is, and only until the value of `"name"` can no longer be an offered tool's
(`{"name": "Ada Lovelace", ...}` streams from its name on). A JSON answer whose `"name"` is an offered
tool's (`{"name": "web_search", "description": ...}`) is held to its end, or to that tool's bound, and
a Stop during that hold loses it; any other text, JSON included, streams as it comes and is the
answer, untouched. One that got to its `"arguments"` and stops there is a call that is not whole: it
neither runs nor shows. A command of the shell called as a tool (`remember`, `doc`) counts as one the
turn offers when it carries the shell, and goes on as the `bash` call it means
([The agent's shell](shell.md#a-command-called-as-a-tool)). What the model wrote before it leaves the
answer as soon as the call begins, like before any call, though its name is only known once it is whole.

### How much the model may think: reasoning effort

A conversation carries a reasoning effort — one of `none`, `low`, `medium`, `high`, `xhigh` — that
says how much the model may deliberate before answering. `medium` is the default: a conversation
starts at the level saved for its model with `/config global`, else at the global default
(`user_settings.default_reasoning_effort`), and owns its level afterwards, so changing the global
setting only affects the next conversation. There is no per-model recommendation: a model without a
saved level starts at the global default whether it reasons or not.

In the app the level is a 5-notch slider in `/effort` and `/config`, saved through a one-field
PATCH the moment it changes; on the home page the same slider starts at the level the
conversation would get (see [Session controls in the
app](#session-controls-in-the-app-the-header-the-settings-window-the-menu-and-the-slash-commands)). The Settings page's
"Default reasoning effort" card sets the global default.

What a level costs on the wire depends on the model's own chat template, never on its family name: a
community fine-tune keeps its parent's name and ships whatever template its author baked in. The
verdict is read per artifact (`backend/src/engines/reasoning_lever.py`), from the
`chat_template_caps` llama-server reports for the running child and from a differential render of the
template otherwise, and it takes one of three values:

| the template… | how a level is delivered |
|---|---|
| reads `reasoning_effort` (gpt-oss and friends) | the level goes on the wire, natively |
| only honours `enable_thinking` (Qwen3 and friends) | `none` turns thinking off; `medium` is the natural behaviour; the other levels become a graded instruction |
| exposes no lever, but the model reasons | `medium` is the natural behaviour; every other level becomes a graded instruction |
| exposes no lever and the model does not reason | `none` changes nothing; every other level asks for a chain of thought written between `<think>` tags, which the splitter above separates from the answer |
| could not be read at all | nothing changes, at any level |

The last row is a deliberate asymmetry: a probe that *failed* is not a model
that *has no lever*. Filing one as the other would, at the default level, teach a
real reasoner whose own protocol we merely failed to read a second one, so an
unreadable template leaves the turn exactly as it was and says so in the log.

Two consequences are deliberate. At `medium`, a model that reasons naturally gets exactly the request
it got before the feature existed — nothing is added to the prompt and nothing to the body. And
`none` is best-effort on every model that reasons: the instruction asks it to answer directly, and a
model that reasons anyway is within its rights. That is why `none` on a template that grades its own
reasoning sends the native value *and* the instruction — llama-server maps `none` to
`enable_thinking=false` and then erases the `reasoning_effort` kwarg, so such a template hears
neither and falls back to its own default; the instruction is the only lever left there.

Induced reasoning has one accepted cost. When the server has no parser for the `<think>` block the
model was asked to write, the split happens in Erudi rather than server-side, so the tags and the
reasoning stay inside the assistant message the agent state keeps and are replayed as history on the
following turns — bounded, like everything else in the thread, by compaction.

Falling back from a level to an instruction is silent in the interface and recorded once per turn in
the backend log (`Reasoning effort: level=… lever=… wire_effort=… degraded_from=…`), which is what a
field report is read against.

Utility calls never reason, whatever the conversation's level: the conversation title and the
compaction summary both run at `none` — the summary through a second client on the same child server.

### When a turn ends without an answer

A thinking model can spend its whole turn reasoning and never write an answer. Instead of a generic
error (which would also discard the reasoning trace), the stream then ends with a curated `answer`
line picked by the model's `finish_reason`, persisted like any other answer and replayed to the
model on the next turn:

- generation was cut mid-reasoning (`length`):
  `Generation stopped during reasoning, before an answer was written. Send a follow-up asking for the final answer directly, or lower the reasoning effort.`
- the model closed its turn without an answer (`stop`):
  `The model finished its turn without writing an answer. Send a follow-up asking it to continue.`

The model reads that English line back; the interface shows it in its own language (kinds
`empty_answer_length` and `empty_answer_stop`, see [Curated turns](#curated-turns)).

When a tool was called, the model is asked for its answer once more first (#90): some models end their
turn empty after a tool result, or write the answer inside their reasoning. The request goes again
without reasoning, and its last tool result ends with a line asking for the answer now, then the
answer-language line the search results carry (`_AskAgainMiddleware`): a model that knows no effort
value gets something new all the same, and no message is added, which strict templates would refuse.
What precedes that line is still in the server's cache, and the thread holds neither the line nor the
empty message. The model may answer, or call a tool and go on. It is asked once per run of the turn:
a second empty answer ends the turn on `empty_answer_after_tools`:
`The model called its tools, then finished its turn without writing an answer. Anything they changed is kept. Send a follow-up asking what it did or found.`
What a tool returned stays in the steps of the answer, and is never shown as the answer itself.

### When the prompt no longer fits the context window

Both local engines reject an over-budget prompt with a precise 400 that names the real numbers --
llama-server as `n_prompt_tokens`/`n_ctx` in its error body, mlx_vlm.server as a `MAX_KV_SIZE` detail
string. `src.agents.overflow.parse_context_overflow` discriminates that specific failure from any
other 400 (strictly on the llama body's `type`, never on message text) and the runner surfaces it as
an honest `error` turn instead of the generic one:

`This conversation no longer fits the model's context window (the request needs about N tokens; the
window holds W). Start a new conversation or send less at once.`

When the limit the engine refused on is the memory bound the Apple-Silicon child enforces
(`memory_bound_tokens()`, see [Engines](../dev/architecture/engines.md#the-memory-bound-mlx)), the
turn names memory instead:

`This conversation no longer fits what your computer's memory can hold for this model (the request
needs about N tokens; memory allows W). Start a new conversation, send less at once, or switch to a
smaller model.`

Either way, when the request would still not fit WITHOUT its history, the new message is what is
too long, and a new conversation would not help: the turn is the "this message alone" one
(`message_too_long`, or `message_too_long_memory` when the limit is the memory bound, wording
below). The engine only counts the whole request, so the chat client attaches to its overflow
error the share `s` of that request that is not the history -- the system prompt, the tool schemas,
the last user message and the current turn's tool calls and results after it, over the whole
request (`token_accounting.alone_share`). Both sides are weighed by one estimator, the script
weight of each text with the output budget's settings and no measured ratio, so its error on a
given kind of text cancels in the share. The runner scales the engine's exact count by it:
`needed = ceil(P × s) + 512`, `P` the engine's prompt count (the prompt alone when mlx_vlm.server
breaks it out), 512 the output budget's floor. The estimate can be off in absolute terms (digits,
short words), but by about the same factor on every part of one request, so the share stays
right. When `needed` exceeds the limit, the turn quotes `needed`; otherwise it is the conversation
kind with the engine's figures. When it exceeds the limit but the same request without the turn's tool
calls and results would fit (`message_share`), the message is not what is too long: the steps of the
answer are, and the turn says so (`steps_too_long`, `steps_too_long_memory`). The `Agent stream hit a context-window overflow` warning in
`backend.log` carries `alone_share`, and the `Model call: ... failed` line before it the request's
two estimates (`est_prompt_tokens`, chars/4, and `est_budget_tokens`, the output budget's).

A turn seldom gets there by its own steps: a tool's result is cut to what the window has left
(`src/agents/result_room.py`, the compaction middleware's `awrap_tool_call`). The room is the allocated
window, less what the call that asked for the tool already occupied (the engine's own count when it gave
one), less an eighth of the window (1,024 tokens at least) kept for the answer; what a compaction can
still absorb counts as free, unless one failed in this turn or the automatic one is paused, and the calls of
one step share the room, as do the texts of one result. A result past it loses its middle, never
its end, about 1,300 characters (what a command changed and how it ended, how to read on, the instruction
lines of a search), and says
how much was left out and that the model must answer from what it has. `backend.log` has one
`Tool result cut, the context window is nearly full` warning per result. An image a command shows is
not cut.

When the wire error matched but its numbers didn't parse, the turn drops the figures but keeps the
same honest wording. There is no silent truncation or shifting of the conversation to make it fit --
the user always gets a turn that says why and what to do next.

Two refusals come before the engine is asked anything, from the compaction middleware, against
the allocated window -- the limit the engine refuses on. They count the request as the
[output budget](#output-budget) does (no weight below 1.0, Chinese, Japanese and Korean characters
0.65 token each, a digit as the loaded model's tokenizer spends it), not with the compaction's
counter, which counts higher on purpose to compact a little early: a refusal counted that way
would turn away requests the engine serves.

- **A message too long on its own.** When the new message, with the request's overhead (system
  prompt, tool schemas, knowledge-base block) and the output budget's 512-token floor, exceeds the
  allocated window, no compaction can make room for it: the turn is refused at once, without a
  summary call and without rewriting the history — the refused question is closed like any failed
  turn (`message_too_long`, or `message_too_long_memory` when the allocated window is the child's
  memory bound):

  `This message alone is too long for the model's context window (with the app's instructions and
  room for an answer it needs about N tokens; the window holds W). Send a shorter message or split
  it into several, or switch to a model with a larger window.`

  When the overhead alone already exceeds the window, the message is not what is too long, and the
  engine's own overflow above answers instead.
- **A conversation that could not be summarized.** When an automatic compaction produced no
  usable summary (see [the failed summary](#how-conversation-state-is-kept)) — or, during the pause
  after one, the compaction tried anyway fails too — and the whole request does not fit the
  allocated window with the 512-token floor, the turn is refused (`summary_failed`): `This
  conversation no longer fits the model's context window, and its earlier messages could not be
  summarized to make room (...). Start a new conversation, or use Compact in this conversation's
  settings to summarize it now.` Once a tool of the turn ran, the refusal is a normal line that says
  what the steps did is kept (`summary_failed_after_steps`): its trace stays, and the model reads it back.

`backend.log` carries one `Agent turn refused before generation: kind=...` warning per refusal,
with both figures.

### Curated turns

Each sentence above, and the ones of a model that did not start answering in time, went silent
mid-answer, or hit the tool-loop limit, is a **curated turn**: one entry of `CURATED_KINDS` in
`src/agents/curated_turns.py`, an English, ASCII line with its numbers as placeholders.

| Kind | Params | When |
|------|--------|------|
| `context_overflow` | `prompt_tokens`, `context_tokens` | The prompt does not fit the model's window |
| `context_overflow_unsized` | — | The same, its numbers unparsed |
| `memory_overflow` | `prompt_tokens`, `context_tokens` | The prompt does not fit what memory allows |
| `message_too_long` | `prompt_tokens`, `context_tokens` | The new message alone does not fit the window; refused before any compaction |
| `message_too_long_memory` | `prompt_tokens`, `context_tokens` | The same, the window being the memory bound |
| `steps_too_long` | `prompt_tokens`, `context_tokens` | The message fits, the tool calls and results of its own turn do not; what the steps did stays (a normal answer, not red) |
| `steps_too_long_memory` | `prompt_tokens`, `context_tokens` | The same, the window being the memory bound |
| `summary_failed` | `prompt_tokens`, `context_tokens` | The summary that would make room failed or was rejected, and the request does not fit; suggests a new conversation or Compact in the conversation's settings |
| `summary_failed_after_steps` | `prompt_tokens`, `context_tokens` | The same once a tool of the turn ran; what the steps did stays (a normal answer, not red) |
| `prefill_timeout` | `minutes` | No first token within the budget |
| `decode_timeout` | `seconds` | Silent mid-answer past the inter-chunk budget |
| `loop_limit` | — | The limit of tool steps, with no answer written; what the steps did stays (a normal answer, not red) |
| `metal_out_of_memory` | — | The MLX child's GPU ran out of memory (Metal); keeps its Details |
| `answer_too_long` | — | Under an answer the model had no room to finish (`finish_reason` `length`), on every engine; the model reads on its next request that this answer was cut |
| `empty_answer_length` | — | Cut during reasoning, no answer written (a normal answer, not red) |
| `empty_answer_stop` | — | The turn closed without an answer (a normal answer, not red) |
| `empty_answer_after_tools` | — | Tools were called, and the model wrote no answer, asked twice (a normal answer, not red) |
| `tool_call_cut` | — | A tool call cut before its end or not readable, twice; it did not run (a normal answer, not red) |

The English line is what the database stores as the message content and what an older interface
shows. The model reads back an English line too: the empty-answer, step-limit, filled-by-its-steps or cut-call line itself, and, for a red
curated turn, the generic apology the runner closes the thread state with. The answer event (and
the wire `error` event of a red one) carries `curated_error: {"kind", "params", "text"}` beside
the line, `text` being the English line itself without the sentinel, and the message's trace keeps
it as `{"t": "curated_error", "kind", "params", "text"}`, pinned like an `error_detail`. The
renderer shows `chat:curated.<kind>` in the interface language, with the numbers formatted for it
(`frontend/src/utils/curatedTurns.js`), live, after a reload and after a language switch, in
place of exactly `text` in the content: what streamed before it and what the same turn added after
it (the red line of a later failure, the line of an interrupted stream) stay as they are. A message stored before curated turns carried their
kind, with a kind the interface has no key for, or whose content no longer holds `text`, shows as
stored. A new kind is one entry of
`CURATED_KINDS` and `chat:curated.<kind>` in the four locales.

### Parsing the stream

Lines can be split across network chunks, so buffer and only parse complete lines:

```js
const response = await fetch(`${API_BASE_URL}/conversations/${id}/query`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question }),
});

const reader = response.body.getReader();
const decoder = new TextDecoder();
let buffer = "";

for (;;) {
  const { value, done } = await reader.read();
  if (done) break;
  buffer += decoder.decode(value, { stream: true });

  const lines = buffer.split("\n");
  buffer = lines.pop() ?? ""; // keep the trailing partial line

  for (const line of lines) {
    if (!line.trim()) continue;
    const event = JSON.parse(line);
    switch (event.t) {
      case "answer":
        appendAnswer(event.text);
        break;
      case "answer_retracted":
        // The end of the answer was narration before a tool call.
        moveAnswerEndToThinking(event.text);
        break;
      case "thinking":
        appendThinking(event.text);
        break;
      case "tool_call":
        showToolCall(event.name, event.args);
        break;
      case "tool_result":
        showToolResult(event.name, event.text);
        break;
      case "error":
        showError(event.text);
        break;
      case "done":
        refetchMessages();
        break;
    }
  }
}
```

The renderer's own implementation lives in `frontend/src/shared/turns/` — the turn belongs to the
app, not to the page that shows it. A session store (`turnStore.js`) owns the fetch, the event
accumulation (`ndjsonTurn.js`, the pure reducer of the cases above), the line splitting
(`readNdjson.js`) and the title stream, and serializes the
conversations' turns through a renderer-side engine slot (`engineSlot.js`, the image of the
backend's generation lock: one FIFO by arrival across the conversations and the
[Arena](#the-arena)'s panels, which are conversations too). A conversation on a
[cloud model](providers.md) is outside it: it waits for its own answers only
(`cloudConversations.js`, from the `provider` of each conversation read).
The conversation page renders the rows it fetched plus the store's tail (the
live bubbles, the messages queued behind them (see
[Messages sent while an answer is written](#messages-sent-while-an-answer-is-written)), and the
just-ended turn until a refetch of rows newer than the turn covers it), so an
answer keeps being written when the user looks elsewhere, the sidebar marks its conversation —
answering while it writes, then answer ready or failed until the conversation is seen again — and
coming back reattaches to the accumulated text. The requests go through
`frontend/src/services/api/client.js`, which adds the retry, timeout and `X-Request-ID`
correlation described in [Logging & Traceability](../logging.md).

"Regenerate the answer" is the store's `regenerate`: a turn like any other (it takes the engine slot
and waits behind other conversations' turns) whose request carries `regenerate`,
`regenerate_user_message_id` and a new `client_turn_id`, and no question. "Edit this message" is
the store's `edit`, the same kind of turn whose request carries `edit_of_message_id` and the edited
content. Where the page offers them, and what they show, is in
[Editing, regenerating and taking back](#editing-regenerating-and-taking-back).

### When an answer ends out of sight

An answer that ends while the user looks elsewhere is announced twice: by a badge, always, and by
a system notification, unless the **System notifications** switch of the Settings page is off
(`system_notifications_enabled`, on by default, see [User Settings](../reference/user_settings.md)).

- **Unseen.** The turn store marks a conversation `done-unseen` (or `error-unseen` for a failure)
  when its answer ends while another conversation or another page is shown, or while the window is
  hidden; the sidebar's row shows a green (red) dot until the conversation is opened, or until the
  window comes back to it. A turn the user stopped, or that ended because its conversation was
  deleted or left, is never unseen.
- **The OS badge.** The number of conversations with an unseen answer shows on the Dock icon
  (macOS, `app.setBadgeCount`), as a dot over the taskbar button (Windows, `setOverlayIcon`, the
  count in its accessible description), and on a Linux launcher that reads the LauncherEntry
  D-Bus API (best effort: Ubuntu Dock, KDE Plasma, for an AppImage integrated into the desktop).
  It counts conversations, not answers (plus one for the Arena when its answers ended unseen),
  follows every opening, and ignores the switch.
- **The system notification.** It shows when an answer ends while the window is in the background,
  minimized or hidden, or while another conversation or another page of the app is shown; never
  for the conversation displayed in the focused window. A failure is announced too, whenever the
  sidebar marks it red: an error during the answer, a request the backend refused before its
  stream, a connection lost before the question was written. Nothing is announced for what the
  user did: an answer stopped or taken back, a conversation deleted, a regenerate the backend
  refused, an answer cut by the backend restart that switching the inference engine causes, a
  queued message the backend no longer held.
  Its title is the conversation's title, as the sidebar's Recents last held it (read from memory,
  `frontend/src/shared/conversationTitles.js`, else the title being written, else "New
  Conversation"); its body the beginning of the answer, as plain text cut at about 100 characters
  with an ellipsis (`frontend/src/utils/answerExcerpt.js`), or "The answer failed" for a failure,
  without the error. A conversation with queued messages gets one notification, when its queue
  has drained: after its last answer, or, for an answer still unseen, when the queue empties
  without a further answer (handed back to the composer by a failure, or its last message no
  longer held by the backend). Each conversation has one notification at a time (a newer one replaces it). When
  three or more answers end within ten seconds, one summary replaces them, "N answers are ready";
  it counts every answer it announced that is not seen yet, so an answer that ends while it is on
  screen joins it, and an answer opened meanwhile leaves it. A summary that holds a failure never
  calls it ready: it reads "N answers have ended" and says how many failed. Clicking a
  notification brings the window to the front (restored if minimized) on that conversation, also
  when the click lands while the window still shows its loading screen; opening the conversation
  by any other route withdraws its notification.

The renderer decides what ended and what is displayed (`frontend/src/shared/attention/`, mounted
once by `AttentionBridge` inside the router); the Electron main process applies the quiet rule
again against the real window state and owns the notifications and the badge
(`frontend/src/utils/attentionNotifier.js`, wired in `main.js`). The two talk over
`window.attentionAPI` ([Architecture](../architecture.md#the-app-window-electron-main-process)).
The Arena reports through the same bridge as one more source of answers
(`frontend/src/shared/attention/arenaAttentionSource.js`, over `arenaStore.js`); its panels are
never announced as conversations. When nothing is left to answer in the Arena while it is not shown
in the focused window, it announces itself under the title "Arena", quoting the first answer of the
latest prompt that finished ("The answer failed" when every panel failed); a panel that pauses on a
permission card is announced at once, as a conversation is. Never for answers stopped or taken
back. A click opens the Arena.

What shows depends on the operating system as well: macOS asks for permission at the first
notification (refused, neither the banners nor the Dock count show; the sidebar dots do), Focus or
Do Not Disturb holds the banners in the notification center, and Windows shows Erudi's toasts only
for the installed app, whose Start menu shortcut carries the identifier the app announces itself
with (`com.erudi.app`). A run from source shows them under Electron's name, or not at all.

### Persistence of a turn

A turn first waits for the work its conversation already runs to end: a turn the client stopped,
which persists its answer after the generation lock is released, or a manual compaction. Each turn,
title and manual compaction is registered on its conversation
(`backend/src/domains/conversations/turns.py`), and a new turn waits for what was registered before
it (`ConversationTurns.wait_for_open`), never for itself nor for later work, so two questions sent
together cannot wait for each other. Its question is therefore written after the previous answer,
and the rows keep the order of the exchanges (a Stop followed at once by a new question gives
question, stopped answer, question, answer). The wait never refuses: past 15 s
(`OPEN_WORK_WAIT_S`) the turn goes on, so a turn whose end never comes costs the next one 15 s,
never the conversation. The registry knows each piece of work's kind (`turn`, `title`,
`compact`, `exclusive`): an earlier turn still open is one `WARNING` (`Conversation N: K earlier
turn(s) still open after 15 s; ...`), since its answer may land after the new question; a manual
compaction still running is one `INFO` line, since it writes no message row and the generation lock
orders the model calls. A title is waited for by a delete alone: it writes only the conversation's
name, and only over the default one, so a name you give while it is generated stays. A [take-back](#take-back-a-turn), a
[settle of queued messages](#queued-messages) or a [regenerate](#regenerate-the-answer)
under way (`exclusive`) is waited for first, by a turn, a title and a `/compact` alike, up
to its own bound of 30 s (`SECTION_WAIT_S`, one `WARNING` past it).

A reused `client_turn_id` is checked twice, before anything is written: by the endpoint (the 409
above), and again by the stream once the earlier work has ended, for a turn of that name whose
question was written after the endpoint looked. The second refusal is an `error` event carrying
`refused: "turn_id_reused"` (translated by the interface, `chat:errors.turnIdReused`, and not
counted as a bug), then `done` with both ids `null`. A unique index on
`(conversation_id, client_turn_id)` backs both. A `queue_id` is checked the same way, twice
(`refused: "queue_item_gone"`), and a third time by the write itself: the question's row and the
deletion of its queue row are one transaction, and when another writer took the queued message
in between (the settle), both are rolled back and the turn is refused the same way.

The user message is then persisted, so it shows up before generation starts, and the `turn` event
gives its row id. When the stream
ends, the accumulated `answer` text becomes the assistant message's `content`, and the non-answer
events (`thinking`, `tool_call`, `tool_result`, and `compaction` with `phase: "done"`) are stored in
order as that message's `trace`, so the reasoning and tool panel and the compaction markers can be
replayed on reload; so are the `notice` events of the notices opening the answer. The serialized trace is capped at 32 KB, drop-oldest, with a
`{"t": "truncated"}` marker prepended when events were dropped; compaction events are never dropped
(they lead the capped trace, ahead of the marker, which follows them only when a reasoning or tool
step was dropped). Error turns persist their compaction events (a compaction is checkpointed even
when the model call after it fails) and, for an unexpected failure, an `error_detail` event, or, for
a curated one, its `curated_error` event, and their `notice` events — and no other trace.
`error_detail`, `curated_error` and `notice` are pinned like a compaction (a curated empty-answer
line keeps its `curated_error` beside its reasoning, an answer its notices whatever reasoning
follows them). `compaction` with `phase: "start"`, `turn`, `memory_warning` and `memory_reload` reach the wire but
are **never** persisted: the first two describe the turn in flight, and the memory events describe the
computer's memory at that moment — an old conversation reopened on a bigger machine must not replay
them.

A turn the client **leaves** — Stop, a closed window, a reload — sends no `done` and persists what
it has in its `finally`: the answer text streamed so far, with its trace (reasoning, tool steps,
compactions and notices, as for a completed answer). When the model had written no answer text yet
(a Stop while the model loads or reads the history, or while it reasons), the answer row holds the
line `[The answer was interrupted.]` (`INTERRUPTED_ANSWER_MESSAGE`), after any notice, with the
trace kept, so the conversation never ends on an unanswered question and `/compact` accepts it.
What the thread holds then depends on how far the turn got. Once the agent had started, the
runner closed the turn there with the same line (see
[How conversation state is kept](#how-conversation-state-is-kept)): question and line in both
stores. A Stop before the agent started (while the turn waits for the generation lock or the model
loads) leaves the question and the line in the `messages` table and **nothing** in the thread: the
question never reached it, and the thread still ends on the previous answer. The interface shows "Answer interrupted"
(`chat:message.interrupted`) in place of the answer bubble, small and muted, never as an error,
and the Markdown export writes that label in the interface language; the copy action copies the
notes before it only. An answer is read as interrupted when its content is the line alone, or one
`*<note>*` paragraph per `notice` event of its trace followed by the line — exactly what the
backend writes — never because some answer happens to end with the line
(`frontend/src/utils/interruptedAnswer.js`). Starlette ends the stream of a client that left by
cancelling it (an anyio cancellation, re-delivered at every await), so this write runs in a task of
its own, waited for shielded — and so do the question's write and the answer's write before
`done` or after an error, so a client that leaves while one of them runs never leaves a question
without its answer. A write that fails after the client left is an `ERROR` in `backend.log`
(`Could not save the answer of conversation N after the client left`). An answer row is never written without its
question: a turn left before its question was persisted (while it waits for the earlier work, or
reads its attachments) writes nothing, and neither does a turn whose question could not be saved,
or was [taken back](#take-back-a-turn) before the answer was written (the answer row is written only
while its question row exists, checked in the same transaction).

A turn the **backend stops** — the inference-engine switch, Retry, Clear All Data, a quit — ends
the same way, by itself, before the backend stops anything it writes to. Every shutdown path
interrupts the turns (`interrupt_active_turns`, `src/domains/conversations/turns.py`): each read of
the model call's stream runs in a cancel scope the turn's stop cancels (`TurnStop.next_of`), so the
runner gets the cancellation a Stop delivers, honoured at the same points (a model being loaded
is waited for, as for a Stop), and closes the turn in the thread. The service persists the answer
like a Stop's, the text streamed so far or the interrupted line, and the stream still ends on
`done` with both row ids: the renderer reads a finished turn. A turn asked for once the backend
is stopping, or stopped while it still waited for the earlier work or read its documents, is
refused before it writes anything, like a turn on a conversation being deleted: the `error` event
and `done` without ids, no question row, no queued message consumed, no regenerate taken back. The
lifespan's first shutdown step waits, bounded, for every piece of conversation work and every
conversation delete to end before the engine, the checkpointer and the database stop (see
[Shutdown and orphan prevention](backend-run.md#shutdown-and-orphan-prevention)).
The renderer side: a stream a restart the user asked for still cuts after its question was written
settles as interrupted, no red line, until the new backend is ready; the turn store then reads the
conversation's rows, and without an answer row after the question (the backend was killed before
it could save it, or the rows cannot be read) the turn shows the lost connection after all. The
conversation page reads the conversation and the models again each time a restarted backend is
ready (`backend_ready`, `useBackendReadyCount`), which clears the error a read made while the
backend was gone. Before a quit or Clear All Data stops the backend, the main process tells the
window (`backend_stopping`): its queue holds, so nothing more is sent, and the main process
neither notifies nor badges an answer that ends while the app quits.

## Queued messages

A message sent while an answer is being written waits its turn in a queue the renderer owns (see
[Messages sent while an answer is written](#messages-sent-while-an-answer-is-written)). The
renderer mirrors that queue in the `conversation_queue` table, so a reload, a closed window or a
quit finds the messages again. The table holds one row per queued message: its `queue_id` (a UUID
the client generates, the same form as `client_turn_id`, kept in lowercase), its conversation, its
`position`, its `question` (`''` when the attachments carry the message), and the local paths of
its images (`image_paths`) and documents or folders (`attachments`). A conversation's queued
messages go with it when it is deleted (`ON DELETE CASCADE`). None of these routes takes the model
or streams anything.

```bash
# Queue a message (the renderer waits for this answer before it sends the message)
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42/queue \
  -H 'Content-Type: application/json' \
  -d '{"queue_id": "0b6f2f5e-2a43-4f7e-9a51-7c3d2b1e9f00", "question": "And in Spain?"}'
# → 201 {"queue_id": "0b6f…", "conversation_id": 42, "position": 1, "question": "And in Spain?",
#        "image_paths": null, "attachments": null, "created_at": "…"}

curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42/queue                    # in queue order
curl -X PATCH -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/queue/0b6f… \
  -H 'Content-Type: application/json' -d '{"question": "And in Portugal?"}'
curl -X DELETE -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/queue/0b6f…      # {"deleted": true}
```

- `POST /conversations/{id}/queue` puts the message at the end of the queue (the largest position
  plus one). It is idempotent: a `queue_id` already queued in this conversation returns that
  message unchanged, with a 200 instead of the 201. A `queue_id` queued in another conversation,
  or already naming a turn of this one (sent, or put back by the settle), is a 409
  (`detail.reason: "queue_id_in_use"`): a late repeat never queues a sent message again. A
  conversation that does not exist, is being deleted, or is deleted before the message is written
  is a 404. A message needs text or the path of an image, a document or a folder (a blank path
  does not count): otherwise it is a 422.
- `PATCH /conversations/queue/{queue_id}` replaces each field it carries (`question`,
  `image_paths`, `attachments`; `null` clears a list). It reads the row locked (`SELECT ... FOR
  UPDATE`): a hand-off or a settle that takes the message meanwhile is waited for, and the edit is
  then a 404 (`QUEUE_ITEM_NOT_FOUND`), never a row written back. An edit that leaves the message
  with nothing to send is a 422.
- `DELETE /conversations/queue/{queue_id}` is idempotent: `{"deleted": false}` when the message was
  no longer queued: sent, put back by the settle, or slipped into the answer being written. The
  renderer deletes a message the user takes back into the composer, and one whose turn was
  abandoned before its question was written. A DELETE and the backend taking the message into an
  answer serialize on the queue row's lock, so the answer always says which one won. Its answer decides whether a message
  taken out of the queue comes back into the composer (see
  [Messages sent while an answer is written](#messages-sent-while-an-answer-is-written)).
- `GET /conversations/{id}/queue` lists the conversation's queued messages in queue order (404 for
  a conversation that does not exist or is being deleted).

**The hand-off.** The query that sends a queued message carries its `queue_id` (see [Asking a
question](#asking-a-question)): the queue row is deleted and the question's row written in one
transaction, so the message is never both queued and sent, and never neither. The queue row goes
first, as in the settle (queue rows locked before any message is written), so a hand-off and a
settle of one message never wait for each other in a cycle: the second finds it gone. A
`queue_id` that names no message queued in the conversation is refused before anything is written
(409 `queue_item_gone` from the endpoint, or `refused: "queue_item_gone"` on the stream).

**The settle.** `POST /conversations/queue/settle` puts every queued message back in its
conversation as a plain sent message and answers `{"dumped": {"<conversation id>": <count>},
"failed": [<conversation id>, ...]}` (conversations with nothing put back are left out of
`dumped`). The renderer calls it at every boot and window reload, before it sends anything: the
queue it owned went with the page. The backend never settles at its own start, so a backend
restarted while the window stays open (the Settings inference-engine switch) leaves the window's
queue alone, and the window sends it once the backend is back.

Each conversation is settled on its own. A failure is one `ERROR` naming the conversation (`Queue
settle of conversation N failed; ...`), its id goes to `failed`, its messages stay queued for the
next settle, and the other conversations are settled all the same. For each conversation, in
queue order:

- the settle runs in an exclusive section of the conversation, like a take-back
  (`ConversationTurns.exclusive`, see [Persistence of a turn](#persistence-of-a-turn)): it waits
  for the work registered before it — a turn the reload stopped still closes its thread and writes
  its answer, and the messages land after both — for at most 60 s (`SETTLE_OPEN_WORK_WAIT_S`, one
  `WARNING` past it: `... the settle of its queued messages goes on ...`), all conversations
  waiting at once so their waits never add up; a turn, a title or a compaction registered after it
  waits for it; a conversation being deleted is skipped, its queued messages going with it. The database work then runs one conversation at a time;
- each message becomes a user row whose content is built like a turn's (the question and one
  `[image_path:…]` / `[file_path:…]` marker per attachment, a folder listed file by file, so the
  attachments show), named by its `queue_id` (`client_turn_id`), and recording what it carried in
  `messages.attachments`, as a query does (so regenerating it reads its documents; a folder
  with no document left records none, as a send of it does). A message without text whose
  folders hold no document any more shows the folders' own paths; a stored message with no text
  and no path at all (never accepted by the API) is dropped with one `WARNING`;
- the checkpointer thread gains one `HumanMessage` per row, with the same `queue_id` as its id, so
  both stores name each message the same way. Its content is the typed text; the documents and
  images are **not read**, and a message without text is written as the names of its attachments
  (`[Attached files, not read: report.pdf, photo.png]`). A thread that does not exist yet is
  created;
- the thread is written first, then the user rows are inserted and the queue rows deleted in one
  commit. The thread is the store that can be taken back: when the rows cannot be written, the
  questions just appended are removed from the thread by id and the transaction is rolled back,
  so both stores are as before. Should that removal fail too (one more `ERROR`), the messages are
  still queued and the next settle writes the same ids again: replaced in place in the thread,
  never doubled, and the rows follow. Writing the rows first would leave, after a thread failure,
  rows that nothing could bring to the thread any more.

Nothing runs: no answer, no title, no compaction. The conversation ends on unanswered user
messages, and `/compact` refuses it (409 `unanswered_question`, see
[Compact a conversation now](#compact-a-conversation-now)) until one is answered — once there is
something to compact: a conversation too short for a summary still answers `{"summarized": 0}`,
decided before the last message is read. The next question is sent after them and the model sees
them all, as stored in the thread; for a model whose chat template requires strict
user/assistant alternation, the request separates them with empty answers (see
[How conversation state is kept](#how-conversation-state-is-kept)). An ephemeral conversation's
queued messages are dropped, never put back. Without a checkpointer (never in the app) the rows
are written and the thread is not, with one `WARNING`. `backend.log` shows one `Queue settle: N
queued message(s) put back in conversation <id>` line per conversation and one `Queued messages
put back: N in M conversation(s), failed: K` line per settle.

## When a turn fails

A turn that ends in error shows a red bubble. Two kinds exist:

- **Generic failure** (an unexpected exception): the backend writes the English apology
  (`ERROR_MESSAGE`, behind the `[ERROR_MESSAGE_SYSTEM]` sentinel) as the message content, and the
  renderer shows the headline translated (`chat:errors.generationFailed`) at display time, so it
  follows the interface language live, after a reload and after a language switch. Under it a
  discreet **Details** control shows the cleaned cause and the request id.
- **Curated turn** (the prompt does not fit the window or the computer's memory, the model did not
  start answering in time or went silent mid-answer): the app's own sentence,
  in the interface language with its numbers in that language's format (see
  [Curated turns](#curated-turns)), without Details (`metal_out_of_memory` is the exception, see
  below). The runner sets `curated: true` on these
  turns and it rides on the error event;
  the renderer logs them at WARNING, so they do not count as a bug in the sidebar or in
  Diagnostics. A model that fails to load (a missing folder, a corrupt file, a child that died on
  spawn) also shows its own sentence, without Details, but it is a real failure: it is not
  flagged, the renderer logs it at ERROR, and the backend records it at ERROR too.

The cleaned cause (`src/core/error_detail.py`) is the message of the innermost exception of the
chain whose message says something (`__cause__`, then `__context__`; an `AppBaseException` ends
the walk, its message being written for the reader; with no message anywhere, the outermost
exception's type name), on one line, at most 300 characters, sanitised *before* truncation (only the first 16 KB of a
message is read, and a message that is only a quoted key, like a `KeyError`, is prefixed with its
type):
absolute POSIX, Windows (also in the doubled-backslash form an exception message quotes, and
without a drive) and UNC paths, percent-encoded paths and `file://` URLs (decoded first) become
their file name, a home directory alone becomes `~`; user names and passwords in URLs, bearer and
basic tokens, `--api-key` values, `api_key`, `password` and `secret` pairs (also as
`OPENAI_API_KEY=` or `PGPASSWORD=`), a `token` pair whose value looks like a secret (tokenizer
words such as `<|im_end|>` stay readable), `sk-` and Hugging Face keys, and database URLs are
masked. It is never a traceback and never translated: it is quoted as the backend produced it.
The sentence of a model that fails to load is sanitised the same way.

When the inference process died during the answer (`kill -9` on `mlx_vlm.server`, `llama-server`
ended from Task Manager or a crash), the stream breaks with an HTTP transport error (`peer closed
connection without sending complete message body`, a bare `ReadError` on Windows), which is only
the symptom. The cause is then the engine's own account of the death,
`BaseChatServerEngine.child_death()`: its `cause`, for example `mlx_vlm.server child is dead (pid
61112, port 27300, exit code -9)`, cleaned the same way. The liveness check is the engine's (the
`multiprocessing.Process` of MLX, the `Popen` handle of llama-server), read once for both the
record and Details: the `ERROR` record `Agent streaming failed: llm=…` ends with that line and the
child's last output, and is written before anything waits. When that read found the child still
running and the failure is a transport error, the runner looks again for up to a second
(`CHILD_DEATH_GRACE_S`), for Details only, because the connection can drop before the process
handle reports the exit; a death seen then is the Details leaf, and the record, already written,
does not name it. A child still running after that is not the cause, and the exception's leaf is
shown.

When the GPU ran out of memory (the MLX child writes `[METAL] Command buffer execution failed:
Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)` to its log), the turn is
the curated `metal_out_of_memory` turn instead of the generic apology: the model is probably too
large for this computer's memory right now, with the hint to close other apps or pick a smaller
model. The runner recognises it, whether the child survived the error or died with it, with
`find_metal_out_of_memory` (`src/engines/metal_oom.py`) over the failure's own messages and what
the child wrote to its log during this turn (`BaseChatServerEngine.child_output_tail(since_mark)`,
the only place a surviving child leaves it; the mark is the log's size when the turn began, so an
out-of-memory a surviving child reported on an earlier turn is never pinned on a later failure). It matches the
`kIOGPUCommandBufferCallbackErrorOutOfMemory` token, or `Insufficient Memory` on a `[METAL]` line,
never a vague word: a Python `MemoryError`, a CUDA or llama.cpp allocation failure and the other
`[METAL]` errors stay generic failures. Like the other curated kinds, the app answers it on its
own: the record is one `WARNING`, without traceback, `Agent streaming failed: llm=…` ending with
`; Metal out of memory: <the line>`, so it does not count as a bug; the
turn carries `curated: true` (no bug badge) and keeps Details, whose leaf names the stopped process
when there is one, then the engine's line.

It is built where the exception is caught (agent construction, agent streaming, the conversation
service's last-resort handler), sent on the `error` event with the request id (`X-Request-ID`, the
id of the matching Diagnostics entry), and persisted as `{"t": "error_detail", "text",
"request_id"}` in the failed message's trace. A turn counts as a generic failure when its trace
holds `error_detail` or, for turns stored before this existed, when its content ends with the exact
generic apology; such an older turn shows the translated headline and no Details. A failure after
part of the answer was written keeps that text above the red headline, with Details.

## Messages sent while an answer is written

The composer is never locked by an answer: a message sent while one is being written, in this
conversation or another, is accepted at once and waits its turn in the renderer's queue
(`frontend/src/shared/turns/turnStore.js`). The engine slot (`engineSlot.js`) answers one message
at a time, in the order they were sent across the whole app, whether or not their conversation is
on screen (a conversation on a [cloud model](providers.md) answers beside them, and waits for its own
messages only); each is answered with its own conversation's model and settings as they are when its
turn comes (a `/model` switch made meanwhile applies to it). Every message that does not start at
once shows as queued and is mirrored (below).

- **Where it shows.** In its conversation, a queued message shows below the answer being written,
  dimmed and labelled "Queued" (`components/QueuedMessage.jsx`), and moves down as that answer
  grows; when its turn comes it becomes the next exchange in place. The sidebar shows a
  conversation whose messages wait behind another one as waiting (a hollow dot) and the one being
  answered as answering.
- **The notice.** A message that does not start at once gets a short line above the composer
  (`components/QueueNotice.jsx`, `role="status"`, polite, gone about four seconds after it was
  said). Its sentence says what the message waits for, read from the slot's holder
  (`getSlotHolder()`): an Arena panel, another conversation (this conversation's queued messages wait
  behind it too), or this conversation's own answer or earlier messages. A message that waits only
  for the previous page's settle or a backend restart gets no notice.
- **Taking a queued message back.** A click on the bubble itself (not the width of its row), or
  Enter or Space on it, brings it back into the composer to be edited, above anything typed, with
  the focus in the composer, and it leaves the queue. A press that drags or selects text pulls
  nothing back, so the text can be selected. The bubble is named by its own text and described by
  its "Queued" label and how to edit it. Arrow Up in an empty composer (no text, no image, no
  document, the slash drop-up closed, no input method composing) does the same for the last
  message queued in this conversation. A message already sent is never taken back this way. Stop
  and **Take back my message** return the queued messages too (see
  [Stopping an answer and taking a message back](#stopping-an-answer-and-taking-a-message-back)).
- **A failed answer stops the queue.** When an answer fails (an error event, a refusal, a lost
  connection; never the user's own Stop, nor a backend restart the app asked for), the messages
  queued in that conversation come back into its composer, in order, and nothing is sent by
  itself; the other conversations' messages go on. When the failure carries an engine code (the
  model cannot run on this machine), every conversation's queued messages come back into their own
  composers, since the next one would fail the same way. A conversation that is not on screen gets
  them when its composer next mounts (`queueRestore`).
- **A message that never reached the backend is never lost.** When a turn ends with an error before
  the backend named its question (no `turn` event: the connection lost, the backend restarted, the
  request or its turn id refused), the message comes back into its conversation's composer with
  its images and documents, ahead of any queued message returned with it, and the red line stays
  in the thread. A take-back gives the message back through the page, and a Stop before the
  backend named it still sends it (saved as interrupted).

**Kept across a restart.** Each queued message is written
to the backend's queue (`POST /erudi/conversations/{id}/queue` with a `queue_id` the renderer
generates, see [Queued messages](#queued-messages)) before it can be sent, and its `/query` then
carries that `queue_id`, so the backend deletes the row in the transaction that writes the
question. The writes of one conversation go one after the other, so the rows keep the order the
messages were sent in; a write waits for the settle below and for a backend restart to end. A
message that starts at once is never written there. An ephemeral conversation's messages are
written too: the backend takes a message into the answer being written from that queue (see
[Messages that slip into the answer](#messages-that-slip-into-the-answer)), and the rows go with
the conversation when the user leaves it, or are dropped by the settle. A write that fails keeps the message queued for this session, with one WARNING: it is
then lost if the window closes before it is sent.

The row is deleted (`DELETE /erudi/conversations/queue/{queue_id}`) when the message leaves the
queue unsent (taken back, returned by Stop, a take-back or a failure, its conversation deleted) and
when its turn ends before the backend named its question (the turn's `turn` event never came: taken
back or the connection lost during its preparation, its turn id refused, its backend restarted), so
the next start never shows it as sent. A DELETE that fails (one WARNING), or that is due while the
backend restarts, is asked again when the backend is ready and before the next message is sent.

**The backend decides what comes back.** A message taken out of the queue for the composer (a click
on it, Arrow Up, Stop, a failed answer) comes back only when the backend answers its DELETE with
`{"deleted": true}`, or when it was never written to the backend's queue (a write that failed). `{"deleted": false}` means the backend no longer held it: it was
already in the conversation (sent, or slipped into the answer being written, see
[Messages that slip into the answer](#messages-that-slip-into-the-answer)). It does not come back,
no notice is shown, and the page reads the conversation again, where the message is an ordinary
one (one INFO line, `... was already in the conversation: not given back`). A body that does not
say `false` counts as deleted.

- **Unanswered DELETEs.** A DELETE counts as unanswered when it fails, when it answers any status
  that is not a success (a 5xx such as `503 DATABASE_BUSY`, a 4xx alike), or when it has not
  answered within 10 s (the request is then aborted). It is asked again on a timer while a message
  waits on it (after 250 ms, then backing off to every 5 s), as well as before the next message is
  sent and when the backend is ready again. A replay asked while another runs gets one more pass.
  The answer of a replay gives the message back, `false` included: the first DELETE may have
  committed and lost its answer, and a duplicate the user can see is better than a lost message;
  only a message the answer's stream showed as slipped in (`user_injected`) is not given back a
  second time. A message waits on its DELETE for one minute at most: it then comes back all the
  same, with one WARNING (`... could not be removed for 60 s: given back all the same`), and its row
  is no longer asked for by the timer. Before a message is sent, the replay holds it for 10 s at
  most: a DELETE that hangs never holds the queue.
- **Order.** The messages taken out together come back together, once every DELETE has answered,
  and the hand-backs of one conversation land in the order the messages left, whatever order
  their DELETEs answer in.
- **Take back my message.** The backend's retract removes the live question and every row after it,
  the messages that slipped into its answer included, with the pasted images of every question it
  removes: those messages come back too, right after the taken-back message, with the paths of
  their pasted images emptied (the composer saves them again from their bytes), and a queued
  message answered `false` (it slipped into that answer) comes back with the others, likewise. A
  message that slipped in comes back with its whole record: the window's own when it had queued it
  (taken out of the queue just before included), otherwise the one its stored content's markers
  name (its documents, and its images read again from their files). The take-back waits for the
  queued messages' DELETEs at most 1.5 s (`TAKE_BACK_DECISION_MS`); a message still undecided then,
  and the ones after it, come back on their own once decided, and the conversation is never held
  meanwhile. The take-back's own restore does not wait for a hand-back of the conversation asked
  before it and still undecided: that one lands after it.

**Rows the window does not know.** When a conversation opens (and again when the backend is
back), and at the start of each of its turns, the renderer reads its queue (`GET
/erudi/conversations/{id}/queue`, `reconcileQueue` in the turn store, after the settle below) and
adopts every row whose `queue_id` it did not name itself in this session: a row left there (a
settle that failed for that conversation) shows again as a waiting message, after the messages
already queued, and is sent in its turn with its `queue_id`, like any other; it is never written
to the backend again, and its images are read back from their files. A row is adopted once; a row
the window named (queued here, sent, or with its DELETE still due) is never adopted. A read that
fails is one WARNING and adopts nothing; a conversation that no longer exists (404) has no queue.

At every start and window reload, the renderer calls `POST /erudi/conversations/queue/settle` once
(`frontend/src/shared/turns/queueSettle.js`) before any page reads a conversation (`App.jsx` keeps
the loading screen until it answers) and before the turn store sends anything: the messages the
previous page left show as plain sent messages without an answer. A failed settle is one WARNING;
its messages stay queued for the next start. A backend restarted while the window stays open (the
inference-engine switch, `useEngineSwitch`; the sidebar's **Restart**, `ConnectionStatus`; the
error screen's **Retry**) is not a new page: the queue holds from just before the restart
(`holdForBackendRestart`), the answer the restart cuts gives nothing back (the backend saved it as
it stopped, and it stays in the thread as interrupted), and the queued messages
are sent, in order, once the new backend is ready (`App.jsx` calls `resumeAfterBackendRestart` on
`ready`, as does the restart's caller when the restart fails). When a `/query` names a queued
message the backend no longer holds (`queue_item_gone`, a 409 or the stream's `refused` reason: it
was already sent or put back), the message leaves the thread, the page reads the conversation
again, the notice says it was not sent again, and the queue goes on.

### Messages that slip into the answer

A message sent while an answer is written does not always wait for the end of the answer. Before
each model call of the answer that follows a tool's result (a **tool boundary**: the answer called
the calculator, searched the knowledge base or the web, and the model is about to read the
result), the backend takes the messages sent meanwhile out of the queue and into the answer
(`backend/src/domains/conversations/mid_turn.py`, called from the compaction middleware's
`abefore_model` in `backend/src/agents/runner.py`). The model reads each one as a user message of
its own right after the tool's result, and answers with them in mind. A turn with no tool step
has no boundary: its queued messages wait for its end and run as their own turns, as above.

- **Which messages.** Only those sent while this answer is written, in the order they were sent:
  the transaction that commits the turn's question (a send, an edit, a regenerate) notes the
  messages already queued then — sent before the turn, behind another conversation's answer or
  while its question still read its documents — and those stay turns of their own, served in
  order. The backend takes the head of the queue up to the first of them: a message never
  overtakes one sent before it. A message larger than the whole context window on its own
  (with the request's system prompt, tools and the answer's floor) is not taken either, nor
  anything after it: it waits for its own turn, which refuses it with the
  [message too long](#when-the-prompt-no-longer-fits-the-context-window) turn a send of it gets.
- **What it becomes.** Each message leaves the queue and becomes a user row of the
  conversation, in one transaction: exactly what a send of it writes — its content (the text and
  one `[image_path:…]` / `[file_path:…]` marker per attachment), its record in
  `messages.attachments`, its `queue_id` as its `client_turn_id`. What the model does not get from
  it (an image a model without vision does not see, a document that could not be read or was
  shortened) is said by the [answer notices](#attached-documents) vocabulary, stored in **its
  row's** trace as `{"t": "notice", "kind", "params"}` — a notice cannot open an answer it
  slipped into. Nothing else marks it: it is an ordinary message of the conversation. Then the
  thread gains one `HumanMessage` per message, its id the `queue_id`, holding what a send of it
  holds (its documents' text, its images as the copies the model reads), and the stream says it
  (`user_injected`, below).
- **The context window.** The answer goes on with them as if they had been sent: when they make
  the request overflow the window, the compaction runs on this very call, with no notice, exactly
  as for a message sent normally; a summary that fails takes the same paths (a pause, or the
  `summary_failed_after_steps` line when the request no longer fits, since a tool ran before them).
- **Inside the turn.** A slipped message is not where the turn starts: its own bounds stay the
  question's (its tool results are sent whole, the compaction never summarizes past the question,
  a pause anchors on the question). Every bound of the turn finds the question through
  `last_human_index`, which skips the messages that slipped into the turn being run
  (`backend/src/agents/mid_turn.py`); once the turn has ended, they are ordinary user messages.
- **What the answer covers.** The question and every message that slipped in, except what a later
  message corrects or cancels. The requests of that turn carry a note after the last slipped
  message (`pending_notes` in `backend/src/agents/mid_turn.py`, added by
  `_PendingMessagesNoteMiddleware`): it says that the earlier messages have no answer yet, has
  the model first decide, for each one, whether a later message drops, corrects or replaces it
  (naming the ways people say so in French and English: "laisse tomber", "oublie", "plutot",
  "en fait non", "je voulais dire", "never mind", "instead"), then answer only the ones still
  wanted, one after the other, and say nothing of the dropped ones; a second question that is
  unrelated or an addition ("Et au passage...", "Also...") is answered with the first. It
  quotes what each message says, on one line (`message_words` in
  `backend/src/agents/language.py`: never the text of a document, a code block or a quoted line).
  A message that holds nothing else, such as a lone code block, is quoted with all it holds
  besides its documents. The quotes share 1500 characters: each one gets an equal part, at most
  300 and at least 80 (so from 19 messages on they add up to more than 1500), and is cut between
  two words. Without it a model reads the last message
  alone as its question and drops the one the turn started with. The note is in the request only:
  not in the thread, not in the stream, not in a later turn. It stays after the same message while
  the turn calls more tools, and moves when another message slips in. When a request ends with the
  result of a tool called since, a reminder closes that result: the same list, to be read in
  order, with the same decision for each message before the answer to every one still wanted.
  Without it the model answers what it searched for last and forgets the rest. Told only to
  answer every message unless one cancels the others, a small model answers a question the user
  dropped in passing ("laisse tomber le bitcoin, dis-moi plutôt...") even when its thinking says
  it should not; the decision asked first is what makes it leave that question out. In a search result, which ends with its
  answer-language line, the reminder goes just before that line, so the line stays the last thing
  the model reads (the spot small models honour, see
  [Knowledge Base](knowledge_base.md)). The reminder follows the newest result at every hop: from
  the previous hop's last result on, a request differs from the previous one, and the server's
  prefix cache is reused up to there only. Text the model writes beside a tool call is shown as
  its thinking, not as the answer; once a message has slipped in, that text is left out of the
  turn's next requests (the thread keeps it), or the model takes the question as answered there
  and leaves it out of the answer. The compaction counts the note and the reminder with the
  request's overhead, like the system prompt; the context gauge, which measures the next request,
  never holds them.
- **The database.** The take runs on a connection of its own (see
  [Persistence](../architecture.md#persistence)): each queue row is locked in turn, compared with
  what was read and deleted, in queue order; the first one edited or removed since stops the take
  there, and it and every one after it stay queued. A connection or a queue row's lock still
  busy after 2 s takes nothing, in silence (one `INFO` line): the next boundary tries again, and
  at worst the message is its own turn after the answer.
- **Stop and shutdown.** A take that has started runs to its end whatever stops the turn, and the
  turn's closure writes every message whose row it committed into the thread, once: the thread
  gains them with the checkpoint of the call that took them, and a closure (a Stop, a failure, a
  refusal) writes the ones that checkpoint did not hold. No boundary takes anything once the
  backend is stopping. Only a process killed between the take's commit and that checkpoint
  leaves a slipped row the thread never received: the model does not see it on the next turns,
  and editing or regenerating from it works as for any message the thread never received.

A message that slips into the answer being written is an ordinary message of the conversation: no
label, no style of its own, and edit, regenerate and take-back treat it like any other. The
renderer reads it from the turn's stream as

```json
{"t": "user_injected", "items": [{"queue_id": "0b6f…", "user_message_id": 43, "content": "And in Spain?",
  "notices": [{"kind": "images_ignored", "params": {}}]}]}
```

sent once the rows are committed. For each item (`injectQueued` in the turn store):

- the queued message named by `queue_id` leaves the queue: it is never sent again and its mirror
  row, consumed by the backend, is not deleted. A message taken out of the queue while its DELETE
  was on its way keeps the window's record, and the late answer of that DELETE gives nothing back;
  a message the window never held shows from the event's `content` (the row's stored content,
  markers included);
- its bubble shows between the question of the answer being written and that answer, where a
  reload puts it (row ids increase), and the typing indicator goes on: the event is not the model
  speaking;
- its notices show under its bubble, each a `{kind, params}` (a bare string is a kind without
  params): the [answer notices](#attached-documents) vocabulary (`images_ignored`,
  `attachments_unreadable`, `attachments_truncated`), said by `chat:notices.<kind>` in the
  interface language, and a kind the interface does not know by `chat:noticeUnknown`. A message
  of the user whose stored row carries `{"t": "notice", "kind", "params"}` events in its `trace`
  shows them the same way, so a reload shows what the event showed;
- a later read of the rows covers the bubble by `user_message_id`: it is never shown twice. An item
  already listed (the same `user_message_id`) is not listed again.

A turn whose stream carries no `user_injected` event shows and sends its queue as above.

## Stopping an answer and taking a message back

Two gestures end a turn that is in progress. Both belong to the conversation page and to the turn
store (`frontend/src/shared/turns/turnStore.js`); neither sends anything by itself.

### Stop

While this conversation has a turn in progress, the composer's send button is a square **Stop**
button, and **Escape** does the same. Stop keeps the partial answer: the backend persists what was
written, and a turn stopped before the model wrote a word shows the muted "Answer interrupted"
(see [When a turn fails](#when-a-turn-fails)). When the stop lands while the model is still loading, the backend writes that interrupted answer
as soon as it sees the stream cut, and the load goes on in the background, so a message sent right
after waits only for the rest of that load. The page's read of the rows at the turn's end can still
land before that write, so it reads them again 0.3, 1, 3, 7 and 15 seconds after the stop, then every
10 seconds for about two minutes (then one warning in the log), until the row appears. A read already in flight is never overtaken, a turn that ended with `done` is not waited
for, and neither is a turn whose question was never written or that persisted nothing. The messages queued in this conversation leave the
queue and come back into the composer, in order, above anything typed (nothing is sent), except a
message the backend no longer held, which stays in the conversation (see "The backend decides what
comes back" in
[Messages sent while an answer is written](#messages-sent-while-an-answer-is-written)).

Escape is a reflex key and acts only when nothing else claims it. It does nothing when a modal
dialog is open (every overlay carries `role="dialog"` and `aria-modal="true"` and closes on Escape
itself, so the key never reaches the page behind it), when the key was already handled (the slash
drop-up, a picker, a menu), when focus is in a text field other than the composer, in a list or a
menu, or while an input method is composing.

Stop before the backend has named the turn (while the first message's title is still being written,
or before the first stream event) cannot end the turn at once: nothing is persisted yet. The title
is abandoned and never stored, the message is still sent, and the turn ends at its first event, so
the question is saved and carries the "Answer interrupted" marker. The title of a first message is
what loads the model: stopped, it ends at once and leaves the load running in the background, so
the message's request, which waits for the title, names its turn at once too. On a
[cloud model](providers.md) the title is asked for when the backend names the turn, and Stop leaves it.

### Take back my message

On the user message whose answer is being written (waiting, loading the model or streaming,
the title phase included), a **Take back my message** action (a pencil icon and the full label) is
shown on hover and on keyboard focus, first in the message's action row. It is not offered on the
message of an edit or a regenerate (Stop is their way out), nor on any other message. Once the
turn has ended, the same gesture is **Delete**, on the last answer (see
[Editing, regenerating and taking back](#editing-regenerating-and-taking-back)).

Taking a message back aborts the turn, takes the messages queued behind it (and those that slipped
into its answer, see "The backend decides what comes back" above), and calls
`POST /erudi/conversations/{id}/turns/{client_turn_id}/retract` with the id the message was sent
with. The backend removes that exchange from the thread and from the model's memory, older copies
included (see [Take back a turn](#take-back-a-turn)). The composer receives the message back,
followed by the ones that slipped into its answer and the queued ones, in order: the texts joined
by a blank line, above anything typed meanwhile, with the images and documents appended. While the request is in
flight the message stays in the thread, dimmed, and a message sent meanwhile waits for the answer so
that it is read against the conversation as it is left.

- **Title.** When the message was the first of the conversation, the backend puts the default name
  back (`title_reset`); the next first message is titled again, and the sidebar shows the default
  name after the refresh the take-back triggers.
- **Images and documents.** They come back into the composer with the message, and can be sent
  again even when the originals are gone: [the conversation's copies](#the-copy-a-conversation-keeps)
  stay until its next turn starts. The file of an image pasted into the taken-back message is gone
  once its copy is made, so when the exchange is removed the image comes back with no path and the
  composer saves it again from its bytes. Images of the queued messages were not touched and keep their paths.
- **Failure.** A refusal (409) or a lost connection never loses the text: the content still goes
  back into the composer and a notice says that the take-back could not be confirmed (the earlier
  copy may remain in the thread).
- **Where it lands.** The content is queued for the conversation's composer
  (`queueRestore` in `frontend/src/shared/composerDrafts.js`): whichever composer is alive for that
  conversation takes it, when the answer arrives or when it mounts, so leaving the page and coming
  back meanwhile loses nothing.

## Editing, regenerating and taking back

Every message of the conversation offers its gestures in its action row, shown on hover and on
keyboard focus (`frontend/src/utils/messageGestures.js` decides which, from the rows the page
fetched):

- **Edit this message** (a pencil icon) on every message of the user, a slipped-in one included;
- **Regenerate the answer** (a circular arrow) on every answer — finished, red error or "Answer
  interrupted" — and on a message of the user that has no answer of its own;
- **Delete** (a bin icon and the label) on the last exchange: on the last answer, or on the last
  message of the user when it has no answer; its tooltip and accessible name say what it does
  ("Delete this answer and put my message back in the composer", or "Delete this message and put
  it back in the composer").

Every action shows the app's green focus ring when reached with the keyboard.

None of them is offered while this conversation has an answer being written, a turn settling,
messages waiting in its queue, a take-back in flight, a rewrite's old rows still out of the thread
or a `/compact` running, nor on a row of the summarized part: the backend marks every row
(`summarized`, see [Read messages](#read-messages)), and the page hides Edit and Regenerate on the
marked rows and Delete when the last message of the user is marked — the same rule the backend's
`summarized_zone` refusal applies, so a gesture shown is a gesture the backend accepts. Edit and
Delete name the message by its turn (`client_turn_id`): a row stored before 1.4.0 offers neither.
Regenerate names the row, and the backend aligns a message without a turn name by its text, as the
conversation's last message only: such a message regenerates only while no other message of the
user follows it (elsewhere the backend answers `history_unclear`). Edit and Regenerate need the
conversation's model; Delete loads none.

**The confirmation.** An edit or a regenerate drops everything after its message. When at least
one other message of the user follows that message (the one edited, or the one the regenerated
answer answers), a dialog asks first: "Delete what follows?", "The messages that follow will be
deleted.", **Cancel** (which holds the focus) and **Confirm** — the same dialog for both gestures
(`frontend/src/components/modals/DropFollowingDialog.jsx`), translated, and naming nothing: no
count, no message, no star, no title. Editing the last message or regenerating the last answer asks
nothing. Cancel leaves everything as it was (an edit's composer stays open with its text).

**Edit this message** opens an inline composer in place of the message's bubble, prefilled from
the message's record (`MessageResponse.attachments`, read by `frontend/src/utils/messageRecord.js`):
the words as typed, the images read again from their files through the main process's image
reader (an image that cannot be read is left out, one `WARNING` in the renderer log), and the
documents as chips. The text is edited, an image or a document is removed with its cross; Enter or
Send sends (after the confirmation when it applies), Shift+Enter breaks the line, Escape or Cancel
closes it and gives the focus back to the message's Edit button. Its box takes the green focus cue
of the app's fields. A message that stops being editable while its composer is open (the
conversation busy, or the message now in the summarized part after a compaction) keeps the
composer and its text, Send disabled. The edit runs as a turn of the store (`edit`): the edited message and everything after
it are out of the thread at once, the edited message shows with its new answer streaming, and the
refetch at its end brings the stored rows. The title is never touched, and the star of the edited
message falls.

**Regenerate the answer** runs the store's `regenerate` from that answer's message: the message
and everything after it are out of the thread while it runs and until a refetch covers it, and the
message shows again, word for word, with the new answer streaming.

**While they wait.** An edit or a regenerate waits behind another conversation's answer like any
turn; the message (an edit) or the answer (a regenerate) says "Waiting to send the edited
message…" or "Waiting to regenerate…", with a Cancel. Cancel, Stop or Escape drop it before it
sends anything; an edit's content then comes back into the composer.

**When nothing is written.** A refusal (`nothing_to_regenerate` or `nothing_to_edit`,
`summarized_zone`, `turn_in_progress`, `history_unclear`, from the 409 pre-check or the stream's
`error`) or a request that never got an answer keeps no bubble, brings the old rows back and shows
its own notice above the composer, in the interface language; an edit's content comes back into
the composer, nothing typed is lost. A refusal is the user's gesture answered, not a defect: one
`INFO` line in the renderer log (a request that failed outright stays an `ERROR`).

**Delete** is the [take-back](#take-back-my-message) of a finished exchange: the page reads the last
message's record first (the removal deletes a pasted image's file), then the store's
`takeBackLast` calls `POST /erudi/conversations/{id}/turns/{client_turn_id}/retract` with that
message's turn name. While it runs the rows it removes stay, dimmed, with "Taking back your
message…", and a message sent meanwhile waits for the answer. Once the backend removed them, the
composer gets the message back — its words, its images (a pasted one with no path, saved again
from its bytes) and its documents — above anything typed, and the thread is read again. Pressed
again, it takes back the exchange before, unpicking the conversation from the end until the
summarized part, where it is no longer offered. A refusal (`summarized_zone`, `not_last_turn`, a
409) leaves the thread as it is, puts nothing in the composer and says why; a request the backend
did not confirm hands the message back all the same and says the take-back could not be confirmed;
a backend that removed nothing (`removed: false`: the exchange was already gone) hands nothing
back, and the thread read again shows the conversation as it is. One take-back runs at a time per
conversation, and none while the conversation is being deleted.
An emptied conversation takes the default name back and its next first message is titled again.

**The Summary separator** of the conversation's last automatic compaction is drawn above the first
message the compaction kept — the message of the turn it fired in, named by the stored event's
`kept_from` — when that message is on screen, the live turn's message included: everything above
the line is the summarized part, and that message stays editable. A `/compact` run, a separator
without `kept_from` (stored by 1.4.x, or moved by a truncation) and one whose message is gone keep
their usual place (see [What the thread shows of a compaction](#what-the-thread-shows-of-a-compaction)),
and earlier compactions always stay where they were drawn.

## Session controls in the app: the header, the settings window, the "+" menu and the slash commands

A conversation's header reads "You are chatting with <model>", and the model name is a picker: one
click (or Enter, Space or an arrow key on it) opens the installed models, the arrows move, Enter
picks, Escape closes and returns the focus to the name
(`frontend/src/components/ModelPicker.jsx`). It lists the models `/model` lists (a Knowledge Base
assistant whose weights are missing is left out, `offeredModels` in
`frontend/src/utils/modelWeights.js`) and picks through the same path as `/model`, a
`PATCH` of `llm_id` alone, so the model's saved or recommended values apply exactly as there. It is
disabled while an answer is being written and while a compaction runs, like `/model`. When no model
can be offered, the open picker says to download one in Models or to re-bind the assistant in
Knowledge Base. The settings icon beside the line (`data-testid="conversation-settings-button"`)
opens the conversation settings window directly, the window `/config` opens (see below); it is
greyed while a compaction runs. When the conversation's model was deleted, the whole line becomes a
red "Please select a model" that is the picker's button, the settings icon is outlined red, and the
composer is blocked; picking a model there, or in the settings window's Model section, unblocks
sending. The composer's "+" menu stays usable then: Compact the conversation and Context used say
to pick a model first and ask the backend nothing, Export as Markdown exports. The state is also
announced in a polite live region, and the picker button keeps the keyboard focus when the pick
ends it. The list is drawn beside the heading, not inside it; it closes when the conversation
changes, and a picker locked while open hands the focus to the settings icon. The composer also stays blocked until the conversation's
values are loaded, so no turn goes out without them; when the conversation cannot be read, an error
line with a Retry button shows above the composer and runs the load again. When it no longer
exists (its detail answers 404 with the code `CONVERSATION_NOT_FOUND`: an ephemeral conversation
deleted when it was left, reached again through Back), the page says "This conversation no longer
exists." with no Retry, and the renderer records it at info, since the user's own action caused it.
Any other 404 (a route an older backend does not serve) keeps the error line and its Retry. The
model pickers, `/model`, `/context` and `/compact` are unavailable while this conversation's turn
is live — from the send to the end of the stream, in the header, the settings window and the
composer alike (typed in full they run nothing and a notice says to wait for the answer; the
drop-up and the "+" menu leave them out) — and enabled again the moment it ends; a turn in another
conversation disables nothing here. A context panel drawn earlier goes the moment
a message is sent (it describes a request now sent).

While a model is loaded, the settings window's Model section (here and on the new-conversation
page) also shows a small red **Unload <model>** button (`data-testid="conversation-settings-unload"`)
naming the model in memory, whichever conversation loaded it; it asks
`GET /erudi/llms/loaded` when the window opens, when this conversation's turn starts, once a turn
has completed in any conversation (the loaded model may have changed), when
the conversation's model changes and after an unload, and is absent when nothing is loaded. Any of
these reads clears a refusal message shown earlier. Pressing it unloads the model it names
(`POST /erudi/llms/loaded/unload` with its `llm_id`) and the button goes; while an answer is being
generated the backend refuses with "The model is busy; try again in a moment." and nothing is
interrupted, and when another model was loaded since, it refuses with "Another model is loaded
now." and the button names that model. The next message of a conversation then says "You unloaded the model;
reloading it…" until the model answers (see [Model residency](#model-residency)).

Left of the message box, a green **+** (`frontend/src/components/PlusMenu.jsx`,
`data-testid="plus-menu-button"`) opens a menu above the composer, or below it on the home page
(`plus-menu`, `data-placement` `above` or `below`): **Add photos and files** (`plus-menu-attach`;
**Add files** on a model without vision) opens the composer's file picker, with the same accepted
types and caps as before, greyed while the composer is blocked or both caps are reached; its
tooltip says files and a folder can also be dropped on the message box, and a photo pasted there;
then, after a line, **Compact the conversation** (`plus-menu-compact`), **Context used**
(`plus-menu-context`) and **Export as Markdown** (`plus-menu-export`), each with its slash form as
a hint and run exactly as typing it does, without touching the text being written. The menu lists
those of them the page offers at that moment (`PLUS_MENU_COMMANDS` and `plusMenuCommands` in
`frontend/src/utils/slashCommands.js`): on the home page it holds the attach item alone, in the
Arena Compact and Context run for every panel, while this conversation answers Compact and Context
leave it, as they leave the drop-up, and on an ephemeral conversation Export is left out. Enter,
Space and the arrows on the **+** open it on an item; the arrows, Home and End move, Enter and
Space run, Escape closes it and gives the focus back to the **+** (an Escape the menu takes never
stops an answer), Tab closes it and goes on to the message box, Shift+Tab back to the **+**, and a
press outside closes it. With every item greyed the focus stays on the **+**, where Escape and Tab
close it the same way. It is greyed with the composer, except on a conversation without a usable
model (above). Dropping or pasting files on the composer works as before.

The same commands are typed in the composer. Slash names are a typing shortcut: they appear in the
composer's drop-up and as the hints of the "+" menu, drawn from the registry, and nowhere else in
the interface (the Settings page and the header explain defaults in their own words). Their names
are fixed English identifiers in every interface language
(`frontend/src/utils/slashCommands.js`); their descriptions and popups are translated. A message
runs a command only when it is exactly one of `/config`, `/config global`, `/context`, `/compact`,
`/effort`, `/export`, `/mcp`, `/memory`, `/model` or `/permissions` (surrounding spaces aside); anything else is an
ordinary message sent to the model — the name of a [skill](skills.md#name-use-a-skill-yourself), which then goes
with the message, an unknown name (`/foo`), an argument a command does not take
(`/effort high`, `/compact now`), or text before the command. A command never reaches the model, clears the composer and keeps the files
attached to it for the next message.

The composer is a combobox whose popup is that drop-up. Typing `/` at the start of the composer
opens a drop-up listing the commands, then the [skills](skills.md) in use, with a one-line
description, narrowed as the name is typed. Picking a skill writes its name and a space: the message is
then yours to finish. The skills are read when the slash is typed (`useUsableSkills.js`). Arrow Up/Down move the highlight, Enter runs it (the
first entry until the highlight moves), Tab completes the name, Escape closes the list and leaves
the text alone, and a space after a complete name closes it. When the composer already holds a
complete command, Enter runs exactly that text, so `/config global` never turns into the
highlighted `/config`. Enter while an input method is composing (Chinese, Japanese) does nothing.

The popups share one shell: it takes the focus when it opens (its first field), keeps Tab inside,
closes on Escape (not the Escape that cancels an input method's composition) and gives the focus
back to where it was. It is at most 85 % of the window's height: its title and close button stay in
place and its body scrolls (`frontend/src/components/modals/ModalShell.jsx`). The keys are heard on the whole page
while a popup is open, so a click on a heading or a label never lets them escape. Each popup carries
a subtitle and a `?` help button next to each field, whose help shows on hover and on keyboard
focus, drawn above the page so nothing clips it and placed inside the popup; Escape on the `?`
closes the help alone. An engine failure that opens its dialog closes any command popup first.

- **`/config`** (and the header's settings icon) opens the conversation settings window. Its
  **Model** section comes first (`data-testid="conversation-settings-model"`): the same picker as
  the header's line, as a field (`conversation-settings-model-picker`), picking through the same
  path and locked at the same moments, with the Unload button below it; the window stays open on
  the new model's values. The window opens with the focus on the reasoning effort (the first field
  after the section). When the picker's list closes by itself, the focus goes back to the picker,
  or, when the picker locked (this conversation's answer starts), to the section around it. Then every adjustable value: the reasoning effort as a 5-notch slider (None, Low,
  Medium, High, Xhigh), web search as a switch, creativity (0–2) and diversity (0–1) as sliders,
  the compaction threshold (50 % to 90 % in steps of 5) and the custom instructions. Web search is
  disabled, its help saying why, when the model cannot run tools or its tool calls are not verified
  yet; a note says when the model's publisher recommends no sampling values. There is no Apply
  button: the effort, the switch and the threshold are saved by a one-field `PATCH` the moment they
  change, the instructions on Save, when the editor loses the focus or when the popup closes, and
  creativity and diversity 300 ms after the slider stops. Saves go out one after another, in the
  order they were made, each to the conversation it was made in (switching conversation never
  lets one conversation's save touch another, nor makes a send wait for another's save). Sending a message first waits for every pending
  save, so a message sent right after a change runs on it; the turn's `Turn settings: ...` line in
  `backend.log` shows the values. A failed save re-reads the conversation and shows what the server
  holds (the last saved value when that read fails too), and a short error says the change was not
  saved, until the next successful save, a conversation switch or a few seconds. A conversation
  row loaded while a save or a `/model` switch was made is dropped, and so is a load of a
  conversation the page has already left. The header, the popups
  and the send path read one state (`frontend/src/shared/hooks/useConversationSettings.js`), so
  two views never disagree. At the bottom of the window, **Save as defaults for <model>** does what
  `/config global` does (it opens the same popup, after saving the instructions being edited), on a
  conversation and on the home page, so the defaults are reachable without typing. It
  is disabled while an answer is being written or a compaction runs, as `/config global` cannot be
  typed then.
- **`/config global`** saves the six current values as the defaults of the current model with
  `PUT /erudi/llms/{id}/conversation_defaults` (see
  [Conversation defaults per model](#conversation-defaults-per-model)); the popup names the model,
  confirms the save and lists what was saved (a value not known yet reads as a dash, and nothing
  is saved then). Empty instructions clear the instructions saved for the model.
- **`/effort`** is the effort slider alone, saved the same way.
- **`/export`** exports the conversation as Markdown (see [Export as Markdown](#export-as-markdown)).
  On an ephemeral conversation it exports nothing and a notice says it is deleted when it is left;
  while a compaction runs it says to wait for it.
- **`/mcp`** opens the window of the external tools: each MCP server, how it stands and its switch
  for this conversation, with **Sign in** for one that asks for it ([External tools](mcp.md)). In
  the Arena its switches are every panel's.
- **`/memory`** opens the memory window: this conversation's notes and the global memory, in two
  tabs ([The agent's memory](memory.md)). It is not offered in the Arena; on an ephemeral
  conversation its first tab says there are no notes.
- **`/model`** lists the installed models, leaving out a knowledge-base assistant whose weights are
  missing. Picking one sends `PATCH {"llm_id": <id>}` alone, after the pending saves; the backend
  applies the new model's saved values and recommended sampling (see
  [Update a conversation](#update-a-conversation)) and the page adopts the conversation it
  returns; when the switch fails, the page re-reads the conversation and shows its model.
- **`/compact`** first opens a confirmation (`frontend/src/components/modals/ConfirmDialog.jsx`)
  saying the earlier messages are replaced, for the model, by the same summary it writes on its
  own, that the latest exchange is kept word for word and the whole conversation stays on screen;
  Cancel (which takes the focus), Escape or the close button compact nothing, and the dialog
  confirms once per opening (a second click during its closing animation does nothing). Confirming
  sends `POST /erudi/conversations/{id}/compact` (see [Compact a conversation now](#compact-a-conversation-now))
  through `tracedFetch`, without the API client's 30-second timeout and with a ceiling of 10
  minutes. One run per conversation: the runs are held for the whole window session
  (`frontend/src/shared/compactingConversations.js`), so a second confirmation starts nothing, and
  a conversation left and opened again while its summary runs is still locked with its status
  row (a reload of the window forgets it; the backend still refuses a second run); when that run
  ends, the page re-reads the conversation. While it runs a status row at the end of the thread
  reads "Summarizing earlier messages to make room…", and the composer, the commands and every
  header button are disabled; another conversation stays free. While this conversation's answer is
  being written, Compact waits for it like Model and Context; when the engine is busy elsewhere,
  the backend still answers that the model is busy, with its own sentence. What
  follows the answer happens only while the page still shows that conversation:
  - A summary re-reads the conversation, the separator appears below the last answer, and the
    `/context` panels go. The status row waits for that re-read at most a minute, so the
    conversation is always unlocked (a re-read that lands later still shows).
  - `{"summarized": 0}` shows "Nothing to compact yet." for a few seconds and re-reads nothing.
  - A conversation whose model is gone (`no_model`) is loaded again, so its header asks for a
    model, and the notice says to pick one.
  - A conversation deleted meanwhile (404) is left for the home page, which shows
    "This conversation no longer exists." (no re-read: it could only fail). The page hands the
    notice over in the history entry's state and clears it from there once read, so a reload of
    the window does not show it again.
  - Every other refusal or failure shows its message above the composer until it is closed or the
    next command runs — the model is busy, the last question has no answer yet, the summary could
    not be written (nothing was changed), the separator could not be saved, "The summary failed:
    <message>" for an error without its own copy that carries the server's message, or, for an
    answer without one, a request that failed or the 10-minute ceiling, that the summary did not
    come back — and re-reads the conversation, so a summary that succeeded on the server still
    shows its separator.
- **`/context`** reads `GET /erudi/conversations/{id}/context` (see [Context usage](#context-usage))
  and draws a panel at the end of the thread (`frontend/src/components/ContextUsagePanel.jsx`): a
  grid of 100 small blocks coloured per category — system prompt, tools, messages, the summary
  when there is one, the free space as empty blocks and the auto-compaction reserve as dashed
  ones — and a legend giving each category's tokens and share of the window, labelled as
  estimates (`frontend/src/utils/contextUsage.js`: the blocks are shared out, by largest
  remainders, over what the categories hold together, which is the window while the request fits
  and what is used past it; the grid always has 100 blocks when anything is counted, and a
  category that holds tokens always keeps at least one). Notes say, as they apply, that this
  computer's memory limits the window the model supports (or, on a sliding-window model
  on the CUDA or processor engine, that Erudi sizes the window with a cautious estimate of the
  model's memory needs, so it may use less than this computer could hold; or that the memory
  brake reduced the window to free memory), that a model not loaded is measured
  against its trained window (the window this computer allows is known once it loads), that a
  knowledge-base assistant's counts leave out the excerpts a question retrieves, that the
  conversation is past its compaction threshold or the next request would not fit the window
  (the next turn summarizes first), or that no window is known (counts without shares). Opening it
  never loads the model. The panels are a list of their own, never part of the messages and never
  stored: each has a close button, and sending a message, the end of its turn, the re-read after
  `/compact`, opening another conversation or reloading the page removes them; a usage read that
  lands after any of these is dropped. A new panel brings the end of the thread into view;
  closing one never moves it. A read that fails says the usage could not be read; for a
  conversation whose model is gone it loads the conversation again and says to pick a model first.

The home page (`/erudi/chat`, `frontend/src/pages/ChatPage.jsx`) is a new conversation, and the
page the app opens on: `/`, `/erudi` and any unknown route lead there (`HOME_PATH` in
`frontend/src/utils/routes.js`, where every route path lives). It has no header: a greeting by the
time of day (`chat:home.greeting.<morning|afternoon|evening>`, from 5:00, 12:00 and 18:00 local
time, `utils/greeting.js`; it takes the page's width, not the composer's column, so it stays on one
line whenever the window has room for it), the composer, and under it one discreet line
(`frontend/src/components/HomeModelLine.jsx`, `data-testid="home-model-line"`): the model's name, the
same picker as a conversation's header; a laptop icon and "On this computer"; the reasoning effort
("Medium effort"), which opens the effort popup (`/effort`); and the settings icon
(`conversation-settings-button`), which opens the settings window. A private-browsing ghost icon at
the top right switches the next conversation to [ephemeral](#ephemeral-conversations). With no model
that can answer (none installed, or only Knowledge Base assistants whose base model is gone), the
greeting stays, the composer is disabled and one line replaces the model line: "No model on this
computer — Choose a model" (or "Your assistants have no model to run on — Download a model"), whose
link opens the Models page; on a first launch the welcome dialog
(`frontend/src/components/WelcomeDialog.jsx`) opens over it. The welcome dialog is first-run only:
`GET /erudi/startup/welcome-popup` marks it shown the first time it is read, and nothing in the app
opens it again; the computer's evaluation it shows stays on the Models page (the computer readout
at its top). A `?model=<id or name>` deep link
preselects that model; a reference the page does not know reads the installed models once more (a
model installed while the page was open).

The home page carries the same settings window and commands as a conversation, editing the draft
the conversation is created from. `/compact`, `/context`, `/export`, `/mcp`, `/memory` and `/permissions` are neither in its drop-up
nor in its "+" menu, which holds **Add photos and files** alone and opens below the message box;
typed exactly, they send nothing
and a notice says they work once the conversation exists. Picking a model reads its resolved values with `GET
/erudi/llms/{id}/conversation_defaults` (when that read fails, the sliders show the model's
recommended sampling and the shipped defaults); an answer for a model the user has since left is
ignored. On a model switch, the values the user did not set take the new model's; those set before
the switch follow the `/model` rule (creativity and diversity are dropped at once, the new model's
saved values replace the others when they arrive), and a value set after the switch started stays.
Sending waits for the picked model's values. The creation `POST` carries the model and only the
values the user set, every other field being resolved by the backend for that model; the first
message is then sent on the values of the conversation as created, read back by the conversation
page. `/config global` there, and the **Save as defaults** button of the draft's settings window
(shown there because the draft holds the values and the model it saves), save the draft's values
for the picked model; they refuse while the model's values are on their way, and after a failed
read they read them again first, so they never save the shipped defaults shown in their place. The
header's model name and the window's Model section are the same picker there, and pick through
the draft's model path.

## The Arena

The Arena sends one prompt to several models side by side (two panels, up to four). Each panel is
an [ephemeral conversation](#ephemeral-conversations) of its own, answered by everything this page
describes: the same routes, services and runner, a history over several questions, compaction,
attachments and images, [permission cards](permissions.md), the [shell](shell.md) in a work folder
of its own, regenerate, edit and take back. There is no Arena route in the backend, and nothing
tells one of its conversations from another ephemeral one. What the Arena is lives in the window:

- **The panels.** `frontend/src/shared/turns/arenaStore.js`, a session store, creates one ephemeral
  conversation per panel when the page is first opened, and gives it to the turn store as the
  Arena's (`claimForArena`). A panel (`components/ArenaPanel.jsx`) draws its conversation with the
  hooks and the components the conversation page uses (`useConversationThread`,
  `useThreadGestures`, `useConversationCommands`, `ConversationThread.jsx`,
  `ConversationNotices.jsx`) under the same header (`ConversationHeader.jsx`): the model's name is
  the picker, the icon beside it opens the
  [settings window](#session-controls-in-the-app-the-header-the-settings-window-the-menu-and-the-slash-commands)
  of that panel's conversation, whole: effort, creativity, diversity, web search, compaction
  threshold, instructions, permission mode and rules, Unload, Save as defaults. The model is locked
  while its panel answers, the window stays open to changes, as on the conversation page. A panel
  whose model is no longer installed moves to the model at its place in the list; one whose
  conversation no longer exists says so and locks the composer until a new comparison.
- **What a panel starts from.** A panel's conversation is created like any other: every value the
  user did not set is left to the backend (the value saved for the model with `/config global`,
  else the global setting). The store keeps, for each panel, only what the user set on it,
  permission mode included (`rememberSetting`), and creates its next conversation with that.
  Picking another model drops the creativity and diversity set before it (`forgetSamplingFor`), and
  the values the new model has its own for (`rememberModel`); a change that could not be saved is
  not kept either. The rules set "In this conversation" end with it.
- **The skills** are listed and forced as in a conversation: every panel gets the skill the prompt names.
- **The composer's commands** run for every panel (`COMMAND_SCOPES.ARENA`). `/config`, `/effort`,
  `/model` and `/permissions` open the same windows once: only a control that is really moved
  saves, in every panel (web search only in those whose model can use tools, which the window
  says); a value the panels do not share looks and reads as different (`useEveryPanelSettings.js`),
  and instructions they do not share are cleared by Save alone; `/permissions` sets one mode for
  all and lists each panel's own rules under its number and model. `/compact` asks once and
  summarizes one panel after the other, the engine doing one at a time: every panel is locked until
  the last one is done, and one found answering is skipped and says so. `/context` draws each
  panel's usage in its own thread. Three are not there and say why when typed: `/export`, because a
  comparison is not kept, `/memory`, because its conversations are ephemeral, and `/config global`, because the panels may hold different values for
  the same model (each panel's window has its Save as defaults).
- **The layout.** The panels stand side by side, four on two rows, and none is narrower than
  20 rem: where the window has no room for that, the next panel goes below, and the page scrolls to
  it as it does for four panels.
- **A prompt goes to every panel**, each through its conversation's own turn, in the order of the
  panels. The turns take the engine slot first come, first served, so two local models answer one
  after the other and only one is in memory at a time. A panel on a [cloud model](providers.md) takes
  no slot and answers beside them; a panel never opens on one by itself while a local model is there. The prompt shows as queued in the panels
  that wait. A second prompt waits its turn in every panel; a click on a queued one, or Arrow Up in
  the empty composer, takes it out of every panel and back into the composer, once, as long as no
  panel has started it. Several that come back together come back in the order they were sent.
- **A panel paused on a card** holds no slot: the next panel answers. "In this conversation" on a
  card covers that panel only; "Always allow" writes the global rule. While a card waits and
  nothing else runs, the composer holds the next prompt, as in a conversation. The time a card
  waits is no part of an answer's duration: the turn ends at the card and another one resumes it
  (`duration_ms` in `backend.log` counts each).
- **Stop** (the square, Escape) ends every panel. The panel that was writing keeps its partial
  answer, a waiting card is refused, and a panel that had not started the running prompt keeps the
  question with an interrupted answer, to regenerate. An edit that waited its turn and the prompts no
  panel had started come back into the composer. **Take back my message** removes the running prompt
  from every panel, answered or not, and hands it back followed by the edits that waited and the
  prompts behind it. It is not offered on a prompt that slipped into another panel's answer to the
  one before (a [queued message](#queued-messages) read at a tool step): that answer covers both, and
  Stop is the way out. Regenerate, Edit and Delete act on
  their panel alone.
- **A failure** stays in its panel. When every panel failed on a prompt, the prompts behind it come
  back into the composer; so does a prompt the backend wrote in no panel. A removed panel no longer
  counts. An engine failure the app can act on opens its dialog once, however many panels it hit.
- **Never a conversation in the app's eyes.** Its conversations are ephemeral, so never listed under
  Recents, searched, counted, exported nor titled; the turn store keeps them out of the sidebar's
  statuses, the badges and the notifications. The Arena's own entry shows their state: a panel waits
  for an approval (amber), the answers are ready or failed out of sight (green, red), until the
  Arena is opened.
- **How long they last.** Leaving the page keeps the comparison, running or not. The **New
  comparison** button (once a prompt was sent) deletes the conversations and starts over on the
  same models with what the user set on each panel; removing a panel deletes its conversation. A
  window that closes or reloads deletes them all (`pagehide`), and what it cannot delete goes at
  the [quit or the next start](#ephemeral-conversations), work folders included. A backend that
  restarts under the window (the inference-engine switch, a crash) deletes them too: the panels
  start over, a line above the composer says so, and the prompts no panel had started come back
  into it.

## The sidebar and its Recents

Every page shares one sidebar (`frontend/src/components/Sidebar.jsx`, mounted once by
`AppLayout.jsx` around the routes of `App.jsx`): the Erudi logo (a link to the home page) and a
fold button, **New conversation** (the home page), **Search** (the [search
palette](#search-the-history), ⌘K on macOS, Ctrl+K elsewhere), **Models**, **Knowledge bases**, **Arena**, then
**Recents ▾**, and at the bottom **Settings**, **Report a bug** (the Diagnostics page, hidden during a
download, with its error badge) and the connection status. The current page's entry is marked
(`aria-current="page"`). Folded, the sidebar keeps the icons (their names as tooltips), hides Recents
and shows the connection's dot alone; the choice is kept in `localStorage`
(`erudi.sidebarCollapsed`). On the home page, **New conversation** starts it over in place (the
composer emptied and focused, the ephemeral switch off, the model kept) instead of navigating to
where it already is. The connection status (`ConnectionStatus.jsx`) sits in the sidebar, so it is
on every page: it asks the local backend's `GET /erudi/health/` once at mount and every 15 s
while the window is open, and nothing else (connectivity comes from the operating system).

Recents (`frontend/src/components/RecentConversations.jsx`) lists the conversations, newest
activity first, from one list the pages share (`frontend/src/shared/conversationList.js`). The
sidebar alone reads it (`GET /erudi/conversations/`), on the changes that move it rather than on
every page change: when it mounts, when a turn ends in any conversation (a first answer's title,
the new order; a turn is over once its status leaves waiting, loading and streaming, a stopped one
included), when the page shows a conversation the list does not hold (one just created), and when
a restarted backend is ready again. A rename or a delete from a row changes the list in place once
its request succeeded. A read never brings back what such a change removed: a read that started
before the last rename or delete is dropped and the list is read once more, and a read overtaken
by a newer one is dropped too. A failed read keeps the list and says so above it. Each row is a
link to its conversation (Tab reaches it, Enter opens it; the open one is marked); on hover or keyboard focus it offers export, rename (in place: Enter
saves, Escape cancels) and delete (after a confirmation; the row issues the one `DELETE`). Deleting
the open conversation leads to the home page. A row shows its conversation's turn as a dot
(answering, waiting, ready or failed out of sight) and, while the first answer's title streams,
that title. The heading folds the list; its refresh icon reads it again.

## Other endpoints

### Generate a title

```bash
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42/generate_title \
  -H 'Content-Type: application/json' \
  -d '{"question": "Explain quantum entanglement in simple terms"}'
```

Streams `text/plain` (not NDJSON) — the title, sent once generation ends. The result is sanitized before use:
code fences, backticks, wrapping quotes and list markers are stripped, only the first line is kept
(a sentence announcing the title, "Here is a title", "Voici un titre", "以下是标题", gives what follows
its colon or else the next line, and a line ending with a colon is skipped when another one follows),
a colon after the title is dropped, a leading label is dropped (the word "title" in a language a title prompt asks for, as a whole word
at the start, with at most one of the few words that make a label of it, then a colon: "Titre : Les
Volcans" gives "Les Volcans", and so do "Suggested title:", "Titre proposé :", "Título sugerido:"
and "建议标题："; "Title IX: ...", "Job Title: ..." and "Subtitle: ..." keep the word), French
and CJK quotes are stripped like ASCII ones, consecutive duplicate words are collapsed, and the
length is capped. The title follows the language
of the first message: the prompt names the detected language outright ("Write the title in
French.") and closes the prompt, right before the question, with the same instruction written in that
language ("Écris le titre en français."; French, Spanish, Chinese, German, Italian, Portuguese and
Dutch have one). For those languages other than English the English examples are dropped (French
keeps its own), since they pull the title toward English; they are kept for English, for an
unconfident detection and for a language without a localized line. The prompt falls back to a
generic "same language as the user's message" line when detection is not confident (a very short
message), never to English. Only the user's own words are read:
attachment text, code, URLs, quoted lines and a pasted text following an instruction line do not
set the language. Letters of a script the message does not use are then dropped (a stray Han word
in a French title; Latin words and lone Greek letters are always kept, so "iPhone" or "π" survive). The stream carries the checked title, once,
so the sidebar shows what is stored. If nothing usable remains, the conversation keeps the default
name.

An [ephemeral conversation](#ephemeral-conversations) gets no title: the app does not ask for one,
and the endpoint streams nothing, calls no model and stores nothing for it.

A first message that is only a greeting ("Bonjour !", "Hi", "Salut, ça va ?", or a greeting followed
by a short request to introduce oneself, "in two sentences", "briefly") gets no title: the stream is empty, no model is called, and the
stored name stays `New Conversation`, which the sidebar shows in the interface language (the stored
value is language-neutral, so it stays right when the interface language changes). A greeting
followed by a real question is titled normally.

The app requests the title on the first message of a conversation, **before** the chat request:
the chat starts once the title stream has ended, whether it succeeded or failed (a failed title
never delays the answer). The llama.cpp engines keep one conversation's KV in a single slot, and a
title run after the first turn would overwrite it. The first message therefore waits for the title's own time (the prefill of the
question, plus the model load when the model is cold) before the chat request starts its attachment
and Knowledge Base preparation.

### Read messages

```bash
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42/fetch_messages
```

Each `MessageResponse` carries `id`, `conversation_id`, `sender` (`user`, `assistant` or `llm`),
`content`, `timestamp`, `starred`, the optional `trace` described above, `client_turn_id` (the
turn's name, on its user row), `attachments` (what the question carried, as sent — the record of
[Attached documents](#attached-documents): the words as typed, the images' paths, the documents'
paths; what an [edit](#edit-a-message) prefills from and what a take-back puts back in the input;
`null` on assistant rows and on rows stored before 1.4.0) and `summarized` (whether the row is in the conversation's
[summarized zone](#edit-a-message): the gestures are refused there, and the field is what an
interface hides Edit, Regenerate and the take-back by, without re-reading the compaction markers.
An answer takes its question's value — the gesture an answer offers, regenerating it, is decided
on its question — so the answer carrying a `/compact` or 1.4.x separator says `summarized` like
its frozen question. Evaluated once per read, from the same rule the gestures apply; the same
flags ride the messages of `GET /erudi/conversations/{id}`).

The fetch is read only. When the thread carries a truncation an [edit](#edit-a-message) or a
[regenerate](#regenerate-the-answer) left half-done (its key still set, its target row still there),
the fetch says so — one `WARNING` per key, and only while no work is open on the conversation (an
edit or a regenerate in flight shows its key between its two writes, which is not a defect) — and
repairs nothing: a GET deletes no rows and never races a gesture in flight; the next gesture or
turn finishes the truncation.

`GET /erudi/conversations/` lists conversations without their messages, in one statement: each
row's `last_message_time` (its newest message's time, else its creation's) is computed in SQL with
it, so no conversation's messages are loaded to list it (and
`GET /erudi/conversations/search?q=` finds some, see [Search the history](#search-the-history));
`GET /erudi/conversations/{id}` returns the conversation with its full message list.

### Search the history

```bash
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" 'http://127.0.0.1:27182/erudi/conversations/search?q=zeppelin&limit=8'
```

Returns the conversations (the same rows as `GET /erudi/conversations/`, each with an `excerpt`)
whose **title** or whose **message text** contains `q`, most recently active first (the newest
message's time, else the creation's), at most `limit`: 20 by default, between 1 and 50 (422
otherwise). `excerpt` is the text around the first match in the oldest matching message: its
visible text (markers cut, whitespace collapsed to single spaces), about 60 characters before the
match and 140 after, cut at word boundaries, with "…" on each side that was cut; `null` when only
the title matched. The match is a case-insensitive substring
(`ILIKE`); an ephemeral conversation is never found. The `%`, `_` and `\` the user types are
taken literally (`ESCAPE`), so `100%` finds
"100%" and never "1000". Only `messages.content` is searched: the model's reasoning lives in the
message's `trace`, so text that appears only in a reasoning block finds nothing, and a failed turn
(the `[ERROR_MESSAGE_SYSTEM]` line) is not conversation text and never matches. The attachment
markers a user message stores (`[file_path:...]`, `[image_path:...]`, `[image]`) are cut from the
text before it is matched: the chat never shows them, so "pdf" or a folder name that sits only in
an attached file's path finds nothing. A blank `q` matches
nothing; `q` is required and holds at most 200 characters (422 otherwise). The route is declared
before `/{conversation_id}`, which would otherwise take `search` for an id.

In the app, the search is the **search palette** (`frontend/src/components/SearchPalette.jsx`),
opened by the sidebar's **Search** and by ⌘K (macOS) or Ctrl+K (Windows, Linux) on any page
(`AppLayout.jsx`; the shortcut closes it again). The shortcut is the physical K key whatever the
keyboard layout, a held key opens it once, Ctrl+K on macOS stays the text fields' own (delete to
the end of the line), and it does nothing while another dialog is open (the welcome dialog, a
confirmation), so Escape keeps closing that dialog. While the palette is open the sidebar and the
page are inert and Tab keeps the focus in its field (the line under it shows the focus); any change of page closes it (a link, the back
button, a notification's click). With nothing typed it lists the 8 most recent conversations (the
sidebar's list), or says the list is being read before its first read. Typing asks `GET /erudi/conversations/search?q=<text>&limit=20`
after a pause of 200 ms; each result shows the conversation's title in bold, the excerpt below it,
the typed text highlighted in green in both (`utils/highlight.js`), and on the right its last
activity (`formatRelativeDay` in `frontend/src/i18n/format.js`: the time today, "yesterday",
"3 d" up to 30 days, then the date). A "No conversation matches." line says when nothing does, a
red line when the search fails. Only the latest query's answer is shown; the previous results stay
on screen while the next answer is on its way. ↑ and ↓ move the highlighted result, Enter opens it,
Escape or a click outside closes the palette and the focus goes back where it was. The match is
case-insensitive but not accent-insensitive: "ecole" does not find "École".

### Export as Markdown

A conversation exports from two places: the download icon on its row under the sidebar's Recents (with rename and
delete: shown on hover or keyboard focus, each reachable with Tab and pressed with Enter or Space) and,
for the open conversation, `/export`, typed or run from **Export as Markdown** in the composer's "+"
menu; `/export` exports nothing while a compaction runs (a notice says to wait for it) nor on an
ephemeral conversation. Both run `frontend/src/utils/conversationExport.js`: it reads
`GET /erudi/conversations/{id}`, writes the Markdown in the interface language
(`utils/conversationMarkdown.js`, a pure function) and hands the title and the text to the Electron
main process (`window.exportAPI.saveMarkdown`, the `conversation:saveMarkdown` channel). **Main**
opens the save dialog (in the user's documents folder, proposing "`<title> <YYYY-MM-DD>`.md", the
title made safe as a file name on every OS: no path separator, control, zero-width or
bidirectional character) and writes the text to the path the user chose. The dialog asks the
system to confirm an overwrite; a name typed without an extension gets `.md`, and a file already at
that name is not touched (the dialog never confirmed it). A target that is a symbolic link is
refused, and the file is opened without following a link (`O_NOFOLLOW` where the platform has it).
The renderer sends no path and receives none, only a status (`saved`, `cancelled`, `invalid`,
`error`); main accepts requests from the main frame of the app window alone, reads only a string
title and a non-empty string text of at most 20 million characters, and never logs the text. A
failure opens the error dialog.

The file holds the title, the start date, then the messages in order under a role heading
(`## You`, `## Assistant`). A message's own Markdown cannot break what surrounds it: a code fence
it left open is closed, and its headings move two levels down (below the role headings, at most
`######`). A **compaction** is a separator (`---`, a line saying how many earlier
messages were summarized, `---`) where it took over: before the answer of the turn that ran it, after
the answer a `/compact` run was saved on. The summary itself is not written. **Left out**: the
model's reasoning and tool activity, and the failed turns. **In the interface language**: the
notices opening an answer and a curated empty-answer line, as the conversation shows them
(`labels.answer`, from the kinds their trace carries). **Named, not embedded**: an image is
`> Image: <file name>` (`> Image` for a pasted one that has no file), an attached document is
`> Attachment: <file name>`; no file path is written.

An [ephemeral conversation](#ephemeral-conversations) is not exported: it has no row under Recents, its
header has no export button, and `conversationExport.js` throws on one before calling main.

### Update a conversation

```bash
curl -X PATCH -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42 \
  -H 'Content-Type: application/json' \
  -d '{"name": "Physics questions", "temperature": 0.3}'
```

`ConversationUpdate` accepts `name`, `llm_id`, `temperature`, `top_p`, `max_tokens`, `custom_prompt`,
`web_search_enabled`, `reasoning_effort` and `compaction_threshold`; omitted fields are left
unchanged, and a `compaction_threshold` off the 50–90 scale (or not a multiple of 5) is a 422. Switching `llm_id` is how an unbound
conversation (its model was deleted) is put back to work.

A PATCH whose `llm_id` differs from the stored one (the `/model` command) also brings the new model's
values, in the same transaction, and returns the updated conversation:

- every value saved for the new model replaces the conversation's, whatever the PATCH carries for it;
- `temperature` and `top_p` it has not saved take its recommendation; a `temperature` or `top_p` in
  the same PATCH is ignored;
- `reasoning_effort`, `compaction_threshold`, `web_search_enabled` and `custom_prompt` it has not
  saved take the PATCH's value when it carries one, and otherwise stay as they are;
- `max_tokens`, unless the PATCH carries one, takes the new model's fallback budget, as at
  creation.

A PATCH with the same `llm_id` re-applies nothing. A switch to a model that does not exist is a 404
and changes nothing. Once the update is written, `backend.log` records the fields it wrote as
`Conversation updated: id=<id>, fields=[...]` and, for a switch, what the new model brought as
`Conversation <id> switched to model <llm_id>: saved=[...], temperature=<value> (<source>),
top_p=<value> (<source>), max_tokens=<value>`.

### Conversation defaults per model

`/config global` saves a conversation's values as the defaults of its model, in the
`model_defaults` table (one row per model, one nullable column per value, NULL = not saved; the row
is deleted with the model, so a model deleted and downloaded again starts with nothing saved, and a
KB assistant keeps its own values when it is re-bound).

```bash
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/57/conversation_defaults
curl -X PUT -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/llms/57/conversation_defaults \
  -H 'Content-Type: application/json' \
  -d '{"reasoning_effort": "high", "temperature": null, "custom_prompt": ""}'
```

`GET` answers, for each of `reasoning_effort`, `temperature`, `top_p`, `compaction_threshold`,
`web_search_enabled` and `custom_prompt`, the value a new conversation on that model starts from and
its `source`: `saved`, `settings` (the global default), `model` (the publisher's recommendation) or
`fallback` (a constant). One resolver (`backend/src/domains/llms/conversation_defaults.py`) answers it
for the routes, the conversation creation, and the model switch.

`PUT` is partial: a field left out is unchanged, an explicit `null` clears it, and empty or
whitespace-only `custom_prompt` clears the saved instructions (empty instructions are never saved).
It never touches another model's values and returns the resolved values. A value off its scale or an
unknown field is a 422 and saves nothing; an unknown model is a 404, and a model that is not
downloaded (a catalog entry, a download in progress) is a 400. The bounds are the same on every
path: temperature 0.0–2.0 and `top_p` 0.0–1.0, whether they are saved here, sent at creation, in a
PATCH or with a turn. Custom instructions have no character cap on any path: the model's context
window bounds them, and a prompt that does not fit gets the overflow answer (see
[When the prompt no longer fits the context window](#when-the-prompt-no-longer-fits-the-context-window)).

### Star and unstar a message

Both are POSTs at the collection level, taking the message id in the body:

```bash
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/star_message \
  -H 'Content-Type: application/json' -d '{"message_id": 345}'

curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/unstar_message \
  -H 'Content-Type: application/json' -d '{"message_id": 345}'
```

Starred messages are read back when a turn is planned and appended to the system prompt under
"Important points from the conversation so far" (`build_system_prompt` in
`backend/src/utils/prompt_utils.py`). The block rides every request and compaction never shortens
it, so it is bounded (`bound_starred_messages` in `backend/src/agents/prompts.py`): each starred
message is carried whole up to about **500 tokens**, and only its beginning past that, marked
`[...]`; all of them together carry about **2,000 tokens**, the oldest stars first (the newer ones
are the likelier to still be in the history word for word) — a star past that total is not carried.
Tokens are counted with the compaction's own counter, on the head that is carried (a Chinese
beginning of a mostly English message is cut on its own weight), and a star of which not even a
beginning fits what is left is skipped. A short starred message is carried word for word; the end
of a long one is not recalled from the star.

### Compact a conversation now

```bash
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42/compact
```

Summarizes the earlier messages right away (`/compact` in the composer) with the same summary as
the automatic compaction, and answers `{"summarized": N, "reason": "length"|"memory", "summary":
"..."}` — N counts the questions and answers the summary replaced. The cutoff is the automatic
compaction's (`compaction_cutoff`) with a keep budget of one token, no futility guard and never the
message-count fallback (`manual_compaction_cutoff`), so the model keeps
`[summary, previous answer, last question, last answer]`: the summary is inserted as a user
message, and keeping the last question alone would put two user messages in a row, which strict
chat templates reject. With two exchanges or more (a previous summary counts as history) everything
before the previous answer is summarized; a single exchange, or nothing said since the last manual
compaction, is `{"summarized": 0}` — decided on the committed thread before the model is loaded,
and nothing is stored. The separator saved on the last answer carries no `kept_from`: it sits
under that answer and freezes everything above it — after a `/compact`, the kept last exchange
cannot be edited, regenerated or taken back (`summarized_zone`, see
[Edit a message](#edit-a-message)), although the model still reads it.

The request never re-assigns a model and never waits in line:

- A conversation whose model was deleted is a 409 (`STATE_CONFLICT`, `detail.reason: "no_model"`,
  "pick a model first").
- While an answer streams, the model reloads, or a memory or idle check holds the model, the
  request waits at most 2 seconds and then is a 409 (`ENGINE_BUSY`, "The model is busy; try again in
  a moment."): it takes the engine's non-blocking guard (`try_generation_guard`), never the queue.
- Once it holds the guard, a conversation whose last message is a question without an answer (a
  turn killed before it ended, or the queued messages the settle put back, see
  [Queued messages](#queued-messages)) is a 409 (`detail.reason: "unanswered_question"`). The last message
  is read only then, because a turn saves its answer after it releases the model. An answer of
  any kind is accepted, a failed one included — a turn that timed out on a long history is exactly
  when shrinking it helps. A thread whose failed turn was left open (the runner's repair did not
  land) is closed the way that repair closes it, in the same write as the summary.

Then, in a turn's order: the memory brake's turn-start sample, the model (loaded if needed), the
prefix-cache claim for this conversation, the memory measurement window a turn opens (so the
brake counts `/compact` as a turn, and a child its start sample restarted is not announced as a
reload again on the next turn), the summary call, bounded on the server by the summary client's
first-chunk ceiling plus its length decoded at the watchdog's conservative rate
(`manual_summary_timeout_s`); the thread state rewritten as the `model` node; the prefix-cache reset
of a compaction; the separator saved on the answer read under the guard; the window closed and the
brake's turn-end sample, also after a failure (a model that could not load included).
`backend.log` shows one `Conversation compacted: ... threshold=<pct>%, manual` line.

Each failure has one record in `backend.log`:

- A summary that fails, is rejected (too short for what it replaces, a copy of the last message,
  or stale — a repeat of the previous summary:
  the automatic compaction's rule, see [How conversation state is kept](#how-conversation-state-is-kept))
  or runs past its bound, or a thread state that cannot be written, changes
  nothing — the model still sees the whole history — and is a 503 (`COMPACTION_FAILED`). Its one
  warning names the causes of each attempt; the summarizer's per-attempt records are debug-level
  for a manual compaction.
- A conversation deleted while its summary ran is a 404 (`CONVERSATION_NOT_FOUND`, logged at info):
  the thread written back meanwhile is deleted again, so a later conversation that reuses the id
  never inherits it.
- A separator that cannot be saved after the thread was rewritten is a 500
  (`COMPACTION_SEPARATOR_NOT_SAVED`, "The history was summarized, but the separator could not be
  saved.", one error with its traceback).

A client that goes away during the summary releases the model with nothing written (the memory
window is closed as abandoned, as for a turn); once the stores are being written, they are finished
first, and a failure no response will carry is logged then.

### Context usage

```bash
curl -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42/context
```

What the conversation's **next** request would carry (`/context` in the composer), a snapshot the
panel renders and never stores:

```json
{
  "categories": {"system_prompt": 412, "tools": 0, "messages": 2310, "summary": 180,
                 "free": 3651, "autocompaction_buffer": 1639},
  "window": {"working": 8192, "allocated": 8192, "trained": 40960,
             "reduced_by_memory": false, "cut_by_estimate": false, "reduced_by_brake": false,
             "model_loaded": true},
  "kb_excerpts_excluded": false,
  "mcp_tools_left_out": [],
  "over_window": false
}
```

The counts are estimates in real tokens, from the same projection the compaction trigger and the
memory notice use (`project_next_request`): the committed thread, past knowledge-base and web
results as the light copy every request sends (see
[Search results in later turns](#search-results-in-later-turns)), an empty next question, the
weights frozen once on the whole set and then split by category — the system prompt and the tool
schemas share the overhead's weight, and the previous summary is never counted inside the
messages. The system prompt is planned the way a turn plans it: the conversation's own
instructions (its stored value), its starred messages, its reasoning-effort section, and the tools
its mode carries. An assistant that searches its knowledge base on every question is counted in
that mode — its knowledge-base instructions, no tools — without the excerpts a question retrieves
(`kb_excerpts_excluded: true`); an assistant that searches through a tool counts the tool and the
results of its earlier searches that no compaction has absorbed yet. The tools of the MCP servers it has
on count too, and `mcp_tools_left_out` names those the requests have no room for
([External tools](mcp.md#what-the-model-reads)).

`used` is `system_prompt + tools + messages + summary`. The denominator `W` is the working window
when this conversation's model is the loaded one — the allocated window, folded with the memory
ceiling on Apple Silicon; `reduced_by_memory` says this computer's memory bounds it, and
`cut_by_estimate` says the window is below the trained one because the CUDA or processor engine
sizes a sliding-window model (Gemma lineage) with a conservative estimate of its memory needs,
memory not binding, and `reduced_by_brake` says the memory brake's cap put the allocated window
under the one sized at spawn (`static_window_tokens`; the llama.cpp engines only), neither of the
other two applying (at most one of the three is true; Apple Silicon never sets the estimate flag:
its window is the trained one, lowered only by a measured memory bound) — and the
model's trained window otherwise (`model_loaded: false`; the window this computer allows is known
once the model loads). With `T` the compaction trigger at the conversation's threshold
(`trigger_tokens(W, pct)`), `free = max(0, T − used)` and `autocompaction_buffer = max(0, W −
max(T, used))`: the six blocks add up to `W` while the request fits. Past the threshold `free` is 0
and the next turn compacts first; past the window (`over_window: true`) every block is used. With
no window known at all, both are 0.

The request takes no lock, never loads the model and never writes: a conversation whose model was
deleted is a 409 (`detail.reason: "no_model"`) and is never re-assigned one. Without the lock, the
loaded model is read once: its handle is checked to serve this conversation's model, and the
allocated window, the memory bound and the memory ceiling all come from that one snapshot, so a
model swapped meanwhile never lends its window to the panel.

### Take back a turn

```bash
curl -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42/turns/6f1c2b9e-0d4a-4e7b-8c3f-2a5d9e1b7c40/retract
→ {"removed": true, "title_reset": false}
```

"Take back my message": removes the turn the client named `client_turn_id` on its
[query](#asking-a-question) — its question and everything after it — from both stores. The client
aborts the turn's stream, and its title request when one runs, first, then sends this; the
endpoint never stops a turn itself. The id is the same UUID as on the query (any other form is a
422; either case names the same turn). Only the conversation's **last** question can be taken
back: a turn followed by another question, in either store, is a 409 (`STATE_CONFLICT`,
`detail.reason: "not_last_turn"`) and nothing is written. A later question is a user message after
an answer of the turn: the messages that [slipped into its answer](#messages-that-slip-into-the-answer)
lie between its question and its answer, in both stores, and go with it, so taking back the live
turn gives back its question and every message that slipped into it. Any user message with no
answer between it and the turn goes with it the same way: through the API alone, that is also the
messages a settle put back after a turn whose answer was never written (the process was killed);
the window only ever takes back the live turn or the last user message. A turn above the summarized-zone
boundary — the rule the [edit](#edit-a-message) defines, shared by the three gestures — is a 409
(`detail.reason: "summarized_zone"`) and nothing is written: a summary holds its question, and
removing the rows would make the screen forget what the model still remembers. Taking back
repeatedly unpicks the conversation from the end until it reaches the summarized part: an
automatic compaction never absorbs the conversation's last question, so the first take-back after
one runs, and the following ones stop at the boundary (the marker's `kept_from` — the first KEPT
question, often an earlier one than the last). After a `/compact`, whose separator sits under the
last answer, the take-back is refused at once. An unknown conversation, or one being deleted, is a
404.

The retract runs in an **exclusive section** of the conversation
(`ConversationTurns.exclusive`, `backend/src/domains/conversations/turns.py`): it first waits for
the work the conversation already runs — the stopped turn persisting its answer, a title — bounded
at 15 s like a new turn's wait (an earlier turn still open past it is one `WARNING`, and the
retract goes on). New work on the conversation is never refused for it: a query sent meanwhile (the
taken-back message sent again at once), a title or a `/compact` waits for the section to end, so
the new question is written after the removal. That wait is bounded at 30 s (`SECTION_WAIT_S`,
one `WARNING` past it, then the work goes on), and so is the section's own thread write (10 s,
`RETRACT_WRITE_TIMEOUT_S`: past it the take-back fails with a 500 `DATABASE_ERROR`, the table
untouched), so a database that hangs never freezes the conversation. A delete waits for the
section like for any work. The section takes no generation lock: another conversation answering
never delays it.

Then, by the turn's identity, never by position:

- **The checkpointer thread** loses the `HumanMessage` whose id is the turn's name and every
  message after it (the answer, tool calls and results, reasoning), on the committed checkpoint,
  in one `aupdate_state` as the `model` node with a `RemoveMessage` per id
  (`AgentRunner.aremove_turn`). A question that never reached the thread — the turn was stopped
  while it waited for the generation lock or its model loaded — means no thread write at all: the
  thread still ends on the previous answer, which stays. A summary never holds the last question
  (the compaction cutoff never passes the current question, see
  [Compact a conversation now](#compact-a-conversation-now)), so taking back the last turn leaves
  the summary as it is. A compaction pause anchored on the taken-back question (the question
  whose automatic compaction failed) is cleared in the same write: the next turn tries the
  compaction again.
- **The `messages` table** loses the user row carrying that `client_turn_id` and every row after
  it: its answer, an interrupted marker, an error row. An automatic compaction that ran during the
  turn left its marker in the removed answer's trace; it moves to the trace of the answer before
  the question (where `/compact` saves its separator) — or of the last remaining row when no
  answer remains — appended after the events that row already carries, since the thread keeps the
  summary. Each moved copy is stamped with the row id the deletion started at (`removed_from`);
  when the take-back deletes the row `kept_from` names, the zone is read from that point, and the
  next take-back into the summarized part is refused (`summarized_zone`, above).
- **The title**: a conversation left with no message — whether rows were removed or the question
  never reached the table — takes the default name back (`New Conversation`, translated by the
  interface), and `title_reset` is true; the next first message titles it again. A title still
  being generated for the emptied conversation is not saved when it ends.
- **Its attachments**: [the conversation's copies](#the-copy-a-conversation-keeps) of what the
  removed question carried stay until the next turn starts, for the composer to send again. A
  pasted image it names in `pasted-images/` (a message put back from the queue) is deleted under
  the rule of [Delete](#delete).
- **The prefix cache** (Apple Silicon), when it holds this conversation, is marked stale
  (`forget_prefix`): the next claim resets it under the generation lock. llama.cpp reuses the
  longest common prefix of its slot by itself and needs nothing.

**The thread's older checkpoints** go once the section is over, when the thread was written (even
if the table then failed: a new request would find the thread without the question and write
nothing). The checkpointer keeps a checkpoint per step of every turn, each with the whole message
history of its time, so the ones before the write still hold the taken-back turn; every checkpoint
of the thread but the latest is deleted, with the blobs and pending writes the latest does not read
(`keep_latest_checkpoint` in `backend/src/agents/checkpoint.py`: the batches of
[The thread's older checkpoints](#the-threads-older-checkpoints), scoped by the thread id, run to
the end). Nothing reads an older checkpoint, and the latest one — its messages, its summary, its
compaction pause — is left as it is, so the conversation goes on from there; no other thread is
touched. It runs after the section, shielded like the writes
(`AgentRunner.aforget_older_checkpoints`): the work that waited for the section — the message sent
again at once — starts meanwhile, which is safe since each batch keeps whatever checkpoint is the
latest when it runs. It is bounded at 30 s (`HISTORY_PRUNE_TIMEOUT_S`; a thread of 300 turns never
compacted, 1,200 checkpoints and 285 MB of message lists, takes under a second). A deletion that
fails or passes the bound is one `WARNING` (`Thread N: deleting the older checkpoints ...`) and the
take-back still succeeds; the checkpoints it had not deleted yet then stay until the next turn
that ends normally prunes them, or the conversation is deleted. Nothing is deleted when the thread
was not written.

A stopped turn can outlive the section's wait (one still writing its answer, or closing its
thread). A turn stopped while its model loads is not one of them: it ends at once and the load
goes on in the background, writing nothing. Whatever a late turn writes finds its question gone: its answer row is written
only while its question row exists, checked in the same transaction under a row lock the take-back
also takes (`MessageRepository.create_answer`, `get_turn_tail`), and its thread closure has
nothing to close, since the thread still ends on an answer. Such a turn, still writing after the
section's bounded wait, may also leave a checkpoint later than the deletion that still holds the
taken-back text; the conversation's next turn that ends normally, its next take-back or
regenerate, or deleting it, removes it.

The thread is written before the table, and the turn's user row stays locked from the read to
the table's commit. A failure between the two leaves the turn's rows, and the take-back answers an
error; nothing retries it, and a new take-back request for the same turn removes the rows then
(the thread no longer holds the question, so it is not written again). `removed` is false when
neither store held the turn (the abort landed before the question was written, or the turn was
already taken back) **and** the take-back's entry did not finish a half-done
[edit truncation](#edit-a-message) either: when that repair deleted rows (the named turn possibly
among them), `removed` is true — the conversation did change. The message sent again after a take-back is a new turn
with a **new** `client_turn_id`: the old one names the taken-back turn, and a query reusing it is a
409 (`turn_id_reused`) as long as its row exists. The interface offers it while the turn runs
("Take back my message") and on the last exchange once it has ended ("Delete", see
[Editing, regenerating and taking back](#editing-regenerating-and-taking-back)). An ephemeral
conversation is taken back the same way. `backend.log` shows one `Turn taken back in conversation N: rows_removed=...,
thread_messages_removed=..., title_reset=...` line, followed, when the thread was written, by
`Thread N: older checkpoints deleted: checkpoint_blobs=..., checkpoint_writes=...,
checkpoints=...`.

### Regenerate the answer

```bash
curl -N -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42/query \
  -H 'Content-Type: application/json' \
  -d '{"regenerate": true, "regenerate_user_message_id": 311,
       "client_turn_id": "a3d8f0c1-5b2e-4f69-9e7a-0c4b1d2e3f56"}'
```

"Regenerate the answer": any answer below the summarized-zone boundary is answered again, as a new
turn named by the request's `client_turn_id` (required with `regenerate`, and new: a name already
used in the conversation is the usual 409 `turn_id_reused`). The request names the answer's
**source message** — the user row before it, a slipped-in one included — by its row id,
`regenerate_user_message_id`, and carries no message: the backend takes it from its stored row.
Regenerating is a **truncation**, like an [edit](#edit-a-message): the source message and
everything after it — later messages and their answers included — leave the screen and the model's
memory, and the source message is sent again word for word. One action for a finished answer, an
answer that ended in an error, an interrupted one, and a message that has no answer at all (a
message put back after a restart, a message whose turn never wrote its answer). The stream is a
normal turn's stream, opened by its `turn` event (the message's new row id and the new
`client_turn_id`) and closed by `done`.

The endpoint checks before the stream starts, and the exclusive section checks again under the
lock; a refusal is a 409 (`STATE_CONFLICT`, `detail.reason` below) from the endpoint (an unknown
conversation is a 404), or an `error` event carrying `refused` on the stream (each reason with its
own English line in `text`), `done` with both ids `null`, and nothing written:

- `nothing_to_regenerate`: the named row is gone (taken back meanwhile) or is no user row of the
  conversation;
- `summarized_zone`: the source message sits above the conversation's summarized-zone boundary —
  the edit's rule (`truncation.in_summarized_zone`, called on the source message; see
  [Edit a message](#edit-a-message)): the thread only holds a summary of that part, and the
  conversation cannot go back before a summary. The answer of the turn an automatic compaction
  fired in is regenerable (its message is the first one the compaction kept); after a `/compact`,
  whose separator freezes everything above its answer, the last answer is not;
- `history_unclear`: the source message has no turn name (stored before 1.4.0, or by a client that
  sent none) and another message follows it, or the thread cannot be aligned with the rows (below);
- `turn_in_progress`: earlier work (a turn, a `/compact`, another rewrite) is still open past the
  bounded wait and could write the conversation alongside the regenerate.

The regenerate registers its turn and its **exclusive section** together
(`ConversationTurns.begin_section`, the section a [take-back](#take-back-a-turn) and an edit run
in), so every piece of work registered after it — a title, a `/compact`, a query — waits for the
rewrite and never runs alongside it. Unlike another turn, a regenerate waits for the conversation's
earlier work once, in its section: for all the work registered before its turn (never for itself),
within 15 s in all (`OPEN_WORK_WAIT_S`), earlier sections included. A regenerate rewrites the
history: a turn, a `/compact` or another rewrite still open past that wait could write the
conversation alongside it, and the regenerate is refused (`turn_in_progress`); a title still running
writes the name only and is not waited for past it. The section then lasts at most that wait, the
clear of a pending key a repair at its entry finishes (2 s, `PENDING_CLEAR_TIMEOUT_S`) and its
thread write (10 s, `RETRACT_WRITE_TIMEOUT_S`): 27 s, under the 30 s (`SECTION_WAIT_S`) the work
registered after it waits for the section, so that work never goes on while the section still
rewrites. A delete that started before the section or during its wait ends it the same way as any
query of a conversation being deleted. A backend that began stopping while the regenerate waited
writes nothing (the standard stopping refusal). In the section, by the message's identity, never by
position:

- **Where the truncation starts in the thread.** A source message stored with a `client_turn_id` is
  anchored as an edit's is (`truncation.locate_at`, over `AgentRunner.athread_questions`): its own
  question when it reached the thread; else the first later question that did (the rows between
  never entered the thread); else nothing — the thread is left untouched and the table alone is
  truncated. A slipped-in message is an ordinary source: its question is the `HumanMessage` named
  by its queue id, so the tool steps made before it stay. A source message stored without one is
  the conversation's last message (any other is refused above), located by aligning the thread's
  questions with the conversation's user rows from the end, by their text
  (`src/domains/conversations/regenerate.py`, `locate`: the words after the documents' block, and
  as many images): once supposing the message reached the thread, once supposing it did not.
  Exactly one of the two must hold; when both do (the same words asked twice in a row) or neither
  does (an older question missing from the thread in the middle), nothing can be told apart and
  the regenerate is refused (`history_unclear`) rather than remove the wrong exchange or leave the
  stores apart.
- **The checkpointer thread** loses the anchor and every message after it — the answers, tool calls
  and results of the removed turns, reasoning, the error line a failed turn closed the thread with,
  the interrupted line of a stopped one, the later questions — on the committed checkpoint
  (`AgentRunner.atruncate_thread`); the compaction pause anchored on a removed message is cleared.
- **The `messages` table** loses the source message's row and every row after it, and gets the
  message back, word for word with its markers and its record (its star kept), under the new
  `client_turn_id`, in the same transaction: the conversation never shows a moment without it. A
  slipped-in message written back is the question of its own turn, as after an edit. A compaction
  marker a removed row carried moves to the answer before, stamped with where the deletion started
  (`removed_from`), as on a take-back: the rewritten message, written after it, stays below the
  boundary.
- **The pasted images** only the removed rows referenced are deleted after the commit; the ones
  the regenerated message shows are protected by its own markers.
- **Kept**: the title.
- **The prefix cache** (Apple Silicon), when it holds this conversation, is marked stale when the
  thread was written (`forget_prefix`).

The thread is written before the table, and the source message's row stays locked from the read to
the table's commit. A thread write that fails or passes 10 s (`RETRACT_WRITE_TIMEOUT_S`) ends the
turn red, the table untouched. The thread write carries the `erudi_pending_truncation` key, cleared
once the table commits, exactly as an edit's (see [Edit a message](#edit-a-message), "A failure
between the two stores"): when the table write fails or the backend dies between the two, the next
gesture or turn finishes the truncation. The same regenerate sent again on the pending key's target
reads the source message's row before that repair deletes it, then writes the message again from
it (its words, its record, its star) on the repaired state and runs; a refusal right after a repair
says so instead of "nothing was changed".

Once the section is over, when the thread was written, its older checkpoints, which still hold the
replaced answers, are deleted as after a [take-back](#take-back-a-turn) (same bound, same `WARNING`,
never stopping the regenerate), before the message runs again; the work that waited for the
section is not held back by it. A turn still writing after the section's bounded wait may leave a
later checkpoint that still holds a replaced answer; the conversation's next turn that ends
normally, its next take-back or regenerate, or deleting it, removes it.

Then the question runs as a fresh send of it would, with the attachments its send carried and
nothing else (`regenerate.rebuild`). A row written by a query or by the queue settle records what
its question carried (`messages.attachments`, see [Attached documents](#attached-documents)): its
words as typed, its images' paths and its documents' paths are taken from that record, never from
the displayed content, where a typed text can imitate a marker. The question is written again
with the same record; a row without one gets the record of the question this regenerate sent, so
a second regenerate sends the same. A row stored before the record existed has only its content — the words,
then one marker per attachment — and its trailing markers are read as attachments only when the
thread's copy of the question shows they were sent (its documents' block, as many images);
otherwise they count as typed words. When such a question never reached the thread, nothing shows
it, and only its words are sent — no file is read (one `INFO` line).

The images are read back from their paths with the checks of the renderer's reader
(`src/utils/image_files.py`: an image extension on the real path, opened without following a
symlink and without blocking, a regular file of at most 20 MB checked before any read, a JPEG, PNG,
GIF, WebP or BMP signature) and sent as the copy a send makes of them ([What the model reads of an
image](#what-the-model-reads-of-an-image)), and the documents through the same reader as a fresh send: knowledge
base retrieval, the documents' block, vision gating and the notices behave as they do for a new
question. A document or an image that cannot be read again — moved, deleted, changed, or a bare
`[image]` marker that never kept a file — is named in the answer's `attachments_unreadable` notice
(`missing` or `unreadable`), and the turn runs without it. A last question with no answer (a message
put back after a restart, whose documents were never read) reads its documents this time. A
regenerate the client stops behaves as any stopped turn: the question stays with the interrupted
line, under the new `client_turn_id`, and can be regenerated again. `backend.log` shows
`Regenerating the answer to message M of conversation N`, then `Answer to regenerate in conversation N:
rows_removed=..., thread_messages_removed=...` (followed, when the thread was written, by `Thread
N: older checkpoints deleted: ...`), or `Regenerate refused in conversation N:
<reason>`.

### Edit a message

```bash
curl -N -X POST -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42/query \
  -H 'Content-Type: application/json' \
  -d '{"edit_of_message_id": 311, "question": "the corrected message",
       "client_turn_id": "0c9e8d7f-6a5b-4c3d-8e2f-1a0b9c8d7e6f"}'
```

Editing a message is a truncation: the named user row — any of the user's messages after the
summarized-zone boundary, a slipped-in one included — and **everything after it**, later questions
included, leave the screen and the model's memory, and the edited content takes its place as a new
turn named by the request's `client_turn_id` (required with `edit_of_message_id`, and new). The
request carries the edited content like a normal send: `question`, `images`, `image_paths`,
`attachments`. It is exclusive with `regenerate` and with `queue_id` (422). The stream is a normal
turn's stream, opened by its `turn` event (the edited message's new row id and the new
`client_turn_id`) and closed by `done`. The new row starts unstarred — editing drops the star —
and the conversation's title is never touched.

The endpoint checks before the stream starts, and the exclusive section checks again under the
lock; a refusal is a 409 (`STATE_CONFLICT`, `detail.reason` below) from the endpoint, or an
`error` event carrying `refused` on the stream, `done` with both ids `null`, and nothing written:

- `nothing_to_edit`: the named row is gone, or is no user row of the conversation;
- `summarized_zone`: the row sits **above the conversation's summarized-zone boundary**
  (`src/domains/conversations/truncation.py`, `in_summarized_zone` — the one rule the edit, the
  [regenerate](#regenerate-the-answer) and the [take-back](#take-back-a-turn) share). The thread
  only holds a summary of that part, and the conversation cannot go back before a summary. The
  boundary is read from the conversation's last compaction marker (the last `compaction` event, in
  trace order, of the last answer whose trace holds one): the marker's `kept_from` names the first
  user message the compaction **kept**, and the boundary is that row — the message of the turn the
  compaction fired in stays editable, and so does everything after it. A marker whose `kept_from`
  resolves to nothing is read conservatively, and the whole part above its boundary is frozen
  until the next automatic compaction writes a fresh `kept_from`. Three markers read that way: a
  marker stored by 1.4.x and a `/compact` separator carry none and bound the zone at their own
  row (the manual compaction keeps the last exchange, but its separator sits under the last
  answer, so everything above it is frozen, that exchange included); a marker a truncation moved
  — to the answer before, or to the last remaining row when no answer remains — bounds the zone
  at the deletion point stamped on the moved copy (`removed_from`; every moved copy takes the
  stamp, moved `/compact` and 1.4.x markers included): a question the summary absorbed can
  survive AFTER the marker's new row when it never got an answer row, and must stay frozen. The rule
  reads the table alone, by position against the boundary, never "absent from the thread while a
  summary exists": a question that never reached the thread (stopped while the model loaded) but
  sits below the boundary stays editable;
- `history_unclear`: the row has no turn name (stored before 1.4.0), or the thread cannot be
  aligned with the rows after it;
- `turn_in_progress`: earlier work (a turn, a `/compact`, another rewrite) is still open past the
  bounded wait and could write the conversation alongside the edit.

A backend that began stopping while the edit (or a regenerate) waited in its section writes
nothing: the standard stopping refusal, then `done` without ids, like any turn asked for while the
backend stops.

The edit registers its turn and its exclusive section together, with the same waits, the same
bounds and the same delete semantics as a [regenerate](#regenerate-the-answer). In the section, by
identity (`truncation.locate_at`): the thread anchor is the edited row's own question when it
reached the thread; else the first later question that did (the rows between never entered the
thread); else nothing — the thread is left untouched and the table alone is truncated, which is
atomic on its own. The thread loses the anchor and every message after it, the tool calls and
results of the removed turns included — the blocks of the turns before the edited message stay
(`AgentRunner.atruncate_thread`); the compaction pause anchored on a removed message is cleared,
and the prefix cache (Apple Silicon), when it holds this conversation, is marked stale. The table
then loses the edited row and every row after it and gets the edited message, in one transaction:
the conversation never shows a moment without a message there. The pasted images only the removed
rows referenced are deleted after the commit; the ones the edited message reuses are protected by
its own markers. Once the section is over, the thread's older checkpoints go as after a take-back.

**A failure between the two stores never leaves them quietly apart.** The thread write carries, in
the same checkpoint, the key `erudi_pending_truncation` — the edited row's identity and a
**ceiling**, the conversation's greatest row id at that moment — and the key is cleared once the
table commits (out of the section, bounded on its own: nothing waits on it, and it may queue
behind the prune batches of the thread's older checkpoints). When the backend dies or the table
write fails between the two, the key stays, and the next entry into the conversation finishes the
work (`ConversationService._settle_pending_truncation`). Exactly these settle the key: the entry
of every gesture (an edit, a regenerate, a take-back), the start of a turn — unless work other
than a title is still open past the turn's bounded wait, in which case the repair waits for the
next gesture or turn (a manual compaction never repairs; safe, the ceiling bounds what a later
repair deletes) — and the [settle of the queued messages](#queued-messages), which writes rows at
every reload, right after a crash included. The target row still there means the table was never
written: the target's rows **up to the ceiling** are deleted (one `WARNING` line — the app
finishing on its own what the edit's already-logged failure left; rows written above the ceiling
by a writer that could not repair first are in the thread, and stay). The target gone means only
the clear had failed: the key is cleared, nothing is deleted. The same edit replayed on the
pending key's target finishes the truncation and then runs; replayed on a key whose work was
already done, it is refused (`nothing_to_edit`) instead of writing the message twice, and a
refusal right after a repair says so instead of "nothing was changed".
`GET /{id}/fetch_messages` only detects (see [Read messages](#read-messages)).

**Limit: a compaction separator that could not be saved.** The frozen zone is read from the
compaction markers in the `messages` table. When a compaction could not save its separator
(`separatorNotSaved`: the history is summarized, the marker row is not there), the zone cannot be
told from the table; editing a summarized message then behaves like editing any message absent from
the thread (the table is truncated from it, while the thread's summary keeps what it had absorbed),
and taking one back removes its rows the same way.

`backend.log` shows `Editing message N of conversation M: ...`, then `Message edited in
conversation M: rows_removed=..., thread_messages_removed=...` or `Edit refused in conversation M:
<reason>`.

### Delete

```bash
curl -X DELETE -H "X-Erudi-Session: $ERUDI_SESSION_TOKEN" http://127.0.0.1:27182/erudi/conversations/42
```

Permanent. The app's row under Recents aborts the answer the conversation is streaming before it sends
the DELETE, and sends no second DELETE of a conversation while the first is on its way. It removes, in order, the conversation's row, its messages and its queued messages (they cascade), its
checkpointer thread, its pasted images (those of its queued messages included), and last its work folder in the agent's home when there is one, the copies of its attachments included: to the Trash, or deleted for good for an ephemeral conversation; one that cannot be disposed of is left to the next start's sweep, with one WARNING ([The agent's shell](shell.md)). It first waits for a turn, a title or a manual
compaction still writing to the conversation (see [Ephemeral
conversations](#ephemeral-conversations)), so a delete sent during an answer returns once that
answer has ended.

A pasted image is deleted only when the real path of its `[image_path:...]` marker (symlinks
resolved) is inside the app's pasted-images folder: `PASTED_IMAGES_FOLDER` in the data folder
(`backend/src/launcher/runtime_paths.py`, the folder the Electron main process writes a pasted
image to; the name is pinned on both sides by `backend/tests/fixtures/runtime_paths_layout.json`).
An image attached from the disk is the user's own file and is never touched, nor is a link in that
folder that leads out of it, nor an image another conversation or a queued message still references. An image pasted
before pasted images moved into the data folder (`pasted-images/` under `~/Library/Application
Support/erudi` or `%LOCALAPPDATA%\erudi`) is not inside that folder either and stays on disk; Clear
All Data removes those. A file already
gone is not a failure; one that cannot be deleted stays on disk with one `WARNING`
(`backend/src/utils/pasted_images.py`).

## How conversation state is kept

There is **no multi-tier memory**. Two mechanisms, and only two:

1. **The LangGraph checkpointer.** An `AsyncPostgresSaver` (`backend/src/agents/checkpoint.py`)
   persists the agent's message history in the same embedded PostgreSQL database as the business
   tables. It is opened once for the whole application lifetime by the FastAPI lifespan and reached
   by endpoints through the `get_checkpointer` dependency. The conversation id is the thread id, so a
   turn restores its own prior history without the caller replaying anything. The saver keeps a
   checkpoint per step, each with the whole message history of its time (`checkpoints`,
   `checkpoint_blobs`, `checkpoint_writes`); only the latest is ever read, so the older ones are
   deleted after every turn that ends normally and right after a
   [take-back](#take-back-a-turn) or a [regenerate](#regenerate-the-answer) (see
   [The thread's older checkpoints](#the-threads-older-checkpoints)); deleting the conversation
   deletes the whole thread. A compaction deletes nothing: the summarized messages stay in the
   `messages` table, which the conversation still shows, and in the older checkpoints until the
   turn's prune deletes them (see
   [What a conversation keeps](../privacy.md#what-a-conversation-keeps-and-when-it-goes)).

2. **Summarization middleware (compaction).** `SummarizationMiddleware`
   (`backend/src/agents/runner.py`, `_build_middleware`) runs on the **same local model**. It fires
   when the request — the conversation plus the request overhead *O* (system prompt,
   knowledge-base block, tool schemas: what every request carries beyond the stored history) —
   reaches the conversation's **compaction threshold**, a share of the **working context window**
   `W` recomputed on every turn (the middleware is built after the inference child spawned, so the
   window is fresh for this model on this machine). Token pressure is the **only** trigger while a
   window is known: the number of messages says nothing about the window — every tool round adds
   two messages, so an agentic conversation holds many of them long before it fills the window.

   The threshold is a whole percent from **50 to 90 in steps of 5, 80 by default**. Each
   conversation owns its own (`compaction_threshold`, set in `/config`, in a conversation or on the
   home page); the Settings page's "Default compaction threshold" card sets the
   default a new conversation copies when its model has none saved
   (`default_compaction_threshold`). One helper turns it into the trigger every part of
   compaction reads (`trigger_tokens` in `backend/src/engines/working_window.py`):
   `T = max(1, min(⌊pct × W / 100⌋, W − 768))` — the second term always leaves the answer the output
   budget's 512-token floor and its 256-token margin, and at 80 % it only binds below 3836 tokens.
   A lower threshold summarizes sooner and more often and keeps the conversation smaller; a
   higher one keeps more of it word for word and summarizes less often. Lowering it in an open
   conversation compacts on the next turn when the conversation is already over the new share;
   raising it changes nothing until the conversation grows to it.

   The **working context window** is the single canonical window the memory-aware parts of a turn
   share (`backend/src/engines/working_window.py`, `working_context_tokens`): the **smaller** of

   - **the allocated context window** (`BaseEngine.effective_context_tokens()`, the window the
     loaded child actually runs with), and
   - **the memory ceiling** (**Apple Silicon only**) — the conversation token count at which the
     inference child's predicted footprint reaches the memory budget
     (`backend/src/engines/memory_budget.py`). The budget is 0.9 × the GPU's recommended working
     set (well below total RAM, and not net of the app's other processes). The prediction is a
     **measured prior**: the child's own footprint, measured right after it starts (`base`), plus
     `m × (t0 + step × vocab × 2 bytes + c0 × kv × N)` for a conversation of `N` tokens — `kv` the
     per-token KV-cache cost (`2 × layers × kv_heads × head_dim × 2 bytes f16`, read from the local
     artifact's `config.json`), `step × vocab × 2 bytes` the last prefill chunk's logits, and three
     named priors measured on an M4 16 GB (`c0 = 3.5` KV units per token — the cache, its
     prefix-cache copy and MLX's buffer cache as measured with its default limit —, `t0 = 1 GiB`,
     a margin `m = 1.10`). The child bounds that cache at 0 and the prior is recorded as is for
     that limit, where it is conservative by about 2× (median measured/predicted 0.48 on the
     clean limit-0 points; Phi-3.5, 7B models and windows of 32k and more were not measured at
     limit 0). The ceiling reserves the output budget's 512-token
     floor and stacks no further margin. Nothing is learned while the app runs: every turn's real
     peak is recorded next to its prediction in `memory_calibration.json` in the data folder, and a
     peak above the prediction writes one warning to `backend.log`, the memory the previous turn left in the child at the start of the turn (its residue) being set aside (see
     [Privacy](../privacy.md)). The residue is set aside for that warning only and kept out of
     the admission: on the measured limit-0 points a turn's peak, residue included, stays under
     the prediction for the larger of its own size and the previous turn's. Requests that carry images are outside the prediction (a vision
     tower's activations do not scale with the conversation). The ceiling exists only on MLX because only
     MLX grows its KV cache lazily with usage; on both llama.cpp engines (CPU and CUDA) the cache is
     allocated **in full at load**, for a window sized to fit at spawn (the CPU engine's own RAM
     budget, the CUDA engine's VRAM budget) — memory use does not grow with the conversation, so there
     is nothing per-token to measure (and on a
     discrete card, partial layer offload would make any single-pool accounting dishonest anyway).
     The accounting deliberately never reads the OS's "available" memory (macOS compression and swap
     make it non-deterministic); a model whose facts cannot be read simply runs without the memory
     ceiling. When the ceiling is smaller than the model's trained window, the child itself is
     bounded to it right after it loads, so the allocated window is that bound (see
     [Engines](../dev/architecture/engines.md#the-memory-bound-mlx)).

   over whichever of the two is known. When only the allocated window is known — the common case,
   and every llama.cpp engine — the working window is the allocated window; when the model's
   fixed part alone already fills the memory budget, compaction fires as early as it can. When
   neither window is readable (a llama.cpp `/props` read that failed, an MLX artifact without a
   context length, and no memory ceiling), there is no threshold to count tokens against, so a
   **message-count fallback** takes over: compaction fires at **20 messages** and keeps the last
   **10** — without it, the conversation would grow until every turn overflows. Compaction
   rewrites the checkpointer state: old turns are dropped and replaced by a summary, so the
   agent's context stays bounded. The summary is written in the language of the user's last six
   messages (the previous summary, the model's answers and attached or pasted content do not count;
each message is detected on its own and the language with the most of the user's own words wins):
the prompt names it
   ("Write the whole summary in French, ..."), or asks for the user's language when detection is not
   confident. The prompt has no fixed headings to translate: the summary is the user's stated facts,
   one per line, then, when the conversation holds knowledge-base or web search results, their key
   facts and sources (the document name or the URL), then plain sentences. The template, filled with
   its longest language line, is held at 224 tokens or less (`test_tool_result_memory.py`): the
   summarizer's trim budget keeps 256 tokens for it. The `messages` table is untouched — the UI
   still shows the whole conversation.

   **What a compaction keeps** (`compaction_cutoff` in `runner.py`) starts from a **token budget**
   of `max(1, min(0.4 × W, T − summary_cap(W) − max(256, T / 5)) − O)` tokens, `W` being the
   working window and `T` the trigger: the longest recent part that fits it, however many messages
   that is. The margin under the trigger scales with it, so a low threshold still leaves room to
   grow: at 50 % a compaction leaves about 410 tokens under the trigger on a 4096-token window —
   the next compaction comes a turn or two later — and about 820 on an 8192-token window; at 80 %
   the keep is unchanged for a window of 2229 tokens or more. The bound is in
   tokens only — with token pressure the only trigger, the number of kept messages cannot re-fire
   anything, so a message cap on top would only discard recent context that fits the budget and
   bring the next compaction sooner. Three rules then adjust the cut:

   - the **current question** — the last user message — is never summarized away, even mid-turn
     when a large tool result follows it;
   - the kept part always **starts with an assistant message**. The summary is inserted as a user
     message, and two user messages in a row make strict chat templates (Gemma, Mistral) reject
     every later turn, so the state always reads `[summary, answer, question, …]`. A cut that lands
     on an older user message moves **forward** to the answer after it (keeping less, so the budget
     holds); only a cut that lands on the current question itself moves **back** to the answer
     before it;
   - an assistant message is never separated from its **tool results**. A cut that lands inside a
     tool round of an earlier turn moves **forward** past it, so the call and its results are
     summarized together and the budget holds; only a round that follows the current question
     (mid-turn) is kept whole with its call.

   When only the previous summary would be summarized, nothing is compacted. With a known window,
   a compaction that would gain less than **256 tokens**
   (`count(all) − count(kept) − summary_cap(W)`) is skipped — a small gain is not worth a summary
   call and a prefix-cache reset — unless the request would overflow without it (`O + count + 512`
   above the allocated window, or `O + count` above the working window); the message-count
   fallback has no such guard. What is guaranteed:
   with ordinary messages, the state left behind sits under `T − max(256, T / 5)` and the next
   model call does not compact again. The documented exceptions keep more than the budget: the answer before
   the current question when the cut falls on that question, a current message or a previous
   answer larger than the budget on its own (kept whole, summarized on a later turn, never
   truncated), and a tool round kept whole with its call because it follows the current question,
   or precedes it with no answer in between — the next call can then compact again.
   In the corner where the loaded model alone already exceeds the memory floor (`W = 1`), a model
   call compacts down to the current turn and the answer before it; once the state is
   `[summary, answer, current question, …]` only the summary would remain to summarize, so later
   calls of the same turn do not compact again. Without a known window the keep is the last 10
   messages, adjusted the same way.

   **Every count is in real tokens, as sent.** The trigger, the keep, the summarizer's trim and the
   warning projection cost each message as the output budget does (see
   [Output budget](#output-budget)) over the history as the model receives it: past turns'
   knowledge-base and web results count as the light copy the request sends (their content and
   sources, without their instruction lines), not as the full results the checkpoint keeps, so
   the window fills with every search until a compaction absorbs it, and the refusals count the
   same copies: a turn whose kept results no longer fit compacts, or is refused with its figures
   when no summary can be written. A past result costs at least its own script weight even inside
   the last measured request, whose ratio may not have measured its text (a conversation started
   on a version that sent a short marker in its place): a numeric result at an English ratio
   would otherwise count a quarter of its tokens. The weights are frozen once per model call from
   the whole state, per message, so a partial copy the summarizer trims costs its share. The
   counter counts new text a little higher than the budget — Chinese, Japanese and Korean
   characters one token each, and no script weight below 1.2 — because counting high only
   compacts a little earlier (a paste of tens of thousands of Chinese characters can trigger one
   compaction that was not needed). The usage total a model call reports is never used to
   trigger a compaction directly (a kept answer's report counts messages that are gone). Each
   image counts what it costs the loaded model, and an image the request does not carry counts
   as its `[image]` marker (see [What an image costs](#what-an-image-costs)), so a photo makes the
   conversation compact when it fills the window, not ten photos later. The summary reads the
   images of the part it absorbs on the same terms (see
   [How long an image stays](#how-long-an-image-stays)).

   **The summary itself is bounded**: the summary client is capped at
   `summary_cap(W) = clamp(W / 8, 128, 1024)` tokens, with no automatic output budget and no
   preflight retry (a smaller cap would silently truncate the summary; a rejection takes the size
   path below). It reads up to
   `max(256, min(max(4000, T − cap), W − 2 × cap − 256, (allocated − 2 × cap − 512) / 2))`
   tokens of the history being summarized — sized from the working window, and kept inside the
   allocated window with a factor 2 for the error left in the ratio (it is a whole-request average:
   an English system prompt around a Chinese history under-counts the history). A history over that
   budget is bounded by **fair share** (`_bound_for_summary` in `runner.py`, water-filling): the
   largest per-message cap whose capped history fits the budget, so short messages — the user's
   facts — stay whole however large the document pasted after them, and only the messages above the
   cap are cut, each keeping its head and its tail (about two thirds and one third: attachments come
   before the question in a pasted message, so a head-only cut would erase the question) around an
   ASCII `[... N characters omitted ...]` marker (a tool-calling message's args are replaced by the
   marker in that copy: they can be its whole cost). A history that fits the budget is passed
   **whole** — nothing is dropped from its head, whatever message it starts on. Only when even a
   64-token cap does not fit — too many messages for the budget — are the oldest dropped, with one
   warning saying how many. Past
   knowledge-base and web results reach the summarizer as their light copies, exactly as the model
   last saw them, and the summary prompt asks it to keep their key facts with their sources. Images
   go first: a history over the budget turns its oldest images into their `[image]` mention before
   any text is cut, and the cut keeps the mentions (see
   [How long an image stays](#how-long-an-image-stays)). The
   **previous summary is always part of what the summarizer reads**, prepended on top
   of that budget, so the facts it carries survive every compaction.

   With a large window, compaction is **rare and reads a large pool**. On a 40,960-token window at
   the default 80 % the first compaction fires near 32,768 tokens, keeps up to 16,384, and the summarizer reads up to
   19,200 tokens of history in one call, so that one turn waits for a long prefill before its
   answer starts — slowest on the CPU engine.

   **A failed summary never touches the history.** A transient failure of the summary call (the
   child unreachable or dead, a client timeout, a timeout while the summary was being written, HTTP
   408/409/429/5xx) fails the turn with the history intact: no summary is written and the next turn
   retries. A deterministic failure — a context overflow, another 4xx, a timeout while the model was
   still reading the input (deterministic for that input size), an **empty summary** or a
   **rejected** one — is retried once at half the budget, the history bounded the same way. A
   summary is rejected (`summary_rejection` in `runner.py`) when it
   cannot stand for what the summarizer read:

   - **too short**: fewer tokens than `max(4, min(0.05 × read, 24))`, the summary and what was
     read (the previous summary and the trimmed history) both counted with the compaction's
     counter, so a Chinese summary is not held to a Latin length. On summaries stored in local
     conversations, healthy ones ran 388 to 1,060 characters, at least 0.6 of what they read on
     small pools; degenerate ones ran 8 to 41 characters ("Bonjour.", "None of the above messages
     were provided."), 0.001 to 0.038 of what they read. The floor lets the short summary of a one-
     or two-message history through; the ceiling (about 80 Latin characters, twice the longest
     degenerate one) keeps a long history from asking more than a short summary can carry;
   - **stale**: the new summary adds almost nothing to the previous summary it read — fewer than
     `max(40, 5 % of the previous summary)` characters outside their matching blocks, case and
     spacing ignored — while the new turns it read weigh at least 4 tokens and half the previous
     summary's size: the model copied its old summary over real new content. An incremental
     summary (the previous one carried forward plus a sentence about the new turns) is highly
     similar to the previous one but *adds* something, so it is accepted; and with little new
     content the plain copy is accepted — it *is* the right summary of a history that added
     nothing;
   - **a copy**: with more than one message read and the summary under 0.2 of what it read, the
     summary is a question or an answer it read — **any** of them, not only the last ones — case,
     spacing and the punctuation at its ends ignored, or 90 % similar. A long recap that is also
     the last answer (the user asked to recap everything) is kept.

   `backend.log` carries one warning per failed attempt, a rejection as `Compaction summary
   rejected (<attempt> attempt): too_short|stale|copy, summary_chars=..., read_chars=...,
   read_messages=...`. When the retry fails too, nothing is rewritten — no summary, no separator —
   and automatic compaction **pauses for the next 4 user messages** (one `Automatic compaction
   paused ...` info line): a failing summary is not retried on every turn, each attempt being a
   model call that reads the whole pool, and by the retry the history has grown by four exchanges.
   The pause is kept in the thread state (`erudi_compaction_paused_at`: the id of the question whose
   compaction failed; the fifth user message after it compacts again). Any compaction that rewrites
   the history — automatic, or `/compact` — clears it. On the failing turn the turn goes ahead when
   the request still fits the allocated window with the output budget's 512-token floor, and is
   refused with `summary_failed` otherwise. During the pause a request that fits is sent without a
   summary call; one that does not fit tries one compaction anyway (a summary call and its retry),
   and is refused with `summary_failed` only when that fails too — the pause keeps its anchor (see
   [When the prompt no longer fits the context window](#when-the-prompt-no-longer-fits-the-context-window)).
   A manual compaction (`/compact`) rejects the same summaries and fails with the history untouched
   (see [Compact a conversation now](#compact-a-conversation-now)).

   **A new message that cannot fit on its own is refused before any compaction**: the middleware
   counts it, with the request's overhead, before the trigger, and a compaction that could not make
   room for it never runs (`message_too_long`, see
   [When the prompt no longer fits the context window](#when-the-prompt-no-longer-fits-the-context-window)).

   **Warn only when memory limits the conversation and compaction cannot save it**: the memory
   notice concerns only a model whose window the computer's memory bounds — on Apple Silicon, when
   the memory ceiling is smaller than the model's trained window, the inference child is lowered to
   that bound right after it loads (see [Engines](../dev/architecture/engines.md#the-memory-bound-mlx));
   on the CPU engine, when what 0.75 × the RAM affords is smaller than the model's trained window
   (never for a sliding-window model such as Gemma 3, whose window the budget over-estimates; see
   [Engines](../dev/architecture/engines.md#the-window-on-the-cpu-engine)) — and
   `memory_bound_tokens()` reports it. When the model's own window is the smaller one, memory is
   not the limiting factor and no memory notice is shown, however close to the budget the model
   runs in bytes. For a memory-bound model, the middleware compacts in `before_model`, so
   this turn's growth is compacted on the *next* turn. At the end of each turn the runner therefore
   projects the next request in real tokens — the turn just answered counted as past, an empty
   next question appended (so the projection keeps what the next request's compaction keeps), the
   system prompt and tool schemas on top (not the knowledge-base block of the turn just answered,
   which the next request does not carry): when a compaction would happen, `O` + the tail
   `compaction_cutoff` would keep + a `summary_cap(W)`-token summary; otherwise `O` + the whole
   conversation, with no summary added — and emits one `memory_warning` event only if, even after
   compacting to the kept budget, that projection reaches **85 % of the working window** `W` — for
   a memory-bound model, 85 % of the memory ceiling. Only a model that alone fills the budget (a
   memory ceiling at or below zero: the working window is clamped to 1 token) gets the notice from
   the first turn; any other memory-bound model gets it as soon as the projected next request
   reaches 85 % of the ceiling. At a 90 % threshold, a next request between 85 % and the trigger
   is not compacted yet, but the projection still counts the compaction the threshold will run:
   the notice speaks of what compaction cannot save, never of growth the threshold allows. The
   renderer then shows an amber notice above the
   composer with the approximate memory size of the model and the conversation together
   (`footprint_bytes`; on the CPU engine, what the child allocated at load for its window and
   its weights, since that does not grow with the conversation); the projection's numbers go to `backend.log` in one
   `Memory-bound conversation over 85 % of the working window ...` warning. The warning is about
   the machine *now*, so it is never persisted and clears on the next turn that carries none;
   `backend.log` records one `Memory warning started` / `Memory warning ended` line per
   conversation at each transition. A child whose memory bound could not be applied (the GPU
   working set readable only after the load, a request the child did not apply, an unreadable
   base footprint or model facts) stays at its spawn window, and no `bound` notice can show for it.

   **Under memory pressure, the memory brake acts first.** It samples its engine's signal at the
   start and the end of every turn and every minute while the model is idle, never during an
   answer. On Apple Silicon and the CPU engine that signal is the computer's memory pressure (see
   [Engines](../dev/architecture/engines.md#the-memory-brake-mlx) and
   [the CPU brake](../dev/architecture/engines.md#the-memory-brake-cpu)). On the CUDA engine it
   is the model spilling out of the card's memory into system memory, which only Windows does:
   the computer's memory pressure never drives it, and on Linux it never acts (see
   [the CUDA brake](../dev/architecture/engines.md#the-memory-brake-cuda)). When it shrinks the working window, the next turn
   compacts earlier, and the end of the turn carries `memory_warning` with `reason: "pressure"`;
   when the pressure comes from other apps (this conversation uses little), `reason:
   "pressure_external"`. Either takes precedence over the `bound` projection above, which is then
   not evaluated.

   **Another app taking the graphics card** is not memory pressure and the brake does nothing
   about it: on Windows, when a game or another GPU app evicts the model from the card, the CUDA
   engine's eviction gauge (sampled at the start of a turn and while the model is idle, see
   [the eviction gauge](../dev/architecture/engines.md#the-memory-brake-cuda)) makes every turn
   carry `memory_warning` with `reason: "gpu_contention"` for as long as it lasts. When the
   gauge's cached reading already says so at the start of a turn whose model is the one loaded (right after the turn's start
   sample; nothing more is read), the event goes out then, before the answer the user would
   otherwise wait for unwarned, and the turn end does not send it again; otherwise the turn end
   sends it — after a brake notice, before `bound`, which is then not evaluated. A brake notice
   at the turn end still replaces a contention said at its start. While the renderer shows that
   notice, and no turn runs, it polls `GET /hardware/gpu_contention/status` about every 10 s and
   drops the notice once `active` is false; a failed poll, or `active: null` (no reading),
   keeps it. The notice carries **Free the graphics card**: it unloads the conversation's model
   (`POST /erudi/llms/loaded/unload` with its `llm_id`, the request of the settings window's
   Unload button), is disabled while a turn, an Arena panel's included, holds the renderer's engine
   slot, says
   why on a `409` ("The model is
   busy; try again in a moment." or "Another model is loaded now.") and keeps the notice then,
   and drops the notice once the model is unloaded (the settings window's Unload button then
   reads the loaded model again). Said before the answer, the notice leaves the typing indicator up for
   the prefill (a `memory_warning` is not the model's first reply), and picking another model
   for the conversation drops it. The next message shows the reload state
   (`reason: "manual"`), and that load sizes the model against the card's free memory at that
   moment, so llama.cpp's fit places on the card only the layers that fit. Erudi never unloads
   the model on its own for a contention.
   When the brake unloaded the model while the user was away, the next turn first sends
   `memory_reload` with `reason: "memory"` (after the idle delay's own unload it carries
   `reason: "idle"` and the copy names the pause instead of memory; after the Unload button,
   `reason: "manual"`) and the renderer shows a reload state in the pending answer until the model
   speaks, an error arrives or the turn ends; the model reloads with the reduced window. On Apple
   Silicon the brake unloads the model either after two idle samples under critical pressure or,
   under warning or critical, when its memory release gets no answer while the user is away
   (30 s for its one-token requests, 5 s for the prefix-cache reset) (the model is swapped out, and every request would page it back in); both carry the
   same `reason: "memory"`. On the CPU
   engine a smaller window means restarting the model with it (about 1-2 s, then the
   conversation is read again): under critical pressure at the next turn boundary — a restart at
   the start of a turn sends `memory_reload` in that same turn —, under warning once the user has
   been away two minutes (not when the idle unload is less than two minutes away: the next load
   then carries the smaller window), and the turn that re-reads the conversation shows the same
   reload state. The `pressure` notice is shown once the smaller window applies.

Another middleware runs alongside it, on the replayed state before the model is called: past
knowledge-base and web results lose their instruction lines (see
[Search results in later turns](#search-results-in-later-turns)). Images stay as they were sent
(see [How long an image stays](#how-long-an-image-stays)), except on a model that reads one image
per request.

A thread can hold several user messages in a row: the queued messages the settle put back (see
[Queued messages](#queued-messages)), then the next question; two messages that
[slipped into an answer](#messages-that-slip-into-the-answer). It can also hold a user message
right after a tool's result: a message that slipped in, or a new turn on a thread a take-back left
on a tool step. Some chat templates reject either (Gemma's and Mistral's raise "Conversation roles
must alternate"). The model's own template is probed rule by rule
(`backend/src/engines/alternation_capability.py`, through the engine's capability seam, the way
the system-role probe reads it: local files only, never a download): `user_user` when a single
user message renders, two in a row raise, and two separated by an empty assistant message render;
`tool_user` when a user message, a tool call and its result render, the same followed by a user
message raises, and the same with an empty assistant message before that user message renders
(the tool call's id has nine alphanumeric characters, which Mistral v0.3 requires). For each rule
a model needs, `_AlternationSeparatorMiddleware` (`backend/src/agents/middleware.py`, added last)
puts an empty assistant message in the **request**: between two consecutive user messages, and
between a tool result and the user message after it; the thread stores none, so the compaction, the
summary and the export see no invented turn, and a conversation switched to a strict model with
`/model` renders too. Any other outcome of the probe (a template that cannot render at all, one the
separator does not fix, a model it cannot read) inserts nothing: every other model receives its
messages exactly as before. The verdict of a template that could be read is kept for the
process; a load that failed or found no template is not (it may be transient: the next turn
probes again). A strict template is one `INFO` line the first time it is probed; a model whose
template cannot be loaded is one `WARNING` per turn that tries.

If a turn fails mid-super-step and leaves it open in the checkpointer — its question last, or
tool calls without their results — the runner appends a result for each unanswered tool call and
an error assistant message, so the thread keeps alternating roles: otherwise the next turn would
send two consecutive user messages (or unanswered calls) and the chat template would reject it.

A turn the client **interrupts** — Stop, a closed tab, the app's own client timeout — is closed the
same way. The disconnect cancels the model before its answer is committed to the checkpointer, so
the runner closes the turn itself, before it releases the model: a `[The tool call was
interrupted.]` result for every tool call left unanswered, then one assistant message — the
answer text already streamed to the client, exactly as the conversation stores and shows it
(stripped like its row), or, when nothing was streamed yet, the line `[The answer was
interrupted.]` (the conversation stores the same line as the answer, see
[Persistence of a turn](#persistence-of-a-turn)). An answer cut off after its first words (a Stop,
a closed window, a quit, the app's client timeout) is marked as cut in that message's
`additional_kwargs` (`CUT_ANSWER_KWARG`, never sent to a server), unless the model had already
reported the end of its answer (`finish_reason` `stop` or `length`): the whole answer was then
shown. On a turn that offers the model tools, text a step retracted (narration before its tool
call, see [Narration before a tool call](#narration-before-a-tool-call)) is not answer text: a Stop
after the retraction and before any new answer text leaves the `[The answer was interrupted.]`
line. The decision reads the
**committed** checkpoint: an answer the model produced while the client was no longer reading is
only a pending write there, and the next question would discard it. Nothing is written when the
committed state already ends with an answer. The closing message carries no token usage (it is
counted from its text like any new message). The write is bounded (10 s); past that, one warning
in `backend.log` and the turn is released. The next question therefore never follows another
question, and strict templates keep working.

What the model reads of a question that line closes (and of the messages that slipped into its
turn) carries a note after it, `[The user stopped this message before any answer.]`
(`STOPPED_QUESTION_NOTE`, `note_stopped_questions` in `src/agents/middleware.py`): on its own, the
line reads to a small model as an answer cut short, and it answers the stopped question in place
of the message just sent, or a summary answers it in place of summarizing. The note is added to the
request (`_StopNotesMiddleware`), to the summarizer's transcript (the questions are found on the
whole history, since a pool can end on a question whose line stays in the kept part) and to the
projection of the next request, which the `/context` gauge counts. The compaction counter weighs
each message on the noted copies but counts the messages as the thread holds them, so its trigger
and its cut leave the note out. The thread keeps
the question as it was asked, the summary's language and the check that a summary is no copy of a
message it read both ignore the note, and a regenerate or a take-back, which removes the line,
removes the note with it. A question answered with streamed words gets no note. A turn the app's
quit interrupted before any word is ended like a Stop (`interrupt_active_turns`), so its question
carries the note too.

An answer marked as cut is read as cut the same way, from the mark, never in the assistant's
voice, which a model could copy into its own answers (`note_cut_answers` in
`src/agents/middleware.py`); the notes say the answer was cut, never who cut it. The message after
it, the next question, carries `[The previous answer was cut off before it finished.]`
(`CUT_ANSWER_USER_NOTE`) once before its words, in the request and in the projection of the next
request, which the `/context` gauge counts; the compaction counter weighs its messages on the noted
copies and, as for the stopped question, counts them as the thread holds them. The summarizer's
transcript, which is text to summarize, carries `[This answer was cut off before it finished.]`
(`CUT_ANSWER_NOTE`,
`note_cut_answers_in_transcript`) right after the answer's line instead, so a pool that ends on that
answer still reads it as cut. Without the note the words read as a complete answer that stops
mid-sentence, and a small model finishes it: a summary then holds a whole answer, sources included,
that was never written. The thread keeps the answer as the conversation stores it and the next
question as it was sent; the summary's language and the check that a summary is no copy of a
message it read ignore the notes (in the summary too: a summary that is the words and the note is
still a copy), and a regenerate or a take-back of that turn removes the answer, its mark and its
notes together.

Every question enters the thread with a known id: the `client_turn_id` of its request, or a
generated UUID. `add_messages` keeps a provided id, the checkpointer stores it, and a compaction
re-adds the kept tail as is, so the question keeps it for its whole life in the thread. An id
already in the thread would replace that message in place, which is why a reused
`client_turn_id` is refused before anything is written. A question enters the thread only when
the agent starts: a turn stopped before (while it waits for the generation lock or the model
loads) leaves the thread as it was, its question and its interrupted line in the `messages`
table only.

### The thread's older checkpoints

Every step of a turn writes a checkpoint, and each version of the message list it writes holds
the whole history up to that step; only the latest checkpoint of the thread is ever read. The
older ones are deleted, so the storage of a conversation stays the size of its latest state
instead of growing with the square of its length:

- **After every turn that ends normally** (its answer, or a curated failure), the service
  queues a prune of the thread (`backend/src/domains/conversations/checkpoint_prunes.py`) just
  before the `done` event, so neither `done` nor the next turn waits for it. One worker for the
  whole process runs the passes one at a time, in the order they were asked for: conversations
  that end together are pruned one after the other, never side by side. A thread already waiting
  is not queued twice (its pass reads the latest checkpoint when it runs); a turn that ends while
  its own thread's pass runs gets one more pass after it, since the running pass may already be
  past the blobs the newer checkpoint no longer reads. A turn the client stopped, or the backend
  stopped, queues none: the next turn that ends normally prunes what it left. No pass is queued
  once the backend is stopping.
- **After a take-back or a regenerate**, right after its section, to the end (see
  [Take back a turn](#take-back-a-turn)): the older checkpoints still hold the removed text.

The deletion (`prune_thread` in `backend/src/agents/checkpoint.py`; langgraph's PostgreSQL saver
has no prune of its own) keeps the latest checkpoint of each namespace of the thread and deletes
every other one, with the blobs that latest checkpoint does not read (a blob is keyed by its
channel and version, not by a checkpoint, so it goes when the latest checkpoint reads another
version of its channel) and the pending writes older than it (checkpoint ids are uuid6, ordered by
time; a write for a checkpoint not written yet is newer and stays). It works in batches, each one transaction on the saver's
connection under the saver's own lock, with `SET LOCAL statement_timeout` at 1 s
(`PRUNE_BATCH_TIMEOUT_MS`): the lock is never held across batches and only one pass runs at a
time, so another conversation's turn waits for one batch at most, and each batch picks the latest checkpoint again, so a turn of the
same conversation that writes between two batches keeps what it reads. A batch starts at 128 rows,
is halved when it took longer than 0.2 s and doubled when it took under a quarter of that, up to
1,024 rows; one past the timeout rolls back and is tried again with a quarter of its rows, and a
single row past the timeout ends the pass. Every batch that commits stays deleted: a pass after a
turn works 5 s at most (`PRUNE_PASS_SECONDS`), and a thread holding thousands of older checkpoints
is cleaned over a few turns, each pass going on from where the last one stopped. Measured on the
real cluster, a thread of 300 turns never compacted (1,200 checkpoints, 285 MB of message lists)
is pruned in under a second, and the next pass takes about a millisecond. The deletion needs no
connection of its own: it runs on the saver's
(`backend/src/launcher/postgres_settings.py`, `CHECKPOINTER_CONNECTIONS`).

`backend.log` shows a routine pass at `DEBUG` only (`Thread N: older checkpoints deleted:
checkpoint_blobs=..., checkpoint_writes=..., checkpoints=...`, followed by `the rest goes with the
next turn` when the pass ran out of time). A pass that fails is one `WARNING` (`Thread N: deleting
the older checkpoints failed; they stay until the next turn`, with the traceback): the
conversation is not affected. When the backend stops, the lifespan cancels the pass running as
its shutdown begins, right after the model load is told to stop
(`request_checkpoint_prune_cancel`: the batch in flight is cancelled on the server and rolls
back, the passes still queued are dropped, and none is queued afterwards), then waits for it
before the ephemeral purge and the checkpointer close (`cancel_checkpoint_prunes`, at most
`CHECKPOINT_PRUNE_CANCEL_SECONDS`, 2 s, counted from the cancel, so the wait overlaps the
conversation drain; `backend/tests/fixtures/shutdown_budget.json`); a pass still running past the
bound is one `WARNING` (`The checkpoint prune still runs ...`). Postgres reuses the space of
the deleted rows once autovacuum has cleared them; the database files do not shrink.

### What the thread shows of a compaction

The compaction middleware announces itself on the turn's stream: LangGraph's `custom` stream mode,
which the runner reads beside the `messages` one (`stream_mode=["messages", "custom"]`) and turns
into `compaction` events. The summarizer's own tokens never reach the answer: the runner reads
answer text from the `model` node only.

- **While it runs.** `phase: "start"` goes out right before the summary call. The pending answer
  shows a typing indicator and "Summarizing earlier messages to make room…" in the slot the reload
  state uses (a compaction start replaces a reload state), until the model's first answer, thinking
  or tool event, an error, or the end of the turn. The compaction's `done` drops the text but
  keeps the typing indicator: the model still reads the shortened conversation again before it
  answers, and the separator already says what was summarized.
- **Once it is done.** `phase: "done"` goes out after the history is rewritten (and the prefix
  cache reset). It renders as a thin separator above the turn's reasoning strip and answer: "N
  earlier messages were summarized to keep the conversation within the model's context", or "…to
  fit this computer's memory" when `reason` is `memory` — the engine reports the window as bound by
  memory (`memory_bound_tokens()`, the criterion of the amber notice), the memory ceiling made
  the working window smaller than the allocated one, or the allocated window is unknown and the
  working window comes from the memory ceiling alone. N counts the user messages and the answers
  summarized; with N at 0 the line names no number. "Show summary" reveals the summary as plain
  text, its inline `<think>` blocks removed when the model wrote any. A turn that compacts
  several times shows one separator per compaction, in order. The stored event also carries
  `kept_from`, the first message the compaction kept, which the summarized-zone rule reads (see
  [Edit a message](#edit-a-message)): the conversation's last automatic separator is drawn above
  that message instead, when it is on screen (see
  [Editing, regenerating and taking back](#editing-regenerating-and-taking-back)).
- **When no summary could be written.** A compaction whose summary failed or was rejected sends
  `start` and no `done`: the history is kept, so no separator is drawn, and the pending answer
  shows the model's answer (or the refusal) as usual.
- **After a reload.** The `done` events are part of the persisted trace, error turns included, so
  the separators come back with the conversation; a trace holding only compactions shows no
  reasoning strip.
- **A manual compaction** (`POST /conversations/{id}/compact`) has no turn of its own: its `done`
  event, with `manual: true` and the same other keys, is appended to the trace of the
  conversation's last answer (without re-running the trace cap: a full trace may exceed it by that
  one event), and the separator is drawn **below** that answer: "You summarized N earlier
  messages." whatever its reason ("You summarized earlier messages." with N at 0), with the same
  Show summary / Hide summary. A failed answer carries it too, below its red bubble.

The announcements never cost a turn: a direct call of the middleware (no runtime) has no channel
and stays silent, and a channel that fails is one warning in `backend.log` per turn.

### The prefix cache holds one conversation (Apple Silicon)

On Apple Silicon the inference child keeps a **prefix cache**: a turn re-reads only the part of the
prompt the previous turn did not already process. That cache belongs to **one conversation at a
time**. Every turn claims it for its conversation (titles claim
nothing), and it is **reset** when another conversation claims it and when compaction rewrites the
history — a cached prefix is then never another conversation's, and never a history that no longer
exists. `backend.log` records each reset as `Prefix cache reset: reason=<conversation_change|compaction>`.

The cost is deliberate: **switching conversation re-reads the history** of the conversation you
switch to on its first turn (a longer wait before the first word), and alternating between two
conversations pays that on every switch. Staying in one conversation keeps the cache warm.

A reset never fails a turn: when the child cannot be reached it is deferred (one warning) and
retried on the next turn. When a turn was stopped mid-generation, the next reset first sends a
one-token request so the stopped request is fully settled before the cache is cleared. When the
client goes away mid-turn, the model call and any reset in progress are finished before the next
turn, title or idle unload starts. The llama.cpp
engines (CPU, CUDA) keep the same shape in their own way: one slot and no prompt cache, so the
current conversation's follow-up reuses its prefix and an older conversation is re-read once when
you return to it.

## The system prompt and the KB budget

The system prompt is picked from the model's parameter count by `get_prompting_strategy`
(`backend/src/utils/prompt_utils.py`), which returns a tier (`tiny`, `small`, `medium`, `large`,
`xlarge`) and, when the model has a Knowledge Base attached, the token budget for KB context:

| Parameters | Tier | KB token budget (e5 tokens) |
|------------|------|-----------------------------|
| unknown or ≤ 2 B | `tiny` | 400 |
| ≤ 4 B | `small` | 700 |
| < 8 B | `medium` | 1000 |
| ≤ 16 B | `large` | 1400 |
| > 16 B | `xlarge` | 2000 |

The budget is a ceiling, not a chunk count: retrieval decides per query how much of it to consume.
See [Knowledge Base](knowledge_base.md#token-budget-per-model-size) for the selection algorithm and
for how a KB turn routes between agentic and systematic mode.

## Web search

`web_search_enabled` is a per-conversation toggle, set at creation from the value saved for the
model, else from the global default in `GET /erudi/user_settings/` (itself `false` until changed).
The `web_search` tool is actually carried
on a turn only when the toggle is on **and** the model's tool calls are verified to parse on the
active engine's wire (`supports_tools` and `supports_tools_wire is True`) — the same gate as agentic
Knowledge Base turns. A systematic-KB turn stays zero-tool whatever the toggle says.

When the tool is gated in, it is exposed whether or not the machine is online: an offline turn gets
the tool's explicit failure text instead of a silently missing tool. A search that returned
nothing is no failure: ddgs ends it on a `DDGSException` that holds no engine's error, which the
tool reads as an empty result, with one INFO line (`ddgs returned nothing for this query (no result,
or the engines may have refused it)`) and its `returned 0 result(s)` line. ddgs cannot tell a search
nothing matched from one every engine refused or let time out (an engine that answers non-200
records no error, and one that times out is dropped), so the model reads `The search engines
returned nothing for this query (they may have refused it).`, never that nothing exists. A search
ddgs ends on an error (offline, its own timeout or rate-limit exception, an engine's recorded error)
is one WARNING, with the traceback only for an unexpected cause.

On a Knowledge Base assistant's agentic turn, a `web_search` call made before the turn searched the
documents searches the Knowledge Base first with the same query, and the call's result carries both
(see [Knowledge Base](knowledge_base.md#with-web-search-on-the-documents-first)). The trace shows
the model's one `web_search` call and its one result.

### The language of the answer after a search

A search result ends with a line that says which language to answer in ("Answer in English.",
"Réponds en français."). It follows the user's own words, never the query the model searched with: a
few keywords are often detected as another language (`turn_question` in
`backend/src/agents/tools.py`).

Every user message of the conversation is read, newest first, and the latest one that tells
decides, by asking for a language or by being in a known one; attachments, code, URLs, quoted lines
and a pasted text following an instruction line do not count. A question too short to tell ("E12?")
follows the earlier messages; when none tells, the line is the generic "Answer in the same language
as the user's question.". An earlier request for the answers' language lasts over later messages
("À partir de maintenant, réponds-moi en anglais", "answer in French", "In English, please.",
"请用英语回答", or any request saying "from now on", "désormais", "toujours"); a request with
something to translate or write is done with its turn ("Translate into French: good morning", then
an English question, then "bitcoin price today": English).

The classifier alone is confidently wrong on keywords and names ("Bordeaux wine regions" is French
at 0.99999, "Bosch dishwasher error" German), so `question_language` in
`backend/src/agents/language.py` reads the function words of the text first ("the", "de", "como"),
compared without accents, with the attachments, code, URLs ("https://www.bbc.com" holds Portuguese
"com"), quoted lines and quoted words ("Que veut dire 'out of memory' ?") left out:

- the language with the most of them is the text's, an English request verb opening the text
  ("Explain quantum computing simply") counting as one; anywhere else such a verb is a word French
  and Spanish speakers use as is ("Trier une list Python", "Tu peux m'aider please ?");
- on a tie, the one language whose function word opens the text wins: a title or a place in it sways
  the classifier ("Who wrote Les Misérables?", "Is Le Monde a reliable source?"); else the confident
  classifier settles it (French and Spanish share "tu", "me", "la", "un", "a");
- a confident language without a word list (Danish, Russian, Chinese) is believed in a text of eight
  words or more, or written in another script than Latin;
- a single function word does not decide against the classifier when it places the text in a
  language outside the table ("Co to jest E47?" is not English for its "to"): that language when the
  classifier is sure of it (the generic line), nothing otherwise;
- with no function word at all, the classifier is believed for English and for a text of two words
  or more holding an accented or non-Latin letter ("remboursement vol annulé"); unaccented keywords
  in another language ("rimborso volo cancellato") tell nothing, since the classifier is as sure of
  English names;
- a language without a name in the app's table (Albanian for "Ça marche pas", Breton) is noise.

`backend/tests/fixtures/answer_language_corpus.json` holds everyday questions in seven languages
(the Spanish ones half typed without accents), questions written to break these rules (English words,
product names and URLs in French, foreign titles in English, unaccented Spanish), keyword queries, and
messages that ask for an answer language or name one without asking. `test_answer_language.py`
requires, in every language, at least as many right answers as the classifier alone, never a wrong
language where the classifier alone is right, every French and English sentence right, no French or
English question given another language but the three listed in `known_misses` (wrong with the
classifier alone too), no keyword query given a wrong language, and every message of the requests
read as it is listed.

When a message asks for a language, the line is "Answer in the language the user asked for, or else
in the language of their question.". A request verb opens its clause, possibly after "now",
"please", "can you", "tu peux", "and", or a pronoun ("Tu peux me répondre en anglais ?"), and the
language closes it or is followed by courtesy, "from now on", or what the request goes on with ("in
German for this job"), never by a noun it qualifies ("in Portuguese culture"). The verbs
(`_REQUEST_KINDS`):

- answer, reply, speak, continue ("Réponds en anglais", "¿Puedes responder en inglés?"): the
  request lasts;
- say and tell, with the matter at hand as object ("Say it in Spanish", "Dis-moi en anglais"): it
  lasts;
- translate, to or into a language ("Translate this to Spanish", "Tradúcelo al inglés"), and write,
  rewrite, summarize, give, make ("Write a cover letter in German", "Fais-moi un résumé en anglais"):
  done with its turn;
- want, with a word or two ("Je voudrais la réponse en anglais", never "I want to learn to speak in
  German"): done with its turn;
- explain, with the matter at hand as object ("Explique-moi ça en anglais"): with a noun, the
  language is what is explained ("Can you explain the subjunctive in Spanish?" asks about Spanish
  grammar, in English). Done with its turn.

A clause that is only the request ("In French, please.", "Et en anglais ?") lasts. In Chinese, 用 and
a language before an answer verb ("用中文回答") lasts, before a writing verb or after 翻译成 / 翻译为 /
换成 it is done with its turn; a question about doing something in a language asks for nothing
("怎么用英语写简历？", "用英语写邮件有什么技巧？", "用英语怎么说谢谢？").

A question form asks for nothing, since no request verb opens it: "How do I reply in German to a
formal email?", "Comment répondre à un mail en anglais ?", "I'm learning to write in Spanish". What
a writing verb opening the request writes is in that language ("Write the word cat in Spanish"). A
request inside a pasted text following an instruction and a colon ("Résume ce mail : Hi team,
please reply in English…") does not count once the pasted text is clearly longer than the
instruction, but the first clause after a label does ("Question : réponds en anglais, …", "Note:
reply in French."). Only the first and the last 1,000 characters of a message are searched. A
systematic Knowledge Base turn, which has no search tool, builds its line from the question alone,
by the same rules: an earlier request does not last there.

### Search results in later turns

A knowledge-base or web search result stays in every request of the conversation until a
compaction absorbs its turn: a follow-up can draw on it, quote it or cite its sources without
searching again. The turn that searched receives the whole result; every later turn receives its
**light copy**, which keeps the content and drops the instruction lines written for the turn that
searched (`_StripStaleToolResults` and `past_result_text` in `backend/src/agents/`):

| Result | Kept | Dropped |
|---|---|---|
| `search_knowledge_base` with excerpts | the excerpt header (in the question's language) and every `[Document: <name>]` excerpt | the grounding reminder and the answer-language line |
| `search_knowledge_base` with no excerpts | "No relevant excerpts were found in the user's documents for this query." | "Tell the user the information is not in their documents." |
| `web_search` | `Web search results:` and every `[<title> - <URL>]` snippet | the citation line and the answer-language line |
| `web_search` preceded by the documents' search (see above) | both headers, the documents' part and the web's part | the arbitration line and the answer-language line |
| `web_search` rate-limited | `Error during Web Search: search engines are rate-limiting requests` | ", try again later" |
| a search call the tool node answered with an error (`status: "error"`: bad arguments, a raised tool) | `[the search call failed]` | the error text and its "Please fix the error and try again." |
| a failed search, no web results, another error text, `calculator` | everything: there is nothing to drop | — |

The assistant message that made the call keeps its tool name and its arguments, the searched query
included. Only the two closing lines are cut, and only when both stand exactly at the end of the
result. The copy is deterministic and made once, from the result as the tool returned it: a document
whose excerpt ends like an instruction is followed by the result's own closing lines, so only those
are cut, and the summarizer counts the copies it reads as they are, without cutting them again. The
checkpoint stores every result whole, as the tool returned it.

The window therefore fills with every search, and compaction comes earlier in a conversation that
searches. Everything that counts the request counts the light copies: the compaction trigger and
keep, the refusals, the amber warning's projection and the `/context` panel. When a compaction
absorbs a searching turn, its results leave the request and reach the summarizer as light copies;
the summary prompt asks it to keep their key facts, each with its source (the document name or the
URL).

An assistant that searches its knowledge base on every question (no tool) is not concerned: its
excerpts are retrieved again for each question and merged into that request only
(`_KbContextMiddleware`), never into the thread, so no request carries the block of an earlier
question.

## Model residency

Only one model is resident at a time, and it is unloaded once it has gone unused for the Settings
idle delay ("Unload the model when idle": 5, 15, 30 or 60 minutes, or Never; 5 by default):
`BaseEngine._max_idle_time` holds that delay and the cleanup monitor started by the FastAPI
lifespan ticks every 30 seconds, so at the default the unload lands about 300 to 330 seconds after
the last request. The conversation settings window's Model section also offers **Unload <model>**, which unloads the
loaded model at once (refused with "The model is busy; try again in a moment." while an answer is
being generated). The next question reloads it, which costs the usual load time; the next turn of
an existing conversation says why it reloads (`memory_reload` with `reason: "idle"` or
`"manual"`), while a new conversation shows its usual first-reply hint. See
[LLMs](llms.md#memory-and-the-idle-unload).

## Related pages

- [LLMs](llms.md) — installing and managing the models a conversation binds to.
- [Knowledge Base](knowledge_base.md) — chatting against your own documents.
- [Logging & Traceability](../logging.md) — following one request across the renderer and the backend.
- [API reference](../reference/conversations.md) — generated from the docstrings.
