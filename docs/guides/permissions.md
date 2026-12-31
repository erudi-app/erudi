# Permissions of the agent's tools

Every tool call the model makes in a conversation is decided before it runs: it runs, it
waits for your approval on a card, or it is refused. Two settings decide.

## Modes and rules

- **The mode**: **Ask** (the default), **Auto** or **Never ask**. Settings holds the global
  mode; a conversation can set its own (its settings window, or `/permissions`), which
  then applies there instead. A new conversation can set it before its first message, in
  the settings window of the home page, like its other starting settings
  (`permission_mode` of `POST /erudi/conversations/`); otherwise it follows the global
  mode.
- **The rule of each tool**: **Allow**, **Ask** or **Refuse**. Settings holds the global
  rules; a conversation can set its own rule for a tool, which wins there in both
  directions (an Allow in the conversation beats a global Refuse, and the other way round).
  A tool without a rule of yours keeps its default.

| Tool | Rule key | Default |
|---|---|---|
| Shell: a command that only reads | `files.read` | Allow |
| Shell: new files and folders | `files.create` | Allow |
| Shell: files and folders of yours moved or renamed | `files.move` | Ask |
| Shell: a file's content replaced (to the Trash, but see below) | `files.overwrite` | Ask |
| Shell: a file or folder deleted (to the Trash, but see below) | `files.delete` | Ask |
| Web search | `web_search` | Allow |
| Knowledge base search | `knowledge_base` | Allow |
| Shell: a note of this conversation added or forgotten | `memory.conversation` | Allow |
| Shell: something remembered, or forgotten, for every conversation | `memory.global` | Ask |
| Shell: a [skill](skills.md) installed | `skill.install` | Ask, or Refuse: never Allow |
| Calculator | `calculator` | Allow |
| A tool of an MCP server | `mcp:<server id>/<tool>` | what its server declares: Allow when it only reads or destroys nothing, else Ask ([External tools](mcp.md#permissions)) |

The shell's five keys are decided from what a command **does**, measured on a copy of the
work folder before anything is applied, never from its text ([The agent's shell](shell.md)),
except in the fallback mode (a folder on a volume that allows no copy, such as a USB or
network drive, or one with too many files, [How large a folder](shell.md#a-folder-of-yours)), where only a command proven by its text to only read escapes the rules and
every other one falls under `files.create`, `files.move`, `files.overwrite` and `files.delete`
together (a **Refuse** on any of them refuses it). Otherwise a
command falls under every key its effects touch, and the strictest of their rules
decides. With the defaults, a card shows only when something of yours would be moved or
renamed, or something would be deleted or replaced. **A move** is one of yours unless the
agent created the item in this conversation (and, for a folder, everything in it), by the
identity Auto mode uses, below: the agent's own files move under `files.create`, without a
card. A command that moves many items shows one card with their count; a folder counts as one
item, said with the number of files it takes along. Approved, a move is applied only as the
card said it: each item to the same place; and a folder is deleted only with the files its card
counted: one put there since is never taken along (those a system writes when a folder is opened,
`.DS_Store`, `._*`, `Thumbs.db`, `desktop.ini`, do not count). What is deleted or replaced goes to the Trash, except a file
a command rewrote while keeping it on a hard-link copy (Windows, Linux: the card says its
earlier content cannot be recovered) and every write in the fallback mode, which acts on the folder
itself ([The agent's shell](shell.md)).

The two memory keys are the shell's too: a command that runs `remember`, `note` or `forget` also
falls under the key of each memory it changes ([The agent's memory](memory.md)). They are about
writing; whether a conversation reads the global memory is a switch of its settings.

**Installing a skill always asks** (`always_asks` in the registry): a skill is a lasting instruction in
every conversation. Its rule is Ask or Refuse, the routes refuse Allow (422), Auto and Never ask show
the card all the same, and the card, "Install this skill?", offers neither **Always allow** nor **In
this conversation**: allowed, it is allowed once, whatever else the same command does.

When every one of the five file rules in effect is **Refuse**, the shell is not offered at all:
the request no longer carries its description (about 250 tokens), and the agent has no memory
either, nor skills, which it reads and writes through the shell. A command whose card waited is still
answered, by the rule.

The web search switch of a conversation still says whether the tool is offered to the
model at all; its rule says whether a call needs your approval. Only the calls of the tools a
turn offers are decided: a call to any other name (a tool the model invented, or one a
document it read told it to call) is no permission matter. It gets no card and no rule, and
the model reads the agent's own "not a valid tool" error, as for any unknown tool. A command of the
shell called by its name (`remember`) is not one of them: it is
[read as the shell's call](shell.md#a-command-called-as-a-tool), whose rules decide.

A **Refuse** rule on the knowledge base also stops its systematic retrieval: a model whose
tool calls are not verified gets excerpts of its knowledge base read before it answers, with
no call to decide, and a Refuse rule (the conversation's, else the global one) keeps them
out. Allow and Ask keep that retrieval: attaching the knowledge base is your consent, and
there is no call to ask about.

The decision for one call (`decide`, `backend/src/agents/permissions.py`):

| Rule | Ask mode | Auto mode | Never ask mode |
|---|---|---|---|
| Refuse | refused | refused | refused |
| Allow | runs | runs | runs |
| Ask | card | runs without a card only when the call's file effects touch nothing but files the agent created in this conversation or files you named in your messages; card otherwise | runs |

Auto decides from what the call is measured to touch before it runs, deterministically,
no model judging it (`in_auto_scope`): a call whose effects are not measured is asked as in
Ask mode, and a call measured to touch files runs without a card only when every one is in
its scope (a shell command that only reads falls under `files.read`, which is Allow by
default and so never reaches Auto):

- **the files the agent created in this conversation** are kept by path, each with the
  identity of the agent's version (`agent_created_paths`: its inode, and a file's size and
  date), in step with every command applied. Only new content joins: a file or folder the
  command itself wrote (`Plan.new_paths`, the objects the measurement finds new), never an
  object of yours that a command moved into a folder the agent made, renamed onto one of
  its paths or put in place of one. A path whose object a command deletes or replaces
  leaves, with what it held; a move takes the agent's paths along, and an object of yours
  moved stays yours, and so does a file of yours that a command rewrites (new content at a
  path that was yours: an edit you approved never makes the file the agent's). A path counts
  only while its object is still the agent's version: a file you re-saved or replaced there
  is yours again. Each path is judged on its own, and a
  deleted folder is judged with every path it held, so a folder the agent made and then
  filled with something of yours asks before it goes to the Trash;
- **the files you named** are read from what you typed in the conversation (its stored
  questions: never an attached document's text, never a summary): a span in double quotes,
  guillemets or backticks, and a word that looks like a file name (a dot and an extension)
  or a path (a slash), relative to the work folder. A name covers that path or, for a
  folder, what it holds; a bare file name names the file of that name at the folder's top,
  never one of the same name in a sub-folder. An apostrophe is not a quote.

A command that changes a memory whose rule is Ask shows the card in Auto too, whatever files it
touches. Only the shell's calls have file effects: the web search, the knowledge base and the
calculator show the card in Auto wherever Ask would, and so does a shell command whose
effects cannot be measured (the fallback mode) or that only reads. A
refused call never reaches its tool: the model reads that it was refused, and goes on.
A call that ran or was refused without a card because of the mode or a Refuse rule shows
a discreet note in the answer's steps ("Ran without asking", "Refused by a rule"); a call a
default Allow rule lets through shows nothing new.

The tools are data: a tool that joins the agent declares its rule key, the tool names
under it, its default and its group in `PERMISSION_TOOLS`, and the decision, the routes and
the screens take it as it is. A tool with no entry is decided under its own name with an
**Ask** default, so nothing new ever runs unasked by omission.

## The approval card

When a step of the answer holds a call the rules ask about, the answer pauses on one card
for the whole step, "Allow this tool?" ("Allow this command?" when a call is a command, the
`kind` of its registry entry), with the exact call (the tool and every argument, never cut;
a shell command alone, as it runs) and one sentence saying what it does (a shell command:
one sentence per kind of effect, below). The sentence is never written by a model: the backend sends
a template key and its parameters (`explanation`), and the interface fills the template
of that key in its language (`permissions:explain.<key>`, a generic sentence naming the
tool for a key without one).

A shell command's card (`explanation.key` `shell`) carries one sentence per kind of effect
under a key that asked, most destructive first (`sentences`, built by
`backend/src/shell/effects.py` from the measured effects, then by `backend/src/memory/shelf.py`
from the memories the command changes, each by its title; the titles and texts themselves are listed
under it, `memories`) and by `backend/src/skills/shelf.py` for the skills it installs, listed
with their description and files (`skills`): one file names the file, whole
(never cut in the middle); more than one gives a count and the folder; and every sentence
that loses something says where it goes ("Deletes notes.md, which will go to the Trash.",
"Replaces final.txt with draft.txt; the previous final.txt will go to the Trash.",
"Modifies 12 files in this conversation's folder; their previous versions will go to the
Trash."). The sentence of a folder deleted or replaced is followed by your files inside, the visible ones
first, five at most and then how many more ("Your files inside: archive/report.txt."), never
those the agent created in this conversation nor those a system writes by itself. A folder whose
rule is Allow has neither sentence. In a folder you chose, a sentence that
counts files names it ("in the folder Rapport-Q4"). The templates live under `permissions:explain.shell`, one per key in
`backend/tests/fixtures/shell_sentences.json`, which both sides are held to; the interface
renders the whole matrix in each language in its tests. **In this conversation** and
**Always allow** on a shell card set Allow for every key the command asked under; the card's
heading names them all.

The answers:

- **Allow once** runs the step's asked calls and the answer goes on;
- **In this conversation** does the same and sets the tool's rule to Allow in this
  conversation;
- **Always allow** does the same and sets the tool's global rule to Allow (a tool whose
  name cannot be a rule key gets the one-time answer only);
- **Refuse** refuses this call only (nothing is remembered); **Refuse and say why…** sends
  your reason to the model with the refusal.

The rules are read again when the answer resumes the turn: a Refuse rule set while the card
waited refuses the call it covers, even one you allowed once and one a rule had let run at
the pause.

Once answered, the card folds into one line kept in the answer ("Allowed by you", "Refused
by you" with your reason), which opens on the full call again.

While a card waits, nothing else waits on it: other conversations answer, the model can be
unloaded, the app can quit. In its conversation the composer still takes text, but sending
is disabled until the card is answered, and the messages already queued stay queued (a
window reload keeps them too). The conversation's row in the history shows the "Waiting for
your approval" indicator, and a system notification says so when the window is in the
background (unless Settings turned system notifications off). There is no timeout.

What refuses a waiting card, before anything else happens:

| Gesture | The card's line says |
|---|---|
| Stop (the button or Escape) | Refused: you stopped the answer (no model runs) |
| Switching the conversation's model | Refused: the model changed |
| Changing the permission mode in effect (the conversation's own, or the global one it follows) | Refused: the permission mode changed |
| `/compact` | Refused: the conversation was compacted |
| A message sent anyway (another window, an older client) | Refused: a new message was sent |
| Quitting the app | Request interrupted (at the next start) |

Setting a conversation to the mode it already follows changes nothing in effect and keeps
its card; a change that is refused (an invalid rule in the same request, an unknown model)
refuses no card, since the card is settled only once the change is saved.

Where each gesture closes the paused step:

- Stop, a model change and a mode change (the conversation's or the global one) close it in
  the conversation's exclusive section, after the work still open on it (at most
  `OPEN_WORK_WAIT_S`, 15 s), and only when a card waits.
- A new message is a turn of its own: it waits for the earlier work like any turn, then
  closes the step; when earlier work other than a title is still open past that wait, it
  is refused (`refused: "turn_in_progress"`, nothing written) and the card still waits.
- `/compact` closes it after the exclusive sections only, without waiting for an open
  turn. A paused turn still writing its answer then finds its card settled: it writes the
  row and marks it at once ("Answer interrupted", with the decision in its trace).
- Quitting leaves the step to the next start, which closes it before the first request.

Taking the message back removes the paused turn with its card; while the card waits, the
window disables Regenerate and Edit (the backend supersedes the card if one arrives anyway),
and the queued messages are not sent before the conversation's waiting card is known.

Each panel of the [Arena](conversations.md#the-arena) is a conversation of its own: it pauses on
its own card while the other panels answer, runs under its own mode and rules (the global ones
until the user sets the panel's), and an answer "In this conversation" covers that panel only.

## How it works

- **The permission step** (`backend/src/agents/permission_middleware.py`) is a LangChain
  middleware on every conversation turn that carries tools: one graph node after the model
  decides the step, and a tool wrapper turns a refused call into an error result without
  running it, so the results keep the order of the calls. A step that asks records every
  call of the step in `tool_approvals` under one approval id (`pending` for the asked ones,
  the rule's verdict for the others), then pauses the turn on one LangGraph `interrupt()`.
  The rows are the source of truth: when the turn resumes, the node runs again from its
  start, takes each call's fate from its row (and the rules in effect now: a Refuse rule
  wins over an `approved` row), and calls `interrupt()` again only while a row is still
  `pending`. Without a checkpointer an interrupt would end the turn silently, so the step
  refuses to run there. The rows store the model's strings
  bounded (128 characters) and each call id once, so recording a step never fails the
  turn; a card lists its calls in the order the model wrote them (`position`).
- **The shell decides its own calls** (`SELF_DECIDING_TOOLS`): its effects exist only once
  its command ran on a mirror, so the permission step lets an offered `bash` call through
  (one whose id another offered call of the step shares is refused with it: the shell may
  ask, and a card shows one call per id), and the `bash`
  tool (`backend/src/shell/tool.py`) decides from the measured effects, records its own row
  (with the effects, the keys that asked and the card's sentences, `tool_approvals.effects`)
  and pauses on its own `interrupt()`, in the tools node. Resumed, the call runs again from
  its start, on a fresh mirror, under the rules in effect now (a Refuse rule set while its
  card waited refuses it), and is applied only when what it does is still within what
  the card approved; otherwise nothing is applied and the model is told. The shell calls of
  one step run one at a time, in order; only the first one that needs a card may ask, before
  any other shell call of its step changed the folder (a later one that would ask is not
  run, and the model is told to call it on its own), so a settled card never hides a change
  another call of its step applied. A turn that cannot pause (no checkpointer) refuses a
  shell command that would ask, as the permission step does, and records no row.
- **The pause** ends the turn: the stream sends `approval_request` (the card) then `done`,
  the generation lock is released, and the answer row holds the pending line
  (`[Waiting for the user's approval.]`, never shown; a paragraph of its own after the notices
  that opened the answer) with the card in its trace. The card's rows name that row and the
  turn's question, which the resumed turn answers. Nothing
  closes the turn in the thread: no second request for an answer, no empty-answer line.
- **The answer** (`POST /erudi/conversations/{id}/approvals/{approval_id}`) checks that
  the card still waits (a 409 `approval_not_pending` otherwise, nothing changed), then
  streams the resumed turn like a turn (`turn` with `resumed: true`, `approval_decision`,
  the answer, `done`); the resumed answer continues the paused answer row. The card's
  pending rows flip in the stream, once the resume is registered and the paused turn has
  ended, in one transaction with the rule it asks for (`UPDATE ... WHERE status =
  'pending'`): a stream never read, or refused while the backend stops, changes nothing and
  the card still waits; a card another gesture answered in between ends the stream on an
  `error` with `refused: "approval_not_pending"`. A resume that ends without running its
  step (stopped while it waits for the engine) closes the step in the thread and marks its
  answer interrupted. A resume after an idle unload reloads the model like any turn.
- **The settle** (`backend/src/domains/conversations/approvals.py`) refuses a waiting card
  for a gesture: its rows flip to `refused`, the paused step is closed in the thread (an
  error result per call, then the interrupted answer) and the answer row reads "Answer
  interrupted" with the decision in its trace. A take-back, a regenerate or an edit flips
  the rows to `superseded` and its own truncation removes the step. A new message reads one
  row first (a card waits, or the conversation's last answer is a card's) and reads the
  thread only then. The queue settle reads the card again inside each conversation's
  section, so a turn that pauses while the settle waits for it keeps its queue.
- **At the next start** the lifespan closes every card left `pending` as `interrupted`, the
  same way, before the first request. The cards are found from `tool_approvals`, never from
  the graph's state, which no longer sees an interrupt whose node a newer version renamed.
- **The tool-step budget**: a turn takes at most `MAX_TOOL_HOPS` tool steps. LangGraph's
  recursion limit is computed from the agent each turn builds (one superstep per node a
  step crosses), and since each resume starts that budget again, the permission step also
  counts the open turn's steps from the thread and ends the turn past the budget, like the
  recursion limit. The answer then says that the limit was reached and that what the steps did is kept
  (`loop_limit`); the model reads the same, so it can go on when asked.

Routes: `GET`/`PUT /erudi/permissions/` (the global mode and rules), `GET`/`PUT
/erudi/conversations/{id}/permissions` (a conversation's own mode and rules; a change of the
mode in effect refuses a waiting card, as a change of the global mode does in every
conversation that follows it), `POST /erudi/conversations/{id}/approvals/{approval_id}` and
`.../stop`; `GET /erudi/conversations/{id}` carries `pending_approval`, and the list
`approval_pending`.
