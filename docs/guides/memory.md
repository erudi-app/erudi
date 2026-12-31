# The agent's memory

What Erudi keeps from one answer to another is made of **files you can open**: one memory,
one text file. There are two memories:

- **the global memory**, `memory` in the [agent's home](shell.md#where-it-works) (`~/.erudi/memory`
  in the installed app), read by every conversation;
- **a conversation's notes**, `conversations/<id>/notes` in the same home, read by that
  conversation only, whether it is free or in a folder of yours. They go with it: to the Trash
  when you delete the conversation.

## The files

A memory is `<id>.md`: its **first line is the title**, the rest is the detail, of any length.
The agent's ids are six characters (no vowel, no capital), so they say nothing of what they hold.
Write, edit, rename or delete these files with any editor: the next question reads them as they
are. A file you add is a memory under the name you gave it.

`src/memory/files.py` is the only module that touches them. What is not a plain, visible `.md` file
(a link, a pipe, a folder) is not a memory. Of each file only the first 4 KB are read to list it, so
a file of any size never slows an answer. A write goes to a draft beside the file, then takes its
place whole. What is forgotten, by you or by the agent, goes to the **Trash**.

**An edit in the app changes what you changed, and nothing else**: the byte order mark, the `#` and the
blank lines around the title, the line endings and the file's permissions stay as your editor left
them, and so does a title you did not touch, however long. A file the app could not write back
exactly (not UTF-8, two kinds of line endings, over 256 KB) is shown and never written: **Open the
folder** leads to it. A title you change is limited to 200 characters, a content to 250 KB, and the
editor says so before you save.

## What the model reads

The model is given the **titles**, never the details: one line per memory, `- <id>: <title>`, the
last changed first. It reads a detail when it needs one, with `cat /erudi/memory/<id>.md`
or `cat /erudi/notes/<id>.md` in its [shell](shell.md). So the memory goes with the shell: a model
whose tool calls are not verified, or an answer without the shell, has none.

Erudi builds the list from the files for every question (`src/memory/index.py`); the model
never writes it. It is the last section of the system prompt. The engines read again only what
follows the first change, so the list costs nothing while no memory changes, and one reading of
the conversation when one does. It counts in the context like the rest of the prompt
(`/context`), and takes at most:

| Model size | Tiny | Small | Medium | Large | Very large |
|---|---|---|---|---|---|
| Tokens for the titles | 200 | 300 | 500 | 800 | 1 200 |

and never over 1/32 of the model's context window (128 tokens of a window of 4,096).

The two memories share that room, neither taking more than half when both would fill it; what does
not fit is counted in one line ("+12 more"), and the model can list the folder. A title is cut to
one line of 120 characters, invisible characters are left out, and the characters chat templates build
their markers from are replaced: a title can open neither a line, a section nor a message of the
prompt. A file name the model could not copy as it is shows as `(see ls)`.

## What the agent writes

Three commands of its shell, and nothing else, change a memory:

| Command | What it does | Rule | Default |
|---|---|---|---|
| `remember "title" "detail"` | adds to the global memory | `memory.global` | Ask |
| `note "title" "detail"` | adds to this conversation's notes | `memory.conversation` | Allow |
| `forget <id>` | sends one to the Trash | the rule of the memory it is in | |

None has an option: a word that starts with a dash (`remember -l`) changes nothing, and the command answers
its usage. A text that does start with a dash goes after `--`: `note -- "-5 degrees" "in the cellar"`.

The global memory asks by default because a page or a file the agent read could otherwise leave a
lasting instruction in every later conversation. **The card shows the very text that will be
kept**: under the whole command, every title and every detail as they will be written, whatever the
command computes them from (`"$(cat page.txt)"`); a long one is folded, with its length. A memory
to forget is shown by its title. Control, bidi and other invisible characters are taken out of what
the agent writes, so nothing is kept that the card does not show. One command changes 20 memories
and keeps 16 KB of text at most. Auto mode always asks where the rule says Ask:
what it measures is files. A **Refuse** rule also takes the command out of what the model is told.

`/erudi` is mounted read-only: a redirection, `mv`, `sed -i` or `python3` changes nothing there,
and its error names the command that does (`remember`, `note`, `forget`). A
free conversation's notes are in its work folder and hidden from it: the agent does not see
`notes` in `/workspace`, and a command that would create it is refused, told to use another name.

**The commands write nothing themselves.** Like every command, they first run to be measured:
each adds to a list (`src/memory/shelf.py`), and the tool decides on it as on the files the command
changes, the strictest rule winning. The list is written once the command is allowed and its files
are applied, in the same step. A command that is refused, stopped, or whose files could not be
applied therefore changes no memory; one approved on a card changes only the memories the card
showed: the same texts, as many of them, and a memory to forget only in the version it had then. The
model reads "Kept as" or "Forgotten" only once it is done.

In the shell's fallback mode, where a command cannot be measured, a memory command runs with commands
that only read; among others, it asks to be run on its own. After a command Erudi could not foresee, it runs
only on its own. There a command that names the notes'
folder is refused before it runs (`src/shell/hidden.py`), under any spelling the disk takes for it
(`Notes`), a variable's value and the text of a script included. A name a command puts together from
pieces (`${x}ES`) is not recognised: such a command is one of those Erudi cannot foresee, and asks.

A memory written during an answer you take back or regenerate stays: it is a memory like any other.
Duplicates are not looked for.

## Who has a memory

`memory_access` (`src/memory/access.py`) decides, in one place:

- an **ephemeral conversation** has none, and neither has the [Arena](conversations.md#the-arena), whose
  panels are ephemeral;
- a conversation on a [cloud model](providers.md) has its notes and not the global memory, unless
  **Use the global memory with cloud models** is on in Settings → Memory (off by default,
  `user_settings.cloud_memory_enabled`);
- **Settings → Memory** has the general switch, on by default. Off, no conversation reads or writes
  a memory, notes included; the files stay, and you can still correct and forget them;
- **a conversation's settings** have a **Global memory** switch, on by default. Off, the agent keeps
  that conversation's notes and neither reads nor adds to the global memory there.

Titles of conversations and summaries read no memory.

## In the app

- **Settings → Memory** lists the global memory, five at a time, with a search in titles and
  details, whatever the case and the accents. A click on a memory opens it: **Save**, **Cancel**,
  **Forget**. **Open the folder** shows the files; **Forget everything** means every memory, whatever
  the search shows: it asks first, says how many, and leaves the conversations' notes alone.
- **`/memory`**, in a conversation, opens a small window with two tabs, **This conversation** and
  **Global**. **See**, in the conversation's settings, opens the same window.
- **A file changed elsewhere while it is open in the app is never written over.** An edit carries
  the version it started from (`revision`); when the file is another one by then, nothing is saved and
  the app shows both, for you to choose. An edit not saved is not dropped by another click either:
  the app asks you to save or cancel it first, and one you leave behind with the page is open again,
  as you left it, when you come back, until Erudi quits.

## Routes

`/erudi/memory/` lists a page (`search`, `page`, `page_size`) and, on `DELETE`, forgets everything;
`/erudi/memory/{id}` reads, saves (`PUT`, with `revision`) and forgets one. With `conversation_id`
they are about that conversation's notes. An id is looked for among the folder's files, so it
reaches no other. The page's `everything` counts the folder's memories whatever the search, and a
memory's `editable` is false when the app only shows it. A refusal is a 409 whose `detail.reason` is
`changed`, `not_editable`, `no_trash` (the disk's Trash would delete for good), `in_use` (the system
refused) or `ephemeral`. `POST /erudi/memory/folder` answers the folder for **Open the folder** and
makes the global one.

No log holds a memory's title, detail, search or file name ([Logging](../logging.md)).

The switches are `user_settings.agent_memory_enabled` and `conversations.global_memory_enabled`.
The memories have no table: the files are the only store.
