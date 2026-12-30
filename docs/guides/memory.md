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

`src/memory/files.py` is the only module that touches them, and takes them as an editor leaves
them: UTF-8 with or without a byte order mark, any line ending, UTF-16 with its mark, else
Windows' own encoding; a `#` before the title is left out. What is not a plain, visible `.md` file
(a link, a pipe, a folder) is not a memory. Of each file only the first 4 KB are read to list it, so
a file of any size never slows an answer; above 256 KB the app does not open it.
A write goes to a draft beside the file, then takes its place whole. What is
forgotten, by you or by the agent, goes to the **Trash**.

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

The two memories share that room, neither taking more than half when both would fill it; what does
not fit is counted in one line ("+12 more"), and the model can list the folder. A title is cut to
one line of 120 characters, and the characters chat templates build their markers from are
replaced: a title can open neither a line, a section nor a message of the prompt.

## What the agent writes

Three commands of its shell, and nothing else, change a memory:

| Command | What it does | Rule | Default |
|---|---|---|---|
| `remember "title" "detail"` | adds to the global memory | `memory.global` | Ask |
| `note "title" "detail"` | adds to this conversation's notes | `memory.conversation` | Allow |
| `forget <id>` | sends one to the Trash | the rule of the memory it is in | |

The global memory asks by default because a page or a file the agent read could otherwise leave a
lasting instruction in every later conversation. The card says what will be remembered or
forgotten, by its title, above the whole command. Auto mode always asks where the rule says Ask:
what it measures is files. A **Refuse** rule also takes the command out of what the model is told.

`/erudi` is mounted read-only: a redirection, `mv`, `sed -i` or `python3` changes nothing there. A
free conversation's notes are in its work folder and hidden from it: the agent does not see
`notes` in `/workspace`, and a command that would create it is refused.

**The commands write nothing themselves.** Like every command, they first run to be measured:
each adds to a list (`src/memory/shelf.py`), and the tool decides on it as on the files the command
changes, the strictest rule winning. The list is written once the command is allowed and its files
are applied, in the same step. A command that is refused, stopped, or whose files could not be
applied therefore changes no memory; one approved on a card changes only the memories the card showed.

In the shell's fallback mode, where a command cannot be measured, a memory command runs with commands that only
read; among others, it asks to be run on its own. A command you allow there acts on the folder
itself, and on a disk that ignores case could reach the notes under another spelling (`Notes`).

A memory written during an answer you take back or regenerate stays: it is a memory like any other.
Duplicates are not looked for.

## Who has a memory

`memory_access` (`src/memory/access.py`) decides, in one place:

- an **ephemeral conversation** has none, and neither has the [Arena](conversations.md#the-arena), whose
  panels are ephemeral;
- **Settings → Memory** has the general switch, on by default. Off, no conversation reads or writes
  a memory, notes included; the files stay, and you can still correct and forget them;
- **a conversation's settings** have a **Global memory** switch, on by default. Off, the agent keeps
  that conversation's notes and neither reads nor adds to the global memory there.

Titles of conversations and summaries read no memory.

## In the app

- **Settings → Memory** lists the global memory, five at a time, with a search in titles and
  details, whatever the case and the accents. A click on a memory opens it: **Save**, **Cancel**,
  **Forget**. **Open the folder** shows the files; **Forget everything** asks first, and leaves the
  conversations' notes alone.
- **`/memory`**, in a conversation, opens a small window with two tabs, **This conversation** and
  **Global**. **See**, in the conversation's settings, opens the same window.
- **A file changed elsewhere while it is open in the app is never written over.** An edit carries
  the version it started from (`revision`); when the file is another one by then, nothing is saved and
  the app shows both, for you to choose. An edit not saved is not dropped by another click either:
  the app asks you to save or cancel it first.

## Routes

`/erudi/memory/` lists a page (`search`, `page`, `page_size`) and, on `DELETE`, forgets everything;
`/erudi/memory/{id}` reads, saves (`PUT`, with `revision`) and forgets one. With `conversation_id`
they are about that conversation's notes. An id is looked for among the folder's files, so it
reaches no other. A refusal is a 409 whose `detail.reason` is `changed`, `not_editable` (too large,
or not a text), `no_trash` (the disk's Trash would delete for good), `in_use` (the system refused) or
`ephemeral`. `POST /erudi/memory/folder` makes the global folder for **Open the folder**.

The switches are `user_settings.agent_memory_enabled` and `conversations.global_memory_enabled`.
The memories have no table: the files are the only store.
