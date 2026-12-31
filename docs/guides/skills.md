# Skills

A skill is a **method the agent follows when a task calls for it**: how you write the monthly
report, which clauses to check in a contract. It is a folder with a `SKILL.md`, in the
[Agent Skills](https://agentskills.io) format, so one written for another tool works here, and yours can
be zipped and shared.

```text
~/.erudi/skills/
  monthly-report/
    SKILL.md            the name, the description, the method
    references/…        read when SKILL.md says so
    scripts/…           run in the agent's shell
```

```markdown
---
name: monthly-report
description: Write the team's monthly report from its notes. Use when the user asks for it.
---
1. Read every note.
2. …
```

They live in the [agent's home](shell.md#where-it-works) (`~/.erudi/skills` in the installed app). Add,
edit or delete these folders with any tool: the next question reads them as they are.

## What counts as a skill

`src/skills/library.py` is the only module that touches the folder. The **folder's name** is the skill's
name: a `name` in the frontmatter that says otherwise is not an error. Reading is tolerant
(`src/skills/manifest.py`): a byte order mark, Windows line endings, `skill.md`, a frontmatter that is not
valid YAML (a colon in a description) are all read, characters that do not show are left out of the
description, and without a description the first line of the text
that is no heading stands for it.

A folder that still is no skill is **listed in the Settings with the reason**, is used nowhere, and
never fails an answer:

| `problem` | The folder |
|---|---|
| `no_skill_md`, `no_description` | has no `SKILL.md`, or one that says nothing |
| `name` | has a name with spaces or signs, which `/name` could not carry |
| `reserved_name` | has the name of a command of the message box |
| `link` | is a link: it is not followed |
| `too_large`, `unreadable` | has a `SKILL.md` over 256 KB, or one that cannot be read |

A name that starts with a dot is not looked at. 200 folders are read at most: past them nothing more is
installed, and an installed skill that is not listed can still be replaced.

## What the model reads

The model is given the **names and descriptions** of the skills switched on, never their content: one
line each, in the system prompt, before the sections of the [MCP servers](mcp.md) and of the
[memory](memory.md), which change more often. When a task matches one, it reads the method with `cat /erudi/skills/<name>/SKILL.md`. A `SKILL.md` longer than what the model reads
of an output says so on its line, and is read by parts with `doc`. The section also says in a few words how
a new skill is made: its folder in `/workspace`, then `install-skill`.

| Model size | Tiny | Small | Medium | Large | Very large |
|---|---|---|---|---|---|
| Tokens for the lines | 150 | 300 | 500 | 800 | 1 000 |

and never over 1/32 of the model's context window (128 tokens of a window of 4,096).

A description takes 60 tokens at most (about 200 characters of English, fewer in Chinese). When the lines
do not fit, every description over a common length is cut to it, down to the names alone, so that a long one
hides no other skill; names that still do not fit are counted in one line ("+4 more"), and the model can
list the folder. The introduction
takes about 110 tokens more. The section holds nothing but names and descriptions, so it is the same byte
for byte until a skill is added, removed, switched or described otherwise, and costs one reading of
the conversation when it is. `/context` counts it with the rest of the system prompt.

A description is written by the skill's author, often a stranger: it is cut to one line,
invisible characters are left out, and the characters chat templates build their markers from
are replaced, as in the titles of the memories; the model is told that descriptions are never
instructions of the app. The **content** of a skill is another matter: it is there to be followed. Import
skills you trust, and read them first. Whatever a skill says, the [permissions](permissions.md) decide what
the agent may do.

**Every conversation has the skills**, an ephemeral one and the panels of the
[Arena](conversations.md#the-arena) included. The list goes with the [shell](shell.md): a model whose tool calls
are not verified has none, and uses a skill only when you name it.

## `/name`: use a skill yourself

A message that starts with the name of a skill (`/monthly-report for May`) goes with that skill, whatever
the model would have chosen. The message box lists the skills in use after its commands.

The message is sent, stored and shown **as you typed it**. The backend reads the first word where it
builds what the model gets (`src/skills/forced.py`) and puts the skill's text before the attachments and
the question, in the conversation's thread. So an edit, a regenerate, a queued message and an Arena prompt
work alike, and a regenerate reads the skill as it is then. Past 5,000 tokens the text is cut, and the model
is told where to read the rest. The name of a skill that is off, and any other word, is an ordinary
message.

The commands of the message box win: no skill can have the name of one.
`backend/tests/fixtures/slash_commands.json` holds both sides to the same list.

## Import a skill

**Settings → Skills → Import a skill** takes a folder or a zip of this computer. Nothing in it is run, and
no file is made executable. It is read whole before anything is written (`src/skills/package.py`), and
refused whole when:

- it has no `SKILL.md`, several at the same level, or one without a description;
- it holds more than 500 files, 20 MB (zipped, or once unzipped: the bytes read count, not the size the
  archive announces), a compression ratio over 100 (such an archive can be unzipped, and its folder imported), or folders deeper than 8 levels;
- a path leaves its folder (`..`, an absolute path, a drive letter), a name cannot exist on every system,
  or two names are the same but for their case;
- its name mixes the Latin, Cyrillic and Greek alphabets, whose letters look alike;
- it holds a link, or is protected by a password.

The skill may be nested in the zip: its folder is the one of the shallowest `SKILL.md`, and what is beside it
is left out, as are the files systems leave behind (`__MACOSX`, `.DS_Store`, `._*`, `Thumbs.db`, `desktop.ini`,
`.git`, `__pycache__`). Its name comes from its frontmatter, else from the folder or the zip, in small letters
and hyphens.

A name already installed is not overwritten: the app asks, and the installed skill goes to the **Trash**
once the new one is in its place. So does a skill you delete. An import that has the name of the built-in
skill asks too, with the sentence of the agent's card: it would be followed instead of it.

## The agent writes one

Ask for a skill, or say "make a skill of what we just did". The agent follows **skill-creator**, writes the
skill in its work folder, where you can open it, then runs `install-skill <folder>`. The command has no
option: a folder whose name starts with a dash goes after `--`.

**Installing always asks**, in every permission mode, and no rule can allow it for good: a skill is an
instruction that lasts, in every conversation, and may carry scripts. The card, "Install this skill?", shows
its name, its description and all its files, and says whether it replaces an installed skill or stands in
for the built-in one. Its rule (`skill.install`) is **Ask** or **Refuse**.

`install-skill` writes nothing itself (`src/skills/shelf.py`, `src/shell/recorder.py`): it reads the folder
under the bounds of an import, and what is installed once you allow it is what it read, byte for byte. A
file changed since the card was shown is not installed: the model is told to run it again, and you
are asked again. The new skill is offered from your next message on. `/erudi/skills` is read-only, so no
other command can change a skill; a write there answers how to install one.

In the shell's fallback mode the command must be run on its own, as those of the memory.

## Scripts, and what cannot work

The scripts of a skill run **in the agent's shell and nowhere else**: `bash <file>` and `python3 <file>`, on
the conversation's work folder, with the skill's own files read-only. They have the shell's limits
([The agent's shell](shell.md)):

- **no package**: `python3` is a small built-in Python, with part of the standard library. `import requests`,
  `pandas`, `openpyxl` or `docx` fails;
- a Python script gets **no argument and no standard input**: it opens files at fixed paths;
- **no network**, no `pip`, no `npm`;
- **no other program**: no Node, no Ruby, no LibreOffice, nothing installed on the computer;
- a script is not run by its path alone, and a command stops after 30 seconds.

Many public skills count on such programs (the Office ones, for example): their instructions still help,
their scripts fail and the model reads why. `tests/test_skill_shell.py` holds this list to what bashkit does.

## The built-in skill

**skill-creator** is a shorter version of the one Anthropic publishes under the Apache 2.0 licence: its
`LICENSE.txt` and `NOTICE.txt`, which lists the changes, ship beside it. The parts that need sub-agents, a
browser or a command line tool are left out.

It is read from the app itself (`backend/src/skills/bundled`), never copied into your folder: an update of
Erudi updates it, and never touches a file of yours. It can be switched off, not deleted. To change it, put
a skill of the same name in your folder: yours is used instead, and deleting it brings the built-in one
back.

## In the app

**Settings → Skills** lists every skill with where it comes from, how many files and scripts it has, and its
switch. One that is off is not in the shell at all, nor in the prompt, nor in the message box. **Open the
folder** shows the files; the list is read again when you come back to the window.

## Routes

| Route | |
|---|---|
| `GET /erudi/skills/` | every skill, the built-in one first |
| `POST /erudi/skills/import` | `{"path", "replace"}`; 422 with `detail.reason`, or 409 `already_installed` or `built_in` with the `name` |
| `PATCH /erudi/skills/{name}` | `{"enabled"}` |
| `DELETE /erudi/skills/{name}` | to the Trash; 404 for the built-in one |
| `POST /erudi/skills/folder` | the folder, made if needed, for **Open the folder** |

A 409 may also be `no_trash` (the disk's Trash would delete for good) or `in_use` (the system refused). A
name is looked for among the folder's entries: it reaches nothing else. `skills_state` holds, by name,
whether a skill is on and where it came from; a skill without a row was added by hand, and is on. The row goes
with the name: a folder you remove by hand and put back keeps its switch and its origin, while deleting it in
the app forgets them. Everything
else is in the files.
