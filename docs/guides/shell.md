# The agent's shell

In a conversation whose model can use tools, the agent has one tool on files, `bash`: a
sandboxed bash shell on the conversation's own **work folder**. It lists, reads, searches,
creates, moves, renames, edits and deletes files there; what it destroys or replaces goes
to the Trash, and what your permissions ask about waits for your answer on a card
([Permissions of the agent's tools](permissions.md)).

## Where it works

- **The work folder** of a conversation is `conversations/<id>` in the **agent's home**:
  `~/.erudi` (`C:\Users\<name>\.erudi` on Windows) in the installed app, `<data
  folder>/home` in a run from source and under `ERUDI_DATA_ROOT`, the folder
  `ERUDI_HOME_DIR` names when it is set (`runtime_paths.home_dir`). The `<id>` is a random
  identifier (`Conversation.workdir_id`), never the conversation's title.
- It is **created at the first file** a command writes there, and marked with the instance
  that created it (`.erudi-workdir.json`); a conversation that never writes a file has
  none. **Open the folder**, in the steps of an answer that ran a command, opens it in the
  Finder or the Explorer (`GET /erudi/conversations/{id}/workdir`; the Electron side opens
  only a work folder of the home).
- The agent sees it at `/workspace`, where each command of a run starts (a `cd` or a
  variable lasts until the end of the answer, or of its resume after a card). Nothing
  outside it is reachable: absolute host paths, `..`, symbolic links that leave the folder
  are refused by bashkit's file system (cap-std); paths outside `/workspace` (`/tmp`,
  `/home`) are a scratch space in memory that is gone at the end of the answer. There is
  no network (`curl` and `wget` answer that network access is not configured). `python3`
  runs, without packages and without network (bashkit's embedded Monty).
- **Deleting a conversation** sends its work folder to the Trash; **leaving an ephemeral
  conversation** deletes it for good. A folder a delete could not dispose of is disposed of
  the same way at the next start. **Clear All Data** deletes the whole home.

The shell is offered on the same gate as the web search: a model whose tool calls are
verified on this engine's wire (`supports_tools_wire`), on plain and agentic turns, never on
the systematic knowledge-base path; the Arena has none. It adds only the tool and its
description to the request: the system prompt is the same as without it.

## Every command runs on a copy first

A command never acts on the work folder directly (`backend/src/shell/cow.py`, ported from
the 1.6.0 trial):

1. **The mirror.** The folder is mirrored into a folder of the home
   (`mirrors/<instance id>/`): an APFS clone of each entry on macOS (separate files, blocks
   shared until written, so not even a `touch` reaches the real file), hard links
   elsewhere (NTFS, ext4). bashkit mounts the mirror at `/workspace`.
2. **The command runs** on the mirror, bounded at 30 seconds (exit code 124 past it).
3. **Its effects are measured** by comparing the mirror with itself before the command,
   by identity (a file is its inode, a folder or a symbolic link the mirror's object for
   it), never by path: each original is kept, moved (a rename, a folder carrying its
   contents) or destroyed; anything else is new. A swap, a chain of renames, a case-only or
   a Unicode-normalisation rename are moves, never a delete and a create.
4. **The permissions decide** from those effects ([Permissions](permissions.md)): created
   files, moves and renames fall under `files.create`, replaced content under
   `files.overwrite`, deleted files under `files.delete`, and a command that changed
   nothing under `files.read`.
5. **The effects are applied** to the work folder, all or nothing, in four journaled phases
   inside `.erudi-apply-<token>/` at the folder's root: prepare (a conflict check, the new
   content linked in, the journal committed with an `fsync`), detach the originals that
   move or go (deepest first), produce every final path (shallowest first, renames that
   never replace), then the Trash, last, each destroyed original from its original path
   when that path is free again, so *Put Back* / *Restore* returns it there. Nothing in the
   folder is ever deleted with `rmtree`; every original is, at every instant, at exactly
   one place in the folder or in the Trash.
6. **The mirror is emptied** after every command, applied or not, and its entries deleted
   in the background.

What can stop an apply:

- **The folder changed during the command** (you edited a file it moves, created a path it
  writes): nothing is applied, and the model reads that it may run the command again.
- **An error before the Trash phase** (a file in use on Windows) rolls back what was done;
  **a crash** leaves the journal, and the next start rolls the apply forward
  (`recover`, before anything else touches the folder); an apply folder that holds
  originals without a journal is left in place and logged, never deleted.
- **A name starting with `.erudi-`** at the top of `/workspace` is Erudi's (the marker, the
  apply folders): a command that creates one is refused whole.

**Stop.** Stopping the answer while a command runs ends the answer at once. bashkit stops a
command only at its next step, so a running `sleep` goes on in the mirror until it ends or
reaches its 30-second limit; nothing it does is ever applied, and its mirror is deleted
when it returns (31 seconds at most). A quit does not wait for it: the next start deletes
the mirrors this instance left.

**The fallback mode.** On a volume with neither clones nor hard links (FAT, exFAT, some
network shares), no mirror is possible: the command runs on the folder itself, and Erudi
decides from its text before it runs (`backend/src/shell/fallback.py`). A command made only
of commands that read, plus `mkdir` and redirections into paths that do not exist yet, runs
under `files.read` or `files.create`; anything else (another command, a write to an
existing or unknown path, an opaque script, and embedded Python always) falls under both
`files.overwrite` and `files.delete`, and the card says Erudi cannot foresee its effects.
There, Stop cannot hold back what the command already did. A work folder in the agent's home
is on the home's volume, which has one or the other on the systems Erudi supports.

## What the model reads

The command's output, its standard error after a `[stderr]` line, then `[exit code N]`; an
output longer than 8 000 characters keeps its first 6 000 and its last 2 000 with the number
left out between them. On a later turn, a past command's result is sent as its light copy:
its first 800 and last 400 characters (`past_result_text`). When a command is refused or not
applied, the model reads why, in one sentence.

## Implementation

| Module | Role |
|---|---|
| `backend/src/domains/conversations/workdirs.py` | the work folders: path, lazy creation, marker, disposal, orphan sweep |
| `backend/src/shell/cow.py` | the mirror, the identity diff, the journaled apply, `recover` |
| `backend/src/shell/session.py` | one bashkit instance per run, the mirror it runs on, Stop, the fallback mode |
| `backend/src/shell/effects.py` | effects to rule keys, the card's sentences, Auto mode's paths |
| `backend/src/shell/tool.py` | the `bash` tool and its permission step |
| `backend/src/shell/mirrors.py` | the mirrors' folder, background deletion, start sweep |
| `backend/src/shell/startup.py` | at start: `recover` on every work folder, then the mirror sweep |
| `backend/src/utils/trash.py` | the one door to the system's Trash (`send2trash`) |

The tests hold the copy-on-write to the trial's corpus (`tests/test_shell_cow.py`: 61 cases
on hard links, and on the APFS clone on macOS, each with its crash, rollback and conflict
sweeps), the turns and the permissions to real bashkit runs (`tests/test_shell_turns.py`,
`tests/test_shell_conversations.py`), and bashkit 0.25's behaviour the design relies on
(`tests/test_shell_bashkit.py`). The frozen backend's `--bashkit-probe` checks bashkit and
the Trash on every release and smoke build.
