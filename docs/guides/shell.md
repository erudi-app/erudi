# The agent's shell

In a conversation whose model can use tools, the agent has one tool on files, `bash`: a
sandboxed bash shell on the conversation's own **work folder**, or on **the folder of the
computer you chose** when you started it ([A folder of yours](#a-folder-of-yours)). It lists, reads, searches,
creates, moves, renames, edits and deletes files there; what it destroys or replaces goes
to the Trash (except a write that keeps the file on a hard-link mirror and every write in
the fallback mode, below),
and what your permissions ask about waits for your answer on a card
([Permissions of the agent's tools](permissions.md)).

## Where it works

- **The work folder** of a conversation is `conversations/<id>` in the **agent's home**:
  `~/.erudi` (`C:\Users\<name>\.erudi` on Windows) in the installed app, `<data
  folder>/home` in a run from source and under `ERUDI_DATA_ROOT`, the folder
  `ERUDI_HOME_DIR` names when it is set (`runtime_paths.home_dir`). The `<id>` is a random
  identifier (`Conversation.workdir_id`), never the conversation's title.
- It is **created at the first file** a command writes there, in the fallback mode too, or the first one attached to the conversation,
  and marked with the instance that created it (`.erudi-workdir.json`): it is built with
  its marker under a `.creating-` name and renamed into place, so it never exists without
  its marker (a crash leaves a `.creating-` folder the next start removes); a conversation
  that never writes a file and carries none has none. **Open the folder**, in the steps of an answer that ran a command, opens it in the
  Finder or the Explorer (`GET /erudi/conversations/{id}/workdir`; the Electron side opens
  only a work folder of the home).
- Each panel of the [Arena](conversations.md#the-arena) is a conversation, with a work folder of its
  own. The Arena offers no [folder of yours](#a-folder-of-yours): several models would change the
  same files.
- The agent sees it at `/workspace`, where the answer's first command starts. A `cd` lasts
  for the rest of the answer, across an approved card too: the card's row keeps where the
  shell stood, and the answer resumed after an approval starts there again (after a refusal
  it starts at `/workspace`). A variable lasts until the answer
  ends or pauses on a card. Nothing
  outside it is reachable: absolute host paths, `..`, symbolic links that leave the folder
  are refused by bashkit's file system (cap-std); paths outside `/workspace` (`/tmp`,
  `/home`) are a scratch space in memory that is gone at the end of the answer. There is
  no network (`curl` and `wget` answer that network access is not configured). `python3`
  runs, without packages and without network (bashkit's embedded Monty). `/erudi/memory` and
  `/erudi/notes` hold what the agent remembers, read-only, `/erudi/skills` the [skills](skills.md)
  switched on, one folder each, and `/erudi/attachments` what you
  attached ([Documents and images](#documents-and-images)); `notes` and `attachments` in a free
  conversation's work folder are hidden from it ([The agent's memory](memory.md)).
- **Deleting a conversation** sends its work folder to the Trash; **leaving an ephemeral
  conversation** deletes it for good. A folder a delete could not dispose of is disposed of
  the same way at the next start. **Clear All Data** deletes the whole home when Erudi created it (it then carries
  `.erudi-owned`); a home that was there before is left in place and named in its closing
  message.

The shell is offered on the same gate as the web search: a model whose tool calls are
verified on this engine's wire (`supports_tools_wire`), on plain and agentic turns, never on
the systematic knowledge-base path. It is not offered either when every
[file rule](permissions.md) in effect is Refuse. It adds the tool and its description to the
request, the list of the [skills](skills.md) to the system prompt and, where the conversation has a
[memory](memory.md), the memory's section.

## A folder of yours

Under the message box of the home page, a new conversation is free (the default: no access to
your files) or works in a folder: one of the last five you used, or **Choose a folder…**, the
system's own dialog. The folder is fixed when the conversation is created. The conversation's
header names it and opens it; Recents and the search show an icon and its name.

**Which folders.** The backend resolves the path (links, case, accents, short names) and
checks it itself, when you pick it and again when the conversation is created
(`src/shell/folders.py`). It refuses, saying why: the root of the computer's disk (on
Windows, of any fixed disk), the system's folders (`/System`, `/usr`, `C:\Windows`,
`C:\Program Files`…), Erudi's data and log folders, the folder of its interface (Electron's)
and the agent's home with all they hold, and the folders that contain Erudi's data. **Your home folder can be
chosen whole**, Erudi's own folders in it out of the agent's reach
([Your whole home folder](#your-whole-home-folder)). A network folder or a removable disk, its
root included, can be chosen.

**When it is not there** (moved, deleted, its disk not connected), the conversation stays
readable, the header and a line above the message box say "Folder not found", and the shell
is not offered; a command already waiting on a card is answered that the folder is gone.
Erudi never creates it again. It is looked for whenever the window comes back and every few
seconds while it is missing, so the conversation finds it again by itself. The conversation
keeps the path: another folder put there (a backup restored, a repository cloned again) is
your folder under the name you chose, and the agent works in it, Auto mode asking about every
file since none is the agent's any more. A symbolic link in its place, or the empty mount
point of a disk taken away, is not your folder.

**Reading copies nothing.** A command that only reads runs on the folder itself, mounted
**read-only**: bashkit refuses every write there at the file system, whatever the command
says. `src/shell/reads.py` recognises such commands from their text, which only saves the
copy: one it takes for a read and that writes is refused by the mount, changes nothing, and
runs again on a copy like any other; one that could hide that refusal (a glob where an option
could write, its errors sent to `/dev/null`) is never taken for a read. The shell
stands at the same place, with the same variables and the same `/tmp`, on both sides.

Each such command opens the folder that is at the path at that moment, and holds it open no
longer than it runs.

**How large a folder.** Every other command runs on a copy, whose cost grows with the number
of files and folders. Measured per command (listing, copying and comparing):

| Entries | APFS clone (macOS) | ext4 (Linux) | NTFS (Windows) |
|---|---|---|---|
| 1 000 | 0.1 s | under 0.1 s | 0.6 s |
| 10 000 | 0.9 s | 0.4 s | 3.9 s |
| 50 000 | 3.8 s | 2.1 s | 16.7 s |

(macOS on an M-series laptop; Linux and Windows on GitHub's hosted runners.) Past
**50 000 entries, 20 000 on Windows** (`session.MIRROR_LIMITS`, about 7 s there), or when
another volume is mounted inside, or on another disk than the agent's home, the folder gets
the [fallback mode](#every-command-runs-on-a-copy-first): reads run as above, and every other
command asks, since Erudi cannot foresee what it does and nothing it deletes goes to the
Trash.

**Files you are editing.** A command never replaces or deletes a file you saved while it ran:
its size and date are compared with the ones the command read, nothing is applied, and the
model reads that it may run it again. A move takes your version along.

**One command at a time.** Two conversations that work in the same folder, or in one that
holds the other, take their turn, from the copy to the apply.

**Files that are only online** (iCloud Drive, OneDrive "online-only"). Listing and copying
the folder download nothing: such a file is recognised by its status, and the copy holds an
unreadable stand-in of the same name, so a command can move, replace or delete the file, and
one that reads it fails and says why. Naming the file in a command that only reads downloads
it, as opening it would. One that only reads and opens files it does not name (`grep -r`,
`cat *`; not `ls *.pdf`, which opens none) downloads none: in a folder that holds such a file it
runs on the copy, or, where no copy is possible, is refused. Where no copy is possible, any other
command may download them (`cp -r`, a loop, a `grep -r` in a pipe that writes): its card says so,
and with rules that ask nothing it runs. A folder too large to be copied is looked through for them first, for 5 seconds at most
(`session.ONLINE_LOOK_S`); one not seen whole by then counts as holding some.

**What Erudi leaves in it: nothing.** An apply works in `.erudi-apply-<token>/` inside the
folder, for a few milliseconds. Its token is recorded in the agent's home first
(`applies/`, `src/shell/applies.py`), so after a crash, or a disk unplugged during the apply,
the next start, or the next command there or in a folder above it, finishes it and removes it
(the record stays until the folder, its disk included, is back; one inside that does not answer,
such as a share whose server is gone, is waited for once and holds no command back); a folder of that name Erudi did not record came with your
files and is left alone. Deleting the conversation, leaving an ephemeral one and Clear All
Data never touch the folder.

Sockets, pipes and Windows junctions in the folder are not shown to the agent and never
followed; they go along when their folder is moved.

### Your whole home folder

Your home folder holds Erudi's own: its database and the password that protects it, its logs,
its interface's storage, the other conversations' work folders. No command, in any mode, reads,
changes, moves or deletes any of these folders:

- **The copy leaves it out**, and a command that would move or delete a folder that holds some
  of it, or put something at its place, is not applied (`Plan.protected`). Nor is one that would
  move, delete or replace a link on the way to them (`~/.config` leading to `dotfiles/config`): the
  agent sees it, and works in what else it leads to.
- **The home folder itself is never opened.** A command that runs without a copy (one that only
  reads, and every command when the folder cannot be copied) sees a folder composed for it
  (`src/shell/compose.py`). The *levels*, the home folder and each folder above one of Erudi's
  (on macOS `Library`, `Library/Application Support` and `Library/Logs`), are read-only and made
  anew for each command: their loose files (a clone or a hard link of each), their symbolic
  links, and one mount for each other folder. Erudi's folders are not in it at all, so neither
  another case (`.ERUDI`) nor a link leads there.

Those folders are resolved when the backend starts and at each command, and what was one of them
stays one until it stops, whatever becomes of the links that led there.

A home folder usually holds more files than a copy is worth, so its commands that write run on
it directly, each asking first, and there:

- what is inside your folders (`Documents`, `Desktop`…) can be created, changed, moved and
  deleted;
- **nothing can be created, changed, moved or deleted directly in a level**, nor can the folders
  directly in one be moved or deleted: `rm -rf Library` is refused whole, before anything in it
  is touched. A folder cannot be moved from one of them to another; a file can (10 MB at most),
  and is then copied, with a new date and without its tags. The model reads it, and that you can
  start a conversation in a folder inside it, where none of this holds;
- a level's folders have one name, with its exact case: read through a link, or in
  another case, they answer "Permission denied";
- a file directly in a level that is only online, or that can be neither cloned nor linked (a
  file of another account on Linux, an agent's home on another disk), cannot be read, nor can a
  folder that is only online: the model reads which.

Composing costs about 0.1 s per command for 320 folders (measured on an M-series laptop). Each
mounted folder takes one of the files the process may open: Erudi raises that limit when it is
too low (256 for a graphical macOS app), and refuses the command when the system does not let it.

## Every command runs on a copy first

A command never acts on the work folder directly (`backend/src/shell/cow.py`):

1. **The mirror.** The folder is mirrored into a folder of the home
   (`mirrors/<instance id>/`): an APFS clone of each entry on macOS (separate files, blocks
   shared until written, so not even a `touch` reaches the real file), hard links
   elsewhere (NTFS, ext4). bashkit mounts the mirror at `/workspace`.
2. **The command runs** on the mirror, bounded at 30 seconds (exit code 124 past it).
3. **Its effects are measured** by comparing the mirror with itself before the command,
   by identity (a file is its inode, a folder or a symbolic link the mirror's object for
   it; read with `lstat` on every system, never from a directory listing, which carries no
   inode on Windows), never by path: each original is kept, moved (a rename, a folder carrying its
   contents) or destroyed; anything else is new. On Linux, where a new folder may get the
   inode of one just deleted, the mirror's own folders carry an extended attribute
   (`user.erudi.mirror`), which a folder the command makes lacks; a volume that does not
   keep that attribute gets the fallback mode, below. A swap, a chain of renames, a case-only or
   a Unicode-normalisation rename are moves, never a delete and a create.
   A file written again with the bytes it already held (a `sed -i` that matches nothing) is
   not modified: it is compared by size, then by bytes, with your file as the command read it
   (`cow.without_identical_rewrites`), and yours stays, with its date. Other rights, or a file
   you save during the comparison, make it a change like any other; so does, on a hard-link
   mirror, a file that has another name (the rewrite takes one of them away). A new date given
   to such a file by the same command is dropped with it.
4. **The permissions decide** from those effects ([Permissions](permissions.md)): created
   files, and moves of what the agent itself created here, under `files.create`, your items
   moved or renamed under `files.move`, replaced content under
   `files.overwrite`, deleted files under `files.delete`, and a command that changed
   nothing under `files.read`.
5. **The effects are applied** to the work folder, all or nothing, in four journaled phases
   inside `.erudi-apply-<token>/` at the folder's root: prepare (a conflict check, the new
   content linked in, the journal committed with an `fsync`), detach the originals that
   move or go (deepest first), produce every final path (shallowest first, renames that
   never replace), then the Trash, last, each destroyed original from its original path
   when that path is free again, so *Put Back* / *Restore* returns it there. Every original
   is, at every instant, at exactly one place in the folder or in the Trash. Nothing of the
   folder is ever deleted with `rmtree`: an apply folder is removed entry by entry, and only
   when it holds nothing but what the apply made (the links of new content, an
   uncommitted journal, empty staging folders).
   A file the command rewrote is a new file: it gets the mode the command left, and the access
   list and the extended attributes (the Finder's tags) of the original it replaces, its folder
   renamed or not (`src/shell/attributes.py`; a failure there is one WARNING and never stops the
   apply). One rewritten and then renamed itself in the same command keeps none: nothing tells it
   from a new file. On Windows, only the entries set on the file itself are carried: the inherited
   ones come from its folder, and follow it.
6. **The mirror is emptied** after every command, applied or not, and its entries deleted
   in the background. Every step of 1, 3, 5 and 6 runs in a thread, so a large folder never
   holds the event loop (other answers, the Stop button); the effects are computed in
   O(n log n) of the folder's paths.

**Hard links and metadata.** On a hard-link mirror (Windows, Linux) a file of the mirror
is the real file: bashkit replaces the file on every content write (pinned by the tests),
so no content reaches it before the apply, but a `touch` or a `chmod` does, and so does a
write that keeps the file (embedded Python opening it for update): the card then says the
file's earlier content cannot be recovered, and it never goes to the Trash. When the
command is not applied (a card that waits or is refused, a change, a conflict, a Stop), every
original file gets its mode and date back, one the command also deleted or moved included.
After a Stop this happens once the stopped command returns, or at the quit if that comes
first, and never for a file a later command changed meanwhile. A crash of the backend loses
it: the stopped command's `chmod` or `touch` then stays, because putting the dates back at
the next start could undo what you changed since.

What can stop an apply:

- **The folder changed during the command** (you edited a file it moves, created a path it
  writes): nothing is applied, and the model reads that it may run the command again.
- **An error before the Trash phase** (a file in use on Windows) rolls back what was done,
  and the model reads that nothing was applied; a rollback that cannot finish leaves the
  journal, and the model reads that the next start completes the command.
- **An error in the Trash phase** (the Trash refuses an item): every rename and creation is
  already done, so the command counts as applied; the model reads which removed paths are
  not in the Trash yet, and the next start sends them there.
- **A crash** leaves the journal, and the next start finishes it (`recover`, below).
- **A Stop during the apply** waits for it: the apply and the record of what the agent
  created finish whole (a short, journaled step) before the answer ends, and the mirror is
  emptied only after.
- **A name starting with `.erudi-`** at the top of `/workspace` is Erudi's (the marker, the
  apply folders): a command that creates one is refused whole.

**What `recover` does at start** (`cow.recover`, `src/shell/startup.py`), on every work
folder of this instance, before the orphan sweep and before the mirror sweep:

- it looks only at a top-level folder named `.erudi-apply-` and 12 hexadecimal digits;
  anything else of that prefix is left in place and logged (a WARNING);
- with a journal, it checks every op first: an op `diff` makes (rename, mkdir, link, trash,
  meta, carry), on paths relative to the folder (no `..`, no absolute path or drive, no empty part),
  a staging path only inside this apply folder, a trash only from its staging; a journal
  that names anything else is left in place, untouched, and logged. Then it rolls the plan
  forward: each op is idempotent and checked by inode (a link too), and no op acts through a
  symbolic link inside the folder. An op that fails stops the roll-forward of that folder,
  logged; the rest waits for the next start;
- what you changed since the crash is yours. A file you saved anew stays: the former version goes
  to the Trash, and so does the agent's when it was not at its place yet. What you moved or
  deleted is not put back, and access rights or tags you set are not replaced. An original whose
  new place you took is left in the apply folder, neither replaced nor sent to the Trash, until
  that place is free; it is logged once, not at each command;
- without a journal (a crash before the commit), it removes the folder entry by entry when
  it holds only what phase 0 makes; otherwise it is left in place and logged;
- a folder whose recovery raises is one WARNING, and the other folders and the mirror sweep
  still run.

**Stop.** Stopping the answer while a command runs ends the answer at once. bashkit stops a
command only at its next step, so a running `sleep` goes on in the mirror until it ends or
reaches its 30-second limit; nothing it does is ever applied, and its mirror is deleted
when it returns (31 seconds at most). A quit does not wait for it: the next start deletes
the mirrors this instance left.

**Locked folders.** A folder of yours that nobody may write (mode 0555, or locked in the
Finder) keeps its lock in the mirror, so a command that writes in it fails there as it would
on the folder; one that moves it is not applied, and the model reads why. A folder that
cannot be read (or, on macOS, a file) cannot be mirrored: every command is refused, and the
model reads which entry it is and that only you can give the right to read it. A folder the
command itself locks is unlocked in the mirror to be measured. The apply never changes a
folder's permissions: a `chmod` on a folder has no effect, and the result says so. Nor does
it take from a file its owner's right to read it, since a file nobody can read would refuse
every later command; the right to write it can be taken, and given back. No lock
keeps a mirror from being deleted (`backend/src/utils/delete_tree.py`).

**A Trash that would keep nothing.** Windows deletes for good, without a word, what a Recycle
Bin that is turned off or too small cannot take. Erudi reads its settings first
(`trash.keeps`): a command that would delete or replace something there is not applied, in
every mode, and the model reads why.

**A file open in another program.** Windows keeps a file that a program such as Word has
open from being moved, replaced or deleted. A command that leaves it alone runs as usual,
its own mirror included. One that would touch it, or a folder that holds it, is not applied
at all and asks for no card: the model reads which file is open and that you can close it
(`cow.held_paths`). A mirror that cannot be emptied, whatever the reason, never fails an
answer: the next command gets a new one, and the old one is deleted later.

**No links on Windows.** There bashkit's `ln` would answer 0 and make an empty file; the
shell replaces it with a failure that tells the model to copy the file.

**The fallback mode.** On a volume with neither clones nor hard links (FAT, exFAT, some
network shares: a home that `ERUDI_HOME_DIR` puts on a USB drive or an SMB share, a
roaming profile), or, on Linux, without the extended attributes of a user, no mirror is
possible: the command runs on the folder itself, and Erudi
decides from its text before it runs (`backend/src/shell/fallback.py`), by a strict
allowlist. A command runs under `files.read` only when bashkit's analysis parses it whole
and every command in it is one that only reads (`ls`, `cat`, `head`, `tail`, `wc`, `grep`,
`stat`, `du`, `pwd` and a few others, `READ_ONLY_COMMANDS`; `find` is not one of them), with
no `<` or `>` anywhere in its text, quoted ones included (so no redirection of any kind, but
also a `grep '<div>'` follows the rules), no brace or glob character (`{`, `}`, `*`, `?`, `[`)
outside quotes (bash expands them after the check: `find . {-delete,-print}` or a file named
`-delete` matched by `-dele?e` would become an option), no function or alias definition, no
variable assignment, no command substitution, and a `cd` only to a literal relative path.
**Every write follows the rules**: anything else, a new file or folder included, falls under
`files.create`, `files.move`, `files.overwrite` and `files.delete` together, so a **Refuse** on any
of them refuses it, and the card says Erudi cannot foresee its effects. Once a command outside the proof ran in the answer (it may have defined a function
or an alias, or set `CDPATH`), and while an alias or `CDPATH` is set, no command is proven
any more: every one follows the rules until the answer ends or pauses on a card. A single command that only asks
for a change (`remember`, `note`, `forget`, `install-skill`) is the exception, unless a function,
an alias or a trap comes with it: its own rule decides. Where the
shell stands is bashkit's own state (`shell_state().cwd`), never what a `pwd` prints. A command that names a
`.erudi-` name at the folder's top is refused, like on a mirror; one that computed such a
name and made it there gets it sent to the Trash at once, and is told so. There is no
Trash for what a command deletes or overwrites itself, and Stop cannot hold back what it
already did: the card is the only protection. A read of a folder not created yet reads an
empty folder and creates nothing.

## Documents and images

What you attach to a conversation is **copied into its work folder** when the message is sent
(`attachments/`, `backend/src/domains/conversations/attachments.py`), whatever folder the
conversation works in; the folder you chose never receives it. The agent sees those copies at
`/erudi/attachments`, read-only (`src/shell/readonly.py`, the mount the
[memory](memory.md) uses), and `attachments` at the top of a work folder is hidden from it like
`notes`: no command can change them. How they are made, named, bounded and deleted:
[Conversations, "The copy a conversation keeps"](conversations.md#the-copy-a-conversation-keeps).

Two commands of the shell read what is no plain text (`src/shell/documents.py`), there, in the
work folder, in a folder of yours and in the scratch space alike. Both are reads: they fall under `files.read`,
run in place on a folder of yours, and reach nothing `cat` does not.

- **`doc <file> [range]`** prints the text of a PDF, Word, Excel, CSV, text or Markdown file, through the
  knowledge base's extractors. The range is in **pages** for a PDF, in **lines** for the others:
  `5`, `5-9`, `5-`. Only the pages asked for are read. Alone in its command it prints one part of
  at most 7 400 characters, then where it stopped and the command that goes on
  (`[pages 3-4 of 41. Go on with: doc "r.pdf" 5-]`); in a pipe or a redirection it prints the
  whole range, and says on the error output where it stopped if it did.
- **`look <image>`** shows an image again to a model that sees images, reduced like any image
  ([what the model reads of an image](conversations.md#what-the-model-reads-of-an-image)); four
  at most per command, one with a model that reads one image per request, which is told so. Its result keeps the image, and the request that follows carries it in a
  user message right after the results of the step (`middleware.show_images`): `mlx_vlm.server` reads the images of
  user messages alone, and `llama-server` leaves a tool result's to each model's template.
  The image counts in `/context` and stays until a summary absorbs it, like one you attach. With a
  model that sees no image the command says so, and the tool's description does not name it.

Given a bare name that is not where the shell stands, both look among the attachments
(`doc report.pdf`); given another path that does not exist, they name the attached file of that name.

**Bytes never reach the model.** An output that shows the bytes of a file that is no text (`cat`,
`head` or `sed` on a PDF, a Word file, an image, an archive) is replaced by one line that says what
the file is and which command reads it, or that none does: `[/erudi/attachments/r.pdf is a PDF. Its
bytes are not shown, nor is the rest of this output. To read it: doc /erudi/attachments/r.pdf, or
some of its pages: doc /erudi/attachments/r.pdf 5-9]`. The file is told by its content
(`documents.readable`), whatever its extension, and the output is looked at once the command
returned, on every way it runs: a pipe or a redirection still carries every byte. When the command
does not name the file (a loop, `find -exec`), the lines that hold such bytes are left out and
counted. A text in another encoding than UTF-8 is shown, and so is one that holds a few control
characters (an old DOS end of file, the backspaces of a progress bar), without them. An output that
is not the file's bytes (`find -print0`, `xxd`, a count) is shown the same way. Telling what a file is
never fails a command that ran: a word that is no path, or a file that cannot be opened, is passed
over.

A hostile or huge file is bounded: 100 MB for a document, 20 MB for an image, 20 seconds, and
[what its reading may take of the memory](knowledge_base.md#supported-formats). A PDF stops between two pages at that time and says
where; any other reader is interrupted 4 seconds later. Each one works in a thread of its own, two at
most in the app, interrupted by a Stop too. A scanned PDF has no text to print, and the command
says so.

## What the model reads

The command's output, its standard error after a `[stderr]` line, what the command changed,
then `[exit code N]`. What it changed is one line, `[changed in /workspace: created out/ (1 file);
moved a.txt -> out/a.txt]`, or `none` (`effects.changed_line`): what was applied to the folder,
never what the command attempted, 10 paths of each kind and 1,000 characters at most, then a
number. A name that could be read as the list itself is quoted, one with invisible characters
written in escapes. A command that deleted or
replaced something says that it is in the Trash, that you can put it back, and that the model
cannot. A command that ran without a copy (the fallback mode) and is no pure read says nothing
of its changes: they are not known. An
output longer than 8 000 characters keeps its first 6 000 and its last 2 000 with the number
left out between them, and loses more of its middle when the window is nearly full
([When the prompt no longer fits](conversations.md#when-the-prompt-no-longer-fits-the-context-window)).
On a later turn, a past command's result is sent as its light copy:
its first 800 and last 400 characters (`past_result_text`). When a command is refused or not
applied, the model reads why, in one sentence.

### A command called as a tool

`remember`, `note`, `forget`, `doc`, `look` and `install-skill` are commands of `bash`, and a small model
calls them as tools all the same: `remember {"title": "Sister", "detail": "Ines"}`. Such a call goes on
as the `bash` call it means, `remember Sister Ines`, its texts quoted
(`src/shell/called_as_tool.py`): the card, the rules, the step in the thread and the history hold
that call and no other. The order of the arguments does not matter, and each may have a few usual names
(`title` or `name`, `detail` or `content`, `page` or `range`). Any other name, two titles, or a memory that
is only an option (`-l`) makes no command: nothing runs, and the model reads which command to write, and
how to list what is kept. It is done only when the turn offers `bash` and no tool of that name: a tool another
server offers as `remember` stays that server's.

## Implementation

| Module | Role |
|---|---|
| `backend/src/domains/conversations/workdirs.py` | the work folders: path, lazy creation, marker, disposal, orphan sweep |
| `backend/src/shell/folders.py` | the folder you chose: which are refused, whether it is there, one command at a time |
| `backend/src/shell/reads.py` | the commands that run on it read-only |
| `backend/src/shell/compose.py` | your home folder mounted without what is Erudi's in it |
| `backend/src/shell/applies.py` | the record of the applies under way in it |
| `backend/src/shell/cow.py` | the mirror, the identity diff, the journaled apply, `recover` |
| `backend/src/shell/attributes.py` | the access list and the tags a rewritten file keeps |
| `backend/src/shell/documents.py` | `doc` and `look`, their bounds, the threads they read in |
| `backend/src/shell/readonly.py` | the read-only `/erudi`: the memory's folders, the skills and the attachments |
| `backend/src/shell/recorder.py` | the commands that ask for a change beside the files: the memory's, `install-skill` |
| `backend/src/shell/called_as_tool.py` | the `bash` command that a call of `remember`, `doc`… as a tool means |
| `backend/src/shell/places.py` | where a path of the shell is on the disk, for `doc`, `look` and `install-skill` |
| `backend/src/shell/session.py` | one bashkit instance per run, the mirror it runs on, Stop, the fallback mode |
| `backend/src/shell/effects.py` | effects to rule keys, the card's sentences, Auto mode's paths |
| `backend/src/shell/tool.py` | the `bash` tool and its permission step |
| `backend/src/shell/mirrors.py` | the mirrors' folder, background deletion, start sweep |
| `backend/src/shell/startup.py` | at start: `recover` on every work folder, then the mirror sweep |
| `backend/src/utils/delete_tree.py` | deleting a folder of Erudi's own for good, locked entries included |
| `backend/src/utils/trash.py` | the one door to the system's Trash (`send2trash`) |

The tests hold the copy-on-write to a corpus of cases (`tests/test_shell_cow.py`: 61 cases
on hard links, and on the APFS clone on macOS, each with its crash, rollback and conflict
sweeps), the turns and the permissions to real bashkit runs (`tests/test_shell_turns.py`,
`tests/test_shell_conversations.py`), and bashkit 0.25's behaviour the design relies on
(`tests/test_shell_bashkit.py`). A folder of yours has its own: what is refused
(`tests/test_shell_folders.py`), what a real folder holds (`tests/test_shell_folder_cow.py`,
and on Windows real online-only files made with the Cloud Files API,
`tests/test_shell_cloud.py`), whole turns in it (`tests/test_shell_chosen.py`), and Erudi's data out of
reach in your home folder, in every mode (`tests/test_shell_home.py`). The frozen backend's `--bashkit-probe` checks bashkit and
the Trash on every release and smoke build.
