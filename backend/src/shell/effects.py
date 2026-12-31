"""What a shell command's effects mean for the permissions (#541, #902).

The shell's calls are decided from what they DO, measured on the mirror
(``src.shell.cow.Effects``), never from the command's text:

* each effect falls under one of the five file rule keys (``keys_of``):
  ``files.read`` (nothing changed), ``files.create`` (new files and folders,
  new hard links, a ``touch``/``chmod``, and the moves of what the agent
  itself created in this conversation), ``files.move`` (an item of the user's
  moved or renamed, a folder with what it holds),
  ``files.overwrite`` (a file's content replaced: ``sed -i``, ``>``, ``cp``
  over it, ``mv`` over it) and ``files.delete`` (removed). With the default
  rules (read and create Allow; move, overwrite and delete Ask) a card shows
  only when something of the user's moves, or something goes to the Trash;
* the card's sentences (``sentences_of``) are built here, deterministically,
  one template key per effect (``permissions:explain.shell.<key>``), with the
  paths whole (beyond one, a count), where they happen, and what happens to
  what is lost (the Trash). A folder deleted or replaced names the user's
  files lost with it (``NAMED_FILES`` at most). No model writes them;
* what the model reads of the effects once they are applied
  (``changed_line``, ``IN_THE_TRASH``);
* Auto mode's paths (``auto_paths``): what the asking effects touch, which
  Auto lets run without a card only when every one is a file the agent
  created in this conversation or one the user named (``named_paths``).

In the fallback mode (no mirror is possible: ``src.shell.fallback``) the
effects are unknown before the command runs: the call falls under create,
move, overwrite and delete, and the card says Erudi cannot foresee them, and
that the command could download files when some of the folder's may be only
online (``may_download``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, Optional

from src.memory.shelf import MEMORY_CONVERSATION, MEMORY_GLOBAL
from src.skills.shelf import SKILL_INSTALL
from src.shell.cow import Effects, _descendants

FILES_READ = "files.read"
FILES_CREATE = "files.create"
FILES_MOVE = "files.move"
FILES_OVERWRITE = "files.overwrite"
FILES_DELETE = "files.delete"
# Strictest last: the key a card is filed under when several ask, among the
# file keys and the ones of what a command asks for beside its files
# (``src.shell.recorder``).
SEVERITY = (
    FILES_READ,
    FILES_CREATE,
    MEMORY_CONVERSATION,
    FILES_MOVE,
    MEMORY_GLOBAL,
    FILES_OVERWRITE,
    FILES_DELETE,
    SKILL_INSTALL,
)

# Where a command runs, as the card names it: the conversation's own work
# folder, or the folder the user chose, named.
WHERE_CONVERSATION = "conversation"
WHERE_FOLDER = "folder"


@dataclass(frozen=True)
class ShellEffects:
    """A command's effects as the permissions read them: the measured ones,
    or ``unknown`` (the fallback mode, before the command runs), or a
    fallback command proven harmless (``safe``: ``files.read`` or
    ``files.create``)."""

    measured: Optional[Effects] = None
    unknown: bool = False
    safe: Optional[str] = None
    # Each folder deleted or replaced, with the files lost with it (links
    # included): the card counts them and names the user's.
    folders_lost: tuple = ()
    # Every path lost with a destroyed or replaced folder: what Auto mode
    # must find in its scope too.
    subtree: tuple = ()
    # Each folder the command moved: its former path, the files it held and
    # every path under it (``moved_folders``).
    moved_folders: tuple = ()
    # The paths that are the agent's own, created in this conversation and
    # still its version (``tool._still_the_agents``).
    agents: frozenset = frozenset()
    # An ``unknown`` command's folder holds files that are only online, or may.
    downloads: bool = False

    def moves(self) -> tuple:
        """``(the user's, the agent's)`` moves, each ``(from, to)``: a folder
        is the agent's only when everything it held is."""
        held = {src: paths for src, _files, paths in self.moved_folders}
        users, agents = [], []
        for src, dst in (self.measured or Effects()).moved:
            own = src in self.agents and all(p in self.agents for p in held.get(src, ()))
            (agents if own else users).append((src, dst))
        return users, agents


def keys_of(effects: ShellEffects) -> dict:
    """The rule keys a command falls under, each with the paths its effects
    touch under it (empty for ``files.read``)."""
    if effects.unknown:
        return {FILES_CREATE: [], FILES_MOVE: [], FILES_OVERWRITE: [], FILES_DELETE: []}
    if effects.safe is not None:
        return {effects.safe: []}
    e = effects.measured or Effects()
    keys: dict = {}
    users, agents = effects.moves()
    create = [
        *e.created,
        *(path for pair in agents for path in pair),
        *(dst for _carrier, dst in e.linked),
        *e.metadata_only,
    ]
    overwrite = [*e.modified, *(path for path, _by in e.overwritten), *e.inplace_writes]
    delete = [*e.deleted, *e.unlinked]
    for key, paths in (
        (FILES_CREATE, create),
        (FILES_MOVE, [path for pair in users for path in pair]),
        (FILES_OVERWRITE, overwrite),
        (FILES_DELETE, delete),
    ):
        if paths:
            keys[key] = sorted(set(paths))
    return keys or {FILES_READ: []}


def strictest(keys: Iterable[str]) -> str:
    """The key a card is filed under: the most severe of ``keys``."""
    ranked = [k for k in SEVERITY if k in set(keys)]
    return ranked[-1] if ranked else FILES_READ


def auto_paths(effects: ShellEffects, asking_keys: Iterable[str]) -> Optional[frozenset]:
    """The paths the asking effects touch, for Auto mode -- a destroyed,
    replaced or moved folder with everything it held, and a moved item by
    where it was, never by where it goes; None when they cannot be known
    (the fallback mode) or touch no path (a read)."""
    if effects.unknown or effects.safe is not None:
        return None
    asking = set(asking_keys)
    keys = keys_of(effects)
    paths = {p for key in asking - {FILES_MOVE} for p in keys.get(key, [])}
    if FILES_MOVE in asking:
        held = {src: under for src, _files, under in effects.moved_folders}
        for src, _dst in effects.moves()[0]:
            paths |= {src, *held.get(src, ())}
    if asking & {FILES_OVERWRITE, FILES_DELETE}:
        paths |= set(effects.subtree)
    return frozenset(paths) or None


def destroyed_subtree(effects: Effects, R0: dict, lost) -> tuple:
    """Every path lost with a folder the command destroyed or replaced (Auto
    mode checks each one). ``lost`` (``Plan.lost``) leaves out what the
    command moved elsewhere first. O(n log n)."""
    paths = sorted(R0)
    roots = [*effects.deleted, *effects.modified, *(p for p, _by in effects.overwritten)]
    return tuple(sorted({q for root in roots for q in _descendants(paths, root) if q in lost}))


def folders_lost(effects: Effects, R0: dict, lost) -> tuple:
    """Each folder the command deletes or replaces, with its files that are
    lost (``lost`` as in ``destroyed_subtree``): what it moved elsewhere
    first is not. O(n log n)."""
    paths = sorted(R0)
    roots = (*effects.deleted, *effects.modified, *(p for p, _by in effects.overwritten))
    return tuple(
        (root, tuple(q for q in _descendants(paths, root) if q in lost and R0[q].kind != "d"))
        for root in roots
        if root in R0 and R0[root].kind == "d"
    )


# Files the systems write by themselves in a folder someone only opens: never
# the user's own, so no card names them and an approval holds without them.
# Nothing else is exempt.
_SYSTEM_FILES = frozenset({".ds_store", "thumbs.db", "desktop.ini"})


def written_by_the_system(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.casefold() in _SYSTEM_FILES or name.startswith("._")


def files_asked(effects: ShellEffects, asking: Iterable[str]) -> list:
    """The files a card asks about without the command naming them: those its
    folders take along (a deleted folder is under delete, one replaced under
    overwrite), but the system's. An approval covers no other."""
    asking, deleted = set(asking), set((effects.measured or Effects()).deleted)
    return sorted(
        path
        for root, files in effects.folders_lost
        if (FILES_DELETE if root in deleted else FILES_OVERWRITE) in asking
        for path in files
        if not written_by_the_system(path)
    )


def moved_folders(effects: Effects, R0: dict) -> tuple:
    """For each folder moved: its former path, how many files it held, and
    every path under it. O(n log n)."""
    paths = sorted(R0)
    out = []
    for src, _dst in effects.moved:
        if src in R0 and R0[src].kind == "d":
            under = tuple(_descendants(paths, src))
            out.append((src, sum(1 for q in under if R0[q].kind == "f"), under))
    return tuple(out)


def created_changes(effects: Effects, R0: dict, new_paths, agents=frozenset()) -> tuple:
    """How a command applied changes the files the agent created in this
    conversation (Auto mode's scope): the paths that now hold new content
    (``add``: ``new_paths``, the objects the command itself wrote, which
    ``cow.diff`` tells apart from the originals; never an object of the
    user's moved into a created folder, renamed onto an agent path or put in
    place of one), the paths whose object is gone (``remove``: deleted,
    replaced or unlinked, with what they held), and the moves (``moves``: a
    created path follows its object, an original only ever its own scope).
    A new object at a path the folder already held joins only when that
    path was the agent's (``agents``, the created paths still the agent's
    version): a file of the user's that a command rewrites stays theirs.
    O(n log n)."""
    gone = {
        *effects.deleted,
        *effects.unlinked,
        *effects.modified,
        *(p for p, _by in effects.overwritten),
    }
    r0 = sorted(R0)
    remove = set(gone)
    for root in gone:
        remove.update(_descendants(r0, root))
    add = frozenset(q for q in new_paths if q not in R0 or q in agents)
    return add, frozenset(remove), tuple(effects.moved)


def _ancestors(path: str):
    while "/" in path:
        path = path.rsplit("/", 1)[0]
        yield path


def apply_created_changes(current: dict, add: dict, remove, moves) -> dict:
    """The agent-created set (path -> identity of the agent's version) after
    an applied command: ``remove`` first (each path with what it held),
    then every created path under a moved one follows it, then ``add``.
    O(n x depth)."""
    removed = set(remove)
    after = {
        p: ident
        for p, ident in current.items()
        if p not in removed and not any(a in removed for a in _ancestors(p))
    }
    # A path follows the deepest of its own move and its folders' moves
    # (a child moved out of a moved folder has its own).
    by_src = dict(moves)
    if by_src:
        moved = {}
        for p, ident in after.items():
            target = by_src.get(p)
            if target is None:
                for a in _ancestors(p):
                    if a in by_src:
                        target = by_src[a] + p[len(a) :]
                        break
            moved[target if target is not None else p] = ident
        after = moved
    after.update(add)
    return after


# What the user names in a message: a quoted or backticked span, or a word
# that looks like a file name (a dot and an extension) or a path (a slash).
_QUOTED = re.compile(r"[`\"“”«»]([^`\"“”«»\n]{1,200})[`\"“”«»]")
_WORD = re.compile(r"[^\s`\"“”«»'(),;:!?\[\]{}<>]+")
# The markers the stored questions carry for what is attached
# (``[image_path:...]``, ``[file_path:...]``): no words of the user's.
_MARKER = re.compile(r"\[(?:image|file)_path:[^\]]*\]")
_FILE_LIKE = re.compile(r"(?:/|\.[A-Za-z0-9]{1,10}$)")


def _normalized(token: str) -> str:
    token = token.strip().rstrip(".")
    for prefix in ("/workspace/", "./"):
        if token.startswith(prefix):
            token = token[len(prefix) :]
    return token.strip("/")


def named_paths(texts: Iterable[str]) -> frozenset:
    """The paths the user named in ``texts`` (their messages): quoted or
    backticked spans, and words that look like a file name or a path,
    relative to the work folder. Deterministic; a name the user only
    describes ("the archives folder") is not one."""
    found = set()
    for text in texts:
        if not isinstance(text, str):
            continue
        text = _MARKER.sub(" ", text)
        for span in _QUOTED.findall(text):
            if span.strip():
                found.add(_normalized(span))
        # A quoted span is one name: its words are not names of their own.
        for word in _WORD.findall(_QUOTED.sub(" ", text)):
            if _FILE_LIKE.search(word.rstrip(".")):
                found.add(_normalized(word))
    return frozenset(p for p in found if p and ".." not in p.split("/"))


def _one_or_many(paths: list, one_key: str, many_key: str, **one_params) -> dict:
    if len(paths) == 1:
        return {"key": one_key, "params": {"name": paths[0], **one_params}}
    return {"key": many_key, "params": {"count": len(paths)}}


def _moved(moves: list, effects: ShellEffects) -> list:
    """The sentence of ``moves``: one item by its name, several by their
    count; a folder is one item, said with the files it takes along."""
    if not moves:
        return []
    files = {src: count for src, count, _under in effects.moved_folders}
    if len(moves) == 1:
        src, dst = moves[0]
        if src in files:
            params = {"name": src, "to": dst, "count": files[src]}
            return [{"key": "moved_folder", "params": params}]
        return [{"key": "moved_one", "params": {"name": src, "to": dst}}]
    if any(src in files for src, _dst in moves):
        total = sum(files.get(src, 1) for src, _dst in moves)
        return [{"key": "moved_items", "params": {"count": len(moves), "files": total}}]
    return [{"key": "moved_many", "params": {"count": len(moves)}}]


# How many of the user's files a card names, of those a folder takes along.
NAMED_FILES = 5


def _users_files(effects: ShellEffects, roots) -> list:
    """The sentence naming the user's files lost with the folders ``roots``,
    right after the one that says those go: what the agent created here, still
    its version, is not theirs. The visible ones first, the least deep first."""
    found = []
    for root, files in effects.folders_lost:
        if root not in roots:
            continue
        for path in files:
            if path not in effects.agents and not written_by_the_system(path):
                inside = path[len(root) + 1 :].split("/")
                hidden = any(part.startswith(".") for part in inside)
                found.append((hidden, len(inside), path))
    if not found:
        return []
    names = [quoted_if_unclear(path) for _hidden, _depth, path in sorted(found)[:NAMED_FILES]]
    params = {"names": ", ".join(names)}
    more = len(found) - NAMED_FILES
    if more <= 0:
        return [{"key": "users_files", "params": params}]
    return [{"key": "users_files_more", "params": {**params, "count": more}}]


def sentences_of(effects: ShellEffects, asking_keys: Iterable[str]) -> list:
    """The card's sentences, one per kind of effect under an asking key,
    most destructive first: ``{"key", "params"}`` each, the template key
    under ``permissions:explain.shell``; every sentence takes ``where`` too
    (filled by the interface from ``where.<place>``)."""
    asking = set(asking_keys)
    if effects.unknown:
        keys = ["unknown", "may_download"] if effects.downloads else ["unknown"]
        return [{"key": key, "params": {}} for key in keys]
    if effects.safe is not None:
        return [{"key": "read" if effects.safe == FILES_READ else "created_unknown", "params": {}}]
    e = effects.measured or Effects()
    users, agents = effects.moves()
    out = []
    folders = {root: len(files) for root, files in effects.folders_lost}
    if FILES_DELETE in asking:
        if len(e.deleted) == 1 and e.deleted[0] in folders:
            out.append(
                {
                    "key": "deleted_folder",
                    "params": {"name": e.deleted[0], "count": folders[e.deleted[0]]},
                }
            )
        elif len(e.deleted) == 1:
            out.append({"key": "deleted_file", "params": {"name": e.deleted[0]}})
        elif e.deleted:
            all_files = not any(p in folders for p in e.deleted)
            out.append(
                {
                    "key": "deleted_files" if all_files else "deleted_items",
                    "params": {"count": len(e.deleted)},
                }
            )
        out.extend(_users_files(effects, e.deleted))
        if e.unlinked:
            out.append({"key": "unlinked", "params": {"count": len(e.unlinked)}})
    if FILES_OVERWRITE in asking:
        replaced = [p for p in e.modified if p in folders]
        rewritten = sorted(p for p in e.modified if p not in folders)
        if len(replaced) == 1:
            params = {"name": replaced[0], "count": folders[replaced[0]]}
            out.append({"key": "replaced_folder", "params": params})
        elif replaced:
            out.append({"key": "replaced_folders", "params": {"count": len(replaced)}})
        out.extend(_users_files(effects, replaced))
        if e.overwritten:
            if len(e.overwritten) == 1:
                path, by = e.overwritten[0]
                out.append({"key": "overwritten", "params": {"name": path, "by": by}})
            else:
                out.append({"key": "overwritten_many", "params": {"count": len(e.overwritten)}})
            out.extend(_users_files(effects, [p for p, _by in e.overwritten]))
        if rewritten:
            out.append(_one_or_many(rewritten, "modified_file", "modified_many"))
        if e.inplace_writes:
            # A hard-link mirror shares the file: such a write reached it
            # before any decision, and its previous content is gone.
            out.append({"key": "modified_in_place", "params": {"count": len(e.inplace_writes)}})
    if FILES_MOVE in asking:
        out.extend(_moved(users, effects))
    if FILES_CREATE in asking:
        if e.created:
            out.append(_one_or_many(e.created, "created_file", "created_many"))
        out.extend(_moved(agents, effects))
        if e.linked:
            out.append({"key": "linked", "params": {"count": len(e.linked)}})
        if e.metadata_only:
            out.append({"key": "metadata", "params": {"count": len(e.metadata_only)}})
    if not out:
        out.append({"key": "read", "params": {}})
    return out


# What the model reads of an applied command that sent something to the Trash.
IN_THE_TRASH = (
    "Note: what this command deleted or replaced is in the Trash of the user's computer. The "
    "user can put it back from there; you cannot."
)
# How many paths of a kind of change the model reads, and how long the names of
# all of them may get: a small window holds few deep paths.
CHANGED_NAMES = 10
CHANGED_CHARS = 1000


def quoted_if_unclear(name: str) -> str:
    """``name`` as it is written in a list of names. One that could be read as
    the list itself (a comma, "and 5 more", "(3 files)") is quoted; one that
    holds what shows nothing or turns the line around (a line break, a
    direction mark, a byte that is no character) is written in escapes."""
    unclear = re.search(r'[,;"\[\]()]| and | -> ', name) or name == "none" or name != name.strip()
    if name.isprintable() and not unclear:
        return name
    return json.dumps(name, ensure_ascii=not name.isprintable())


def _path_name(path: str, nodes: dict) -> str:
    """A path as the model reads it: a folder ends with a slash."""
    return quoted_if_unclear(path + "/" if path in nodes and nodes[path].kind == "d" else path)


def _with_files(path: str, nodes: dict) -> str:
    """A created or deleted folder with how many files it holds."""
    name = _path_name(path, nodes)
    if path not in nodes or nodes[path].kind != "d":
        return name
    count = sum(1 for p, n in nodes.items() if n.kind != "d" and p.startswith(path + "/"))
    return f"{name} ({count} file{'' if count == 1 else 's'})"


def _folders_of(path: str) -> list:
    parts = path.split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts))]


def changed_line(effects: Effects, R0: dict, M1: dict) -> str:
    """What an applied command changed, for the model: the paths of the work
    folder (``/workspace``), whole, ``CHANGED_NAMES`` of each kind and
    ``CHANGED_CHARS`` in all at most, then their number; or ``none``. ``R0`` and ``M1``: the folder before and after."""
    e = effects
    moved = {source for source, _target in e.moved}
    # What left a folder before it was deleted was not deleted with it.
    gone = {p: node for p, node in R0.items() if not moved & {p, *_folders_of(p)}}
    kinds = (
        ("created", [*e.created, *(q for _c, q in e.linked)], lambda p: _with_files(p, M1)),
        (
            "changed",
            [*e.modified, *(p for p, _by in e.overwritten), *e.inplace_writes],
            lambda p: _path_name(p, M1),
        ),
        ("deleted", [*e.deleted, *e.unlinked], lambda p: _with_files(p, gone)),
        ("moved", e.moved, lambda m: f"{_path_name(m[0], R0)} -> {_path_name(m[1], M1)}"),
        ("date or rights changed", e.metadata_only, lambda p: _path_name(p, M1)),
    )
    parts = []
    room = CHANGED_CHARS
    for word, items, written in kinds:
        if not items:
            continue
        names = []
        for item in items[:CHANGED_NAMES]:
            name = written(item)
            if len(name) > room:
                break
            room -= len(name)
            names.append(name)
        more = len(items) - len(names)
        if not names:
            parts.append(f"{word} {more} path{'' if more == 1 else 's'}")
        else:
            parts.append(f"{word} {', '.join(names)}" + (f" and {more} more" if more else ""))
    return f"[changed in /workspace: {'; '.join(parts) or 'none'}]"


# Every template key ``sentences_of`` can return (the interface carries one
# template per key in every language: tests/test_shell_effects.py and
# frontend/src/utils/shellSentences.test.js hold both sides to this list).
SENTENCE_KEYS = (
    "deleted_file",
    "deleted_folder",
    "deleted_files",
    "deleted_items",
    "users_files",
    "users_files_more",
    "unlinked",
    "overwritten",
    "overwritten_many",
    "modified_file",
    "modified_many",
    "replaced_folder",
    "replaced_folders",
    "modified_in_place",
    "created_file",
    "created_many",
    "created_unknown",
    "moved_one",
    "moved_folder",
    "moved_many",
    "moved_items",
    "linked",
    "metadata",
    "read",
    "unknown",
    "may_download",
)
# The keys whose sentence takes a ``count`` (a plural form in every language).
COUNTED_KEYS = frozenset(
    {
        "deleted_folder",
        "deleted_files",
        "deleted_items",
        "users_files_more",
        "unlinked",
        "overwritten_many",
        "modified_many",
        "replaced_folder",
        "replaced_folders",
        "modified_in_place",
        "created_many",
        "moved_folder",
        "moved_many",
        "moved_items",
        "linked",
        "metadata",
    }
)
