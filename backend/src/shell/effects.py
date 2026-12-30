"""What a shell command's effects mean for the permissions (#541, #902).

The shell's calls are decided from what they DO, measured on the mirror
(``src.shell.cow.Effects``), never from the command's text:

* each effect falls under one of the four file rule keys (``keys_of``):
  ``files.read`` (nothing changed), ``files.create`` (new files and folders,
  moves and renames, new hard links, a ``touch``/``chmod``),
  ``files.overwrite`` (a file's content replaced: ``sed -i``, ``>``, ``cp``
  over it, ``mv`` over it) and ``files.delete`` (removed). With the default
  rules (read and create Allow, overwrite and delete Ask) a card shows only
  when something goes to the Trash; moves and renames never ask;
* the card's sentences (``sentences_of``) are built here, deterministically,
  one template key per effect (``permissions:explain.shell.<key>``), with the
  paths whole (beyond one, a count), where they happen, and what happens to
  what is lost (the Trash). No model writes them;
* Auto mode's paths (``auto_paths``): what the asking effects touch, which
  Auto lets run without a card only when every one is a file the agent
  created in this conversation or one the user named (``named_paths``).

In the fallback mode (no mirror is possible: ``src.shell.fallback``) the
effects are unknown before the command runs: the call falls under
overwrite and delete, and the card says Erudi cannot foresee them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

from src.shell.cow import Effects, _descendants

FILES_READ = "files.read"
FILES_CREATE = "files.create"
FILES_OVERWRITE = "files.overwrite"
FILES_DELETE = "files.delete"
# Strictest last: the key a card is filed under when several ask.
FILE_KEYS = (FILES_READ, FILES_CREATE, FILES_OVERWRITE, FILES_DELETE)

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
    # Files inside each destroyed folder, for the card ("and its 42 files").
    folder_files: tuple = ()
    # Every path the folder held under a destroyed or replaced folder: what
    # Auto mode must find in its scope too.
    subtree: tuple = ()


def keys_of(effects: ShellEffects) -> dict:
    """The rule keys a command falls under, each with the paths its effects
    touch under it (empty for ``files.read``)."""
    if effects.unknown:
        return {FILES_OVERWRITE: [], FILES_DELETE: []}
    if effects.safe is not None:
        return {effects.safe: []}
    e = effects.measured or Effects()
    keys: dict = {}
    create = [
        *e.created,
        *(dst for _src, dst in e.moved),
        *(src for src, _dst in e.moved),
        *(dst for _carrier, dst in e.linked),
        *e.metadata_only,
    ]
    overwrite = [*e.modified, *(path for path, _by in e.overwritten), *e.inplace_writes]
    delete = [*e.deleted, *e.unlinked]
    for key, paths in (
        (FILES_CREATE, create),
        (FILES_OVERWRITE, overwrite),
        (FILES_DELETE, delete),
    ):
        if paths:
            keys[key] = sorted(set(paths))
    return keys or {FILES_READ: []}


def strictest(keys: Iterable[str]) -> str:
    """The key a card is filed under: the most severe of ``keys``."""
    ranked = [k for k in FILE_KEYS if k in set(keys)]
    return ranked[-1] if ranked else FILES_READ


def auto_paths(effects: ShellEffects, asking_keys: Iterable[str]) -> Optional[frozenset]:
    """The paths the asking effects touch, for Auto mode -- a destroyed or
    replaced folder with everything it held; None when they cannot be known
    (the fallback mode) or touch no path (a read)."""
    if effects.unknown or effects.safe is not None:
        return None
    asking = set(asking_keys)
    keys = keys_of(effects)
    paths = {p for key in asking for p in keys.get(key, [])}
    if asking & {FILES_OVERWRITE, FILES_DELETE}:
        paths |= set(effects.subtree)
    return frozenset(paths) or None


def destroyed_subtree(effects: Effects, R0: dict) -> tuple:
    """Every path the folder held under what the command destroyed or
    replaced (Auto mode checks each one). O(n log n)."""
    paths = sorted(R0)
    roots = [*effects.deleted, *effects.modified, *(p for p, _by in effects.overwritten)]
    return tuple(sorted({q for root in roots for q in _descendants(paths, root)}))


def folder_file_counts(effects: Effects, R0: dict) -> tuple:
    """For each destroyed folder, the files it held (the card counts them)."""
    paths = sorted(R0)
    out = []
    for path in effects.deleted:
        node = R0.get(path)
        if node is not None and node.kind == "d":
            out.append((path, sum(1 for q in _descendants(paths, path) if R0[q].kind == "f")))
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
# The image markers the stored questions carry (``[image_path:...]``).
_IMAGE_MARKER = re.compile(r"\[image_path:[^\]]*\]")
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
        text = _IMAGE_MARKER.sub(" ", text)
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


def sentences_of(effects: ShellEffects, asking_keys: Iterable[str]) -> list:
    """The card's sentences, one per kind of effect under an asking key,
    most destructive first: ``{"key", "params"}`` each, the template key
    under ``permissions:explain.shell``; every sentence takes ``where`` too
    (filled by the interface from ``where.<place>``)."""
    asking = set(asking_keys)
    if effects.unknown:
        return [{"key": "unknown", "params": {}}]
    if effects.safe is not None:
        return [{"key": "read" if effects.safe == FILES_READ else "created_unknown", "params": {}}]
    e = effects.measured or Effects()
    out = []
    if FILES_DELETE in asking:
        folders = dict(effects.folder_files)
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
        if e.unlinked:
            out.append({"key": "unlinked", "params": {"count": len(e.unlinked)}})
    if FILES_OVERWRITE in asking:
        if e.overwritten:
            if len(e.overwritten) == 1:
                path, by = e.overwritten[0]
                out.append({"key": "overwritten", "params": {"name": path, "by": by}})
            else:
                out.append({"key": "overwritten_many", "params": {"count": len(e.overwritten)}})
        if e.modified:
            out.append(_one_or_many(sorted(e.modified), "modified_file", "modified_many"))
        if e.inplace_writes:
            # A hard-link mirror shares the file: such a write reached it
            # before any decision, and its previous content is gone.
            out.append({"key": "modified_in_place", "params": {"count": len(e.inplace_writes)}})
    if FILES_CREATE in asking:
        if e.created:
            out.append(_one_or_many(e.created, "created_file", "created_many"))
        if len(e.moved) == 1:
            src, dst = e.moved[0]
            out.append({"key": "moved_one", "params": {"name": src, "to": dst}})
        elif e.moved:
            out.append({"key": "moved_many", "params": {"count": len(e.moved)}})
        if e.linked:
            out.append({"key": "linked", "params": {"count": len(e.linked)}})
        if e.metadata_only:
            out.append({"key": "metadata", "params": {"count": len(e.metadata_only)}})
    if not out:
        out.append({"key": "read", "params": {}})
    return out


# Every template key ``sentences_of`` can return (the interface carries one
# template per key in every language: tests/test_shell_effects.py and
# frontend/src/utils/shellSentences.test.js hold both sides to this list).
SENTENCE_KEYS = (
    "deleted_file",
    "deleted_folder",
    "deleted_files",
    "deleted_items",
    "unlinked",
    "overwritten",
    "overwritten_many",
    "modified_file",
    "modified_many",
    "modified_in_place",
    "created_file",
    "created_many",
    "created_unknown",
    "moved_one",
    "moved_many",
    "linked",
    "metadata",
    "read",
    "unknown",
)
# The keys whose sentence takes a ``count`` (a plural form in every language).
COUNTED_KEYS = frozenset(
    {
        "deleted_folder",
        "deleted_files",
        "deleted_items",
        "unlinked",
        "overwritten_many",
        "modified_many",
        "modified_in_place",
        "created_many",
        "moved_many",
        "linked",
        "metadata",
    }
)
