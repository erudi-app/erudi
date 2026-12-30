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

from src.shell.cow import Effects

FILES_READ = "files.read"
FILES_CREATE = "files.create"
FILES_OVERWRITE = "files.overwrite"
FILES_DELETE = "files.delete"
# Strictest last: the key a card is filed under when several ask.
FILE_KEYS = (FILES_READ, FILES_CREATE, FILES_OVERWRITE, FILES_DELETE)

# Where a command runs, as the card names it. A conversation's work folder
# is the only place of 1.6.0's free conversations.
WHERE_CONVERSATION = "conversation"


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


def created_changes(effects: Effects, R0: dict, M1: dict) -> tuple:
    """How a command applied changes the files the agent created in this
    conversation (Auto mode's scope): the paths that now hold the agent's
    own content (``add``: what it created, every path inside, and what it
    replaced), the paths gone (``remove``: deleted, with what they held),
    and the moves (``moves``: a created path follows its object)."""
    new_roots = {*effects.created, *effects.modified, *(p for p, _by in effects.overwritten)}
    new_roots |= {dst for _carrier, dst in effects.linked}
    add = {q for q in M1 for root in new_roots if q == root or q.startswith(root + "/")}
    gone = [*effects.deleted, *effects.unlinked]
    remove = {p for p in R0 for root in gone if p == root or p.startswith(root + "/")}
    return frozenset(add), frozenset(remove | set(gone)), tuple(effects.moved)


# What the user names in a message: a quoted or backticked span, or a word
# that looks like a file name (a dot and an extension) or a path (a slash).
_QUOTED = re.compile(r"[`\"“”«»']([^`\"“”«»'\n]{1,200})[`\"“”«»']")
_WORD = re.compile(r"[^\s`\"“”«»'(),;:!?\[\]{}<>]+")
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
        modified = sorted({*e.modified, *e.inplace_writes})
        if modified:
            out.append(_one_or_many(modified, "modified_file", "modified_many"))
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
# frontend/src/utils/shellExplain.test.js hold both sides to this list).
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
        "created_many",
        "moved_many",
        "linked",
        "metadata",
    }
)
