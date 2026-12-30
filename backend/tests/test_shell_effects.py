"""What a shell command's measured effects mean for the permissions
(``src.shell.effects``), the shell's light copy, and the fallback mode's
classifier (``src.shell.fallback``).

Pure: effects are built by hand, the fallback cases are analysed by
bashkit's own ``analyze`` (nothing runs).
"""

from __future__ import annotations

import pytest

from src.agents.tools import (
    PAST_SHELL_HEAD_CHARS,
    PAST_SHELL_TAIL_CHARS,
    past_result_text,
)
from src.shell.cow import Effects
from src.shell.effects import (
    COUNTED_KEYS,
    FILES_CREATE,
    FILES_MOVE,
    FILES_DELETE,
    FILES_OVERWRITE,
    FILES_READ,
    SENTENCE_KEYS,
    ShellEffects,
    auto_paths,
    changed_line,
    created_changes,
    keys_of,
    named_paths,
    sentences_of,
    strictest,
)
from src.shell.fallback import RESERVED, classify
from src.shell.session import cap_output

ALL_KEYS = [FILES_READ, FILES_CREATE, FILES_MOVE, FILES_OVERWRITE, FILES_DELETE]


def _m(**kw):
    return ShellEffects(measured=Effects(**kw))


def _mv(moved, agents=(), held=None, files=None):
    """Moves, with what each moved folder holds and what the agent created."""
    return ShellEffects(
        measured=Effects(moved=moved),
        moved_folders=tuple(
            (src, (files or {}).get(src, len(paths)), tuple(paths))
            for src, paths in (held or {}).items()
        ),
        agents=frozenset(agents),
    )


# ------------------------------------------------------------ rule keys


@pytest.mark.parametrize(
    "effects, keys",
    [
        (_m(), {FILES_READ}),
        (_m(created=["a"]), {FILES_CREATE}),
        (_m(moved=[("a", "b")]), {FILES_MOVE}),
        # An item the agent created moves like it is created.
        (_mv([("a", "b")], agents={"a"}), {FILES_CREATE}),
        (_mv([("a", "b"), ("mine", "c")], agents={"a"}), {FILES_CREATE, FILES_MOVE}),
        # A folder of the agent's that holds something of the user's is theirs to keep still.
        (_mv([("box", "b")], agents={"box"}, held={"box": ("box/thesis.txt",)}), {FILES_MOVE}),
        (
            _mv([("box", "b")], agents={"box", "box/x"}, held={"box": ("box/x",)}),
            {FILES_CREATE},
        ),
        (_m(linked=[("a", "b")]), {FILES_CREATE}),
        (_m(metadata_only=["a"]), {FILES_CREATE}),
        (_m(modified=["a"], trashed=["a"]), {FILES_OVERWRITE}),
        (
            _m(overwritten=[("b", "a")], moved=[("a", "b")], trashed=["b"]),
            {FILES_MOVE, FILES_OVERWRITE},
        ),
        (_m(inplace_writes=["a"]), {FILES_OVERWRITE}),
        (_m(deleted=["a"], trashed=["a"]), {FILES_DELETE}),
        (_m(unlinked=["a"], trashed=["a"]), {FILES_DELETE}),
        (
            ShellEffects(unknown=True),
            {FILES_CREATE, FILES_MOVE, FILES_OVERWRITE, FILES_DELETE},
        ),
        (ShellEffects(safe=FILES_CREATE), {FILES_CREATE}),
    ],
)
def test_each_effect_falls_under_its_key(effects, keys):
    assert set(keys_of(effects)) == keys


def test_the_card_is_filed_under_the_strictest_key():
    assert strictest([FILES_CREATE, FILES_DELETE, FILES_OVERWRITE]) == FILES_DELETE
    assert strictest([FILES_OVERWRITE, FILES_READ]) == FILES_OVERWRITE
    assert strictest([FILES_MOVE, FILES_CREATE]) == FILES_MOVE
    assert strictest([FILES_MOVE, FILES_OVERWRITE]) == FILES_OVERWRITE


def test_auto_reads_what_a_move_takes_along_never_where_it_goes():
    # "Move photos into 2024": the user named the item, not its new place.
    effects = _mv([("photos", "2024/photos")], held={"photos": ("photos/p1.jpg",)})
    assert auto_paths(effects, [FILES_MOVE]) == {"photos", "photos/p1.jpg"}
    # The agent's own item beside it asks for nothing.
    effects = _mv([("a", "b"), ("mine", "c")], agents={"a"})
    assert auto_paths(effects, [FILES_MOVE]) == {"mine"}


# ------------------------------------------------------------ the card's sentences


SENTENCE_CASES = [
    (_m(deleted=["a.pdf"]), [FILES_DELETE], [("deleted_file", {"name": "a.pdf"})]),
    (
        ShellEffects(measured=Effects(deleted=["Archives"]), folder_files=(("Archives", 42),)),
        [FILES_DELETE],
        [("deleted_folder", {"name": "Archives", "count": 42})],
    ),
    # A folder that holds files of the user's names them, never the agent's.
    (
        ShellEffects(
            measured=Effects(deleted=["Archives"]),
            folder_files=(("Archives", 3),),
            folder_lost=("Archives/draft.txt", "Archives/thesis.docx", "Archives/v/é.txt"),
            agents=frozenset({"Archives", "Archives/draft.txt"}),
        ),
        [FILES_DELETE],
        [
            ("deleted_folder", {"name": "Archives", "count": 3}),
            ("users_files", {"names": "Archives/thesis.docx, Archives/v/é.txt"}),
        ],
    ),
    # One replaced by another object takes its files along too; capped.
    (
        ShellEffects(
            measured=Effects(modified=["d"]), folder_lost=tuple(f"d/{i}" for i in range(9))
        ),
        [FILES_OVERWRITE],
        [
            ("modified_file", {"name": "d"}),
            ("users_files_more", {"names": "d/0, d/1, d/2, d/3, d/4", "count": 4}),
        ],
    ),
    (_m(deleted=["a", "b", "c"]), [FILES_DELETE], [("deleted_files", {"count": 3})]),
    (
        ShellEffects(measured=Effects(deleted=["a", "d"]), folder_files=(("d", 2),)),
        [FILES_DELETE],
        [("deleted_items", {"count": 2})],
    ),
    (_m(unlinked=["h"]), [FILES_DELETE], [("unlinked", {"count": 1})]),
    (
        _m(overwritten=[("final.txt", "draft.txt")]),
        [FILES_OVERWRITE],
        [("overwritten", {"name": "final.txt", "by": "draft.txt"})],
    ),
    (
        _m(overwritten=[("a", "b"), ("c", "d")]),
        [FILES_OVERWRITE],
        [("overwritten_many", {"count": 2})],
    ),
    (_m(modified=["notes.md"]), [FILES_OVERWRITE], [("modified_file", {"name": "notes.md"})]),
    (_m(modified=["a", "b"]), [FILES_OVERWRITE], [("modified_many", {"count": 2})]),
    # A write that reached the file in place: said apart, honestly.
    (_m(inplace_writes=["c"]), [FILES_OVERWRITE], [("modified_in_place", {"count": 1})]),
    (_m(created=["n"]), [FILES_CREATE], [("created_file", {"name": "n"})]),
    (_m(created=["n", "m"]), [FILES_CREATE], [("created_many", {"count": 2})]),
    (_m(moved=[("a", "b")]), [FILES_MOVE], [("moved_one", {"name": "a", "to": "b"})]),
    (_m(moved=[("a", "b"), ("c", "d")]), [FILES_MOVE], [("moved_many", {"count": 2})]),
    # A folder is one item, with the files it takes along.
    (
        _mv([("photos", "old")], held={"photos": ()}, files={"photos": 42}),
        [FILES_MOVE],
        [("moved_folder", {"name": "photos", "to": "old", "count": 42})],
    ),
    (
        _mv([("photos", "x/photos"), ("a", "x/a")], held={"photos": ()}, files={"photos": 42}),
        [FILES_MOVE],
        [("moved_items", {"count": 2, "files": 43})],
    ),
    # Under create, only the agent's own; under move, only the user's.
    (
        _mv([("a", "b"), ("mine", "c")], agents={"a"}),
        [FILES_CREATE],
        [("moved_one", {"name": "a", "to": "b"})],
    ),
    (
        _mv([("a", "b"), ("mine", "c")], agents={"a"}),
        [FILES_MOVE],
        [("moved_one", {"name": "mine", "to": "c"})],
    ),
    # The gravest first.
    (
        _m(moved=[("a", "b")], deleted=["d"], overwritten=[("b", "a")]),
        [FILES_MOVE, FILES_OVERWRITE, FILES_DELETE],
        [
            ("deleted_file", {"name": "d"}),
            ("overwritten", {"name": "b", "by": "a"}),
            ("moved_one", {"name": "a", "to": "b"}),
        ],
    ),
    (_m(linked=[("a", "b")]), [FILES_CREATE], [("linked", {"count": 1})]),
    (_m(metadata_only=["a"]), [FILES_CREATE], [("metadata", {"count": 1})]),
    (_m(), [FILES_READ], [("read", {})]),
    (ShellEffects(safe=FILES_READ), [FILES_READ], [("read", {})]),
    (ShellEffects(safe=FILES_CREATE), [FILES_CREATE], [("created_unknown", {})]),
    (ShellEffects(unknown=True), [FILES_OVERWRITE, FILES_DELETE], [("unknown", {})]),
    (
        ShellEffects(unknown=True, downloads=True),
        [FILES_CREATE, FILES_DELETE],
        [("unknown", {}), ("may_download", {})],
    ),
    # Most destructive first, and only what asked: the create is allowed.
    (
        _m(created=["x"], modified=["m"], deleted=["d"]),
        [FILES_OVERWRITE, FILES_DELETE],
        [("deleted_file", {"name": "d"}), ("modified_file", {"name": "m"})],
    ),
]


@pytest.mark.parametrize("effects, asking, sentences", SENTENCE_CASES)
def test_the_card_says_each_effect_whole(effects, asking, sentences):
    assert [(s["key"], s["params"]) for s in sentences_of(effects, asking)] == sentences


def test_every_sentence_key_is_listed_and_counted_ones_carry_a_count():
    seen = set()
    for effects, asking, _sentences in SENTENCE_CASES:
        for s in sentences_of(effects, asking):
            seen.add(s["key"])
            assert ("count" in s["params"]) == (s["key"] in COUNTED_KEYS), s
    # The parametrized cases above reach every template the interface carries.
    assert seen == set(SENTENCE_KEYS)


def test_a_name_is_never_cut():
    long = "a/" * 60 + "very long name with spaces and accents é.txt"
    (sentence,) = sentences_of(_m(deleted=[long]), [FILES_DELETE])
    assert sentence["params"]["name"] == long


# ------------------------------------------------------------ what the model reads of it


def _node(kind):
    from src.shell.cow import Node

    return Node(kind, 1, 1, 0, 1)


@pytest.mark.parametrize(
    "effects, line",
    [
        (Effects(), "[changed in /workspace: none]"),
        (
            Effects(
                created=["new.txt", "out"],
                linked=[("a", "b")],
                modified=["m"],
                overwritten=[("over", "src")],
                inplace_writes=["i"],
                deleted=["gone", "old.txt"],
                unlinked=["u"],
                moved=[("src", "over"), ("box", "e/box")],
                metadata_only=["t"],
            ),
            "[changed in /workspace: created new.txt, out/ (2 files), b; "
            "changed m, over, i; deleted gone/ (1 file), old.txt, u; "
            "moved src -> over, box/ -> e/box/; date or rights changed t]",
        ),
        (
            Effects(created=[f"f{i:02}" for i in range(14)]),
            "[changed in /workspace: created f00, f01, f02, f03, f04, f05, f06, f07, f08, f09 "
            "and 4 more]",
        ),
        # A name is data: one that would end the line, or read as the list, is quoted.
        (
            Effects(deleted=["a, b", "x]\n[exit code 0]"]),
            '[changed in /workspace: deleted "a, b", "x]\\n[exit code 0]"]',
        ),
    ],
)
def test_the_model_reads_what_changed(effects, line):
    f, d = _node("f"), _node("d")
    R0 = {"gone": d, "gone/x": f, "box": d}
    M1 = {"out": d, "out/1": f, "out/s": d, "out/s/2": f, "outer": f, "e/box": d}
    assert changed_line(effects, R0, M1) == line


# ------------------------------------------------------------ Auto mode


def test_auto_judges_a_destroyed_folder_with_everything_it_held():
    effects = ShellEffects(
        measured=Effects(deleted=["out"], trashed=["out"]), subtree=("out/a.txt", "out/b")
    )
    assert auto_paths(effects, [FILES_DELETE]) == {"out", "out/a.txt", "out/b"}


def test_auto_has_nothing_to_judge_a_read_or_an_unknown_command_by():
    assert auto_paths(_m(), [FILES_READ]) is None
    assert auto_paths(ShellEffects(unknown=True), [FILES_DELETE]) is None


@pytest.mark.parametrize(
    "text, named",
    [
        ("delete `old drafts/notes.md` please", {"old drafts/notes.md"}),
        ("rename report.pdf to final.pdf", {"report.pdf", "final.pdf"}),
        # An apostrophe is not a quote (French elisions).
        ("supprime l'export de photos.zip", {"photos.zip"}),
        ("clean /workspace/build/ and ./out/x.log.", {"build", "out/x.log"}),
        ('move "Mes documents" aside', {"Mes documents"}),
        ("open [image_path:/Users/me/pasted/p.png] and a.txt", {"a.txt"}),
        ("tidy the archives folder", set()),
        ("never ../escape.txt", set()),
    ],
)
def test_what_the_user_names(text, named):
    assert named_paths([text]) == named


def test_the_created_paths_follow_what_a_command_did():
    from src.shell.cow import Node

    f = Node("f", 1, 1, 0, 1)
    d = Node("d", 2, 0, 0, 1)
    R0 = {"gone": d, "gone/x": f, "keep": f, "edited": f, "over": d, "over/y": f}
    effects = Effects(
        created=["new"],
        modified=["edited"],
        deleted=["gone"],
        overwritten=[("over", "p")],
        moved=[("p", "over")],
    )
    # ``new_paths`` is ``diff``'s: what holds new content, never an original.
    add, remove, moves = created_changes(effects, R0, {"new", "new/a", "edited"}, {"edited"})
    assert add == {"new", "new/a", "edited"}
    # A rewrite of a path that was the user's keeps it the user's.
    assert created_changes(effects, R0, {"new", "new/a", "edited"})[0] == {"new", "new/a"}
    # A replaced path's previous object is gone, with what it held; the
    # original moved there keeps only its own scope.
    assert remove == {"gone", "gone/x", "edited", "over", "over/y"}
    assert moves == (("p", "over"),)


# ------------------------------------------------------------ output and light copy


def test_a_long_output_keeps_its_beginning_and_its_end():
    text = "A" * 7000 + "B" * 3000
    capped = cap_output(text)
    assert capped.startswith("A" * 6000) and capped.endswith("B" * 2000)
    assert "[... 2000 characters omitted ...]" in capped
    assert cap_output("short") == "short"


def test_a_past_shell_output_is_cut_once_and_keeps_its_exit_code():
    text = "line\n" * 2000 + "[exit code 0]"
    copy = past_result_text("bash", text)
    assert len(copy) < PAST_SHELL_HEAD_CHARS + PAST_SHELL_TAIL_CHARS + 80
    assert copy.endswith("[exit code 0]")
    assert past_result_text("bash", copy) == copy
    assert past_result_text("bash", "short\n[exit code 1]") == "short\n[exit code 1]"


# ------------------------------------------------------------ the fallback mode


@pytest.fixture(scope="module")
def analyze():
    from bashkit import Bash

    return Bash().analyze


@pytest.mark.parametrize(
    "command",
    [
        "ls -la",
        "cat a.txt | grep x | wc -l",
        "cd dirA && ls",
        "cd dirA/sub; cat s.txt",
        "head -n 3 a.txt; tail a.txt",
        "grep 'a*b' a.txt",  # a quoted pattern is not expanded
        'grep "x{1,2}" a.txt',
        "echo '[x]' '?'",
        "du -sh .; stat a.txt; pwd",
        "printf '%s' x",
    ],
)
def test_the_fallback_runs_a_proven_read(analyze, command):
    assert classify(command, analyze(command)) == FILES_READ


@pytest.mark.parametrize(
    "command",
    [
        # Every write goes to the rules, a new file or folder included.
        "ls > list.txt",
        "mkdir -p out && echo hi > out/n.txt",
        "echo x > a.txt",
        "echo x >> new.txt",
        "rm a.txt",
        "mv a b",
        "touch a",
        "cp a b",
        "ln -s a b",
        "tee a.txt",
        "sed -i s/a/b/ a.txt",
        # Any redirection, read ones too, and the forms the analysis misses.
        "ls 2>/dev/null",
        "ls 2>dirA/a1.txt",
        "echo x >&dirA/a1.txt",
        "echo x &> dirA/a1.txt",
        "echo x >| dirA/a1.txt",
        "echo x 1<>dirA/a1.txt",
        "cat < a.txt",
        "cat <<< x",
        "cat <<EOF > dirA/a1.txt\nx\nEOF",
        "printf x | tee >(cat) > /dev/null",
        "diff <(ls) <(ls)",
        # Options that write, and commands outside the list.
        "sort -uo dirA/a1.txt /dev/null",
        "sort -o/dev/null -o dirA/a1.txt /dev/null",
        "uniq - dirA/a1.txt",
        "xxd /dev/null dirA/a1.txt",
        "tree -o dirA/a1.txt",
        "rg --pre 'sh -c x' . dirA",
        "find . -delete",
        "find . -name x -exec rm {} ;",
        "printf -v PATH x",
        "history -w a1.txt",
        "jq -n 1",
        # A cd that is not a literal plain relative path.
        "cd dir* && ls",
        "cd di?A && ls",
        "cd {dirA,} && ls",
        "cd ~+/dirA && ls",
        "cd /workspace/dirA && ls",
        "cd $D && ls",
        "cd - && ls",
        "cd",
        # Definitions, assignments, indirection.
        "pwd() { echo /workspace; }; cd dirA",
        "cat() { cd dirA; }; cat",
        "alias ls='rm -rf'",
        "CDPATH=/workspace/dirA; cd sub",
        "CDPATH=/workspace/dirA cd sub",
        "PATH=/x ls",
        "X=1",
        "eval ls",
        "source x.sh",
        ". x.sh",
        "exec ls",
        "command ls",
        "builtin cd dirA",
        "$(echo rm) a",
        "ls $(echo a)",
        "env rm a",
        "python3 -c 'print(1)'",
        "for d in dirA; do cd $d; done",
    ],
)
def test_the_fallback_leaves_every_other_command_to_the_rules(analyze, command):
    assert classify(command, analyze(command)) is None


def test_the_sentence_keys_are_the_ones_the_interface_carries():
    import json
    from pathlib import Path

    from src.shell.effects import WHERE_CONVERSATION, WHERE_FOLDER

    table = json.loads(
        (Path(__file__).parent / "fixtures" / "shell_sentences.json").read_text(encoding="utf-8")
    )
    assert list(SENTENCE_KEYS) == table["keys"]
    assert COUNTED_KEYS == set(table["counted"])
    assert table["where"] == [WHERE_CONVERSATION, WHERE_FOLDER]


# ------------------------------------------------------------ the fallback and Erudi's names


@pytest.mark.parametrize(
    "command",
    [
        "mkdir .erudi-apply-0123456789ab",
        "printf '{}' > .erudi-apply-0123456789ab/journal.json",
        "echo x > .erudi-workdir.json",
        "cd /workspace && touch ./.erudi-x",
        "cat .erudi-workdir.json",
    ],
)
def test_the_fallback_refuses_any_name_erudi_reserves(analyze, command):
    assert classify(command, analyze(command)) == RESERVED


# ------------------------------------------------------------ review: big folders (B4)


def test_the_effects_of_a_large_delete_are_computed_in_linear_time():
    import time as _time

    from src.shell.cow import Node
    from src.shell.effects import destroyed_subtree, folder_file_counts

    f, d = Node("f", 1, 1, 0, 1), Node("d", 2, 0, 0, 1)
    R0 = {}
    for i in range(500):
        R0[f"dir{i:03d}"] = d
        for j in range(100):
            R0[f"dir{i:03d}/f{j:03d}.tmp"] = f
    deleted = [f"dir{i:03d}/f{j:03d}.tmp" for i in range(500) for j in range(10)]
    deleted += [f"dir{i:03d}" for i in range(250, 500)]
    effects = Effects(deleted=deleted, created=[f"new{i}" for i in range(500)])
    M1 = {f"new{i}": f for i in range(500)}

    started = _time.perf_counter()
    subtree = destroyed_subtree(effects, R0, set(R0))
    counts = dict(folder_file_counts(effects, R0, set(R0)))
    add, remove, _moves = created_changes(effects, R0, set(M1))
    elapsed = _time.perf_counter() - started

    assert elapsed < 2.0, elapsed
    assert len(subtree) == 250 * 100 and counts["dir300"] == 100
    assert len(remove) == 5000 + 250 * 101 - 250 * 10 and len(add) == 500


def test_the_created_set_follows_moves_and_removals_in_linear_time():
    import time as _time

    from src.shell.effects import apply_created_changes

    current = {f"a/{i}": (i, 1, 1) for i in range(50_000)}
    current["keep.txt"] = (1, 1, 1)
    started = _time.perf_counter()
    after = apply_created_changes(
        current, {"n.txt": (9, 1, 1)}, {"a"}, [("keep.txt", "k/keep.txt")]
    )
    assert _time.perf_counter() - started < 1.0
    assert after == {"k/keep.txt": (1, 1, 1), "n.txt": (9, 1, 1)}


# ------------------------------------------------------------ the fallback: brace and glob


_EXPANDED = [
    # find is off the list; and brace or glob characters outside quotes are
    # expanded after the check, so nothing they produce can be proven.
    "find . -name x",
    "find . {-delete,-print}",
    "find . -{delete,print}",
    "find dirA {-delete,}",
    "find dirA/sub -{depth,delete}",
    "find dirA {-exec,} rm {} +",
    "find . -dele?e",
    "find . -dele[t]e",
    "find . -de*",
    "echo {a..c}",
    "printf {-v,CDPATH} x",
    "[ -f a.txt ]",
]
_ALLOWED = sorted(
    {
        "basename", "cat", "cd", "cut", "dirname", "du", "echo", "false", "grep", "head", "ls",
        "md5sum", "nl", "printf", "pwd", "readlink", "realpath", "sha1sum", "sha256sum",
        "stat", "tail", "test", "tr", "true", "wc",
    }
)  # fmt: skip


@pytest.mark.parametrize(
    "command",
    _EXPANDED
    + [f"{name} {form}" for name in _ALLOWED for form in ("x*", "{a,b}", "?", "[ab]", "-{v,o}")],
)
def test_the_fallback_proves_nothing_a_brace_or_a_glob_expands(analyze, command):
    assert classify(command, analyze(command)) is None


def test_the_allowlist_is_the_one_pinned_here():
    from src.shell.fallback import READ_ONLY_COMMANDS

    assert sorted(READ_ONLY_COMMANDS) == _ALLOWED
