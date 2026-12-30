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
    FILES_DELETE,
    FILES_OVERWRITE,
    FILES_READ,
    SENTENCE_KEYS,
    ShellEffects,
    auto_paths,
    created_changes,
    keys_of,
    named_paths,
    sentences_of,
    strictest,
)
from src.shell.fallback import RESERVED, classify
from src.shell.session import cap_output

ALL_KEYS = [FILES_READ, FILES_CREATE, FILES_OVERWRITE, FILES_DELETE]


def _m(**kw):
    return ShellEffects(measured=Effects(**kw))


# ------------------------------------------------------------ rule keys


@pytest.mark.parametrize(
    "effects, keys",
    [
        (_m(), {FILES_READ}),
        (_m(created=["a"]), {FILES_CREATE}),
        (_m(moved=[("a", "b")]), {FILES_CREATE}),  # moves never ask by default
        (_m(linked=[("a", "b")]), {FILES_CREATE}),
        (_m(metadata_only=["a"]), {FILES_CREATE}),
        (_m(modified=["a"], trashed=["a"]), {FILES_OVERWRITE}),
        (
            _m(overwritten=[("b", "a")], moved=[("a", "b")], trashed=["b"]),
            {FILES_CREATE, FILES_OVERWRITE},
        ),
        (_m(inplace_writes=["a"]), {FILES_OVERWRITE}),
        (_m(deleted=["a"], trashed=["a"]), {FILES_DELETE}),
        (_m(unlinked=["a"], trashed=["a"]), {FILES_DELETE}),
        (ShellEffects(unknown=True), {FILES_OVERWRITE, FILES_DELETE}),
        (ShellEffects(safe=FILES_CREATE), {FILES_CREATE}),
    ],
)
def test_each_effect_falls_under_its_key(effects, keys):
    assert set(keys_of(effects)) == keys


def test_the_card_is_filed_under_the_strictest_key():
    assert strictest([FILES_CREATE, FILES_DELETE, FILES_OVERWRITE]) == FILES_DELETE
    assert strictest([FILES_OVERWRITE, FILES_READ]) == FILES_OVERWRITE


# ------------------------------------------------------------ the card's sentences


SENTENCE_CASES = [
    (_m(deleted=["a.pdf"]), [FILES_DELETE], [("deleted_file", {"name": "a.pdf"})]),
    (
        ShellEffects(measured=Effects(deleted=["Archives"]), folder_files=(("Archives", 42),)),
        [FILES_DELETE],
        [("deleted_folder", {"name": "Archives", "count": 42})],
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
    (_m(moved=[("a", "b")]), [FILES_CREATE], [("moved_one", {"name": "a", "to": "b"})]),
    (_m(moved=[("a", "b"), ("c", "d")]), [FILES_CREATE], [("moved_many", {"count": 2})]),
    (_m(linked=[("a", "b")]), [FILES_CREATE], [("linked", {"count": 1})]),
    (_m(metadata_only=["a"]), [FILES_CREATE], [("metadata", {"count": 1})]),
    (_m(), [FILES_READ], [("read", {})]),
    (ShellEffects(safe=FILES_READ), [FILES_READ], [("read", {})]),
    (ShellEffects(safe=FILES_CREATE), [FILES_CREATE], [("created_unknown", {})]),
    (ShellEffects(unknown=True), [FILES_OVERWRITE, FILES_DELETE], [("unknown", {})]),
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
    add, remove, moves = created_changes(effects, R0, {"new", "new/a", "edited"})
    assert add == {"new", "new/a", "edited"}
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
    "command, existing, expected",
    [
        ("ls -la", set(), FILES_READ),
        ("cat a.txt | grep x | wc -l", {"a.txt"}, FILES_READ),
        ("ls > list.txt", set(), FILES_CREATE),
        ("mkdir -p out && echo hi > out/n.txt", set(), FILES_CREATE),
        ("echo x > a.txt", {"a.txt"}, None),  # overwrites
        ("echo x >> new.txt", set(), None),  # append: refused by form
        ("rm a.txt", {"a.txt"}, None),
        ("mv a b", set(), None),
        ("sort -o a.txt b.txt", set(), None),
        ("uniq in.txt out.txt", set(), None),
        ("echo x > a*", set(), None),
        ("echo x > ../../escape", set(), None),
        ("python3 -c 'print(1)'", set(), None),  # embedded Python: always the rules
        ("eval ls", set(), None),
        ("$(echo rm) a", set(), None),
        ("env rm a", set(), None),
        ("ls; ls > /dev/null", set(), FILES_READ),
    ],
)
def test_the_fallback_runs_only_what_it_proves_harmless(analyze, command, existing, expected):
    assert classify(analyze(command), lambda rel: rel in existing) == expected


def test_the_sentence_keys_are_the_ones_the_interface_carries():
    import json
    from pathlib import Path

    from src.shell.effects import WHERE_CONVERSATION

    table = json.loads(
        (Path(__file__).parent / "fixtures" / "shell_sentences.json").read_text(encoding="utf-8")
    )
    assert list(SENTENCE_KEYS) == table["keys"]
    assert COUNTED_KEYS == set(table["counted"])
    assert table["where"] == [WHERE_CONVERSATION]


# ------------------------------------------------------------ review: the fallback's cd and Erudi's names (B3, B2)


@pytest.mark.parametrize(
    "command, pwd, existing",
    [
        # The reviewer's case: the redirect lands on dirA/a1.txt.
        ("cd dirA && echo x > a1.txt", "/workspace", {"dirA/a1.txt"}),
        # A cd an earlier call of the run made.
        ("echo x > a1.txt", "/workspace/dirA", {"dirA/a1.txt"}),
        ("cd .. && echo x > a1.txt", "/workspace/dirA/sub", {"dirA/a1.txt"}),
        ("cd /workspace/dirA; echo x > a1.txt", "/workspace", {"dirA/a1.txt"}),
        ("pushd dirA && echo x > new.txt", "/workspace", set()),
        ("cd $D && echo x > new.txt", "/workspace", set()),
        ("cd && echo x > new.txt", "/workspace", set()),
        ("echo x > new.txt", "/tmp", set()),
    ],
)
def test_the_fallback_resolves_a_redirect_where_the_shell_stands(analyze, command, pwd, existing):
    assert classify(analyze(command), lambda rel: rel in existing, pwd=pwd) is None


def test_the_fallback_creates_where_the_shell_stands(analyze):
    # dirA/new.txt does not exist: a creation, not an overwrite.
    assert (
        classify(analyze("echo x > new.txt"), lambda rel: rel == "dirA", pwd="/workspace/dirA")
        == FILES_CREATE
    )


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
    assert classify(analyze(command), lambda rel: False) == RESERVED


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
    subtree = destroyed_subtree(effects, R0)
    counts = dict(folder_file_counts(effects, R0))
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
