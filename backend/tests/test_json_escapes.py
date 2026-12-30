"""A tool call whose only fault is a backslash JSON does not know is read
(``src.core.json_escapes``), and nothing else is."""

import json

import pytest

from src.core.json_escapes import loads_with_shell_escapes

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "written, command",
    [
        # The call Qwen3 4B lost: find's own parentheses.
        (
            r"find . -type f \( -name '*.tmp' -o -name '*.bak' \) -delete",
            r"find . -type f \( -name '*.tmp' -o -name '*.bak' \) -delete",
        ),
        (r"grep -E '\.txt\$' list", r"grep -E '\.txt\$' list"),
        (r"find . -exec rm {} \;", r"find . -exec rm {} \;"),
        # What JSON does know keeps its meaning beside it.
        (r"printf 'a\nb\t\\d\u00e9' \; ls", "printf 'a\nb\t\\d\u00e9' \\; ls"),
        # An escaped backslash is one already: what follows it is a letter.
        (r"grep '\\(x\\)' f \; ls \"q\"", r"grep '\(x\)' f \; ls " + '"q"'),
    ],
)
def test_a_backslash_json_does_not_know_is_the_backslash_itself(written, command):
    text = '{"command": "' + written + '"}'
    with pytest.raises(ValueError):
        json.loads(text)
    assert loads_with_shell_escapes(text) == {"command": command}


@pytest.mark.parametrize(
    "written, command",
    [
        # Raw shell, since JSON could not read it: a word boundary and a path,
        # never a backspace and a form feed.
        (r"grep -E '\.txt\b' list", r"grep -E '\.txt\b' list"),
        (r"cat \"D:\data\file.txt\"", r'cat "D:\data\file.txt"'),
        # sed's escaped slash, which JSON would read as a slash alone.
        (r"sed 's/\/usr\/x/\$HOME/' f", r"sed 's/\/usr\/x/\$HOME/' f"),
        # A line break, a tab and a code point keep JSON's meaning.
        (r"printf 'a\n\t\u00e9' \;", "printf 'a\n\té' \\;"),
    ],
)
def test_a_repaired_command_is_read_as_a_shell_reads_it(written, command):
    assert loads_with_shell_escapes('{"command": "' + written + '"}') == {"command": command}


@pytest.mark.parametrize(
    "written, command",
    [
        # Quotes escaped out of habit, as in a Python string: plain quotes.
        (r"echo \'hello\' > f.txt", "echo 'hello' > f.txt"),
        (r"rm \'my file.txt\'", "rm 'my file.txt'"),
        (r"rm \'a b\' \'c d\'; ls", "rm 'a b' 'c d'; ls"),
        (r"git commit --message=\'a b\'", "git commit --message='a b'"),
        (r"find . -name \'*.tmp\' \( -size 0 \)", r"find . -name '*.tmp' \( -size 0 \)"),
        # In double quotes bash would keep the backslash: nobody means that.
        (r"echo \"it\'s\" > f", 'echo "it\'s" > f'),
        # What bash itself means by it stays: the '\'' idiom, a lone quote in
        # a word, and $'...'.
        (r"echo 'it'\''s here'", r"echo 'it'\''s here'"),
        (r"echo it\'s", r"echo it\'s"),
        (r"printf $'it\'s\n'", "printf $'it\\'s\n'"),
    ],
)
def test_an_escaped_single_quote_is_what_the_model_means_in_bash(written, command):
    text = '{"command": "' + written + '"}'
    with pytest.raises(ValueError):
        json.loads(text)
    assert loads_with_shell_escapes(text) == {"command": command}


def test_a_well_escaped_quote_beside_another_fault_is_left_as_written():
    text = r"""{"command": "echo \\'a\\' \;"}"""
    assert loads_with_shell_escapes(text) == {"command": r"echo \'a\' \;"}


@pytest.mark.parametrize(
    "text",
    [
        '{"command": "ls"}',
        r'{"command": "a \b c \f \/ d"}',
        r'{"command": "a\\(b\\)\n\t\/\u0041\"\b\f\r"}',
        '[1, "x"]',
    ],
)
def test_valid_json_is_read_as_json_reads_it(text):
    assert loads_with_shell_escapes(text) == json.loads(text)


@pytest.mark.parametrize(
    "text",
    [
        r'{"command": "find \( -delete',  # cut short
        r'{"command": "find \("',  # never closed
        r'{"command": "find \("} and then prose',
        r'{"command": \(ls}',  # outside a string
        r'{"command": "C:\users"}',  # a code point cut short, not a stray backslash
        r'{"command": "echo \u12 \; ls"}',
        '{"command": "a\nb \\; c"}',  # a raw line break is another fault
        '{command: "x"}',
    ],
)
def test_anything_else_malformed_is_refused(text):
    with pytest.raises(ValueError):
        loads_with_shell_escapes(text)
