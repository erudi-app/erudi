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
    "text",
    [
        '{"command": "ls"}',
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
