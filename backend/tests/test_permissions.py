"""The permission decision, its lookups and the card's explanation (#902)."""

import pytest

from src.agents.permissions import (
    always_asks,
    MODE_ASK,
    MODE_AUTO,
    MODE_NEVER_ASK,
    PERMISSION_MODES,
    PERMISSION_TOOLS,
    RULE_ALLOW,
    RULE_ASK,
    RULE_DECISIONS,
    RULE_REFUSE,
    AutoScope,
    FileEffects,
    decide,
    default_rule,
    effective_mode,
    effective_rule,
    explanation,
    is_tool_key,
    rules_listing,
    tool_key_of,
)

pytestmark = pytest.mark.unit


# The whole matrix: a refuse rule refuses in every mode, an allow rule runs
# in every mode, an ask rule depends on the mode (no tool has file effects
# today: Auto asks).
@pytest.mark.parametrize("mode", PERMISSION_MODES)
def test_a_refuse_rule_refuses_in_every_mode(mode):
    assert decide(RULE_REFUSE, mode).action == "refuse"


@pytest.mark.parametrize("mode", PERMISSION_MODES)
def test_an_allow_rule_runs_in_every_mode(mode):
    verdict = decide(RULE_ALLOW, mode)
    assert (verdict.action, verdict.by) == ("run", "rule")


@pytest.mark.parametrize(
    "mode, expected",
    [
        (MODE_ASK, ("ask", "mode")),
        (MODE_NEVER_ASK, ("run", "never_ask")),
        (MODE_AUTO, ("ask", "mode")),
    ],
)
def test_an_ask_rule_follows_the_mode(mode, expected):
    verdict = decide(RULE_ASK, mode)
    assert (verdict.action, verdict.by) == expected


def test_auto_runs_a_call_touching_only_created_or_named_files():
    scope = AutoScope(created=frozenset({"/w/a.txt"}), named=frozenset({"/w/b.txt"}))
    verdict = decide(
        RULE_ASK, MODE_AUTO, effects=FileEffects(frozenset({"/w/a.txt", "/w/b.txt"})), scope=scope
    )
    assert (verdict.action, verdict.by) == ("run", "auto")


def test_auto_asks_for_a_call_touching_any_other_file():
    scope = AutoScope(created=frozenset({"/w/a.txt"}))
    verdict = decide(
        RULE_ASK, MODE_AUTO, effects=FileEffects(frozenset({"/w/a.txt", "/w/c.txt"})), scope=scope
    )
    assert verdict.action == "ask"


def test_a_folder_the_agent_created_does_not_cover_a_users_file_moved_into_it():
    # Exact paths: the agent made out/, the user's report was moved there.
    scope = AutoScope(created=frozenset({"out"}))
    verdict = decide(
        RULE_ASK, MODE_AUTO, effects=FileEffects(frozenset({"out", "out/report.pdf"})), scope=scope
    )
    assert verdict.action == "ask"


@pytest.mark.parametrize(
    "named, path",
    [
        ({"Archives"}, "Archives/2024/a.txt"),  # a folder the user named
        ({"notes.md"}, "notes.md"),  # a file name: at the folder's top
        ({"drafts/notes.md"}, "drafts/notes.md"),  # the path
    ],
)
def test_auto_runs_on_what_the_user_named(named, path):
    scope = AutoScope(named=frozenset(named))
    verdict = decide(RULE_ASK, MODE_AUTO, effects=FileEffects(frozenset({path})), scope=scope)
    assert (verdict.action, verdict.by) == ("run", "auto")


def test_a_bare_file_name_never_covers_a_file_of_that_name_elsewhere():
    # S2: "notes.txt" names the folder's notes.txt, not archive/2019/notes.txt.
    scope = AutoScope(named=frozenset({"notes.txt"}))
    verdict = decide(
        RULE_ASK, MODE_AUTO, effects=FileEffects(frozenset({"archive/2019/notes.txt"})), scope=scope
    )
    assert verdict.action == "ask"


def test_the_shells_calls_are_commands_it_decides_itself():
    from src.agents.permissions import SELF_DECIDING_TOOLS, call_kind

    assert "bash" in SELF_DECIDING_TOOLS
    assert call_kind("bash") == "command"


def test_auto_runs_a_call_measured_to_touch_no_file():
    """S9/N6: an empty measurement means "touches no file" and runs; a
    producer that cannot measure passes no effects (None), which asks."""
    measured = decide(RULE_ASK, MODE_AUTO, effects=FileEffects(frozenset()), scope=AutoScope())
    unmeasured = decide(RULE_ASK, MODE_AUTO, effects=None, scope=AutoScope())

    assert (measured.action, measured.by) == ("run", "auto")
    assert (unmeasured.action, unmeasured.by) == ("ask", "mode")


def test_auto_never_overrides_a_refuse_rule_even_on_created_files():
    scope = AutoScope(created=frozenset({"/w/a.txt"}))
    verdict = decide(
        RULE_REFUSE, MODE_AUTO, effects=FileEffects(frozenset({"/w/a.txt"})), scope=scope
    )
    assert verdict.action == "refuse"


def test_the_mode_and_the_rule_of_the_conversation_win_in_both_directions():
    assert effective_mode(MODE_ASK, MODE_NEVER_ASK) == MODE_ASK
    assert effective_mode(None, MODE_NEVER_ASK) == MODE_NEVER_ASK
    assert effective_mode(None, None) == MODE_ASK
    assert (
        effective_rule("web_search", {"web_search": RULE_ASK}, {"web_search": RULE_REFUSE})
        == RULE_ASK
    )
    assert effective_rule("web_search", {}, {"web_search": RULE_REFUSE}) == RULE_REFUSE
    assert (
        effective_rule("web_search", {"web_search": RULE_ALLOW}, {"web_search": RULE_REFUSE})
        == RULE_ALLOW
    )


def test_no_rule_allows_what_always_asks():
    """Installing a skill (#542): Ask or Refuse, whatever a level stored."""
    allow = {"skill.install": RULE_ALLOW}
    assert effective_rule("skill.install", allow, {}) == RULE_ASK
    assert effective_rule("skill.install", {}, allow) == RULE_ASK
    assert effective_rule("skill.install", {}, {"skill.install": RULE_REFUSE}) == RULE_REFUSE
    assert always_asks("skill.install") and not always_asks("files.delete")


def test_the_decided_defaults_of_todays_tools():
    # The shell's five keys (#541): reading and creating run; moving what the
    # user has, overwriting and deleting ask.
    assert {e.key: e.default for e in PERMISSION_TOOLS} == {
        "files.read": RULE_ALLOW,
        "files.create": RULE_ALLOW,
        "files.move": RULE_ASK,
        "files.overwrite": RULE_ASK,
        "files.delete": RULE_ASK,
        "web_search": RULE_ALLOW,
        "knowledge_base": RULE_ALLOW,
        # The memories (#578): a conversation's notes run, the global one asks.
        "memory.conversation": RULE_ALLOW,
        "memory.global": RULE_ASK,
        "skill.install": RULE_ASK,
        "calculator": RULE_ALLOW,
    }
    assert tool_key_of("search_knowledge_base") == "knowledge_base"
    assert tool_key_of("web_search") == "web_search"
    assert tool_key_of("calculator") == "calculator"


def test_a_tool_without_an_entry_is_asked_under_its_own_name():
    assert tool_key_of("Some_Tool") == "some_tool"
    assert default_rule("some_tool") == RULE_ASK
    assert effective_rule("some_tool", {}, {}) == RULE_ASK


@pytest.mark.parametrize(
    "tool, args, expected",
    [
        (
            "web_search",
            {"query": "météo Lyon"},
            {"key": "web_search", "params": {"query": "météo Lyon"}},
        ),
        (
            "search_knowledge_base",
            {"query": "contrat"},
            {"key": "knowledge_base", "params": {"query": "contrat"}},
        ),
        (
            "calculator",
            {"expression": "6*7"},
            {"key": "calculator", "params": {"expression": "6*7"}},
        ),
        ("calculator", {}, {"key": "generic", "params": {"tool": "calculator"}}),
        ("web_search", {"query": "  "}, {"key": "generic", "params": {"tool": "web_search"}}),
        ("mystery", {"x": 1}, {"key": "generic", "params": {"tool": "mystery"}}),
        ("web_search", "not a dict", {"key": "generic", "params": {"tool": "web_search"}}),
    ],
)
def test_the_explanation_names_the_tool_and_its_argument(tool, args, expected):
    assert explanation(tool, args) == expected


def test_a_listing_with_defaults_names_every_registered_key_then_the_others():
    listing = rules_listing({"zeta": RULE_REFUSE, "calculator": RULE_ASK}, include_defaults=True)
    assert [r["tool_key"] for r in listing] == [
        "files.read",
        "files.create",
        "files.move",
        "files.overwrite",
        "files.delete",
        "web_search",
        "knowledge_base",
        "memory.conversation",
        "memory.global",
        "skill.install",
        "calculator",
        "zeta",
    ]
    assert {r["tool_key"]: r["decision"] for r in listing} == {
        "files.read": RULE_ALLOW,
        "files.create": RULE_ALLOW,
        "files.move": RULE_ASK,
        "files.overwrite": RULE_ASK,
        "files.delete": RULE_ASK,
        "web_search": RULE_ALLOW,
        "knowledge_base": RULE_ALLOW,
        "memory.conversation": RULE_ALLOW,
        "memory.global": RULE_ASK,
        "skill.install": RULE_ASK,
        "calculator": RULE_ASK,
        "zeta": RULE_REFUSE,
    }
    assert {r["tool_key"]: r["group"] for r in listing}["web_search"] == "search"


def test_a_listing_without_defaults_names_only_the_stored_rules():
    assert rules_listing({"calculator": RULE_ALLOW}, include_defaults=False) == [
        {"tool_key": "calculator", "group": "other", "decision": RULE_ALLOW, "origin": None}
    ]


@pytest.mark.parametrize(
    "value, ok",
    [
        ("web_search", True),
        ("files.delete", True),
        ("mcp:github/create_issue", True),
        ("Web", False),
        ("", False),
        ("a b", False),
        (3, False),
        ("x" * 65, False),
    ],
)
def test_a_rule_key_is_a_short_lowercase_identifier(value, ok):
    assert is_tool_key(value) is ok


def test_the_decisions_and_modes_as_stored():
    assert RULE_DECISIONS == ("allow", "ask", "refuse")
    assert PERMISSION_MODES == ("ask", "auto", "never_ask")


@pytest.mark.parametrize(
    "tool, kind", [("web_search", "tool"), ("calculator", "tool"), ("mystery", "tool")]
)
def test_a_call_is_a_tool_unless_its_entry_says_command(tool, kind):
    from src.agents.permissions import call_kind

    assert call_kind(tool) == kind
