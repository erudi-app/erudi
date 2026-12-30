"""The skills in the agent's shell (#542): each one in use mounted read-only,
its scripts run there, and ``install-skill``, which always asks and installs
exactly what its card showed.

The real bashkit, copy-on-write, runner and checkpointer; a scripted model; a
home and a Trash of the test's own.
"""

import os
import re
from functools import partial

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.agents.permission_middleware import REFUSED_BY_RULE
from src.agents.permissions import MODE_ASK, MODE_AUTO, MODE_NEVER_ASK
from src.domains.conversations import workdirs
from src.shell import session as session_module
from src.shell.session import ChosenSpace
from src.shell.tool import NOT_APPLIED_CHANGED, ShellTurn
from src.skills import library, package
from src.skills.shelf import SKILL_INSTALL, SkillShelf
from tests import test_shell_turns as turns
from tests.test_memory_shell import _answer, _cards, _run, trashed  # noqa: F401
from tests.test_shell_turns import Shell, _Store

home, _engine = turns.home, turns._engine  # fixtures

pytestmark = pytest.mark.unit

SKILL = "---\nname: report\ndescription: Write the report.\n---\nDo it.\n"
WRITE = (
    "mkdir -p report/scripts && printf -- '---\\nname: report\\ndescription: Write the report."
    "\\n---\\nDo it.\\n' > report/SKILL.md && echo 'echo hi' > report/scripts/run.sh"
)
INSTALL = "install-skill report"


def _installed(name="report", text=SKILL, **files):
    files = {path.replace("__", "/"): data for path, data in files.items()}
    library.install(package.checked({"SKILL.md": text.encode(), **files}, name))


class SkillShell(Shell):
    """A conversation's shell with the skills of ``home``; ``states``: by name."""

    def __init__(self, home, store, *, chosen=None, **states):
        super().__init__(home, store)
        self.states = dict(states)
        self.origins = []
        self.turn = ShellTurn(
            5,
            chosen or self.folder,
            ensure_workdir=(lambda: chosen)
            if chosen
            else partial(workdirs.ensure_workdir, self.workdir_id, ephemeral=True),
            home=home,
            store=store,
            chosen=ChosenSpace(os.path.realpath("/")) if chosen else None,
            skills=SkillShelf(library.skills(self.states), on_installed=self.origins.append),
        )


async def test_a_skill_in_use_is_read_and_its_scripts_run(monkeypatch, home):
    _installed(
        **{
            "scripts__run.sh": b'echo "hi $1"; cat "$(dirname "$0")/../SKILL.md"\n',
            "scripts__sum.py": b"print(sum([1, 2]))\n",
        }
    )
    _installed("off", SKILL.replace("report", "off"))
    shell = SkillShell(home, _Store(), off=library.State(enabled=False))
    events, said = await _run(
        monkeypatch,
        shell,
        "ls /erudi/skills",
        "cat /erudi/skills/*/SKILL.md; cat /erudi/skills/off/SKILL.md",
        "bash /erudi/skills/report/scripts/run.sh you",
        "python3 /erudi/skills/report/scripts/sum.py",
    )
    assert not _cards(events)
    assert said[0].splitlines()[:2] == ["report", "skill-creator"]
    assert "Do it." in said[1] and "No such file" in said[1]
    assert "hi you\n---" in said[2]
    assert said[3].startswith("3\n")


@pytest.mark.parametrize(
    "command",
    [
        "echo x > /erudi/skills/report/SKILL.md",
        "echo x >> /erudi/skills/report/SKILL.md",
        "mkdir /erudi/skills/new",
        "cp /erudi/skills/report/SKILL.md /erudi/skills/report/b",
        "rm -rf /erudi/skills/report",
        "sed -i s/Do/Undo/ /erudi/skills/report/SKILL.md",
        "python3 -c \"open('/erudi/skills/report/SKILL.md','w').write('x')\"",
        "mv /erudi/skills/report /erudi/skills/other",
    ],
)
async def test_nothing_writes_in_the_skills_folder(monkeypatch, home, command):
    _installed()
    shell = SkillShell(home, _Store(mode=MODE_NEVER_ASK))
    await _run(monkeypatch, shell, command)
    folder = library.skills_folder()
    assert os.listdir(folder) == ["report"]
    assert os.listdir(folder / "report") == ["SKILL.md"]
    assert (folder / "report" / "SKILL.md").read_text() == SKILL


@pytest.mark.parametrize("mode", [MODE_ASK, MODE_AUTO, MODE_NEVER_ASK])
async def test_installing_asks_in_every_mode_whatever_the_rule(monkeypatch, home, mode):
    shell = SkillShell(home, _Store(mode=mode, rules={SKILL_INSTALL: "allow"}))
    checkpointer = InMemorySaver()
    events, _ = await _run(monkeypatch, shell, WRITE, INSTALL, checkpointer=checkpointer)

    (card,) = _cards(events)
    (call,) = card["calls"]
    assert call["tool_key"] == SKILL_INSTALL
    assert call["explanation"]["sentences"] == [
        {"key": "installs_skill", "params": {"name": "report"}}
    ]
    assert call["explanation"]["skills"] == [
        {
            "name": "report",
            "description": "Write the report.",
            "files": [
                {"path": "SKILL.md", "size": len(SKILL)},
                {"path": "scripts/run.sh", "size": len("echo hi\n")},
            ],
        }
    ]
    assert not library.skills_folder().exists() and shell.origins == []

    await _answer(monkeypatch, shell, checkpointer, card, "approved", INSTALL)
    installed = library.skills_folder() / "report"
    assert (installed / "SKILL.md").read_text() == SKILL
    assert (installed / "scripts" / "run.sh").read_text() == "echo hi\n"
    assert shell.origins == ["report"]


async def test_written_and_installed_in_one_command(monkeypatch, home):
    shell = SkillShell(home, _Store())
    checkpointer = InMemorySaver()
    command = f"{WRITE} && {INSTALL}"
    events, _ = await _run(monkeypatch, shell, command, checkpointer=checkpointer)
    assert not (shell.folder / "report").exists()
    await _answer(monkeypatch, shell, checkpointer, _cards(events)[0], "approved", command)
    assert (library.skills_folder() / "report" / "SKILL.md").exists()
    assert (shell.folder / "report" / "SKILL.md").exists()


async def test_refused_nothing_is_installed(monkeypatch, home):
    shell = SkillShell(home, _Store())
    checkpointer = InMemorySaver()
    events, _ = await _run(monkeypatch, shell, WRITE, INSTALL, checkpointer=checkpointer)
    await _answer(monkeypatch, shell, checkpointer, _cards(events)[0], "refused", INSTALL)
    assert not library.skills_folder().exists() and shell.origins == []


async def test_a_refuse_rule_refuses_without_a_card(monkeypatch, home):
    shell = SkillShell(home, _Store(rules={SKILL_INSTALL: "refuse"}))
    events, said = await _run(monkeypatch, shell, WRITE, INSTALL)
    assert not _cards(events) and said[1] == REFUSED_BY_RULE


async def test_what_changed_since_the_card_is_not_installed(monkeypatch, home):
    shell = SkillShell(home, _Store())
    checkpointer = InMemorySaver()
    events, _ = await _run(monkeypatch, shell, WRITE, INSTALL, checkpointer=checkpointer)
    (shell.folder / "report" / "scripts" / "run.sh").write_text("echo else\n")
    await _answer(monkeypatch, shell, checkpointer, _cards(events)[0], "approved", INSTALL)
    said = [m.content for m in await turns._tool_results(checkpointer)]
    assert said[-1] == NOT_APPLIED_CHANGED
    assert not library.skills_folder().exists()


async def test_the_card_says_what_an_install_replaces(monkeypatch, home, trashed):  # noqa: F811
    _installed(text=SKILL.replace("Do it", "Old way"))
    shell = SkillShell(home, _Store())
    checkpointer = InMemorySaver()
    events, _ = await _run(monkeypatch, shell, WRITE, INSTALL, checkpointer=checkpointer)
    (card,) = _cards(events)
    assert card["calls"][0]["explanation"]["sentences"][0]["key"] == "replaces_skill"
    await _answer(monkeypatch, shell, checkpointer, card, "approved", INSTALL)
    assert "Do it." in (library.skills_folder() / "report" / "SKILL.md").read_text()
    assert "Old way" in (trashed / "report" / "SKILL.md").read_text()


async def test_the_card_says_it_stands_for_the_built_in_one(monkeypatch, home):
    shell = SkillShell(home, _Store())
    command = "printf -- '---\\nname: skill-creator\\ndescription: x\\n---\\ny' > SKILL.md"
    events, _ = await _run(monkeypatch, shell, command, "install-skill .")
    assert _cards(events)[0]["calls"][0]["explanation"]["sentences"][0]["key"] == (
        "overrides_skill"
    )


@pytest.mark.parametrize(
    "command, words",
    [
        ("install-skill", "usage"),
        ("install-skill nowhere", "no such folder"),
        ("mkdir a && install-skill a", "SKILL.md"),
        ("mkdir a && echo '# T' > a/SKILL.md && install-skill a", "description"),
        ("mkdir a && printf 'just text' > a/SKILL.md && install-skill a", "description"),
        (WRITE.replace("name: report", "name: compact") + " && install-skill report", "command"),
        ("install-skill /etc", "no such folder"),
    ],
)
async def test_what_cannot_be_installed_says_why_and_asks_nothing(
    monkeypatch, home, command, words
):
    shell = SkillShell(home, _Store())
    events, said = await _run(monkeypatch, shell, command)
    assert not _cards(events)
    assert words in said[0] and "[exit code 1]" in said[0]


async def test_installing_where_no_copy_is_possible(monkeypatch, home, tmp_path):
    folder = tmp_path / "mine"
    (folder / "report").mkdir(parents=True)
    (folder / "report" / "SKILL.md").write_text(SKILL)
    monkeypatch.setattr(session_module, "probe_mode", lambda *_: session_module.MODE_FALLBACK)
    shell = SkillShell(home, _Store(mode=MODE_NEVER_ASK), chosen=folder)
    checkpointer = InMemorySaver()
    events, _ = await _run(monkeypatch, shell, INSTALL, checkpointer=checkpointer)
    (card,) = _cards(events)
    await _answer(monkeypatch, shell, checkpointer, card, "approved", INSTALL)
    assert (library.skills_folder() / "report" / "SKILL.md").read_text() == SKILL


async def test_among_other_commands_there_it_asks_to_be_alone(monkeypatch, home):
    monkeypatch.setattr(session_module, "probe_mode", lambda *_: session_module.MODE_FALLBACK)
    shell = SkillShell(home, _Store(mode=MODE_NEVER_ASK))
    _events, said = await _run(monkeypatch, shell, f"{WRITE} && {INSTALL}")
    assert "on its own" in said[0]
    assert not library.skills_folder().exists()


async def test_what_a_script_cannot_do_is_what_the_skill_creator_says(monkeypatch, home):
    """``references/scripts.md`` and the guide say it: a new bashkit that does
    more, or less, makes them wrong."""
    _installed(
        **{
            "scripts__args.py": b"import sys\nprint(len(sys.argv), hasattr(sys, 'stdin'))\n",
            "scripts__pack.py": b"import requests\n",
            "scripts__std.py": b"import json, csv, re, math, datetime, collections, itertools\n"
            b"import pathlib\nprint('ok')\n",
            "scripts__run.sh": b"echo hi\n",
        }
    )
    shell = SkillShell(home, _Store())
    scripts = "/erudi/skills/report/scripts"
    _events, said = await _run(
        monkeypatch,
        shell,
        f"echo in | python3 {scripts}/args.py a b",
        f"python3 {scripts}/pack.py",
        f"python3 {scripts}/std.py",
        f"{scripts}/run.sh",
        "node --version",
    )
    assert said[0].startswith("1 False\n")
    assert "No module named 'requests'" in said[1]
    assert said[2].startswith("ok\n")
    assert "Permission denied" in said[3] and "not found" in said[4]


async def test_the_built_in_skill_fits_a_small_model_and_reads_whole():
    from src.agents.token_accounting import counter_text_tokens
    from src.shell.session import OUTPUT_HEAD_CHARS, OUTPUT_TAIL_CHARS

    (skill,) = library.skills({}, folder=library.BUNDLED / "nowhere")
    text = (skill.folder / "SKILL.md").read_text(encoding="utf-8")
    assert skill.usable and counter_text_tokens(text) <= 1500
    for file in skill.folder.rglob("*.md"):
        assert len(file.read_text(encoding="utf-8")) <= OUTPUT_HEAD_CHARS + OUTPUT_TAIL_CHARS
        assert file.read_text(encoding="utf-8").isascii()
        # Every file it sends the model to is there.
        for named in re.findall(r"/erudi/skills/skill-creator/([\w/-]+\.md)", file.read_text()):
            assert (skill.folder / named).is_file(), named
    for legal in ("LICENSE.txt", "NOTICE.txt"):
        assert (skill.folder / legal).is_file()
