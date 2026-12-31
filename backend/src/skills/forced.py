"""``/name`` at the start of a message: the skill goes with the question (#542).

The message is sent, stored and shown as it was typed. Here, where what the
model reads of a question is put together, a first word ``/name`` that is the
name of a skill in use puts its ``SKILL.md`` before everything else, in the
conversation's thread. So an edit, a regenerate, a queued message or a panel of
the Arena needs nothing of its own, and a model without tools gets the skill
too. Any other first word is an ordinary message.
"""

from __future__ import annotations

import re
from typing import Iterable

from src.agents.token_accounting import counter_head, counter_text_tokens
from src.core.logging import logger
from src.skills import library
from src.skills.index import SKILLS_MOUNT, path_of
from src.skills.package import InvalidPackage
from src.utils.attachment_utils import SKILL_FOOTER, SKILL_HEADER

# What the Agent Skills format recommends a SKILL.md to stay under.
FORCED_TOKENS = 5_000
_COMMAND = re.compile(r"\s*/(\S+)(?:\s|$)")


def with_skill(
    question: str, text: str, skills: Iterable[library.Skill], *, with_shell: bool
) -> str:
    """``text`` (what the model reads of ``question``) behind the skill the
    question names; itself when it names none. ``with_shell``: the model can
    read the skill's other files. Blocking (it reads a file)."""
    command = _COMMAND.match(question)
    skill = library.find(list(skills), command.group(1)) if command else None
    if skill is None or not skill.usable:
        return text
    try:
        body = library.body(skill).body
    except InvalidPackage as exc:
        # Changed since it was listed: the question goes without it.
        logger.warning(f"Skill {skill.name!r} not read for a question: {exc.reason}")
        return text
    lines = [SKILL_HEADER.format(name=skill.name)]
    if with_shell:
        lines.append(f"(Its files are in {SKILLS_MOUNT}/{skill.name})")
    if counter_text_tokens(body) > FORCED_TOKENS:
        kept = counter_head(body, FORCED_TOKENS)
        lines += [kept, "[The rest of this skill is left out: it is too long.]"]
        if with_shell:
            lines.append(
                f"[Read it with bash, by parts: doc {path_of(skill)} {kept.count(chr(10)) + 1}-]"
            )
    else:
        lines.append(body)
    lines.append(SKILL_FOOTER)
    logger.info(f"Skill forced by the user: {skill.name!r}")
    return "\n".join(lines) + f"\n\n{text}"
