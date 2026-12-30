"""An image the agent asks to see again reaches the model (#890).

The runner's real graph, the real shell; the model's requests are recorded.
The thread keeps the image in the tool's result; the request carries it as a
user message after the results of the step, the one place both servers read
an image from (mlx-vlm drops one in a tool message).
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image
from pydantic import Field

from src.agents import runner as runner_module
from src.agents.image_costs import IMAGE_COSTS_KWARG, ImagePricer, request_image_stamp
from src.agents.middleware import (
    SHOWN_LINE,
    _ImageCostMiddleware,
    show_images,
    strip_images,
)
from src.agents.permission_middleware import REFUSED_BY_RULE
from src.agents.runner import AgentRunner
from src.agents.token_accounting import last_human_index
from src.agents.tools import TurnToolContext
from src.domains.conversations import workdirs
from src.engines import alternation_capability
from src.engines.alternation_capability import TOOL_USER, USER_USER
from src.engines.image_tokens import ImageTokenRule
from src.shell.documents import Documents
from src.shell.tool import ShellTurn, bash_tool
from tests import test_shell_turns as turns
from tests._helpers import ToolableFakeChatModel
from tests.test_image_cost_consumers import _entry
from tests.test_shell_turns import Shell, _bash, _Store, _tool_results

home, _engine = turns.home, turns._engine  # fixtures

pytestmark = pytest.mark.unit

_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


class _Recording(ToolableFakeChatModel):
    requests: Any = Field(default_factory=list)

    def _generate(self, messages, *args, **kwargs):
        self.requests.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def _shell(home, store, vision=True):
    shell = Shell(home, store)
    folder = shell.folder / "attachments"
    workdirs.ensure_workdir(shell.workdir_id, ephemeral=False)
    folder.mkdir()
    Image.new("RGB", (40, 20), "red").save(folder / "p.png")
    shell.turn = ShellTurn(
        5,
        shell.folder,
        ensure_workdir=lambda: shell.folder,
        home=home,
        store=store,
        documents=Documents(folder, vision=vision),
        hidden=frozenset({"attachments"}),
    )
    return shell


async def _turn(monkeypatch, shell, checkpointer, *messages, vision=True):
    model = _Recording(messages=iter(messages))
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: model)
    events = []
    try:
        async for event in AgentRunner(checkpointer=checkpointer).astream_text(
            llm=turns._Llm(),
            user_message="what colour is it?",
            system_prompt="s",
            params=turns._PARAMS,
            thread_id="5",
            tools=[bash_tool(shell.turn)],
            context=TurnToolContext(shell=shell.turn),
            permissions=runner_module.TurnPermissions(5, shell.store),
            supports_vision=vision,
            compaction_threshold=80,
        ):
            events.append(event)
    finally:
        shell.turn.end_run()
    return events, model.requests


def _look():
    return AIMessage(content="", tool_calls=[_bash("look /erudi/attachments/p.png", "c1")])


async def test_the_model_sees_the_image_after_the_result(monkeypatch, home):
    shell, checkpointer = _shell(home, _Store()), InMemorySaver()
    events, requests = await _turn(
        monkeypatch, shell, checkpointer, _look(), AIMessage(content="Red.")
    )

    *_, result, shown = requests[-1]
    assert result.type == "tool" and "p.png: shown to you" in result.content
    assert shown.type == "human"
    assert shown.content[0] == {"type": "text", "text": SHOWN_LINE}
    assert shown.content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    # The thread holds one message for it, the tool's.
    (kept,) = await _tool_results(checkpointer)
    assert [p["type"] for p in kept.content] == ["text", "image_url"]
    # Nothing of its bytes on the wire nor in the trace.
    (said,) = [e for e in events if e["t"] == "tool_result"]
    assert "base64" not in said["text"] and "p.png" in said["text"]

    # A later turn sends the same bytes at the same place.
    _, later = await _turn(monkeypatch, shell, checkpointer, AIMessage(content="Still red."))
    assert later[-1][: len(requests[-1])] == requests[-1]


async def test_a_model_without_vision_later_reads_its_mention(monkeypatch, home):
    shell, checkpointer = _shell(home, _Store()), InMemorySaver()
    await _turn(monkeypatch, shell, checkpointer, _look(), AIMessage(content="Red."))
    _, requests = await _turn(
        monkeypatch, shell, checkpointer, AIMessage(content="Hm."), vision=None
    )
    (result,) = [m for m in requests[-1] if m.type == "tool"]
    assert result.content.endswith("[image]")
    assert len([m for m in requests[-1] if m.type == "human"]) == 2


async def test_a_refused_read_shows_nothing(monkeypatch, home):
    shell, checkpointer = _shell(home, _Store(rules={"files.read": "refuse"})), InMemorySaver()
    await _turn(monkeypatch, shell, checkpointer, _look(), AIMessage(content="No."))
    (result,) = await _tool_results(checkpointer)
    assert result.content == REFUSED_BY_RULE


async def test_a_strict_template_keeps_its_alternation(monkeypatch, home):
    monkeypatch.setattr(
        alternation_capability, "model_alternation_rules", lambda _link: (USER_USER, TOOL_USER)
    )
    shell = _shell(home, _Store())
    _, requests = await _turn(
        monkeypatch, shell, InMemorySaver(), _look(), AIMessage(content="Red.")
    )
    assert [m.type for m in requests[-1]][-3:] == ["tool", "ai", "human"]


def _result(call, *parts, **kwargs):
    return ToolMessage(
        content=list(parts), tool_call_id=call, id=f"m-{call}", name="bash", **kwargs
    )


def test_the_images_follow_every_result_of_their_step():
    text = {"type": "text", "text": "a.png: shown"}
    messages = [
        HumanMessage("q", id="q"),
        AIMessage("", tool_calls=[_bash("look a.png", "1"), _bash("look b.png", "2")]),
        _result("1", text, _IMAGE),
        ToolMessage("b", tool_call_id="2", name="bash", id="m-2"),
        AIMessage("done"),
    ]
    sent = show_images(messages)
    assert [m.type for m in sent] == ["human", "ai", "tool", "tool", "human", "ai"]
    assert sent[2].content == "a.png: shown"
    # It bounds no turn: the question is still the first message.
    assert last_human_index(sent) == 0
    assert show_images(messages[:2]) == messages[:2]


def test_a_measured_cost_goes_back_to_the_result(monkeypatch):
    message = _result(
        "1",
        {"type": "text", "text": "x"},
        _IMAGE,
        _IMAGE,
        additional_kwargs={
            IMAGE_COSTS_KWARG: [_entry(n=100, measured=False), _entry(n=200, measured=False)]
        },
    )
    (one,) = strip_images([message], vision=True, single_image=True)
    _tool, shown = show_images([one])
    stamp = request_image_stamp([shown], ImagePricer(None))
    assert stamp["erudi_request_new_images"] == [["m-1", 1, 200]]


async def test_a_usage_corrects_the_cost_the_result_stores():
    rule = ImageTokenRule.__new__(ImageTokenRule)  # its family alone is read
    object.__setattr__(rule, "family", _entry(n=1)["family"])
    message = _result(
        "1", _IMAGE, additional_kwargs={IMAGE_COSTS_KWARG: [_entry(n=100, measured=False)]}
    )
    answer = AIMessage(
        "Red.",
        usage_metadata={"input_tokens": 160, "output_tokens": 1, "total_tokens": 161},
        response_metadata={
            "erudi_request_est": 90,
            "erudi_request_image_est": 85,
            "erudi_request_image_real": 0,
            "erudi_request_new_images": [["m-1", 0, 100]],
        },
    )
    update = await _ImageCostMiddleware(rule).aafter_model({"messages": [message, answer]}, None)
    (written,) = update["messages"]
    assert written.id == "m-1" and written.type == "tool"
    assert written.additional_kwargs[IMAGE_COSTS_KWARG][0]["measured"] is True


@pytest.mark.parametrize("vision", [True, False])
def test_the_model_reads_of_look_only_when_it_sees(home, vision):
    description = bash_tool(_shell(home, _Store(), vision).turn).description
    assert ("look <image>" in description) is vision
    assert "doc <file>" in description and "/erudi/attachments" in description
