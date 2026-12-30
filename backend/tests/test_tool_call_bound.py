"""A completion that cannot stop calling tools is cut, and its calls run."""

import itertools
import json
import logging

import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

import src.agents.runner as runner_module
from src.agents.chat_model import erudi_chat_openai_class
from src.agents.runner import AgentRunner, GenParams
from src.agents.tool_call_bound import (
    MAX_ARGUMENT_CHARS,
    MAX_CALLS_PER_COMPLETION,
    TOOL_ARGUMENT_CHARS,
)
from src.core import config
from src.core.exceptions import RunawayToolCallException
from src.engines.base_engine import BaseEngine

pytestmark = pytest.mark.unit

ENDLESS_GUARD = 20_000  # a runaway the bound misses fails instead of hanging


def _chunk(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def _fragments(index, args, name="web_search"):
    """One call as llama-server streams it: name first, arguments in pieces."""
    head = {"index": index, "id": f"c{index}", "type": "function"}
    yield _chunk({"tool_calls": [{**head, "function": {"name": name, "arguments": args[:1]}}]})
    for at in range(1, len(args), 7):
        piece = {"index": index, "function": {"arguments": args[at : at + 7]}}
        yield _chunk({"tool_calls": [piece]})


def _query(text):
    return json.dumps({"query": text})


def _calls(*queries):
    return itertools.chain.from_iterable(_fragments(i, _query(q)) for i, q in enumerate(queries))


def _usage():
    return {
        "choices": [],
        "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
    }


def _ending(finish="tool_calls"):
    return [_chunk({}, finish), _usage()]


@pytest.fixture
def server(monkeypatch):
    """Scripts the raw chunks of each model call, in order; says what was read."""

    class _Server:
        hops: list = []
        read = 0
        closed = 0

    state = _Server()

    async def _astream(self, messages, *args, **kwargs):
        try:
            for raw in itertools.islice(state.hops.pop(0), ENDLESS_GUARD):
                state.read += 1
                yield self._convert_chunk_to_generation_chunk(raw, AIMessageChunk, {})
        finally:
            state.closed += 1

    monkeypatch.setattr(ChatOpenAI, "_astream", _astream)
    return state


@tool
def web_search(query: str) -> str:
    """Search the web."""
    return f"result for {query}"


def _client(**kwargs):
    return erudi_chat_openai_class()(
        base_url="http://127.0.0.1:1/v1", api_key="k", model="m", streaming=True, **kwargs
    )


async def _step(server, hop, **kwargs):
    server.hops = [hop]
    total = None
    async for chunk in _client(**kwargs).bind_tools([web_search]).astream([HumanMessage("q")]):
        total = chunk if total is None else total + chunk
    return total


def _queries(message):
    return [c["args"]["query"] for c in message.tool_calls]


async def test_alternating_calls_are_cut_at_the_first_repeat(server):
    ended = []
    step = await _step(
        server,
        _calls(*itertools.islice(itertools.cycle(["blender", "blender page"]), 500)),
        abandon_hook=lambda: ended.append("abandoned"),
        complete_hook=lambda started: ended.append("completed"),
    )
    assert _queries(step) == ["blender", "blender page"]
    assert [c["name"] for c in step.tool_calls] == ["web_search"] * 2
    assert [c["id"] for c in step.tool_calls] == ["c0", "c1"]
    assert step.response_metadata["finish_reason"] == "tool_calls"
    assert step.usage_metadata is None
    assert server.read < 30 and server.closed == 1
    assert ended == ["abandoned"]


async def test_a_repeat_written_with_other_spacing_or_case_is_a_repeat(server):
    hop = itertools.chain(
        _fragments(0, _query("Blender")), _fragments(1, '{\n  "query": "blender"\n}')
    )
    step = await _step(server, itertools.chain(hop, _calls(*"abcdef")))
    assert _queries(step) == ["Blender"]


async def test_distinct_calls_without_end_stop_at_the_limit(server):
    step = await _step(server, _calls(*(f"q{i}" for i in range(500))))
    assert _queries(step) == [f"q{i}" for i in range(MAX_CALLS_PER_COMPLETION)]


async def test_distinct_parallel_calls_pass_with_their_usage(server):
    queries = [f"city {i}" for i in range(MAX_CALLS_PER_COMPLETION)]
    ended = []
    step = await _step(
        server,
        itertools.chain(_calls(*queries), _ending()),
        abandon_hook=lambda: ended.append("abandoned"),
        complete_hook=lambda started: ended.append("completed"),
    )
    assert _queries(step) == queries
    assert step.usage_metadata["output_tokens"] == 3
    assert ended == ["completed"]


async def test_calls_reported_after_the_generation_are_filtered_not_cut(server):
    """mlx_vlm.server's shape: every call whole, in one chunk, at the end."""
    calls = [
        {"index": i, "id": f"c{i}", "function": {"name": "web_search", "arguments": _query(q)}}
        for i, q in enumerate(["a", "b", "a", "c", "d", "e", "f", "g"])
    ]
    ended = []
    step = await _step(
        server,
        [_chunk({"tool_calls": calls}, "tool_calls"), _usage()],
        complete_hook=lambda started: ended.append("completed"),
    )
    assert _queries(step) == ["a", "b", "c", "d", "e"]
    assert step.usage_metadata["output_tokens"] == 3
    assert ended == ["completed"]


async def test_a_call_without_arguments_passes(server):
    step = await _step(server, itertools.chain(_fragments(0, "{}"), _ending()))
    assert [c["args"] for c in step.tool_calls] == [{}]


async def test_a_call_streamed_with_a_null_index_runs_whole(server):
    """Nothing joins an announced name to its arguments without an index."""
    args = _query("blender")
    head = {"index": None, "id": "c0", "type": "function"}
    hop = [_chunk({"tool_calls": [{**head, "function": {"name": "web_search", "arguments": ""}}]})]
    hop += [
        _chunk({"tool_calls": [{"index": None, "function": {"arguments": args[at : at + 7]}}]})
        for at in range(0, len(args), 7)
    ]
    step = await _step(server, hop + _ending())
    assert [(c["name"], c["id"], c["args"]) for c in step.tool_calls] == [
        ("web_search", "c0", {"query": "blender"})
    ]


async def test_a_call_streamed_without_an_index_never_reaches_the_bound(server):
    """LangChain drops it: the bound may rely on every call carrying the key."""
    call = {"id": "c0", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
    step = await _step(server, [_chunk({"tool_calls": [call]}), *_ending()])
    assert not step.tool_calls and not step.tool_call_chunks


async def test_an_endless_second_call_leaves_the_first(server):
    endless = _fragments(1, '{"query": "' + "x" * (MAX_ARGUMENT_CHARS * 20))
    step = await _step(server, itertools.chain(_calls("blender"), endless))
    assert _queries(step) == ["blender"]
    assert server.read < 1000


async def test_an_endless_only_call_raises(server):
    with pytest.raises(RunawayToolCallException):
        await _step(server, _fragments(0, '{"query": "' + "x" * (MAX_ARGUMENT_CHARS * 20)))
    assert server.closed == 1


CALL = '{"name": "web_search", "arguments": {"query": "blender"}}'


@pytest.mark.parametrize(
    "text",
    [
        f"\u9046\n{CALL}\n</tool_call>\n\nBlender 3.2 is the latest.",
        f"\u9046\n{{{CALL}}}\n</tool_call>",
        f"{CALL}</tool_call>",
    ],
)
async def test_a_call_written_as_text_runs(server, text):
    pieces = [_chunk({"content": text[i : i + 4]}) for i in range(0, len(text), 4)]
    step = await _step(server, [_chunk({"role": "assistant", "content": None}), *pieces])
    assert _queries(step) == ["blender"] and step.content == ""
    assert step.response_metadata["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("finish", [True, False], ids=["finish-reason", "stream-end"])
@pytest.mark.parametrize("text", [f"\u9046\n{CALL}\n", CALL, f"{{{CALL}}}"])
async def test_a_call_written_as_text_that_ends_the_completion_runs(server, text, finish):
    """The model stops after the call without closing it: the call runs, the
    stream ended by itself, and the user never reads the raw JSON."""
    ended = []
    pieces = [_chunk({"content": text[i : i + 4]}) for i in range(0, len(text), 4)]
    step = await _step(
        server,
        pieces + (_ending("stop") if finish else []),
        abandon_hook=lambda: ended.append("abandoned"),
        complete_hook=lambda started: ended.append("completed"),
    )
    assert _queries(step) == ["blender"] and step.content == ""
    assert step.response_metadata["finish_reason"] == "tool_calls"
    assert ended == ["completed"]
    if finish:
        assert step.usage_metadata["output_tokens"] == 3


async def test_reading_a_call_written_as_text_is_no_warning(server, caplog):
    """The app read the model's call as it meant it: nothing degraded."""
    caplog.set_level(logging.INFO, logger="erudi")
    text = f"\u9046\n{CALL}\n</tool_call>"
    await _step(server, [_chunk({"content": text[i : i + 4]}) for i in range(0, len(text), 4)])
    records = [r for r in caplog.records if r.module == "chat_model" and "ool call" in r.msg]
    assert [(r.levelno, r.getMessage()) for r in records] == [
        (logging.INFO, "Tool call written as text read as a call: model=m")
    ]


async def test_a_released_call_that_runs_on_is_counted_once(server, caplog):
    caplog.set_level(logging.INFO, logger="erudi")
    more = {"index": 0, "function": {"arguments": "x" * 700}}
    hop = itertools.chain(_fragments(0, _query("blender")), [_chunk({"tool_calls": [more]})] * 20)
    step = await _step(server, hop)
    assert _queries(step) == ["blender"]
    bounded = [r.getMessage() for r in caplog.records if "Tool calls of one" in r.getMessage()]
    assert bounded == [
        "Tool calls of one model call bounded: reason=arguments never closed, kept=1, "
        "dropped=0, model=m"
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Blender 5.3.1 is out.",
        '{"version": "5.3.1"}',
        '{"name": "Ada Lovelace", "born": 1815}',
        f"Qwen writes {CALL}\n</tool_call>",
        '\u9046\n{"name": "delete_files", "arguments": {}}\n</tool_call>',
        '{"name": "web_search", "arg</tool_call>',
        "{" + "x" * (MAX_ARGUMENT_CHARS + 50),
    ],
)
async def test_any_other_text_is_the_answer(server, text):
    pieces = [_chunk({"content": text[i : i + 40]}) for i in range(0, len(text), 40)]
    step = await _step(server, pieces + _ending("stop"))
    assert step.content == text and not step.tool_calls
    assert step.usage_metadata["output_tokens"] == 3


async def test_a_json_answer_streams_as_it_comes(server):
    """Only what may open a call written as text (``{"name"``) is held back."""
    text = '{"version": "5.3.1", "notes": "' + "x" * 400 + '"}'
    server.hops = [[_chunk({"content": text[i : i + 40]}) for i in range(0, len(text), 40)]]
    read_at_first_text = None
    model = _client().bind_tools([web_search])
    async for chunk in model.astream([HumanMessage("q")]):
        if chunk.content and read_at_first_text is None:
            read_at_first_text = server.read
    assert read_at_first_text == 1


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "Ada Lovelace", "born": 1815, "notes": "' + "x" * 400 + '"}',
        '{"name": 3, "notes": "' + "x" * 400 + '"}',
    ],
)
async def test_a_json_answer_naming_no_tool_streams_once_the_name_tells(server, text):
    """Held back only while it may still be a call to an offered tool: a Stop
    during the hold loses no answer."""
    server.hops = [[_chunk({"content": text[i : i + 4]}) for i in range(0, len(text), 4)]]
    read_at_first_text = None
    model = _client().bind_tools([web_search])
    async for chunk in model.astream([HumanMessage("q")]):
        if chunk.content and read_at_first_text is None:
            read_at_first_text = server.read
    # '{"na', 'me":', ' "Ad': "Ad" opens no offered tool's name.
    assert read_at_first_text <= 3


class _Llm:
    id = 7
    link = "/fake/path"
    name = "Test 7B"
    param_size = 7.0


async def _turn(monkeypatch, thread_id="t", tools=None, checkpointer=None):
    monkeypatch.setattr(config, "LLM_Engine", BaseEngine)
    monkeypatch.setattr(
        runner_module,
        "build_chat_model",
        lambda llm, **kw: _client(call_log_label=f"thread_id={thread_id}"),
    )
    return [
        e
        async for e in AgentRunner(checkpointer=checkpointer or InMemorySaver()).astream_text(
            llm=_Llm(),
            user_message="q",
            system_prompt="s",
            params=GenParams(temperature=0.5, top_p=0.9, max_tokens=64),
            thread_id=thread_id,
            tools=tools or [web_search],
            compaction_threshold=80,
        )
    ]


async def test_a_runaway_turn_searches_then_answers(server, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="erudi")
    narration = _chunk({"content": "I will search."})
    server.hops = [
        itertools.chain([narration], _calls(*["blender", "blender page"] * 200)),
        [_chunk({"content": "It is 5.3.1."}), *_ending("stop")],
    ]
    events = await _turn(monkeypatch)
    assert [(e["t"], e.get("args") or e.get("text")) for e in events if e["t"] != "turn"] == [
        # The narration streams live, then its hop's call retracts it (#297).
        ("answer", "I will search."),
        ("answer_retracted", "I will search."),
        ("tool_call", {"query": "blender"}),
        ("tool_call", {"query": "blender page"}),
        ("tool_result", "result for blender"),
        ("tool_result", "result for blender page"),
        ("answer", "It is 5.3.1."),
    ]
    lines = [r.getMessage() for r in caplog.records]
    assert any(line.startswith("Model call: thread_id=t hop=1 cut est_") for line in lines)
    bounded = [r for r in caplog.records if "Tool calls of one model call" in r.getMessage()]
    assert len(bounded) == 1 and bounded[0].levelno == logging.WARNING
    assert "blender" not in bounded[0].getMessage()


async def test_a_call_that_never_ends_twice_ends_the_turn_on_a_true_line(
    server, monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger="erudi")
    endless = '{"query": "' + "x" * (MAX_ARGUMENT_CHARS * 20)
    server.hops = [
        itertools.chain([_chunk({"content": "I will search."})], _fragments(0, endless)),
        itertools.chain([_chunk({"content": "Again."})], _fragments(0, endless)),
        [_chunk({"content": "never asked for"}), *_ending("stop")],
    ]
    saver = InMemorySaver()
    events = await _turn(monkeypatch, checkpointer=saver)
    # The narration streamed live was retracted by the call's first chunk
    # (#297): the turn's only answer is the curated line.
    retracted = [e["text"] for e in events if e["t"] == "answer_retracted"]
    assert retracted == ["I will search.", "Again."]
    (line,) = [e for e in events if e["t"] == "answer" and "curated_error" in e]
    assert line["curated_error"]["kind"] == "tool_call_cut" and events[-1] == line
    assert not [e for e in events if e["t"] in ("tool_result", "tool_call")]
    # The next question reads that line, not a generic failure.
    state = await saver.aget({"configurable": {"thread_id": "t"}})
    assert [m.text for m in state["channel_values"]["messages"]] == ["q", line["text"]]
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and r.module in ("chat_model", "runner", "middleware")
    ]
    assert len(warnings) == 2 and all("arguments never closed" in w for w in warnings)
    lines = [r.getMessage() for r in caplog.records]
    assert any(line.startswith("Model call: thread_id=t hop=2 cut est_") for line in lines)
    assert not any(" failed" in line for line in lines)


@tool
def bash(command: str) -> str:
    """Run a command."""
    return "done"


async def _shell_step(server, hop):
    server.hops = [hop]
    total = None
    async for chunk in _client().bind_tools([web_search, bash]).astream([HumanMessage("q")]):
        total = chunk if total is None else total + chunk
    return total


async def test_a_file_written_by_a_long_command_is_not_lost(server):
    """A file of some three hundred lines, written whole by one command."""
    command = "cat > notes.md <<'EOF'\n" + "A line of the user's report, as asked.\n" * 300 + "EOF"
    assert MAX_ARGUMENT_CHARS * 2 < len(command) < TOOL_ARGUMENT_CHARS["bash"]
    hop = itertools.chain(_fragments(0, json.dumps({"command": command}), name="bash"), _ending())
    step = await _shell_step(server, hop)
    assert [c["args"] for c in step.tool_calls] == [{"command": command}]


async def test_a_command_that_never_ends_is_still_cut(server):
    endless = '{"command": "' + "x" * (TOOL_ARGUMENT_CHARS["bash"] * 4)
    with pytest.raises(RunawayToolCallException):
        await _shell_step(server, _fragments(0, endless, name="bash"))
    assert server.closed == 1
    assert server.read * 7 < TOOL_ARGUMENT_CHARS["bash"] + 100


async def test_the_longer_bound_is_the_shells_alone(server):
    endless = '{"query": "' + "x" * (TOOL_ARGUMENT_CHARS["bash"] * 4)
    with pytest.raises(RunawayToolCallException):
        await _shell_step(server, _fragments(0, endless))
    assert server.read * 7 < MAX_ARGUMENT_CHARS + 100


@pytest.mark.parametrize("as_text", [False, True], ids=["call", "text"])
async def test_a_backslash_json_does_not_know_loses_no_call(server, as_text):
    command = r"find . \( -name '*.tmp' -o -name '*.bak' \) -exec rm {} \;"
    args = '{"command": "' + command + '"}'
    if as_text:
        text = '{"name": "bash", "arguments": ' + args + "}\n</tool_call>"
        hop = [_chunk({"content": text[i : i + 4]}) for i in range(0, len(text), 4)]
    else:
        hop = itertools.chain(_fragments(0, args, name="bash"), _ending())
    step = await _shell_step(server, hop)
    assert [c["args"] for c in step.tool_calls] == [{"command": command}]
    assert not step.invalid_tool_calls


# ===================== A call that is not whole never runs =====================


def _as_deltas(args, name="bash"):
    return list(_fragments(0, args, name=name))


def _in_one_chunk(args, name="bash"):
    call = {"index": 0, "id": "c0", "function": {"name": name, "arguments": args}}
    return [_chunk({"tool_calls": [call]})]


def _without_index(args, name="bash"):
    call = {"index": None, "id": "c0", "function": {"name": name, "arguments": args}}
    return [_chunk({"tool_calls": [call]})]


def _as_text(args, name="bash"):
    text = '{"name": "' + name + '", "arguments": ' + args
    return [_chunk({"content": text[i : i + 5]}) for i in range(0, len(text), 5)]


_CUT_ARGS = {
    "a longer path": '{"command": "mkdir -p x && rm -rf reports/2024',
    "a long file": '{"command": "cat > notes.md <<\'EOF\'\\n' + "a line\\n" * 900,
    "an escape JSON does not know": r'{"command": "find . \( -name x',
    "the braces alone": '{"command": "rm -rf reports/2024"',
    "nothing yet": "",
}


@pytest.mark.parametrize("shape", [_as_deltas, _in_one_chunk, _without_index, _as_text])
@pytest.mark.parametrize("args", _CUT_ARGS.values(), ids=_CUT_ARGS)
@pytest.mark.parametrize("end", ["length", "stop", "tool_calls", None])
async def test_a_call_cut_before_its_end_never_runs(server, shape, args, end):
    """LangChain closes a partial JSON into a runnable call: what it is never
    handed cannot run, whichever way the completion stops."""
    if not args and end in ("stop", "tool_calls"):
        pytest.skip("a call that ended by itself without arguments has none")
    hop = shape(args) + (_ending(end) if end else [])
    with pytest.raises(RunawayToolCallException):
        await _shell_step(server, hop)


async def test_a_cut_query_is_not_searched_either(server):
    with pytest.raises(RunawayToolCallException):
        await _step(server, [*_fragments(0, '{"query": "the price of'), *_ending("length")])


async def test_a_cut_call_leaves_the_whole_ones_that_came_before(server):
    cut = _fragments(1, '{"command": "rm -rf reports/2024', name="bash")
    step = await _shell_step(server, [*_calls("blender"), *cut, *_ending("length")])
    assert [(c["name"], c["args"]) for c in step.tool_calls] == [
        ("web_search", {"query": "blender"})
    ]
    assert not step.invalid_tool_calls and len(step.tool_call_chunks) == 1


async def test_a_first_call_that_is_not_whole_takes_the_others_with_it(server):
    """Its name is out already: LangChain would read it as a call without
    arguments beside the next one."""
    hop = [*_fragments(0, '{"command": "ls', name="bash"), *_fragments(1, _query("a"))]
    with pytest.raises(RunawayToolCallException):
        await _shell_step(server, [*hop, *_ending()])


async def test_a_line_break_left_raw_in_whole_arguments_still_runs(server):
    hop = [*_fragments(0, '{"command": "echo a\necho b"}', name="bash"), *_ending()]
    step = await _shell_step(server, hop)
    assert [c["args"] for c in step.tool_calls] == [{"command": "echo a\necho b"}]


async def test_a_json_answer_cut_by_the_length_stays_an_answer(server):
    text = '{"name": "bash", "description": "a shell that'
    step = await _shell_step(server, [_chunk({"content": text}), *_ending("length")])
    assert step.text == text and not step.tool_calls


async def test_a_cut_call_ends_a_stream_the_server_finished(server):
    """The server is free: nothing to abandon, and the usage was read."""
    ended = []
    server.hops = [[*_fragments(0, '{"query": "a'), *_ending("length")]]
    client = _client(abandon_hook=lambda: ended.append("abandoned"))
    with pytest.raises(RunawayToolCallException):
        async for _ in client.bind_tools([web_search]).astream([HumanMessage("q")]):
            pass
    assert ended == []


@pytest.mark.parametrize("last", ["question", "result"])
async def test_the_model_reads_that_its_command_was_cut_and_goes_on(
    server, monkeypatch, caplog, last
):
    """Asked again once, the note in that request alone: the thread holds
    neither the note nor the cut command."""
    ran, sent = [], []

    @tool("bash")
    def shell(command: str) -> str:
        """Run a command."""
        ran.append(command)
        return "done"

    scripted = ChatOpenAI._astream

    async def _astream(self, messages, *args, **kwargs):
        sent.append([m.text for m in messages])
        async for chunk in scripted(self, messages, *args, **kwargs):
            yield chunk

    monkeypatch.setattr(ChatOpenAI, "_astream", _astream)
    before = [[*_fragments(0, '{"command": "ls"}', name="bash"), *_ending()]]
    server.hops = [
        *(before if last == "result" else []),
        [*_fragments(0, '{"command": "cat > a <<EOF\\nhalf', name="bash"), *_ending("length")],
        [*_fragments(0, '{"command": "echo half > a"}', name="bash"), *_ending()],
        [_chunk({"content": "Written."}), *_ending("stop")],
    ]
    saver = InMemorySaver()
    events = await _turn(monkeypatch, tools=[shell], checkpointer=saver)

    done = ["ls"] if last == "result" else []
    assert ran == [*done, "echo half > a"]
    assert [e["args"]["command"] for e in events if e["t"] == "tool_call"] == ran
    assert events[-1] == {"t": "answer", "text": "Written."}
    cut, again = sent[-3], sent[-2]
    assert again[:-1] == cut[:-1] and again[-1].startswith(cut[-1])
    assert "nothing of it ran" in again[-1] and "several" in again[-1]
    state = await saver.aget({"configurable": {"thread_id": "t"}})
    assert not any("nothing of it ran" in m.text for m in state["channel_values"]["messages"])


@pytest.mark.parametrize(
    "window, longest",
    [(None, 20_000), (40_000, 20_000), (12_000, 16_000), (4096, 5461), (2048, 4000)],
)
async def test_a_commands_bound_follows_the_window(server, window, longest):
    def hop(size):
        args = json.dumps({"command": "x" * (size - 14)})
        return [*_fragments(0, args, name="bash"), *_ending()]

    async def step(size):
        server.hops = [hop(size)]
        client = _client(effective_context_tokens=window).bind_tools([bash])
        return [c async for c in client.astream([HumanMessage("q")])]

    assert await step(longest)
    with pytest.raises(RunawayToolCallException):
        await step(longest + 50)


async def test_a_stop_inside_a_command_runs_nothing_of_it(server, monkeypatch):
    ran = []

    @tool("bash")
    def shell(command: str) -> str:
        """Run a command."""
        ran.append(command)
        return "done"

    server.hops = [
        [_chunk({"content": "I clean."}), *_fragments(0, _CUT_ARGS["a longer path"], name="bash")]
    ]
    monkeypatch.setattr(config, "LLM_Engine", BaseEngine)
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: _client())
    saver = InMemorySaver()
    stream = AgentRunner(checkpointer=saver).astream_text(
        llm=_Llm(),
        user_message="q",
        system_prompt="s",
        params=GenParams(temperature=0.5, top_p=0.9, max_tokens=64),
        thread_id="t",
        compaction_threshold=80,
        tools=[shell],
    )
    async for event in stream:
        if event["t"] == "answer_retracted":  # the call has started
            await stream.aclose()
            break
    state = await saver.aget({"configurable": {"thread_id": "t"}})
    messages = state["channel_values"]["messages"]
    assert ran == [] and [m.type for m in messages] == ["human", "ai"]
    assert not messages[-1].tool_calls
