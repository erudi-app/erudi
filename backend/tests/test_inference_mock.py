"""The inference mock (``tools/inference-mock/mock_server.py``, plan #739 §3.3).

The end-to-end suites replace the inference children with this process. These
tests hold it to what Erudi sends and reads:

* its argv is strict: the real spawn argv of every engine is accepted, any
  other flag exits 2, and ``--list-devices`` answers like llama-server;
* the reading rule: the turn's message is the last ``user`` message carrying
  a ``[MOCK:`` directive (a slipped message carries none), with the canonical
  examples, a knowledge-base merge, a folded system prompt, ``oom`` answered
  inertly, titles, pings and compactions kept apart;
* token holds: ``held-<token>`` written on entry and removed at the end,
  ``release-<token>`` consumed, a regenerate replays, a restarted mock holds
  nothing, ``/health`` answers during a hold, a hold that times out cuts the
  connection and the turn fails, a Stop is seen as an EOF;
* the stateless arity of ``tool=`` / ``tool-hold`` / ``answer-hold``, a
  deterministic ``usage``, ``echo-history`` and ``echo-summary``;
* Erudi's own client (``Erudi_Chat_OpenAI``) and engines against it: the real
  ``CPU_Engine`` spawn through the seam, the probe, ``/props``, the SSE parser.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import get_buffer_string

from tests._inference_mock import (
    KEY,
    MAKE_FIXTURE_GGUF,
    MAKE_FIXTURE_MLX,
    MOCK_SERVER,
    free_port,
    load,
    running,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def mock():
    return load(MOCK_SERVER)


@pytest.fixture
def control(monkeypatch, tmp_path):
    directory = tmp_path / "control"
    directory.mkdir()
    monkeypatch.setenv("ERUDI_MOCK_CONTROL_DIR", str(directory))
    return directory


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    out = tmp_path_factory.mktemp("mock-fixtures")
    gguf = load(MAKE_FIXTURE_GGUF)
    mlx = load(MAKE_FIXTURE_MLX)
    return {
        **{variant: gguf.build(variant, out / "gguf") for variant in gguf.VARIANTS},
        "mlx": mlx.build(out / "mlx"),
    }


@pytest.fixture
def gguf_model(fixtures):
    """The GGUF of the with-template fixture."""
    return next(fixtures["template"].glob("*.gguf"))


def _llama_args(model: Path, *extra: str) -> list[str]:
    return [
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--api-key",
        KEY,
        "--no-slots",
        "--no-webui",
        *extra,
    ]


def _mlx_args(model: Path, *extra: str) -> list[str]:
    return ["--model", str(model), "--port", "0", "--api-key", KEY, *extra]


def _embedding_args(snapshot: Path, *extra: str) -> list[str]:
    return ["--embedding-model", str(snapshot), "--port", "0", "--api-key", KEY, *extra]


def _auth() -> dict:
    return {"Authorization": f"Bearer {KEY}"}


def _wait(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


async def _await(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return predicate()


def _journal(control: Path) -> list[dict]:
    """Every record of the journals; a last line still being written is skipped."""
    records = []
    for path in sorted(control.glob("journal-*.ndjson")):
        lines = path.read_text(encoding="utf-8").split("\n")
        records += [json.loads(line) for line in lines[:-1] if line]
        if lines[-1]:
            try:
                records.append(json.loads(lines[-1]))
            except ValueError:
                pass  # a partial last line: the writer has not finished it
    return records


def _user(text, **extra):
    return {"role": "user", "content": text, **extra}


def _call(name="calculator", call_id="AbCdEf123", arguments='{"expression": "6*7"}'):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        ],
    }


def _tool(call_id="AbCdEf123", content="42"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


_CALCULATOR = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
}
_SEARCH_KB = {
    "type": "function",
    "function": {
        "name": "search_knowledge_base",
        "description": "Search the knowledge base.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}


def _chat(messages, tools=None, **extra):
    body = {"model": "erudi-1", "messages": messages, "stream": True, **extra}
    if tools:
        body["tools"] = tools
    return body


# ====================== the argv ======================


def _run(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(MOCK_SERVER), *args], capture_output=True, text=True, timeout=timeout
    )


def _refused(mock, args: list[str], match: str = "") -> None:
    """``args`` is refused at parsing: the mock's ``main`` prints the
    ``UsageError`` and exits 2 (held by ``test_an_unknown_flag_exits_2``)."""
    with pytest.raises(mock.UsageError, match=match):
        mock.parse_argv(args)


class TestArgv:
    def test_an_unknown_flag_exits_2(self, mock, fixtures, gguf_model):
        result = _run(*_llama_args(gguf_model, "--threads", "4"))
        assert result.returncode == 2
        assert "--threads" in result.stderr
        # Each mode has its own table: an mlx-vlm flag Erudi never passes.
        _refused(mock, _mlx_args(fixtures["mlx"], "--trust-remote-code"), "--trust-remote-code")

    def test_an_argv_with_no_mode_exits_2(self, mock):
        _refused(mock, ["--port", "1234"], "no mode")

    def test_a_flag_given_twice_exits_2(self, mock, gguf_model):
        _refused(mock, _llama_args(gguf_model, "--jinja", "--jinja"), "given twice")

    def test_a_host_other_than_loopback_exits_2(self, mock, gguf_model):
        args = _llama_args(gguf_model)
        args[args.index("--host") + 1] = "0.0.0.0"
        _refused(mock, args, "127.0.0.1 only")

    def test_a_non_integer_value_exits_2(self, mock, gguf_model):
        _refused(mock, _llama_args(gguf_model, "-c", "big"), "expects an integer")

    def test_a_model_that_is_not_a_gguf_fails_like_the_server(self, tmp_path):
        bogus = tmp_path / "bogus.gguf"
        bogus.write_bytes(b"NOPE")
        result = _run(*_llama_args(bogus))
        assert result.returncode == 1
        assert "failed to load model" in result.stderr

    def test_list_devices_answers_like_llama_server(self):
        from src.engines import cuda_memory

        result = _run("--list-devices")
        assert result.returncode == 0
        assert cuda_memory.list_devices_memory_mib(result.stdout) == (8192, 8192)

    @pytest.mark.parametrize("mode", ["llama", "mlx", "mlx-embeddings"])
    def test_the_mock_flags_are_accepted_in_every_mode(self, mock, fixtures, gguf_model, mode):
        build = {
            "llama": lambda *e: _llama_args(gguf_model, *e),
            "mlx": lambda *e: _mlx_args(fixtures["mlx"], *e),
            "mlx-embeddings": lambda *e: _embedding_args(fixtures["mlx"], *e),
        }[mode]
        config = mock.parse_argv(build("--mock-loading-ms", "300", "--mock-hold-timeout-s", "2"))
        assert config.mode == mode
        assert config.loading_s == 0.3
        assert config.hold_timeout_s == 2.0

    @pytest.mark.parametrize("mode", ["llama", "mlx", "mlx-embeddings"])
    def test_a_missing_api_key_exits_2(self, mock, fixtures, gguf_model, mode):
        args = {
            "llama": _llama_args(gguf_model),
            "mlx": _mlx_args(fixtures["mlx"]),
            "mlx-embeddings": _embedding_args(fixtures["mlx"]),
        }[mode]
        at = args.index("--api-key")
        _refused(mock, [*args[:at], *args[at + 2 :]], "--api-key")

    @pytest.mark.parametrize("flag", ["--no-slots", "--no-webui"])
    def test_llama_without_a_closing_flag_exits_2(self, mock, gguf_model, flag):
        args = _llama_args(gguf_model)
        args.remove(flag)
        _refused(mock, args, flag)

    def test_a_server_without_a_key_accepts_nothing(self, mock, gguf_model):
        config = mock.parse_argv(_llama_args(gguf_model))
        config.api_key = None
        with running(config) as (_s, url):
            assert requests.get(f"{url}/health", timeout=5).status_code == 200
            for headers in (None, {"Authorization": "Bearer None"}, {"Authorization": "Bearer "}):
                assert requests.get(f"{url}/props", headers=headers, timeout=5).status_code == 401

    def test_the_key_never_reaches_the_journal(self, mock, control, gguf_model):
        with running(_llama_args(gguf_model)):
            pass
        spawn = [r for r in _journal(control) if r["event"] == "spawn"]
        assert spawn and KEY not in json.dumps(spawn)
        assert "<redacted>" in spawn[0]["argv"]


def _serve_until_healthy(argv: list[str], port: int, headers=None) -> None:
    """Start ``argv``; wait for ``/health`` 200 on ``port``; stop it."""
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        url = f"http://127.0.0.1:{port}/health"

        def healthy():
            assert proc.poll() is None, proc.stderr.read().decode("utf-8", "replace")
            try:
                return requests.get(url, headers=headers, timeout=1).status_code == 200
            except requests.RequestException:
                return False

        assert _wait(healthy, timeout=60)
    finally:
        proc.terminate()
        proc.wait(timeout=30)


class TestRealArgvIsAccepted:
    """The argv each engine really builds starts the mock (it would exit 2
    on any flag it does not know)."""

    def test_cpu(self, fixtures):
        from src.engines.cpu_engine import CPU_Engine

        model = next(p for p in fixtures["vision"].glob("*.gguf") if "mmproj" not in p.name)
        port = free_port()
        argv = CPU_Engine._full_spawn_argv(
            program=[sys.executable, str(MOCK_SERVER)],
            model_path=model,
            alias="erudi-1",
            port=port,
            api_key=KEY,
            ctx_size=4096,
            gpu_layers=0,
        )
        assert "--mmproj" in argv
        _serve_until_healthy(argv, port)

    def test_cuda_left_to_fit(self, fixtures, gguf_model):
        from src.engines.cuda_engine import CUDA_Engine

        port = free_port()
        argv = CUDA_Engine._full_spawn_argv(
            program=[sys.executable, str(MOCK_SERVER)],
            model_path=gguf_model,
            alias="erudi-1",
            port=port,
            api_key=KEY,
            ctx_size=None,
            gpu_layers=-1,
            fit_target_mib=2048,
        )
        _serve_until_healthy(argv, port)

    def test_mlx_chat(self, monkeypatch, tmp_path, fixtures):
        from src.engines import mlx_engine

        args = _captured_mlx_args(monkeypatch, tmp_path, mlx_engine)
        mlx_engine.MLX_Engine._spawn_child(
            model_path=fixtures["mlx"], alias="erudi-1", port=free_port()
        )
        argv = args[0][0]
        assert "--max-kv-size" in argv, "the fixture declares its trained window"
        mock_argv = _seam_argv(monkeypatch, "ERUDI_MOCK_MLX_SERVER", args[0])
        port = int(argv[argv.index("--port") + 1])
        key = argv[argv.index("--api-key") + 1]
        _serve_until_healthy(
            [sys.executable, *mock_argv], port, headers={"Authorization": f"Bearer {key}"}
        )

    def test_mlx_embeddings(self, monkeypatch, tmp_path):
        from src.ingestion import mlx_embedder

        args = _captured_mlx_args(monkeypatch, tmp_path, mlx_embedder)
        snapshot = tmp_path / "e5"
        snapshot.mkdir()
        port = free_port()
        mlx_embedder.spawn(port=port, api_key=KEY, model_path=snapshot, log_path=None)
        mock_argv = _seam_argv(monkeypatch, "ERUDI_MOCK_MLX_EMBEDDER", args[0])
        _serve_until_healthy([sys.executable, *mock_argv], port, headers=_auth())


def _seam_argv(monkeypatch, variable: str, process_args: tuple) -> list[str]:
    """The argv the MLX seam (``src.seams.mlx.mock_server_main``) hands the
    double for the args the engine passed to ``mp.Process``: the runner's
    own call, with ``runpy`` replaced by a recorder."""
    import runpy

    from src.seams import mlx as mlx_seam

    argv, _log, apc, queue_timeout, watch, _pid = process_args
    monkeypatch.setenv(variable, str(MOCK_SERVER))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    seen: dict = {}
    monkeypatch.setattr(
        runpy, "run_path", lambda path, run_name: seen.update(argv=list(sys.argv), path=path)
    )
    # The parameters exactly as ``run_mlx_vlm_server`` records them.
    params = {"apc_num_blocks": apc, "token_queue_timeout_s": queue_timeout, "watch_parent": watch}
    main = mlx_seam.mock_server_main(list(argv), params)
    assert main is not None, "the seam did not arm"
    main()
    assert seen["path"] == str(MOCK_SERVER)
    return seen["argv"]


def _captured_mlx_args(monkeypatch, tmp_path, module) -> list:
    """Record the ``mp.Process`` args ``module`` spawns with."""
    monkeypatch.setenv("ERUDI_DATA_ROOT", str(tmp_path / "root"))
    calls: list = []

    class _Recorder:
        pid = 4242

        def __init__(self, target=None, args=(), daemon=None):
            calls.append(args)

        def start(self):
            pass

    monkeypatch.setattr(module.mp, "Process", _Recorder)
    return calls


# ====================== the reading rule ======================


Q1 = "first question [MOCK:tool=calculator]"
G = "a message slipped in while the model answers"


class TestReadingRule:
    """The turn's message: the last ``user`` message carrying a directive."""

    def test_a_new_question_after_a_tool_step(self, mock):
        messages = [_user(Q1), _call(), _tool(), _user("q2 [MOCK:tokens=3]")]
        assert mock.select_carrier(messages) == 3
        plan = mock.plan_request(_chat(messages, [_CALCULATOR]))
        assert plan.kind == "text" and len(plan.content) == 3

    def test_a_slipped_message_after_a_tool_step(self, mock):
        messages = [_user(Q1), _call(), _tool(), _user(G)]
        assert mock.select_carrier(messages) == 0
        # The carrier's tool already ran: this hop answers in text.
        assert mock.plan_request(_chat(messages, [_CALCULATOR])).kind == "text"

    def test_a_slipped_message_after_an_empty_separator(self, mock):
        messages = [
            _user(Q1),
            _call(),
            _tool(),
            {"role": "assistant", "content": ""},
            _user(G),
        ]
        assert mock.select_carrier(messages) == 0

    def test_a_new_question_after_a_slipped_message_and_its_answer(self, mock):
        messages = [
            _user(Q1),
            _call(),
            _tool(),
            _user(G),
            {"role": "assistant", "content": "a1"},
            _user("q2 [MOCK:tokens=2]"),
        ]
        assert mock.select_carrier(messages) == 5

    def test_a_new_question_after_an_interrupted_answer(self, mock):
        messages = [
            _user(Q1),
            _call(),
            _tool(),
            {"role": "assistant", "content": "an interrupted ans"},
            _user("q2 [MOCK:tokens=2]"),
        ]
        assert mock.select_carrier(messages) == 4

    def test_a_knowledge_base_block_merged_into_the_message(self, mock):
        block = "Context from the knowledge base:\n[document_name:guide.md]\nSome excerpt."
        merged = f"{block}\n\nwhat does the guide say? [MOCK:tokens=4]\n\nAnswer in English."
        messages = [_user("old [MOCK:tokens=9]"), {"role": "assistant", "content": "x"}]
        messages.append(_user(merged))
        assert mock.select_carrier(messages) == 2
        assert len(mock.plan_request(_chat(messages)).content) == 4
        # The multimodal form of the merge: the text part carries it.
        messages[2] = _user(
            [
                {"type": "text", "text": merged},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ]
        )
        assert mock.select_carrier(messages) == 2

    def test_a_system_prompt_folded_into_the_first_message(self, mock):
        folded = "You are Erudi, a helpful assistant.\n\nfind the guide [MOCK:tool=search_knowledge_base]"
        plan = mock.plan_request(_chat([_user(folded)], [_SEARCH_KB]))
        assert plan.kind == "tool_call"
        # The query is the user's own words, not the folded system prompt.
        assert json.loads(plan.tool_arguments) == {"query": "find the guide"}

    def test_a_compaction_summary_is_never_the_carrier(self, mock):
        from src.agents.runner import SUMMARY_MESSAGE_PREFIX

        summary = SUMMARY_MESSAGE_PREFIX + "- q [MOCK:tokens=9]"
        messages = [_user(summary), _user("new [MOCK:tokens=2]")]
        assert mock.select_carrier(messages) == 1
        assert mock.select_carrier([_user(summary), _user(G)]) is None

    def test_the_note_after_a_slipped_message_is_never_read(self, mock):
        """The note quotes the question, its directives whole or cut."""
        from src.agents.mid_turn import PENDING_NOTE

        for quoted in (Q1, Q1[: Q1.index("tool=")]):
            note = PENDING_NOTE.replace("{messages}", f"1. {quoted}\n2. {G}")
            for content in (
                f"{G}\n\n{note}",
                [{"type": "text", "text": G}, {"type": "text", "text": note}],
            ):
                messages = [_user(Q1), _call(), _tool(), _user(content)]
                assert mock.select_carrier(messages) == 0
                assert mock.plan_request(_chat(messages, [_CALCULATOR])).kind == "text"

    def test_the_note_opens_as_the_backend_writes_it(self, mock):
        from src.agents.mid_turn import PENDING_NOTE_OPENING

        helper = Path(__file__).parents[2] / "frontend" / "e2e" / "helpers" / "conversation.js"
        assert mock.PENDING_NOTE_OPENING == PENDING_NOTE_OPENING
        assert f'"{PENDING_NOTE_OPENING}"' in helper.read_text(encoding="utf-8")

    def test_oom_is_answered_once_then_inert(self, mock):
        first = [_user("boom [MOCK:error=oom]")]
        plan = mock.plan_request(_chat(first))
        assert (plan.kind, plan.status) == ("oom", 500)
        after = first + [
            {"role": "assistant", "content": "Something went wrong."},
            _user("again [MOCK:tokens=2]"),
        ]
        plan = mock.plan_request(_chat(after))
        assert plan.kind == "text" and len(plan.content) == 2

    def test_no_carrier_answers_the_default(self, mock):
        plan = mock.plan_request(_chat([_user("hello")]))
        assert plan.kind == "text" and len(plan.content) == mock.DEFAULT_TOKENS

    def test_an_unknown_directive_is_refused(self, mock):
        plan = mock.plan_request(_chat([_user("x [MOCK:explode]")]))
        assert (plan.kind, plan.status) == ("error", 400)
        assert "explode" in plan.message


class TestSignals:
    """Titles, the readiness ping and compactions: told apart by the shape
    Erudi really sends, never by a directive."""

    @pytest.mark.parametrize("model_type", ["qwen2", "mistral"])
    def test_a_title_request(self, mock, model_type):
        from src.domains.conversations.services import ConversationService

        question = "explain this [MOCK:error=oom]"
        prompt = ConversationService._build_title_prompt_text(None, question, model_type)
        plan = mock.plan_request(_chat([_user(prompt)], max_tokens=12))
        assert plan.kind == "title"
        assert "".join(plan.content) == mock.TITLE_TEXT

    def test_the_readiness_ping_and_the_mlx_barrier(self, mock, monkeypatch, fixtures):
        """Both requests, as the engines really send them, are pings."""
        from src.engines import base_chat_server_engine, mlx_engine

        sent: list = []

        def record(url, json=None, **_kw):
            sent.append(json)
            raise requests.ConnectionError("recorded")

        for module in (base_chat_server_engine, mlx_engine):
            monkeypatch.setattr(module.requests, "post", record)
            monkeypatch.setattr(
                module.requests, "get", lambda *a, **k: SimpleNamespace(status_code=200)
            )
        with pytest.raises(Exception):
            base_chat_server_engine.BaseChatServerEngine._probe_ready(
                "http://127.0.0.1:1", model_field="erudi-1"
            )
        handle = {"base_url": "http://127.0.0.1:1", "model_path": str(fixtures["mlx"])}
        mlx_engine.MLX_Engine._send_barrier(handle, None, reason="t", purpose="claim", timeout_s=1)
        assert len(sent) == 2
        for body in sent:
            assert mock.plan_request(body).kind == "ping", body

    def test_a_turn_whose_budget_is_one_token_is_not_a_ping(self, mock):
        plan = mock.plan_request(_chat([_user("[MOCK:tokens=3]")], max_tokens=1))
        assert plan.kind == "text" and len(plan.content) == 3

    def _summary_prompt(self, messages):
        from src.agents.runner import summary_request

        return summary_request(messages)

    def test_echo_summary_echoes_the_pool_of_a_compaction(self, mock):
        from src.agents.runner import summary_rejection

        pool = [
            HumanMessage("my name is Ada [MOCK:echo-summary]"),
            AIMessage("Nice to meet you, Ada."),
            HumanMessage("I live in Lisbon [MOCK:tokens=3]"),
            AIMessage("tok1 tok2 tok3"),
        ]
        plan = mock.plan_request(_chat([_user(self._summary_prompt(pool))]))
        summary = "".join(plan.content)
        assert plan.kind == "summary"
        assert summary.startswith("[echo-summary]\n")
        # The pool, its directives written inert: an echo never carries one.
        assert get_buffer_string(pool).replace("[MOCK:", "[mock:") in summary
        assert "[MOCK:" not in summary
        assert summary_rejection(summary, pool) is None

    def test_echo_summary_does_not_outlive_its_compaction(self, mock):
        """The next compaction reads the previous summary in its pool; the
        directive that summary echoed is not a directive there."""
        from src.agents.runner import SUMMARY_MESSAGE_PREFIX, SUMMARY_SOURCE_MARKER

        first_pool = [
            HumanMessage("my name is Ada [MOCK:echo-summary]"),
            AIMessage("Nice to meet you, Ada."),
        ]
        first_plan = mock.plan_request(_chat([_user(self._summary_prompt(first_pool))]))
        first = "".join(first_plan.content)
        assert first.startswith("[echo-summary]")
        previous = HumanMessage(
            SUMMARY_MESSAGE_PREFIX + first,
            additional_kwargs={"lc_source": SUMMARY_SOURCE_MARKER},
        )
        second_pool = [
            previous,
            HumanMessage("I live in Lisbon [MOCK:tokens=2]"),
            AIMessage("tok1 tok2"),
        ]
        second = mock.plan_request(_chat([_user(self._summary_prompt(second_pool))]))
        assert second.kind == "summary"
        assert not "".join(second.content).startswith("[echo-summary]")

    def test_the_default_summary_stands_for_its_pool(self, mock):
        from src.agents.runner import summary_rejection

        pool = [
            HumanMessage("my name is Ada [MOCK:tokens=2]"),
            AIMessage("tok1 tok2"),
            HumanMessage("I live in Lisbon [MOCK:tokens=2]"),
            AIMessage("tok1 tok2"),
        ]
        plan = mock.plan_request(_chat([_user(self._summary_prompt(pool))]))
        summary = "".join(plan.content)
        assert plan.kind == "summary" and not summary.startswith("[echo-summary]")
        assert summary_rejection(summary, pool) is None

    def test_echo_summary_has_no_effect_on_a_chat_request(self, mock):
        plan = mock.plan_request(_chat([_user("remember this [MOCK:echo-summary]")]))
        assert plan.kind == "text" and len(plan.content) == mock.DEFAULT_TOKENS


# ====================== arity, echo, usage ======================


class TestArity:
    """Stateless, by the request's structure: a tool step only while no
    ``tool`` message follows the carrier."""

    def test_tool_calls_its_tool_then_answers(self, mock):
        q = _user("search [MOCK:tool=search_knowledge_base]")
        plan = mock.plan_request(_chat([q], [_SEARCH_KB, _CALCULATOR]))
        assert (plan.kind, plan.tool_name) == ("tool_call", "search_knowledge_base")
        assert len(plan.tool_id) == 9 and plan.tool_id.isalnum()
        after = [q, _call("search_knowledge_base", plan.tool_id), _tool(plan.tool_id, "x")]
        assert mock.plan_request(_chat(after, [_SEARCH_KB])).kind == "text"

    def test_a_regenerate_replays_the_same_step(self, mock):
        body = _chat([_user("again [MOCK:tool=calculator]")], [_CALCULATOR])
        first, second = mock.plan_request(body), mock.plan_request(body)
        assert first == second and first.kind == "tool_call"

    def test_tool_hold_calls_the_calculator_unless_tool_names_another(self, mock):
        plan = mock.plan_request(_chat([_user("[MOCK:tool-hold=T1]")], [_CALCULATOR]))
        assert (plan.kind, plan.tool_name, plan.hold) == ("tool_call", "calculator", "T1")
        assert json.loads(plan.tool_arguments) == {"expression": "6*7"}
        plan = mock.plan_request(
            _chat(
                [_user("[MOCK:tool-hold=T1][MOCK:tool=search_knowledge_base]")],
                [_CALCULATOR, _SEARCH_KB],
            )
        )
        assert (plan.tool_name, plan.hold) == ("search_knowledge_base", "T1")

    def test_answer_hold_holds_the_text_hop_only(self, mock):
        q = _user("[MOCK:tool=calculator][MOCK:answer-hold=A1]")
        first = mock.plan_request(_chat([q], [_CALCULATOR]))
        assert (first.kind, first.hold) == ("tool_call", None)
        second = mock.plan_request(_chat([q, _call(), _tool()], [_CALCULATOR]))
        assert (second.kind, second.hold) == ("text", "A1")

    def test_answer_hold_rearms_on_every_later_text_hop_of_its_carrier(self, mock):
        q = _user("q [MOCK:answer-hold=A1]")
        answered = {"role": "assistant", "content": "tok1 tok2"}
        assert mock.plan_request(_chat([q])).hold == "A1"
        # A slipped message after the answer: the carrier is still q.
        assert mock.plan_request(_chat([q, answered, _user(G)])).hold == "A1"
        q_tool = _user("q [MOCK:tool=calculator][MOCK:answer-hold=A2]")
        hop = [q_tool, _call(), _tool(), _user(G)]
        assert mock.plan_request(_chat(hop, [_CALCULATOR])).hold == "A2"

    def test_narrate_writes_text_before_the_call_of_its_tool_hop(self, mock):
        q = _user("[MOCK:tool=calculator][MOCK:narrate]")
        plan = mock.plan_request(_chat([q], [_CALCULATOR]))
        assert plan.kind == "tool_call"
        assert "".join(plan.content) == "".join(mock.NARRATE_CHUNKS)
        # The text hop after the call answers as usual, without narration.
        after = mock.plan_request(_chat([q, _call(), _tool()], [_CALCULATOR]))
        assert after.kind == "text" and after.content[0] == "tok1"

    def test_narrate_needs_a_tool_hop(self, mock):
        plan = mock.plan_request(_chat([_user("[MOCK:narrate]")]))
        assert (plan.kind, plan.status) == ("error", 400)

    def test_a_tool_not_offered_is_refused(self, mock):
        plan = mock.plan_request(_chat([_user("[MOCK:tool=web_search]")], [_CALCULATOR]))
        assert (plan.kind, plan.status) == ("error", 400)

    def test_the_same_token_for_both_holds_is_refused(self, mock):
        plan = mock.plan_request(_chat([_user("[MOCK:tool-hold=X][MOCK:answer-hold=X]")]))
        assert plan.kind == "error"


class TestEchoAndUsage:
    def test_echo_history_serializes_the_request(self, mock):
        messages = [
            {"role": "system", "content": "be brief"},
            _user("q1"),
            _call(),
            _tool(content="42"),
            _user("q2"),
            {"role": "assistant", "content": ""},
            _user("q3\nline two [MOCK:echo-history]"),
        ]
        text = "".join(mock.plan_request(_chat(messages, [_CALCULATOR])).content)
        assert text == "\n".join(
            [
                "[echo-history]",
                "tools: calculator",
                '#0 system: "be brief"',
                '#1 user: "q1"',
                '#2 assistant: "" tool_call=calculator {"expression": "6*7"} id=AbCdEf123',
                '#3 tool id=AbCdEf123: "42"',
                '#4 user: "q2"',
                '#5 assistant: ""',
                '#6 user: "q3\\nline two [mock:echo-history]"',
            ]
        )

    def test_usage_is_deterministic(self, mock):
        body = _chat([_user("abcdefgh"), {"role": "assistant", "content": "abcd"}])
        assert mock.usage_for(body, 3) == {
            "prompt_tokens": (2 + 4) + (1 + 4),
            "completion_tokens": 3,
            "total_tokens": 14,
        }


# ====================== images ======================


def _png_url(width: int, height: int) -> str:
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (10, 120, 200)).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _jpeg_url(width: int, height: int) -> str:
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 120, 10)).save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _image_part(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


class TestImages:
    """What the mock does with the images of a request: the summary's echo
    shows each after the transcript that numbers it, the usage counts each at the formula of the
    vision fixture's Qwen projector (the backend's own), and a model mlx-vlm
    serves one image per request refuses a second as mlx-vlm does."""

    #: Sizes around the formula's corners: a half cell, the floor of 8
    #: tokens, the ceiling of 4096, an odd ratio.
    SIZES = [(448, 336), (14, 14), (29, 43), (5000, 3000), (1023, 77)]

    def _vision(self, mock, fixtures):
        mmproj = next(fixtures["vision"].glob("mmproj-*.gguf"))
        model = next(p for p in fixtures["vision"].glob("*.gguf") if p != mmproj)
        config = mock.parse_argv(_llama_args(model, "--mmproj", str(mmproj)))
        return mock.image_model(config), mmproj

    def test_the_vision_fixture_counts_images_with_the_backend_s_qwen_formula(self, mock, fixtures):
        from src.engines.gguf_header import read_header
        from src.engines.image_tokens import GRID, rule_from_mmproj

        images, mmproj = self._vision(mock, fixtures)
        rule = rule_from_mmproj(read_header(mmproj).fields)
        assert rule.kind == GRID and rule.family == "gguf:qwen2vl_merger:grid:28:8:4096"
        for width, height in self.SIZES:
            assert images.tokens(width, height) == rule.tokens(width, height), (width, height)

    def test_the_mock_s_qwen_projectors_are_the_backend_s(self, mock):
        from src.engines import image_tokens

        backend = {k: v for k, v in image_tokens._LLAMA_GRID.items() if k.startswith("qwen")}
        assert mock.QWEN_PROJECTORS == backend

    def test_usage_counts_each_image_at_its_formula_on_top_of_the_text(self, mock, fixtures):
        images, _mmproj = self._vision(mock, fixtures)
        text = _chat([_user("what is this?")])
        photo = _chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        _image_part(_png_url(448, 336)),
                        _image_part(_jpeg_url(1023, 77)),
                    ],
                }
            ]
        )
        expected = images.tokens(448, 336) + images.tokens(1023, 77)
        assert expected == 16 * 12 + 37 * 3
        assert (
            mock.usage_for(photo, 1, images)["prompt_tokens"]
            == mock.usage_for(text, 1, images)["prompt_tokens"] + expected
        )
        # A model without a Qwen projector counts the text only.
        assert mock.usage_for(photo, 1)["prompt_tokens"] == mock.usage_for(text, 1)["prompt_tokens"]

    def test_echo_summary_shows_the_numbered_lines_then_each_image(self, mock):
        from src.agents.runner import summary_request

        pool = [
            HumanMessage(
                [{"type": "text", "text": "a cat [MOCK:echo-summary]"}, _image_part(_URL_A)]
            ),
            AIMessage("A grey cat."),
            HumanMessage([{"type": "text", "text": "and this one"}, _image_part(_URL_B)]),
            AIMessage("A brown dog."),
        ]
        (request,) = summary_request(pool)
        plan = mock.plan_request(_chat([{"role": "user", "content": request.content}]))
        summary = "".join(plan.content)
        assert plan.kind == "summary" and summary.startswith("[echo-summary]\n")
        assert summary.endswith(
            "Human: a cat [mock:echo-summary] [image 1]\nAI: A grey cat.\n"
            "Human: and this one [image 2]\nAI: A brown dog.\n<image_url>\n<image_url>"
        )

    def test_a_one_image_model_refuses_a_second_image_as_mlx_vlm_does(self, mock, tmp_path):
        snapshot = tmp_path / "llava"
        snapshot.mkdir()
        (snapshot / "config.json").write_text(json.dumps({"model_type": "llava_next"}))
        images = mock.image_model(mock.parse_argv(_mlx_args(snapshot)))
        assert images.single_image
        two = _chat([{"role": "user", "content": [_image_part(_URL_A), _image_part(_URL_B)]}])
        plan = mock.plan_request(two, images)
        assert (plan.kind, plan.status) == ("error", 400)
        assert plan.message == (
            "Model llava_next does not support multi-image chat. Please only use 1 image."
        )
        one = _chat(
            [{"role": "user", "content": [{"type": "text", "text": "hi"}, _image_part(_URL_A)]}]
        )
        assert mock.plan_request(one, images).kind == "text"
        # Every other model reads them all.
        assert mock.plan_request(two, mock.ImageModel()).kind == "text"

    def test_an_image_outside_a_user_message_is_refused(self, mock):
        messages = [
            {"role": "user", "content": "look"},
            {"role": "tool", "tool_call_id": "c", "content": [_image_part(_URL_A)]},
        ]
        plan = mock.plan_request(_chat(messages), mock.ImageModel())
        assert (plan.kind, plan.status) == ("error", 400)
        shown = [*messages[:1], {**messages[1], "content": "shown"}]
        shown.append({"role": "user", "content": [_image_part(_URL_A)]})
        assert mock.plan_request(_chat(shown), mock.ImageModel()).kind == "text"

    def test_the_one_image_fixture_reads_as_a_one_image_vision_model(self, mock, tmp_path):
        from src.engines.mlx_engine import MLX_Engine

        snapshot = load(MAKE_FIXTURE_MLX).build(tmp_path / "one-image", "one-image")
        assert mock.image_model(mock.parse_argv(_mlx_args(snapshot))).single_image
        assert MLX_Engine.model_supports_vision(snapshot) is True
        if MLX_Engine.model_reads_one_image(snapshot) is not True:
            pytest.importorskip("mlx_vlm.prompt_utils")
            pytest.fail("mlx-vlm serves llava_next one image per request")

    def test_the_one_image_model_types_are_mlx_vlm_s(self, mock):
        prompt_utils = pytest.importorskip("mlx_vlm.prompt_utils")
        assert mock.SINGLE_IMAGE_MODEL_TYPES == frozenset(prompt_utils.SINGLE_IMAGE_ONLY_MODELS)


_URL_A = "data:image/png;base64,AAAA"
_URL_B = "data:image/png;base64,BBBB"


# ====================== HTTP ======================


class TestHttp:
    def test_llama_health_is_public_and_the_rest_needs_the_key(self, gguf_model):
        with running(_llama_args(gguf_model)) as (_server, url):
            assert requests.get(f"{url}/health", timeout=5).status_code == 200
            assert requests.get(f"{url}/props", timeout=5).status_code == 401
            body = _chat([_user("hi")], stream=False)
            assert (
                requests.post(f"{url}/v1/chat/completions", json=body, timeout=5).status_code == 401
            )
            assert requests.get(f"{url}/props", headers=_auth(), timeout=5).status_code == 200

    def test_llama_answers_503_on_every_route_while_loading(self, gguf_model):
        with running(_llama_args(gguf_model, "--mock-loading-ms", "1500")) as (_s, url):
            body = _chat([_user("[MOCK:tokens=1]")], stream=False)
            assert requests.get(f"{url}/health", timeout=5).status_code == 503
            assert requests.get(f"{url}/props", headers=_auth(), timeout=5).status_code == 503
            assert requests.get(f"{url}/props", timeout=5).status_code == 503
            chat = requests.post(
                f"{url}/v1/chat/completions", json=body, headers=_auth(), timeout=5
            )
            assert chat.status_code == 503
            assert chat.json()["error"]["message"] == "Loading model"
            assert _wait(lambda: requests.get(f"{url}/health", timeout=5).status_code == 200)
            assert requests.get(f"{url}/props", headers=_auth(), timeout=5).status_code == 200

    def test_the_first_delta_carries_a_null_content(self, gguf_model):
        with running(_llama_args(gguf_model)) as (_s, url):
            raw = requests.post(
                f"{url}/v1/chat/completions",
                json=_chat([_user("[MOCK:tokens=1]")]),
                headers=_auth(),
                timeout=5,
            ).text
        first = json.loads(raw.split("data: ", 2)[1].split("\n\n", 1)[0])
        assert first["choices"][0]["delta"] == {"role": "assistant", "content": None}

    def test_props_carries_the_padded_window_and_the_gguf_template(self, mock, gguf_model):
        from src.engines.gguf_chat_template import load_gguf_chat_template

        with running(_llama_args(gguf_model, "-c", "4000")) as (_s, url):
            props = requests.get(f"{url}/props", headers=_auth(), timeout=5).json()
        assert props["default_generation_settings"]["n_ctx"] == 4096
        assert props["chat_template"] == load_gguf_chat_template(gguf_model).chat_template
        assert props["chat_template_caps"]["supports_tools"] is True

    def test_mlx_needs_the_key_everywhere(self, fixtures):
        with running(_mlx_args(fixtures["mlx"])) as (_s, url):
            assert requests.get(f"{url}/health", timeout=5).status_code == 401
            assert requests.get(f"{url}/health", headers=_auth(), timeout=5).status_code == 200
            assert requests.get(f"{url}/props", headers=_auth(), timeout=5).status_code == 404

    def test_mlx_settings_and_cache_reset(self, fixtures):
        from src.engines.mlx_engine import MLX_Engine

        with running(_mlx_args(fixtures["mlx"], "--max-kv-size", "4096")) as (_s, url):
            handle = {"base_url": url, "api_key": KEY}
            assert MLX_Engine._live_max_kv_size(f"{url}/v1/settings", _auth())[0] == 4096
            assert MLX_Engine._apply_max_kv_size(handle, 2048) is True
            assert MLX_Engine._live_max_kv_size(f"{url}/v1/settings", _auth())[0] == 2048
            reset = requests.post(f"{url}/v1/cache/reset", headers=_auth(), timeout=5)
            assert reset.status_code == 200

    def test_mlx_embeddings_serve_the_recorded_vectors(self, tmp_path):
        reference = json.loads(
            (Path(__file__).parent / "fixtures" / "e5_reference_vectors.json").read_text("utf-8")
        )
        golden = reference["texts"][0]
        with running(_embedding_args(tmp_path)) as (_s, url):
            assert requests.get(f"{url}/health", headers=_auth(), timeout=5).status_code == 200
            missing = requests.post(
                f"{url}/v1/embeddings", json={"input": ["x"]}, headers=_auth(), timeout=30
            )
            assert missing.status_code == 400
            answer = requests.post(
                f"{url}/v1/embeddings",
                json={"model": str(tmp_path), "input": [golden["text"], "other"]},
                headers=_auth(),
                timeout=30,
            ).json()
        rows = sorted(answer["data"], key=lambda r: r["index"])
        assert rows[0]["embedding"] == golden["embedding"]
        assert len(rows[1]["embedding"]) == 384

    def test_oom_answers_500_before_any_stream(self, gguf_model):
        with running(_llama_args(gguf_model)) as (_s, url):
            response = requests.post(
                f"{url}/v1/chat/completions",
                json=_chat([_user("[MOCK:error=oom]")]),
                headers=_auth(),
                timeout=5,
            )
        assert response.status_code == 500
        assert "oom" in response.json()["error"]["message"]

    def test_overflow_answers_llama_servers_context_error(self, gguf_model):
        """``[MOCK:error=overflow]``: llama-server's ``exceed_context_size_error``,
        which the backend's overflow parser reads, with the window of /props."""
        from src.agents.overflow import parse_context_overflow

        with running(_llama_args(gguf_model, "-c", "1000")) as (_s, url):
            response = requests.post(
                f"{url}/v1/chat/completions",
                json=_chat([_user("too long [MOCK:error=overflow]")]),
                headers=_auth(),
                timeout=5,
            )
        assert response.status_code == 400
        error = response.json()["error"]
        assert error["type"] == "exceed_context_size_error"
        assert error["n_ctx"] == 1024 and error["n_prompt_tokens"] > 1024
        overflow = parse_context_overflow(SimpleNamespace(body=error))
        assert (overflow.context_tokens, overflow.prompt_tokens) == (1024, error["n_prompt_tokens"])

    def test_overflow_is_refused_in_mlx_mode(self, fixtures):
        """mlx_vlm reports an overflow as a text detail, not this error body:
        the directive belongs to llama mode."""
        with running(_mlx_args(fixtures["mlx"])) as (_s, url):
            response = requests.post(
                f"{url}/v1/chat/completions",
                json=_chat([_user("[MOCK:error=overflow]")], model="m"),
                headers=_auth(),
                timeout=5,
            )
        assert response.status_code == 400
        assert "llama mode" in response.json()["error"]["message"]


# ====================== holds ======================


def _post_in_thread(url, body, results: list) -> threading.Thread:
    def target():
        try:
            with requests.post(
                f"{url}/v1/chat/completions", json=body, headers=_auth(), stream=True, timeout=60
            ) as response:
                results.append(("status", response.status_code))
                results.append(("body", b"".join(response.iter_content(None)).decode("utf-8")))
        except requests.RequestException as exc:
            results.append(("error", exc))

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def _held_request(control: Path, token: str) -> str:
    return json.loads((control / f"held-{token}").read_text(encoding="utf-8"))["request"]


class TestHolds:
    def test_the_default_hold_ends_before_the_first_chunk_watchdog(self, mock, gguf_model):
        """A forgotten hold must end as a cut connection, never as Erudi's
        first-chunk timeout: the hold expires well before the watchdog's
        floor, which counts from before the request is sent."""
        from src.agents.chat_model import FIRST_CHUNK_FLOOR_S

        assert mock.HOLD_TIMEOUT_S + 20 <= FIRST_CHUNK_FLOOR_S
        assert mock.parse_argv(_llama_args(gguf_model)).hold_timeout_s == mock.HOLD_TIMEOUT_S

    def test_held_is_written_then_removed_and_release_is_consumed(self, control, gguf_model):
        with running(_llama_args(gguf_model)) as (_s, url):
            results: list = []
            thread = _post_in_thread(url, _chat([_user("[MOCK:answer-hold=H1]")]), results)
            assert _wait(lambda: (control / "held-H1").exists())
            # The hold blocks nothing else: /health answers meanwhile.
            started = time.monotonic()
            assert requests.get(f"{url}/health", timeout=5).status_code == 200
            assert time.monotonic() - started < 2
            (control / "release-H1").write_text("", encoding="utf-8")
            thread.join(timeout=10)
        assert not (control / "held-H1").exists()
        assert not (control / "release-H1").exists()
        body = dict(results)["body"]
        assert "tok8" in body and body.rstrip().endswith("data: [DONE]")
        states = [r["state"] for r in _journal(control) if r["event"] == "hold"]
        assert states == ["held", "released"]

    def test_a_regenerate_replays_the_hold_under_a_new_request_id(self, control, gguf_model):
        body = _chat([_user("[MOCK:answer-hold=R1]")])
        ids = []
        with running(_llama_args(gguf_model)) as (_s, url):
            for _ in range(2):
                results: list = []
                thread = _post_in_thread(url, body, results)
                assert _wait(lambda: (control / "held-R1").exists())
                ids.append(_held_request(control, "R1"))
                (control / "release-R1").write_text("", encoding="utf-8")
                thread.join(timeout=10)
                assert dict(results)["status"] == 200
        assert len(set(ids)) == 2 and all(ids)

    def test_chat_requests_are_served_one_at_a_time(self, control, gguf_model):
        """Like ``-np 1`` and mlx_vlm: a second chat request waits for the
        first; ``/health`` and ``/props`` do not."""
        with running(_llama_args(gguf_model)) as (_s, url):
            first: list = []
            t1 = _post_in_thread(url, _chat([_user("[MOCK:answer-hold=L1]")]), first)
            assert _wait(lambda: (control / "held-L1").exists())
            second: list = []
            t2 = _post_in_thread(url, _chat([_user("[MOCK:tokens=1]")]), second)
            time.sleep(0.4)
            assert second == [], "the second chat request ran during the first"
            assert requests.get(f"{url}/health", timeout=2).status_code == 200
            assert requests.get(f"{url}/props", headers=_auth(), timeout=2).status_code == 200
            (control / "release-L1").write_text("", encoding="utf-8")
            t1.join(timeout=10)
            t2.join(timeout=10)
        assert "tok1" in dict(second)["body"]

    def test_a_cut_hold_frees_the_next_chat_request(self, control, gguf_model):
        with running(_llama_args(gguf_model, "--mock-hold-timeout-s", "0.3")) as (_s, url):
            first: list = []
            _post_in_thread(url, _chat([_user("[MOCK:answer-hold=C1]")]), first).join(10)
            assert "error" in dict(first)
            second: list = []
            _post_in_thread(url, _chat([_user("[MOCK:tokens=1]")]), second).join(10)
        assert "tok1" in dict(second)["body"]

    def test_a_locked_rename_or_unlink_is_retried(self, mock, control, gguf_model, monkeypatch):
        """Windows: another process reading the file makes a rename or an
        unlink fail with PermissionError for a moment; both are retried."""
        real_replace, real_unlink = os.replace, Path.unlink
        failures = {"replace": 2, "unlink": 2}

        def flaky_replace(src, dst):
            if failures["replace"]:
                failures["replace"] -= 1
                raise PermissionError(13, "in use")
            return real_replace(src, dst)

        def flaky_unlink(self, *args, **kwargs):
            if self.name.startswith("held-") and failures["unlink"]:
                failures["unlink"] -= 1
                raise PermissionError(13, "in use")
            return real_unlink(self, *args, **kwargs)

        monkeypatch.setattr(mock.os, "replace", flaky_replace)
        monkeypatch.setattr(Path, "unlink", flaky_unlink)
        (control / "held-W0").write_text("{}", encoding="utf-8")
        with running(_llama_args(gguf_model)) as (_s, url):
            # The start-up sweep retried its two refused unlinks.
            assert not (control / "held-W0").exists()
            failures["unlink"] = 2
            results: list = []
            thread = _post_in_thread(url, _chat([_user("[MOCK:answer-hold=W1]")]), results)
            assert _wait(lambda: (control / "held-W1").exists())
            (control / "release-W1").write_text("", encoding="utf-8")
            thread.join(timeout=10)
        assert dict(results)["status"] == 200 and "tok8" in dict(results)["body"]
        assert not (control / "held-W1").exists()
        assert failures == {"replace": 0, "unlink": 0}

    def test_only_a_disconnect_is_read_as_one(self, mock, control, gguf_model):
        import errno

        with running(_llama_args(gguf_model)) as (server, _url):
            for exc in (
                ConnectionResetError(errno.ECONNRESET, "reset"),
                BrokenPipeError(errno.EPIPE, "pipe"),
                OSError(errno.ECONNABORTED, "aborted"),
                PermissionError(errno.EACCES, "denied"),
                OSError(errno.ENOSPC, "full"),
            ):
                try:
                    raise exc
                except OSError:
                    server.handle_error(None, ("127.0.0.1", 1))
        events = [(r["event"], r.get("cause", "")) for r in _journal(control)]
        disconnects = [e for e in events if e[0] == "client_disconnected"]
        errors = [e for e in events if e[0] == "handler_error"]
        assert len(disconnects) == 3
        assert len(errors) == 2
        assert "PermissionError" in errors[0][1] and "denied" in errors[0][1]
        assert "full" in errors[1][1]

    def test_an_old_release_never_frees_a_new_hold(self, control, gguf_model):
        (control / "release-P1").write_text("", encoding="utf-8")
        with running(_llama_args(gguf_model)) as (_s, url):
            # Written again after the start, as a late harness would.
            (control / "release-P1").write_text("", encoding="utf-8")
            results: list = []
            thread = _post_in_thread(url, _chat([_user("[MOCK:answer-hold=P1]")]), results)
            assert _wait(lambda: (control / "held-P1").exists())
            time.sleep(0.3)
            assert (control / "held-P1").exists(), "a stale release freed the hold"
            (control / "release-P1").write_text("", encoding="utf-8")
            thread.join(timeout=10)
        assert dict(results)["status"] == 200

    def test_a_restarted_mock_holds_nothing(self, mock, control, gguf_model):
        (control / "held-Z1").write_text("{}", encoding="utf-8")
        (control / "release-Z2").write_text("", encoding="utf-8")
        with running(_llama_args(gguf_model)):
            assert not (control / "held-Z1").exists()
            assert not (control / "release-Z2").exists()

    def test_a_hold_without_a_control_directory_is_refused(self, monkeypatch, gguf_model):
        monkeypatch.delenv("ERUDI_MOCK_CONTROL_DIR", raising=False)
        with running(_llama_args(gguf_model)) as (_s, url):
            response = requests.post(
                f"{url}/v1/chat/completions",
                json=_chat([_user("[MOCK:answer-hold=N1]")]),
                headers=_auth(),
                timeout=5,
            )
        assert response.status_code == 500
        assert "ERUDI_MOCK_CONTROL_DIR" in response.json()["error"]["message"]

    def test_a_timeout_cuts_the_connection_after_the_headers(self, control, gguf_model):
        args = _llama_args(gguf_model, "--mock-hold-timeout-s", "0.5")
        with running(args) as (_s, url):
            with requests.post(
                f"{url}/v1/chat/completions",
                json=_chat([_user("[MOCK:answer-hold=T1]")]),
                headers=_auth(),
                stream=True,
                timeout=30,
            ) as response:
                assert response.status_code == 200
                assert response.headers["Content-Type"] == "text/event-stream"
                # The body is cut mid-chunk: never a clean end of stream.
                with pytest.raises(requests.exceptions.ChunkedEncodingError):
                    b"".join(response.iter_content(None))
        assert not (control / "held-T1").exists()
        assert [r["state"] for r in _journal(control) if r["event"] == "hold"][-1] == "timeout"


# ====================== Erudi's own client ======================


def _client(url, api_key=KEY, **extra):
    from src.agents.chat_model import erudi_chat_openai_class

    return erudi_chat_openai_class()(
        base_url=f"{url}/v1",
        api_key=api_key,
        model="erudi-1",
        timeout=None,
        max_retries=0,
        stream_chunk_timeout=None,
        effective_context_tokens=4096,
        streaming=True,
        stream_usage=True,
        **extra,
    )


async def _collect(model, messages, seen: list | None = None):
    total = None
    async for chunk in model.astream(messages):
        if seen is not None:
            seen.append(chunk)
        total = chunk if total is None else total + chunk
    return total


class TestErudiClient:
    """``Erudi_Chat_OpenAI`` (the client the runner uses) against the mock."""

    async def test_text_reasoning_and_usage(self, gguf_model):
        with running(_llama_args(gguf_model)) as (_s, url):
            answer = await _collect(_client(url), [HumanMessage("hi [MOCK:tokens=3][MOCK:think]")])
        assert answer.content == "tok1 tok2 tok3"
        assert answer.additional_kwargs["reasoning_content"] == "Mock reasoning before the answer."
        assert answer.usage_metadata["output_tokens"] == 3 + 5
        assert answer.usage_metadata["input_tokens"] > 0

    async def test_mlx_reasoning_reaches_the_runner_field(self, fixtures):
        with running(_mlx_args(fixtures["mlx"])) as (_s, url):
            answer = await _collect(_client(url), [HumanMessage("[MOCK:tokens=1][MOCK:think]")])
        assert answer.additional_kwargs["reasoning_content"] == "Mock reasoning before the answer."

    async def test_a_tool_call_then_its_answer(self, gguf_model):
        from src.agents.tools import calculator

        with running(_llama_args(gguf_model)) as (_s, url):
            model = _client(url).bind_tools([calculator])
            question = HumanMessage("what is six times seven [MOCK:tool=calculator]")
            step = await _collect(model, [question])
            assert step.tool_calls[0]["name"] == "calculator"
            assert step.tool_calls[0]["args"] == {"expression": "6*7"}
            call_id = step.tool_calls[0]["id"]
            assert len(call_id) == 9
            done = await _collect(
                model,
                [
                    question,
                    AIMessage("", tool_calls=step.tool_calls),
                    ToolMessage("42", tool_call_id=call_id),
                ],
            )
        assert done.content.startswith("tok1") and not done.tool_calls

    async def test_narration_streams_before_the_tool_call(self, gguf_model):
        from src.agents.tools import calculator

        with running(_llama_args(gguf_model)) as (_s, url):
            model = _client(url).bind_tools([calculator])
            seen: list = []
            step = await _collect(
                model, [HumanMessage("six times seven [MOCK:tool=calculator][MOCK:narrate]")], seen
            )
        assert step.content == "Mock narration before the call."
        assert step.tool_calls[0]["args"] == {"expression": "6*7"}
        first_call = next(i for i, c in enumerate(seen) if c.tool_call_chunks)
        assert "".join(c.content for c in seen[:first_call]) == step.content

    async def test_a_model_that_cannot_stop_calling_is_cut(self, control, gguf_model):
        """The call runs once and the server is free at once: the mock serves
        one request at a time, so the next answer proves the first one ended."""
        from src.agents.tools import calculator

        with running(_llama_args(gguf_model)) as (_s, url):
            model = _client(url).bind_tools([calculator])
            question = HumanMessage("six times seven [MOCK:tool=calculator][MOCK:tool-loop]")
            step = await asyncio.wait_for(_collect(model, [question]), 20)
            assert [c["args"] for c in step.tool_calls] == [{"expression": "6*7"}]
            assert step.response_metadata["finish_reason"] == "tool_calls"
            answer = await asyncio.wait_for(_collect(model, [HumanMessage("[MOCK:tokens=2]")]), 5)
        assert answer.content == "tok1 tok2"
        assert any(r["event"] == "client_closed" for r in _journal(control))

    async def test_a_stop_during_a_hold_is_seen_as_eof(self, control, gguf_model):
        """The Stop cancels the turn's task; the client closes its HTTP
        response (``chat_model``'s ``aclosing``), and the mock sees the EOF."""
        with running(_llama_args(gguf_model)) as (_s, url):
            task = asyncio.ensure_future(
                _collect(_client(url), [HumanMessage("[MOCK:answer-hold=S1]")])
            )
            assert await _await(lambda: (control / "held-S1").exists())
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await _await(lambda: not (control / "held-S1").exists(), timeout=5)
        states = [r["state"] for r in _journal(control) if r["event"] == "hold"]
        assert states == ["held", "closed"]

    async def test_a_stop_mid_answer_is_seen_as_eof(self, control, gguf_model):
        seen: list = []
        with running(_llama_args(gguf_model)) as (_s, url):
            task = asyncio.ensure_future(
                _collect(_client(url), [HumanMessage("[MOCK:tokens=500][MOCK:delay=20ms]")], seen)
            )
            assert await _await(lambda: len(seen) >= 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await _await(
                lambda: any(r["event"] == "client_closed" for r in _journal(control)), timeout=5
            )
        assert len(seen) < 100


class TestRunnerTurn:
    """A real runner turn through the mock: what the end-to-end suites see."""

    async def test_a_hold_that_expires_ends_the_turn_in_error(
        self, monkeypatch, control, gguf_model, caplog
    ):
        """A forgotten hold cuts the connection, and the turn fails like any
        broken stream. The user sees the curated error turn
        (``ERROR_SENTINEL``); the backend log has one ERROR ``Agent streaming
        failed: llm=<id> (<name>), thread_id=<id>`` with the transport error's
        traceback (``httpx.ReadError``), and no ``Agent stream timed out``
        record: the first-chunk watchdog never fires. A spec that lets a hold
        expire allowlists that ERROR line."""
        import logging

        from langgraph.checkpoint.memory import InMemorySaver

        from src.agents import runner as runner_module
        from src.agents.runner import ERROR_SENTINEL, AgentRunner, GenParams
        from src.core import config
        from src.engines.base_engine import BaseEngine

        class _NoChild(BaseEngine):
            """The base engine's generation guard, with no child to observe."""

        class _Llm:
            id = 7
            link = "/fake/path"
            name = "Test 7B"
            param_size = 7.0

        monkeypatch.setattr(config, "LLM_Engine", _NoChild)
        # No child to wait for: the runner's look for its death is cut short.
        monkeypatch.setattr(runner_module, "CHILD_DEATH_GRACE_S", 0.01)
        monkeypatch.setattr(runner_module, "CHILD_DEATH_POLL_S", 0.001)
        args = _llama_args(gguf_model, "--mock-hold-timeout-s", "0.5")
        caplog.set_level(logging.INFO, logger="erudi")
        with running(args) as (_s, url):
            monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: _client(url))
            events = [
                e
                async for e in AgentRunner(checkpointer=InMemorySaver()).astream_text(
                    llm=_Llm(),
                    user_message="hold me [MOCK:answer-hold=E1]",
                    system_prompt="s",
                    params=GenParams(temperature=0.5, top_p=0.9, max_tokens=64),
                    thread_id="hold-expires",
                    compaction_threshold=80,
                )
            ]
        answer = "".join(e["text"] for e in events if e["t"] == "answer")
        assert ERROR_SENTINEL in answer
        failures = [
            r for r in caplog.records if r.getMessage().startswith("Agent streaming failed")
        ]
        assert len(failures) == 1 and failures[0].levelno == logging.ERROR
        assert type(failures[0].exc_info[1]).__name__ in ("ReadError", "RemoteProtocolError")
        assert not [r for r in caplog.records if "Agent stream timed out" in r.getMessage()]
        states = [r["state"] for r in _journal(control) if r["event"] == "hold"]
        assert states == ["held", "timeout"]


class TestCpuEngineThroughTheSeam:
    """The real ``CPU_Engine`` spawn path with the inference seam armed: the
    GGUF fixture sizes the window, the mock is spawned with the real argv,
    the two-stage probe passes and ``/props`` is read."""

    async def test_spawn_probe_props_and_a_turn(self, monkeypatch, tmp_path, fixtures):
        import atexit

        from src.engines.cpu_engine import CPU_Engine

        monkeypatch.setenv("ERUDI_DATA_ROOT", str(tmp_path / "root"))
        monkeypatch.setenv(
            "ERUDI_MOCK_INFERENCE_ARGV", json.dumps([sys.executable, str(MOCK_SERVER)])
        )
        monkeypatch.delenv("ERUDI_CTX", raising=False)
        model = next(fixtures["template"].glob("*.gguf"))
        handle = await asyncio.to_thread(
            CPU_Engine._start_server, model_path=model, alias="erudi-1", port=free_port()
        )
        try:
            assert handle["context_tokens"] == 4096
            assert handle["chat_template_caps"]["supports_tools"] is True
            client = _client(handle["base_url"], api_key=handle["api_key"])
            answer = await _collect(client, [HumanMessage("[MOCK:tokens=2]")])
            assert answer.content == "tok1 tok2"
        finally:
            CPU_Engine._terminate_process(handle["proc"])
            if CPU_Engine._atexit_handler is not None:
                atexit.unregister(CPU_Engine._atexit_handler)
                CPU_Engine._atexit_handler = None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX spawn of the in-process child")
def test_the_mlx_child_runs_the_mock_through_the_runner(monkeypatch, tmp_path, fixtures):
    """The MLX seam's real path: ``run_mlx_vlm_server`` in a spawned child
    runs this mock with ``runpy`` on the argv ``MLX_Engine`` builds, and the
    engine's own probe passes against it. The probe answers only from the
    double serving in the spawned child on the port and the ``--api-key``
    that reached it by pickle, so a passing probe is also the proof that the
    argv crosses the spawn and that ``runpy`` runs the double in that child."""
    import multiprocessing as mp

    from src.engines import _mlx_vlm_server_runner as runner
    from src.engines import mlx_engine

    args = _captured_mlx_args(monkeypatch, tmp_path, mlx_engine)
    mlx_engine.MLX_Engine._spawn_child(
        model_path=fixtures["mlx"], alias="erudi-1", port=free_port()
    )
    argv, _log, apc, queue_timeout, watch, _pid = args[0]
    monkeypatch.undo()
    monkeypatch.setenv("ERUDI_DATA_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("ERUDI_MOCK_MLX_SERVER", str(MOCK_SERVER))
    port = int(argv[argv.index("--port") + 1])
    key = argv[argv.index("--api-key") + 1]
    proc = mp.get_context("spawn").Process(
        target=runner.run_mlx_vlm_server,
        args=(argv, None, apc, queue_timeout, True, os.getpid()),
        daemon=True,
    )
    proc.start()
    try:
        mlx_engine.MLX_Engine._probe_ready(
            f"http://127.0.0.1:{port}",
            proc=proc,
            model_field=str(fixtures["mlx"]),
            api_key=key,
            probe_timeout_s=120,
        )
    finally:
        proc.terminate()
        proc.join(timeout=30)


# ====================== the frozen smoke build ======================


class TestStdlibOnly:
    """The mock and its builders run in a frozen smoke build and on every
    runner: standard library only."""

    @pytest.mark.parametrize("path", [MOCK_SERVER, MAKE_FIXTURE_GGUF, MAKE_FIXTURE_MLX])
    def test_imports(self, path):
        import ast

        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names.add(node.module.split(".")[0])
        assert names <= set(sys.stdlib_module_names) | {"__future__"}, names
