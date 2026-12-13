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
    return ["-m", str(model), "--host", "127.0.0.1", "--port", "0", "--api-key", KEY, *extra]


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
    records = []
    for path in sorted(control.glob("journal-*.ndjson")):
        records += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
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


class TestArgv:
    def test_an_unknown_llama_flag_exits_2(self, gguf_model):
        result = _run(*_llama_args(gguf_model, "--threads", "4"))
        assert result.returncode == 2
        assert "--threads" in result.stderr

    def test_an_unknown_mlx_flag_exits_2(self, fixtures):
        result = _run("--model", str(fixtures["mlx"]), "--port", "0", "--trust-remote-code")
        assert result.returncode == 2
        assert "--trust-remote-code" in result.stderr

    def test_an_argv_with_no_mode_exits_2(self):
        assert _run("--port", "1234").returncode == 2

    def test_a_flag_given_twice_exits_2(self, gguf_model):
        assert _run(*_llama_args(gguf_model, "--jinja", "--jinja")).returncode == 2

    def test_a_host_other_than_loopback_exits_2(self, gguf_model):
        args = _llama_args(gguf_model)
        args[args.index("--host") + 1] = "0.0.0.0"
        assert _run(*args).returncode == 2

    def test_a_non_integer_value_exits_2(self, gguf_model):
        assert _run(*_llama_args(gguf_model, "-c", "big")).returncode == 2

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

    def test_the_mock_flags_are_accepted_in_every_mode(self, mock, gguf_model):
        config = mock.parse_argv(
            _llama_args(gguf_model, "--mock-loading-ms", "300", "--mock-hold-timeout-s", "2")
        )
        assert config.loading_s == 0.3
        assert config.hold_timeout_s == 2.0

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
        from src.seams.mlx import erudi_flags

        args = _captured_mlx_args(monkeypatch, tmp_path, mlx_engine)
        mlx_engine.MLX_Engine._spawn_child(
            model_path=fixtures["mlx"], alias="erudi-1", port=free_port()
        )
        argv, _log, apc, queue_timeout, watch, _pid = args[0]
        port = int(argv[argv.index("--port") + 1])
        assert "--max-kv-size" in argv, "the fixture declares its trained window"
        mock_argv = [
            sys.executable,
            str(MOCK_SERVER),
            *argv[1:],
            *erudi_flags(
                {
                    "apc_num_blocks": apc,
                    "token_queue_timeout_s": queue_timeout,
                    "watch_parent": watch,
                }
            ),
        ]
        key = argv[argv.index("--api-key") + 1]
        _serve_until_healthy(mock_argv, port, headers={"Authorization": f"Bearer {key}"})

    def test_mlx_embeddings(self, monkeypatch, tmp_path):
        from src.ingestion import mlx_embedder
        from src.seams.mlx import erudi_flags

        args = _captured_mlx_args(monkeypatch, tmp_path, mlx_embedder)
        snapshot = tmp_path / "e5"
        snapshot.mkdir()
        port = free_port()
        mlx_embedder.spawn(port=port, api_key=KEY, model_path=snapshot, log_path=None)
        argv, _log, apc, queue_timeout, watch, _pid = args[0]
        mock_argv = [
            sys.executable,
            str(MOCK_SERVER),
            *argv[1:],
            *erudi_flags(
                {
                    "apc_num_blocks": apc,
                    "token_queue_timeout_s": queue_timeout,
                    "watch_parent": watch,
                }
            ),
        ]
        _serve_until_healthy(mock_argv, port, headers=_auth())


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
        summary = mock.SUMMARY_MESSAGE_PREFIX + "- q [MOCK:tokens=9]"
        messages = [_user(summary), _user("new [MOCK:tokens=2]")]
        assert mock.select_carrier(messages) == 1
        assert mock.select_carrier([_user(summary), _user(G)]) is None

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

    def test_the_readiness_ping(self, mock):
        body = {
            "model": "erudi-1",
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        }
        assert mock.plan_request(body).kind == "ping"

    def test_the_constants_are_the_backends(self, mock):
        from src.agents import runner

        assert runner.SUMMARY_PROMPT.startswith(mock.SUMMARY_SIGNAL)
        assert mock.SUMMARY_POOL_MARKER + "{messages}" in runner.SUMMARY_PROMPT
        assert mock.SUMMARY_MESSAGE_PREFIX == runner.SUMMARY_MESSAGE_PREFIX

    def _summary_prompt(self, messages):
        from src.agents.runner import SUMMARY_PROMPT, build_summary_prompt

        return (
            build_summary_prompt(messages, SUMMARY_PROMPT)
            .replace("{messages}", get_buffer_string(messages))
            .rstrip()
        )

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
        assert get_buffer_string(pool) in summary
        assert summary_rejection(summary, pool) is None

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
                '#6 user: "q3\\nline two [MOCK:echo-history]"',
            ]
        )

    def test_usage_is_deterministic(self, mock):
        body = _chat([_user("abcdefgh"), {"role": "assistant", "content": "abcd"}])
        assert mock.usage_for(body, 3) == {
            "prompt_tokens": (2 + 4) + (1 + 4),
            "completion_tokens": 3,
            "total_tokens": 14,
        }
        assert mock.usage_for(body, 3) == mock.usage_for(json.loads(json.dumps(body)), 3)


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

    def test_llama_health_answers_503_while_loading(self, gguf_model):
        with running(_llama_args(gguf_model, "--mock-loading-ms", "1500")) as (_s, url):
            assert requests.get(f"{url}/health", timeout=5).status_code == 503
            assert _wait(lambda: requests.get(f"{url}/health", timeout=5).status_code == 200)

    def test_props_carries_the_padded_window_and_the_gguf_template(self, mock, gguf_model):
        from src.engines.gguf_chat_template import load_gguf_chat_template

        with running(_llama_args(gguf_model, "-c", "4000")) as (_s, url):
            props = requests.get(f"{url}/props", headers=_auth(), timeout=5).json()
        assert props["default_generation_settings"]["n_ctx"] == 4096
        assert props["chat_template"] == load_gguf_chat_template(gguf_model).chat_template
        assert props["chat_template_caps"]["supports_tools"] is True

    def test_mlx_needs_the_key_everywhere(self, fixtures):
        args = ["--model", str(fixtures["mlx"]), "--port", "0", "--api-key", KEY]
        with running(args) as (_s, url):
            assert requests.get(f"{url}/health", timeout=5).status_code == 401
            assert requests.get(f"{url}/health", headers=_auth(), timeout=5).status_code == 200
            assert requests.get(f"{url}/props", headers=_auth(), timeout=5).status_code == 404

    def test_mlx_settings_and_cache_reset(self, fixtures):
        from src.engines.mlx_engine import MLX_Engine

        args = ["--model", str(fixtures["mlx"]), "--port", "0", "--api-key", KEY]
        args += ["--max-kv-size", "4096"]
        with running(args) as (_s, url):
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
        args = ["--embedding-model", str(tmp_path), "--port", "0", "--api-key", KEY]
        with running(args) as (_s, url):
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


class TestHolds:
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

    def test_a_regenerate_replays_the_hold(self, control, gguf_model):
        body = _chat([_user("[MOCK:answer-hold=R1]")])
        with running(_llama_args(gguf_model)) as (_s, url):
            for _ in range(2):
                results: list = []
                thread = _post_in_thread(url, body, results)
                assert _wait(lambda: (control / "held-R1").exists())
                (control / "release-R1").write_text("", encoding="utf-8")
                thread.join(timeout=10)
                assert dict(results)["status"] == 200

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
                with pytest.raises(requests.RequestException):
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
        args = ["--model", str(fixtures["mlx"]), "--port", "0", "--api-key", KEY]
        with running(args) as (_s, url):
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

    async def test_a_hold_that_times_out_fails_the_call(self, control, gguf_model):
        args = _llama_args(gguf_model, "--mock-hold-timeout-s", "0.5")
        with running(args) as (_s, url):
            with pytest.raises(Exception) as caught:
                await asyncio.wait_for(
                    _collect(_client(url), [HumanMessage("[MOCK:answer-hold=T2]")]), 30
                )
        assert not isinstance(caught.value, asyncio.TimeoutError)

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
    engine's own probe passes against it."""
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
