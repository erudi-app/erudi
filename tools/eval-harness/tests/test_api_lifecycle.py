import json

import pytest

from erudi_eval import lifecycle
from erudi_eval.util import parse_iso
from erudi_eval.api import parse_ndjson, summarize_turn


def lines(*events, t0=100.0, step=0.5):
    return [(t0 + i * step, json.dumps(e) + "\n") for i, e in enumerate(events)]


def test_ndjson_parser_handles_split_lines_and_noise():
    raw = [
        (1.0, '{"t": "thin'),
        (2.0, 'king", "text": "hm"}\n{"t":"answer","text":"Hi"}\n'),
        (3.0, "garbage\n"),
        (4.0, '{"t":"done"}'),
    ]
    events = list(parse_ndjson(raw))
    assert [e["t"] for _, e in events] == ["thinking", "answer", "_unparsed", "done"]
    assert events[0][0] == 2.0  # a split line is timestamped when it completes


def test_turn_metrics_thinking_tool_answer_done():
    evs = parse_ndjson(
        lines(
            {"t": "thinking", "text": "Let me check"},
            {"t": "tool_call", "name": "search_knowledge_base", "args": {"query": "x"}},
            {"t": "tool_result", "name": "search_knowledge_base", "text": "..."},
            {"t": "answer", "text": "Hello "},
            {"t": "answer", "text": "world"},
            {"t": "memory_warning", "used_fraction": 0.9},
            {"t": "done"},
            {"t": "answer", "text": "after done is ignored"},
        )
    )
    m = summarize_turn(99.0, evs)
    assert m.ttft_s == 1.0 and m.first_event_type == "thinking"
    assert m.first_answer_s == 2.5
    assert m.tool_calls == ["search_knowledge_base"]
    assert m.answer_chars == 11 and m.answer_chunks == 2 and m.thinking_chars == 12
    assert m.done and m.memory_warnings == 1
    assert m.wall_s == 4.0 and m.duration_s == 4.0
    assert m.tool_time_s == 1.0  # tool_call -> first token after it
    assert (
        m.generation_s == 0.5 and m.answer_chars_per_s == 22.0
    )  # only the gap between the two answer chunks


def stream(events):
    """(seconds since sent, event) -> the (monotonic, raw line) pairs the parser consumes."""
    return [(t, json.dumps(e) + "\n") for t, e in events]


def test_throughput_is_unavailable_rather_than_absurd_when_everything_arrives_at_once():
    evs = stream(
        [
            (30.0, {"t": "thinking", "text": "x" * 2277}),
            (30.605, {"t": "tool_call", "name": "search_knowledge_base", "args": {}}),
            (30.61, {"t": "answer", "text": "y" * 300}),
            (30.614, {"t": "answer", "text": "z" * 232}),
            (30.62, {"t": "done"}),
        ]
    )
    m = summarize_turn(0.0, parse_ndjson(evs))
    assert m.generation_s == pytest.approx(0.004, abs=1e-6)
    assert m.answer_chars_per_s is None and m.total_chars_per_s is None
    assert (
        "0.05" in m.chars_per_s_note
        and m.wall_s == 30.62
        and m.tool_time_s == pytest.approx(0.005, abs=1e-6)
    )


def test_retracted_narration_counts_as_thinking_not_answer():
    """Narration a step streamed before its tool call is retracted (#297): its
    characters move from the answer to the reasoning, its chunks stay counted
    where they streamed, and the first answer is the one that stayed."""
    evs = stream(
        [
            (1.0, {"t": "answer", "text": "Maybe 30."}),
            (1.1, {"t": "answer_retracted", "text": "Maybe 30."}),
            (1.2, {"t": "tool_call", "name": "search_knowledge_base", "args": {}}),
            (2.0, {"t": "tool_result", "name": "search_knowledge_base", "text": "..."}),
            (2.5, {"t": "answer", "text": "It is 90."}),
            (3.0, {"t": "done"}),
        ]
    )
    m = summarize_turn(0.0, parse_ndjson(evs))
    assert m.answer_chars == 9 and m.thinking_chars == 9
    assert m.first_answer_s == 2.5
    assert m.ttft_s == 1.0 and m.first_event_type == "answer"


CAPTURE = """\
[2026-09-15T09:59:59.000Z] Backend stdout: {"event": "shutdown", "ts": "2026-09-15T09:59:59.000Z"}
[2026-09-15T10:00:01.000Z] Starting backend at /Applications/Erudi.app/Contents/Resources/backend/backend
[2026-09-15T10:00:01.500Z] Backend stdout: {"event": "starting", "arch": "arm64", "mode": "prod", "port": 27182, "first_run": false, "ts": "2026-09-15T10:00:01.400Z"}
[2026-09-15T10:00:02.000Z] Backend stdout: {"event": "phase", "phase": "preparing_database", "ts": "2026-09-15T10:00:01.900Z"}
[2026-09-15T10:00:02.100Z] Backend stdout: INFO:     Uvicorn running on http://127.0.0.1:27182
[2026-09-15T10:00:04.000Z] Backend stdout: {"event": "phase", "phase": "running_migrations", "ts": "2026-09-15T10:00:03.900Z"}
[2026-09-15T10:00:05.000Z] Backend stdout: {"event": "phase", "phase": "loading_catalog", "ts": "2026-09-15T10:00:04.900Z"}
[2026-09-15T10:00:06.000Z] Backend stdout: {"event": "ready", "port": 27182, "ts": "2026-09-15T10:00:05.950Z"}
"""


def test_capture_log_events_after_t0_only():
    t0 = parse_iso("2026-09-15T10:00:00.000Z")
    events = lifecycle.parse_capture_log(CAPTURE, t0)
    assert [e["event"] for e in events] == ["starting", "phase", "phase", "phase", "ready"]
    rows = lifecycle.boot_timeline(
        t0, events, {"cdp_answering": t0 + 1.0, "health_200": t0 + 6.2, "renderer_load": None}
    )
    labels = [r["label"] for r in rows]
    assert labels == [
        "harness_launch",
        "cdp_answering",
        "starting",
        "phase:preparing_database",
        "phase:running_migrations",
        "phase:loading_catalog",
        "ready",
        "health_200",
    ]
    assert rows[-2]["since_t0_s"] == 5.95
