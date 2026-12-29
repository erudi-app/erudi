"""Web search agent tool (issue #310).

The tool wraps the ddgs metasearch library behind the same contract as
``search_knowledge_base``: async ``@tool``, hidden runtime context, bounded
attributed results, and a DETERMINISTIC dynamic error contract — the tool
NEVER raises; every failure returns text the model can read, prefixed
exactly ``Error during Web Search: `` with a cause-specific tail mapped
from the ddgs exception taxonomy. Empty results are NOT an error.
"""

import logging
import socket
from types import SimpleNamespace

import pytest
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

from src.agents.tools import (
    TurnToolContext,
    WEB_SEARCH_ERROR_PREFIX,
    WEB_SEARCH_TIMEOUT_S,
    _estimate_web_tokens,
    format_web_tool_result,
    map_web_search_error,
    web_search,
)

pytestmark = pytest.mark.unit


def _ctx(**kw):
    base = dict(web_max_results=5, web_token_budget=1000)
    base.update(kw)
    return TurnToolContext(**base)


def _runtime(ctx):
    # The tool only reads ``runtime.context`` and ``runtime.state`` — a
    # namespace stands in for ToolRuntime in direct-coroutine unit tests (the
    # full agent round trip is covered in test_agent_runner.py).
    return SimpleNamespace(context=ctx, state={"messages": []})


_RESULTS = [
    {
        "title": "Python 3.13 released",
        "href": "https://www.python.org/downloads/release/python-3130/",
        "body": "Python 3.13.0 is the newest major release of the Python language.",
    },
    {
        "title": "What's new in Python 3.13",
        "href": "https://docs.python.org/3/whatsnew/3.13.html",
        "body": "This article explains the new features in Python 3.13.",
    },
]


class TestWebSearchToolSchema:
    def test_the_model_sees_web_search_with_only_a_query(self):
        # The name is what the KB-before-web guard, the runner and the trace
        # match on; the runtime context stays hidden from the model.
        assert web_search.name == "web_search"
        assert "query" in web_search.args
        assert "runtime" not in web_search.args


class TestFormatWebToolResult:
    def test_results_are_attributed_with_source_urls(self):
        out = format_web_tool_result(_RESULTS, "latest python release", 1000)
        assert "Python 3.13 released - https://www.python.org/downloads/release/python-3130/" in out
        assert "Python 3.13.0 is the newest major release" in out
        assert "What's new in Python 3.13 - https://docs.python.org/3/whatsnew/3.13.html" in out
        # The citation reminder rides with them.
        assert "cite" in out.lower() and "url" in out.lower()

    def test_localized_answer_language_line_rides_last(self):
        out = format_web_tool_result(_RESULTS, "quelle est la dernière version de python ?", 1000)
        assert out.rstrip().endswith("Réponds en français.")

    def test_token_budget_keeps_whole_results_best_first(self, monkeypatch):
        # Fake counter: 10 tokens per result — a 15-token budget keeps ONE.
        monkeypatch.setattr("src.agents.tools._estimate_web_tokens", lambda text: 10)
        out = format_web_tool_result(_RESULTS, "q", 15)
        assert "Python 3.13 released" in out
        assert "What's new in Python 3.13" not in out

    def test_first_result_survives_even_oversized(self, monkeypatch):
        monkeypatch.setattr("src.agents.tools._estimate_web_tokens", lambda text: 9999)
        out = format_web_tool_result(_RESULTS, "q", 100)
        assert "Python 3.13 released" in out


class TestEstimateWebTokens:
    def test_the_estimate_is_utf8_bytes_over_three_rounded_up(self):
        # Each Chinese character below is 3 bytes in UTF-8, so N characters
        # cost exactly N estimated tokens (a character count would give 4).
        text = "你" * 12
        assert len(text.encode("utf-8")) == 36
        assert _estimate_web_tokens(text) == 12
        # 4 bytes: rounded up, not down.
        assert _estimate_web_tokens("abcd") == 2


class TestWebSearchErrorMapping:
    """The locked deterministic contract: exact prefix + cause-specific tail."""

    def test_overall_guard_timeout(self):
        assert (
            map_web_search_error(TimeoutError("guard"))
            == f"{WEB_SEARCH_ERROR_PREFIX}the request timed out"
        )

    @pytest.mark.parametrize(
        ("backend", "failure"),
        [
            # primp, ddgs's Rust client: a DDGSException raised from primp's
            # ConnectError, which is no OSError.
            ("brave", "refused"),
            # httpx (the duckduckgo engine): a DDGSException raised from
            # httpx's ConnectError, itself from ConnectionRefusedError.
            ("duckduckgo", "refused"),
            # primp failing to resolve a name, as every primp engine does with
            # Wi-Fi off: a DNSError, a sibling of its ConnectError.
            ("brave", "unresolvable"),
        ],
    )
    async def test_the_real_ddgs_failing_to_connect_is_offline(self, monkeypatch, backend, failure):
        # The real ddgs and its HTTP clients, sent through a proxy that cannot
        # be reached; ddgs then raises a new DDGSException holding the
        # engine's error as its argument, without ``from``: the user must
        # still read "no internet connection".
        #   refused: a proxy on a closed local port (a proxy receives the
        #     hostnames, so nothing is resolved).
        #   unresolvable: a proxy whose name has a 64-byte label. DNS caps a
        #     label at 63 bytes, so primp's resolver fails while encoding the
        #     query ("label bytes exceed 63") and no DNS server is asked.
        from ddgs import DDGS

        if failure == "refused":
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                closed_port = probe.getsockname()[1]
            proxy = f"http://127.0.0.1:{closed_port}"
        else:
            proxy = f"http://{'a' * 64}.invalid:1"
        monkeypatch.setenv("DDGS_PROXY", proxy)
        # ``_run_ddgs_text`` with one engine instead of ddgs's shuffled
        # "auto" list, so each client's failure is pinned on every run.
        monkeypatch.setattr(
            "src.agents.tools._run_ddgs_text",
            lambda query, max_results: DDGS(timeout=WEB_SEARCH_TIMEOUT_S).text(
                query, max_results=max_results, backend=backend
            ),
        )

        out = await web_search.coroutine(query="latest python release", runtime=_runtime(_ctx()))

        assert out == f"{WEB_SEARCH_ERROR_PREFIX}no internet connection"

    def test_a_primp_dns_timeout_is_never_read_as_offline(self):
        # primp's DNSTimeoutError is a DNSError AND a timeout: a timeout is
        # never "no internet", even held under ddgs's last-engine wrapping.
        import primp

        engine_error = TimeoutException("DNSTimeoutError: lookup")
        engine_error.__cause__ = primp.DNSTimeoutError("lookup")
        out = map_web_search_error(DDGSException(engine_error))
        assert out != f"{WEB_SEARCH_ERROR_PREFIX}no internet connection"

    def test_plain_ddgs_exception_is_unexpected_with_short_cause(self):
        out = map_web_search_error(DDGSException("parser exploded"))
        assert out.startswith(f"{WEB_SEARCH_ERROR_PREFIX}unexpected failure (")
        assert "parser exploded" in out

    def test_empty_message_falls_back_to_type_name(self):
        out = map_web_search_error(RuntimeError())
        assert "RuntimeError" in out


class TestWebSearchTool:
    async def test_returns_formatted_results(self, monkeypatch):
        calls = {}

        def fake_run(query, max_results):
            calls["query"] = query
            calls["max_results"] = max_results
            return _RESULTS

        monkeypatch.setattr("src.agents.tools._run_ddgs_text", fake_run)
        out = await web_search.coroutine(
            query="latest python release", runtime=_runtime(_ctx(web_max_results=3))
        )
        assert calls == {"query": "latest python release", "max_results": 3}
        assert "Python 3.13 released" in out
        assert "https://www.python.org" in out

    async def test_empty_results_never_claim_that_nothing_exists(self, monkeypatch):
        monkeypatch.setattr("src.agents.tools._run_ddgs_text", lambda q, n: [])
        out = await web_search.coroutine(query="xyzzy", runtime=_runtime(_ctx()))
        assert (
            out == "The search engines returned nothing for this query (they may have refused it)."
        )

    async def test_a_search_that_found_nothing_is_an_empty_result_not_a_failure(
        self, monkeypatch, caplog
    ):
        """ddgs raises a bare ``DDGSException("No results found.")`` when no
        engine returned a result and none recorded an error -- which includes
        engines that refused (a non-200 answer is no recorded error) or timed
        out: an empty result, said at INFO as possibly refused, no WARNING,
        no traceback, and never read as proof that nothing exists."""

        class _NothingFound:
            def __init__(self, timeout):
                pass

            def text(self, query, max_results, backend):
                raise DDGSException("No results found.")

        monkeypatch.setattr("ddgs.DDGS", _NothingFound)
        with caplog.at_level(logging.INFO, logger="erudi"):
            out = await web_search.coroutine(query="xyzzy", runtime=_runtime(_ctx()))

        assert (
            out == "The search engines returned nothing for this query (they may have refused it)."
        )
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
        (said,) = [r for r in caplog.records if "ddgs returned nothing" in r.getMessage()]
        assert said.levelno == logging.INFO and said.exc_info is None
        assert "engines may have refused" in said.getMessage()

    async def test_an_engine_error_ddgs_ends_on_is_still_a_failure(self, monkeypatch):
        class _EngineFailed:
            def __init__(self, timeout):
                pass

            def text(self, query, max_results, backend):
                raise DDGSException(ConnectionError("offline"))

        monkeypatch.setattr("ddgs.DDGS", _EngineFailed)
        out = await web_search.coroutine(query="q", runtime=_runtime(_ctx()))

        assert out == f"{WEB_SEARCH_ERROR_PREFIX}no internet connection"

    @pytest.mark.parametrize(
        "exc,tail",
        [
            (TimeoutException("t"), "the request timed out"),
            (
                RatelimitException("429"),
                "search engines are rate-limiting requests, try again later",
            ),
            (ConnectionError("offline"), "no internet connection"),
            (ValueError("weird payload"), "unexpected failure (weird payload)"),
        ],
    )
    async def test_never_raises_returns_mapped_error_text(self, monkeypatch, exc, tail):
        def boom(query, max_results):
            raise exc

        monkeypatch.setattr("src.agents.tools._run_ddgs_text", boom)
        out = await web_search.coroutine(query="q", runtime=_runtime(_ctx()))
        assert out == f"{WEB_SEARCH_ERROR_PREFIX}{tail}"


class TestWebToolDoesNotLoadKbTokenizer:
    """The web tool sizes its results with a byte estimate: it never loads
    the e5 tokenizer (about 250 MB) that only knowledge-base chunking needs."""

    def test_format_web_tool_result_never_loads_the_e5_tokenizer(self, monkeypatch):
        def boom():
            raise AssertionError("the web tool must not load the e5 tokenizer")

        from src.ingestion import chunking

        chunking.shutdown_tokenizer()
        monkeypatch.setattr(chunking, "_load_frozen_tokenizer", boom)
        results = [
            {
                "title": "Python 3.13 released",
                "href": "https://www.python.org/downloads/release/python-3130/",
                "body": "Python 3.13.0 is the newest major release of the Python language.",
            },
            {
                "title": "What's new in Python 3.13",
                "href": "https://docs.python.org/3/whatsnew/3.13.html",
                "body": "This article explains the new features in Python 3.13.",
            },
            {
                "title": "Python release schedule",
                "href": "https://peps.python.org/pep-0719/",
                "body": "PEP 719 documents the release schedule for Python 3.13.",
            },
        ]
        out = format_web_tool_result(results, "some question", 400)
        assert "https://www.python.org/downloads/release/python-3130/" in out


class TestWebSearchToolMalformedResult:
    async def test_lone_surrogate_in_a_result_does_not_raise(self, monkeypatch):
        def fake_run(query, max_results):
            return [{"title": "t", "href": "https://example.com/a", "body": "x" + chr(0xD800)}]

        monkeypatch.setattr("src.agents.tools._run_ddgs_text", fake_run)
        out = await web_search.coroutine(query="q", runtime=_runtime(_ctx()))
        assert "https://example.com/a" in out
