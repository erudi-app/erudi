"""Search across the conversation history (#429).

The route matches the title or the text of a message, case-insensitively, with
the user's ``%`` / ``_`` / ``\\`` taken literally; the model's reasoning (the
``trace`` column) and the failed turns never match; the answer is bounded; each
hit carries the excerpt of its first matching message, which the search palette
shows under the title.
"""

import pytest
from fastapi import status

from src.domains.conversations.repository import (
    EXCERPT_AFTER,
    EXCERPT_BEFORE,
    SEARCH_LIMIT,
    SEARCH_LIMIT_MAX,
    ConversationRepository,
    MessageRepository,
    search_excerpt,
)

_SENTINEL = "[ERROR_MESSAGE_SYSTEM]"
SEARCH = "/erudi/conversations/search"


@pytest.fixture
def make_conversation(test_db_session, mock_llm):
    """Create a conversation with a title and (sender, content[, trace]) messages."""
    conversations = ConversationRepository(test_db_session)
    messages = MessageRepository(test_db_session)

    def _make(name, *turns):
        conv = conversations.create_conversation(llm_id=mock_llm.id, name=name)
        for sender, content, *rest in turns:
            messages.create_message(conv.id, content, sender, rest[0] if rest else None)
        test_db_session.flush()
        return conv

    return _make


def _ids(response):
    assert response.status_code == status.HTTP_200_OK
    return [c["id"] for c in response.json()]


class TestSearchRoute:
    def test_route_is_not_swallowed_by_the_id_route(self, client):
        """`/search` is declared before `/{conversation_id}`: no 422 on the int path param."""
        response = client.get(SEARCH, params={"q": "anything"})
        assert response.status_code == status.HTTP_200_OK
        assert response.json() == []

    def test_matches_a_title_case_insensitively(self, client, make_conversation):
        hit = make_conversation("Quantum Computing Notes")
        make_conversation("Cooking")
        assert _ids(client.get(SEARCH, params={"q": "qUANTUM"})) == [hit.id]

    def test_matches_message_text_of_either_side(self, client, make_conversation):
        by_user = make_conversation("A", ("user", "tell me about zeppelins"))
        by_model = make_conversation("B", ("user", "hi"), ("llm", "Zeppelins are airships"))
        make_conversation("C", ("user", "unrelated"))
        found = _ids(client.get(SEARCH, params={"q": "zeppelin"}))
        assert sorted(found) == sorted([by_user.id, by_model.id])

    def test_a_conversation_appears_once_however_many_messages_match(
        self, client, make_conversation
    ):
        conv = make_conversation("Dup", ("user", "kiwi"), ("llm", "kiwi kiwi"), ("user", "kiwi"))
        assert _ids(client.get(SEARCH, params={"q": "kiwi"})) == [conv.id]

    def test_reasoning_only_text_finds_nothing(self, client, make_conversation):
        make_conversation(
            "Plain title",
            ("user", "What is 2+2?"),
            ("llm", "4", [{"t": "thinking", "text": "secretreasoningtoken here"}]),
        )
        assert _ids(client.get(SEARCH, params={"q": "secretreasoningtoken"})) == []

    def test_failed_turns_never_match(self, client, make_conversation):
        make_conversation(
            "Plain title",
            ("user", "hello"),
            ("llm", f"{_SENTINEL} I apologize, but the zorblax failed"),
        )
        assert _ids(client.get(SEARCH, params={"q": "zorblax"})) == []

    def test_the_failed_turn_filter_takes_the_sentinel_literally(self, client, make_conversation):
        """`_` in the sentinel is not a wildcard: a look-alike text is a real message."""
        lookalike = make_conversation("Plain title", ("llm", "[ERRORXMESSAGEXSYSTEM] zorblax"))
        assert _ids(client.get(SEARCH, params={"q": "zorblax"})) == [lookalike.id]

    @pytest.mark.parametrize(
        "needle, literal, decoy",
        [
            ("100%", "we reached 100% today", "we reached 1000 today"),
            ("a_b", "the a_b variable", "the aXb variable"),
            ("c:\\dir", "open c:\\dir now", "open c:/dir now"),
        ],
    )
    def test_user_wildcards_are_taken_literally(
        self, client, make_conversation, needle, literal, decoy
    ):
        hit = make_conversation("T1", ("user", literal))
        make_conversation("T2", ("user", decoy))
        assert _ids(client.get(SEARCH, params={"q": needle})) == [hit.id]

    def test_a_bare_percent_does_not_match_everything(self, client, make_conversation):
        make_conversation("No wildcard here", ("user", "plain"))
        assert _ids(client.get(SEARCH, params={"q": "%"})) == []

    @pytest.mark.parametrize("q", ["", "   "])
    def test_a_blank_query_matches_nothing(self, client, make_conversation, q):
        make_conversation("Anything", ("user", "text"))
        assert _ids(client.get(SEARCH, params={"q": q})) == []

    def test_an_oversized_query_is_a_422(self, client):
        response = client.get(SEARCH, params={"q": "x" * 201})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_results_are_bounded_newest_first(self, client, make_conversation):
        made = [make_conversation(f"match {i}") for i in range(SEARCH_LIMIT + 5)]
        ids = _ids(client.get(SEARCH, params={"q": "match"}))
        assert len(ids) == SEARCH_LIMIT
        assert ids == [c.id for c in reversed(made)][:SEARCH_LIMIT]

    def test_the_limit_asks_for_fewer(self, client, make_conversation):
        made = [make_conversation(f"match {i}") for i in range(5)]
        ids = _ids(client.get(SEARCH, params={"q": "match", "limit": 2}))
        assert ids == [c.id for c in reversed(made)][:2]

    @pytest.mark.parametrize("limit", [0, SEARCH_LIMIT_MAX + 1])
    def test_a_limit_out_of_bounds_is_a_422(self, client, limit):
        response = client.get(SEARCH, params={"q": "x", "limit": limit})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_the_most_recently_active_comes_first(self, client, make_conversation, test_db_session):
        older = make_conversation("match old", ("user", "hi"))
        newer = make_conversation("match new")
        # PostgreSQL's now() is frozen per transaction: the older one's message
        # is dated later by hand, which makes it the most recently active.
        message = older.messages[0]
        message.timestamp = message.timestamp.replace(year=message.timestamp.year + 1)
        test_db_session.flush()
        assert _ids(client.get(SEARCH, params={"q": "match"})) == [older.id, newer.id]

    def test_the_payload_is_the_history_row_shape(self, client, make_conversation):
        make_conversation("Shape", ("user", "x"))
        row = client.get(SEARCH, params={"q": "shape"}).json()[0]
        assert {"id", "name", "llm_id", "last_message_time", "excerpt"} <= set(row)


class TestExcerpt:
    """Each hit shows where its text matched: the oldest matching message,
    around the match."""

    def _hit(self, client, q):
        return client.get(SEARCH, params={"q": q}).json()

    def test_a_title_only_match_has_no_excerpt(self, client, make_conversation):
        make_conversation("Warranty notes", ("user", "hello"))
        assert self._hit(client, "warranty")[0]["excerpt"] is None

    def test_the_excerpt_comes_from_the_oldest_matching_message(self, client, make_conversation):
        make_conversation(
            "Plain title",
            ("user", "unrelated opening"),
            ("llm", "The legal warranty lasts two years."),
            ("user", "and the warranty card?"),
        )
        assert self._hit(client, "WARRANTY")[0]["excerpt"] == "The legal warranty lasts two years."

    def test_the_excerpt_leaves_the_hidden_markers_out(self, client, make_conversation):
        make_conversation("Plain title", ("user", "see the report[file_path:/a/report.pdf] please"))
        assert self._hit(client, "report")[0]["excerpt"] == "see the report please"

    def test_the_excerpt_skips_failed_turns(self, client, make_conversation):
        make_conversation(
            "Plain title",
            ("llm", f"{_SENTINEL} the kiwi failed"),
            ("llm", "a kiwi is a fruit"),
        )
        assert self._hit(client, "kiwi")[0]["excerpt"] == "a kiwi is a fruit"


class TestSearchExcerpt:
    def test_a_short_text_is_whole(self):
        assert search_excerpt("a kiwi is a fruit", "kiwi") == "a kiwi is a fruit"

    def test_whitespace_collapses(self):
        assert search_excerpt("line one\n\n  kiwi\tline", "kiwi") == "line one kiwi line"

    def test_a_long_text_is_cut_around_the_match_at_word_boundaries(self):
        before = " ".join(["alpha"] * 40)
        after = " ".join(["omega"] * 60)
        excerpt = search_excerpt(f"{before} kiwi {after}", "kiwi")
        assert excerpt.startswith("…alpha") and excerpt.endswith("omega…")
        assert "kiwi" in excerpt
        body = excerpt.strip("…")
        assert len(body) <= EXCERPT_BEFORE + len("kiwi") + EXCERPT_AFTER
        assert all(word in {"alpha", "kiwi", "omega"} for word in body.split())

    def test_the_match_keeps_its_case(self):
        assert search_excerpt("The Kiwi", "kiwi") == "The Kiwi"

    def test_a_query_python_does_not_find_gives_the_beginning(self):
        text = " ".join(["word"] * 100)
        excerpt = search_excerpt(text, "absent")
        assert excerpt.startswith("word") and excerpt.endswith("…")


class TestHiddenMarkers:
    """A user message stores its attachments as markers the chat never shows
    (``[file_path:...]``, ``[image_path:...]``, ``[image]``): they are not text
    the user can search for."""

    CONTENT = "hello world[file_path:/Users/me/my_report.pdf][image_path:/Users/me/pic.png][image]"

    # One term inside each marker kind (the document's path, the image's
    # path, the bare image marker) and the underscore of the marker names.
    @pytest.mark.parametrize("needle", ["pdf", "png", "image", "_"])
    def test_a_marker_only_term_finds_nothing(self, client, make_conversation, needle):
        make_conversation("Plain title", ("user", self.CONTENT))
        assert _ids(client.get(SEARCH, params={"q": needle})) == []

    def test_the_visible_text_still_matches(self, client, make_conversation):
        conv = make_conversation("Plain title", ("user", self.CONTENT))
        assert _ids(client.get(SEARCH, params={"q": "hello"})) == [conv.id]
        assert _ids(client.get(SEARCH, params={"q": "world"})) == [conv.id]

    def test_a_term_visible_elsewhere_still_matches(self, client, make_conversation):
        conv = make_conversation(
            "Plain title", ("user", "see my file[file_path:/a/report.pdf]"), ("llm", "ok")
        )
        assert _ids(client.get(SEARCH, params={"q": "file"})) == [conv.id]

    def test_an_encoded_bracket_in_a_path_does_not_end_the_marker_early(
        self, client, make_conversation
    ):
        make_conversation("Plain title", ("user", "hi[file_path:/a/we%5Dird.pdf]"))
        assert _ids(client.get(SEARCH, params={"q": "ird"})) == []
