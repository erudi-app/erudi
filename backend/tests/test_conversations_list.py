"""The history list (`GET /erudi/conversations/`): one query whatever its length.

Each row's ``last_message_time`` (the newest message's time, else the
creation's) is computed in SQL with the conversations themselves: the list
never loads a conversation's messages to find it, so reading it costs the
same number of statements for two conversations as for twenty. The search
reads it the same way.
"""

from datetime import datetime

import pytest
from fastapi import status
from sqlalchemy import event

from src.domains.conversations.repository import ConversationRepository, MessageRepository

LIST = "/erudi/conversations/"


@pytest.fixture
def make_conversation(test_db_session, mock_llm):
    """A conversation with `count` messages, the last one dated `last` when given."""
    conversations = ConversationRepository(test_db_session)
    messages = MessageRepository(test_db_session)

    def _make(name, count=0, last=None):
        conv = conversations.create_conversation(llm_id=mock_llm.id, name=name)
        made = [messages.create_message(conv.id, f"m{i}", "user") for i in range(count)]
        if last is not None and made:
            made[-1].timestamp = last
        test_db_session.flush()
        return conv

    return _make


@pytest.fixture
def statements(test_db_session):
    """Counts the SQL statements sent while the block runs."""
    sent = []

    def _record(conn, cursor, statement, parameters, context, executemany):
        sent.append(statement)

    connection = test_db_session.connection()
    event.listen(connection, "before_cursor_execute", _record)
    yield sent
    event.remove(connection, "before_cursor_execute", _record)


def _listed(client, test_db_session, statements):
    # Nothing the creation loaded is reused: the request reads from scratch.
    test_db_session.expire_all()
    statements.clear()
    response = client.get(LIST)
    assert response.status_code == status.HTTP_200_OK
    return response.json(), len(statements)


def test_last_message_time_is_the_newest_message_else_the_creation(
    client, test_db_session, make_conversation, statements
):
    newest = datetime(2031, 5, 4, 3, 2, 1)
    talked = make_conversation("Talked", count=3, last=newest)
    silent = make_conversation("Silent")
    rows, _ = _listed(client, test_db_session, statements)
    by_id = {row["id"]: row for row in rows}
    assert datetime.fromisoformat(by_id[talked.id]["last_message_time"]) == newest
    assert by_id[silent.id]["last_message_time"] == by_id[silent.id]["created_at"]


def test_the_list_costs_the_same_statements_for_two_conversations_or_twenty(
    client, test_db_session, make_conversation, statements
):
    for i in range(2):
        make_conversation(f"few {i}", count=5)
    few, few_statements = _listed(client, test_db_session, statements)

    for i in range(18):
        make_conversation(f"many {i}", count=5)
    many, many_statements = _listed(client, test_db_session, statements)

    assert len(many) == len(few) + 18
    assert many_statements == few_statements
    # Not one statement reads a conversation's messages on their own.
    assert not any(s.lstrip().upper().startswith("SELECT MESSAGES.") for s in statements)


def test_the_search_reads_last_activity_in_the_same_query(
    client, test_db_session, make_conversation, statements
):
    newest = datetime(2031, 5, 4, 3, 2, 1)
    hit = make_conversation("match", count=4, last=newest)
    for i in range(10):
        make_conversation(f"match {i}", count=4)
    test_db_session.expire_all()
    statements.clear()
    rows = client.get("/erudi/conversations/search", params={"q": "match"}).json()
    by_id = {row["id"]: row for row in rows}
    assert datetime.fromisoformat(by_id[hit.id]["last_message_time"]) == newest
    # The hits, then their excerpts: two statements whatever the number of hits.
    assert len(statements) <= 2 + 1
