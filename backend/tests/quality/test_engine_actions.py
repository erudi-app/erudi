"""The gestures a scenario step can make (`engine/actions.py`), over a fake
session: what each one asks of the session, and the facts it records for its
checks. The checks themselves are specified in test_engine_checks.py."""

import json

import pytest

from tests.quality.engine import ACTIONS, Session, SessionError, load_scenario


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class GestureSession(Session):
    """A conversation in memory: rows, a queue, a loaded model, a log."""

    llm_id = 5

    def __init__(self):
        self.rows = []
        self.queue = []
        self.loaded = {"llm_id": 5}
        self.log = ""
        self.payloads = []
        self.closed = False
        self.retracted = []
        self.next_id = 40
        self.interrupted_row_after_polls = 0
        self.busy_polls = 0

    def cold_start(self):
        self.loaded = None

    def open_conversation(self, setup):
        return 1

    def _id(self):
        self.next_id += 1
        return self.next_id

    def query(self, conversation, payload):
        self.payloads.append(dict(payload))
        if payload.get("regenerate"):
            asked = [r for r in self.rows if r["id"] == payload["regenerate_user_message_id"]][0]
            index = self.rows.index(asked)
            del self.rows[index:]
            question = asked["content"]
        else:
            question = payload["question"]
            self.queue = [q for q in self.queue if q["queue_id"] != payload.get("queue_id")]
        user = {
            "id": self._id(),
            "sender": "user",
            "content": question,
            "client_turn_id": payload["client_turn_id"],
        }
        self.rows.append(user)
        self.loaded = {"llm_id": getattr(self, "assistant_id", 5) if conversation == 2 else 5}
        self.log += "[INFO] turn\n"
        answer = {"id": self._id(), "sender": "llm", "content": "Paris is the capital."}

        def lines():
            yield json.dumps({"t": "turn", "client_turn_id": payload["client_turn_id"]})
            try:
                yield json.dumps({"t": "answer", "text": "Paris is"})
                yield json.dumps({"t": "answer", "text": " the capital."})
                self.rows.append(answer)
                yield json.dumps({"t": "done", "assistant_message_id": answer["id"]})
            except GeneratorExit:
                self.closed = True
                self.interrupted = answer
                raise

        return lines()

    def fetch_messages(self, conversation):
        if getattr(self, "interrupted", None) is not None:
            if self.interrupted_row_after_polls <= 0:
                self.rows.append({**self.interrupted, "content": "Paris is the"})
                self.interrupted = None
            self.interrupted_row_after_polls -= 1
        return [dict(r) for r in self.rows]

    def generation_busy(self):
        if self.busy_polls:
            self.busy_polls -= 1
            return True
        return False

    def log_mark(self):
        return len(self.log)

    def log_since(self, mark):
        return self.log[mark:]

    def retract(self, conversation, client_turn_id):
        self.retracted.append(client_turn_id)
        user = [r for r in self.rows if r.get("client_turn_id") == client_turn_id][0]
        del self.rows[self.rows.index(user) :]
        return {"removed": True, "title_reset": not self.rows}

    def enqueue(self, conversation, queue_id, question):
        self.queue.append({"queue_id": queue_id, "question": question})

    def queued(self, conversation):
        return list(self.queue)

    def generate_title(self, conversation, question):
        self.title = "Capital of France"
        return self.title

    def conversation_title(self, conversation):
        return getattr(self, "title", "New conversation")

    def loaded_model(self):
        return self.loaded

    def engine_name(self):
        return "CPU_Engine"

    def ingest(self, documents):
        self.log += "[INFO] KB job 3 timings: read_ms=1\n"
        self.assistant_id = 9
        return {"status": "completed", "failed_files": [], "files_by_reason": {}}

    def open_assistant_conversation(self, setup):
        if getattr(self, "assistant_id", None) is None:
            raise SessionError("no knowledge-base assistant was built in this sample")
        return 2

    def sentinel(self, prompt, runs, max_tokens):
        return ["Paris."] * runs


def step_of(do, question=None, args=None, checks=("M5",)):
    raw = {"do": do, "checks": list(checks)}
    if question is not None:
        raw["question"] = question
    if args is not None:
        raw["args"] = args
    scenario = load_scenario({"schema": 1, "id": "t.gesture", "steps": [raw]})
    return scenario.steps[0]


def act(session, do, question=None, args=None, checks=("M5",), first_load=False):
    clock = Clock()
    step = step_of(do, question, args, checks)
    return ACTIONS[do](
        session, 1, step, question or "", clock=clock, sleep=clock.sleep, first_load=first_load
    )


def asked(session, question="What is the capital of France?"):
    return act(session, "ask", question)


@pytest.mark.unit
def test_ask_records_the_log_written_during_the_turn():
    session = GestureSession()
    session.log = "[ERROR] before the turn\n"
    turn = asked(session)
    assert turn.facts["_log"] == "[INFO] turn\n"
    assert "_log" not in turn.summary()["facts"], "the log stays out of the result"


@pytest.mark.unit
def test_regenerate_answers_the_last_question_again():
    session = GestureSession()
    first = asked(session)
    question_row, answer_row = session.rows
    turn = act(session, "regenerate", checks=("H1",))
    sent = session.payloads[-1]
    assert sent["regenerate"] is True
    assert sent["regenerate_user_message_id"] == question_row["id"]
    assert "question" not in sent
    assert sent["client_turn_id"] != session.payloads[0]["client_turn_id"]
    assert turn.question == "What is the capital of France?"
    assert turn.facts["previous_assistant_id"] == answer_row["id"] == first.assistant_message_id


@pytest.mark.unit
def test_regenerate_without_a_question_before_it_is_a_session_error():
    with pytest.raises(SessionError):
        act(GestureSession(), "regenerate", checks=("H1",))


@pytest.mark.unit
def test_retract_takes_back_the_last_turn():
    session = GestureSession()
    asked(session)
    question_row, answer_row = session.rows
    turn = act(session, "retract", checks=("H2",))
    assert session.retracted == [session.payloads[0]["client_turn_id"]]
    assert turn.facts["retract"]["removed"] is True
    assert turn.facts["retracted_ids"] == [question_row["id"], answer_row["id"]]
    assert turn.facts["rows_after"] == []


@pytest.mark.unit
def test_stop_closes_the_stream_after_the_named_event_and_waits_for_the_row():
    session = GestureSession()
    session.interrupted_row_after_polls = 3
    session.busy_polls = 30  # the stopped turn still holds the lock a while
    turn = act(session, "stop", "Capital?", args={"after": "answer"}, checks=("H3",))
    assert session.closed, "the stream was closed: the backend sees the client leave"
    assert turn.facts["stopped_after"] == "answer"
    assert turn.kinds == ["turn", "answer"]
    assert turn.measures["lock_released"] is True
    assert [r["sender"] for r in turn.persisted] == ["user", "llm"]


@pytest.mark.unit
def test_stop_after_the_turn_event_stops_before_any_word():
    session = GestureSession()
    turn = act(session, "stop", "Capital?", args={"after": "turn"}, checks=("H3",))
    assert turn.kinds == ["turn"]
    assert turn.facts["stopped_after"] == "turn"


@pytest.mark.unit
def test_queue_sends_the_queued_message_by_its_queue_id():
    session = GestureSession()
    turn = act(session, "queue", "Capital?", checks=("H4",))
    sent = session.payloads[-1]
    assert sent["question"] == "Capital?" and sent["queue_id"]
    assert turn.facts == {**turn.facts, "queued_before": True, "queued_after": False}


@pytest.mark.unit
def test_title_records_the_streamed_and_the_stored_title():
    session = GestureSession()
    asked(session)
    turn = act(session, "title", "What is the capital of France?", checks=("L1", "L3"))
    assert turn.facts["title"] == "Capital of France"
    assert turn.facts["stored_title"] == "Capital of France"
    assert turn.facts["default_title"] == "New conversation", "the name before the title"


@pytest.mark.unit
def test_assistant_ask_asks_the_assistant_the_ingestion_built():
    session = GestureSession()
    act(session, "ingest", args={"documents": ["a.md"]}, checks=("K1",))
    turn = act(session, "assistant_ask", "Notice period?", checks=("M3",))
    assert turn.facts["assistant_id"] == 9
    assert turn.facts["base_id"] == 5
    assert turn.facts["loaded_before_turn"] == {"llm_id": 5}, "read right before the turn"
    assert turn.facts["loaded_after_turn"] == {"llm_id": 9}
    assert session.payloads[-1]["question"] == "Notice period?"


@pytest.mark.unit
def test_assistant_ask_without_an_assistant_is_a_session_error():
    with pytest.raises(SessionError, match="assistant"):
        act(GestureSession(), "assistant_ask", "Notice period?", checks=("M3",))


@pytest.mark.unit
def test_unload_ask_unloads_then_asks_and_reads_the_loaded_model():
    session = GestureSession()
    turn = act(session, "unload_ask", "Capital?", checks=("M1",))
    assert turn.facts["loaded_after_unload"] is None
    assert turn.facts["loaded_after_turn"] == {"llm_id": 5}
    assert turn.facts["llm_id"] == 5
    assert turn.measures["first_load"] is True, "the turn after an unload loads the model"


@pytest.mark.unit
def test_diagnose_reads_the_engine():
    turn = act(GestureSession(), "diagnose", checks=("M7",))
    assert turn.facts["engine"] == "CPU_Engine"


@pytest.mark.unit
def test_ingest_records_the_job_and_the_log():
    turn = act(GestureSession(), "ingest", args={"documents": ["a.md"]}, checks=("K1", "K2"))
    assert turn.facts["kb_status"]["status"] == "completed"
    assert turn.facts["documents"] == 1
    assert "KB job 3 timings" in turn.facts["_log"]


@pytest.mark.unit
def test_sentinel_records_every_output():
    turn = act(GestureSession(), "sentinel", "Capital?", args={"runs": 3}, checks=("G2",))
    assert turn.facts["sentinel_outputs"] == ["Paris."] * 3


@pytest.mark.unit
def test_a_session_without_a_gesture_fails_the_step():
    class Bare(Session):
        def cold_start(self):
            pass

        def open_conversation(self, setup):
            return 1

        def query(self, conversation, payload):
            return iter(())

        def fetch_messages(self, conversation):
            return []

        def generation_busy(self):
            return False

    with pytest.raises(SessionError, match="does not provide"):
        act(Bare(), "diagnose", checks=("M7",))
    turn = act(Bare(), "ask", "Hello")
    assert "_log" not in turn.facts, "no log: M5 is not measured rather than passed"


# ---- the gestures of the capacity scenarios and the remaining contracts ----------


class ContextSession(GestureSession):
    """A conversation whose context shrinks on a compaction, a model row, the
    corpus, another provisioned model and the ports that still answer."""

    def __init__(self):
        super().__init__()
        self.summarized = False
        self.others = {"llama3.2-1b": 7}
        self.open_ports = set()

    def corpus_text(self, name):
        if name != "filler.txt":
            raise SessionError(f"no corpus document {name}")
        return "A long document."

    def context(self, conversation):
        messages = 200 if self.summarized else 1800
        return {
            "categories": {
                "system_prompt": 300,
                "tools": 0,
                "messages": messages,
                "summary": 150 if self.summarized else 0,
                "free": 100,
                "autocompaction_buffer": 100,
            },
            "window": {"allocated": 4096, "model_loaded": True},
        }

    def compact(self, conversation):
        self.summarized = True
        self.log += "[INFO] compacted\n"
        return {"summarized": 2, "reason": "manual"}

    def model_row(self):
        return {"id": self.llm_id, "supports_vision": False}

    def open_other_conversation(self, models, setup):
        for key in models:
            if key in self.others:
                return 3, self.others[key]
        raise SessionError(f"none of {models} is provisioned")

    def port_answers(self, port):
        return port in self.open_ports


@pytest.mark.unit
def test_ask_can_put_a_corpus_document_before_the_question():
    session = ContextSession()
    turn = act(session, "ask", "Reply with OK.", args={"prefix": ["filler.txt", "filler.txt"]})
    assert (
        session.payloads[-1]["question"] == "A long document.\n\nA long document.\n\nReply with OK."
    )
    assert turn.question == session.payloads[-1]["question"]


@pytest.mark.unit
def test_compact_reads_the_context_before_and_after():
    session = ContextSession()
    asked(session)
    turn = act(session, "compact", checks=("C4",))
    assert turn.facts["compact"] == {"summarized": 2, "reason": "manual"}
    assert turn.facts["context_before"]["categories"]["messages"] == 1800
    assert turn.facts["context_after"]["categories"]["messages"] == 200
    assert turn.facts["_log"] == "[INFO] compacted\n"


@pytest.mark.unit
def test_context_and_model_row_record_what_they_read():
    session = ContextSession()
    assert act(session, "context", checks=("M5",)).facts["context"]["window"]["allocated"] == 4096
    assert act(session, "model_row", checks=("V1",)).facts["row"]["supports_vision"] is False


@pytest.mark.unit
def test_ask_image_sends_a_png_of_the_named_colour():
    import base64
    import struct
    import zlib

    session = ContextSession()
    turn = act(session, "ask_image", "What colour is this?", args={"color": "red"}, checks=("V2",))
    (image,) = session.payloads[-1]["images"]
    assert turn.request["images"] == [image]
    prefix = "data:image/png;base64,"
    assert image.startswith(prefix)
    png = base64.b64decode(image[len(prefix) :])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", png[16:24])
    assert (width, height) == (64, 64)
    idat = png.index(b"IDAT")
    (length,) = struct.unpack(">I", png[idat - 4 : idat])
    pixels = zlib.decompress(png[idat + 4 : idat + 4 + length])
    assert pixels[:4] == b"\x00" + bytes((220, 20, 20)), "filter byte, then a red pixel"


@pytest.mark.unit
def test_edit_rewrites_a_question_and_records_what_leaves():
    session = ContextSession()
    asked(session, "Remember this: the code is 4417.")
    asked(session, "What is the code?")
    first, *rest = session.rows
    turn = act(session, "edit", "Remember this: my cat is Felix.", checks=("H6",))
    sent = session.payloads[-1]
    assert sent["edit_of_message_id"] == first["id"]
    assert sent["question"] == "Remember this: my cat is Felix."
    assert sent["client_turn_id"] not in {p["client_turn_id"] for p in session.payloads[:-1]}
    assert turn.facts["edited_id"] == first["id"]
    assert turn.facts["removed_ids"] == [first["id"]] + [row["id"] for row in rest]


@pytest.mark.unit
def test_edit_without_the_named_question_is_a_session_error():
    with pytest.raises(SessionError):
        act(ContextSession(), "edit", "New text.", args={"user_message": 2}, checks=("H6",))


@pytest.mark.unit
def test_switch_ask_asks_another_model_and_probes_the_stopped_child():
    session = ContextSession()
    session.log_line = "[INFO] [CPU_Engine] Stopping llama-server on port 27201\n"
    session.open_ports = {27201}
    original_query = session.query

    def query(conversation, payload):
        session.log += session.log_line
        session.conversations_asked = conversation
        return original_query(conversation, payload)

    session.query = query
    turn = act(session, "switch_ask", "Hello?", args={"to": ["gemma3-1b", "llama3.2-1b"]})
    assert session.conversations_asked == 3
    assert turn.facts["switched_to"] == 7
    assert turn.facts["stopped_ports_answer"] == {"27201": True}
    assert "loaded_after_turn" in turn.facts


@pytest.mark.unit
@pytest.mark.parametrize(
    "do,args",
    [
        ("ask_image", {"color": "purple"}),
        ("switch_ask", {}),
        ("switch_ask", {"to": []}),
        ("edit", {"user_message": -1}),
        ("ask", {"prefix": ["../secret.txt"]}),
        ("ask", {"prefix": "filler.txt"}),
    ],
)
def test_the_new_gestures_refuse_bad_args_at_load(do, args):
    from tests.quality.engine import ScenarioError

    with pytest.raises(ScenarioError):
        step_of(do, "Q?", args=args)
