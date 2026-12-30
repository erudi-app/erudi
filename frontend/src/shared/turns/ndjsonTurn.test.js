// Case-by-case parity with the conversation page's old NDJSON event handler:
// each stream event maps exactly as it did, with no DOM.
import { describe, it, expect, vi } from "vitest";

const { logMock } = vi.hoisted(() => ({
  logMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
}));
vi.mock("../../utils/logger", () => ({
  createLogger: () => logMock,
  log: logMock,
}));

import { createTurnAccumulator, joinFailure } from "./ndjsonTurn";
import { ERROR_SENTINEL } from "../../utils/messageContent";

const acc = () => createTurnAccumulator({ conversationId: "7" });

// The English catalog's sentences (chat:errors.*), written out: a red line
// built from another key must fail.
const GENERIC_FAILURE = `${ERROR_SENTINEL} I apologize, but I encountered an error while generating a response. Please try asking your question again.`;
const TURN_ID_REUSED_LINE = `${ERROR_SENTINEL} This message was already sent in this conversation; it was not sent again.`;
const CONNECTION_LOST = `${ERROR_SENTINEL} Connection interrupted while generating response.`;

describe("joinFailure", () => {
  it("puts the red line below the partial text with exactly one blank line", () => {
    expect(joinFailure("partial\n\n", "RED")).toBe("partial\n\nRED");
    expect(joinFailure("partial", "RED")).toBe("partial\n\nRED");
    expect(joinFailure("", "RED")).toBe("RED");
  });
});

describe("createTurnAccumulator", () => {
  it("accumulates answer text and coalesces it, the first text painting at once", () => {
    const a = acc();
    const first = a.apply({ t: "answer", text: "Hello " });
    expect(first).toEqual({ flush: "coalesce", immediate: true, done: false });
    const second = a.apply({ t: "answer", text: "world" });
    expect(second).toEqual({ flush: "coalesce", immediate: false, done: false });
    const view = a.view();
    expect(view.content).toBe("Hello world");
    expect(view.firstEventSeen).toBe(true);
    expect(view.sawError).toBe(false);
  });

  it("counts blank text as no answer yet: the first word paints at once", () => {
    const a = acc();
    expect(a.apply({ t: "answer", text: "\n\n" }).immediate).toBe(false);
    expect(a.apply({ t: "answer", text: "Four" }).immediate).toBe(true);
    expect(a.apply({ t: "answer", text: "." }).immediate).toBe(false);
    expect(a.view().content).toBe("\n\nFour.");
  });

  it("keeps a curated_error and a notice riding an answer event in the trace, flushed now", () => {
    const a = acc();
    const r = a.apply({
      t: "answer",
      text: "",
      curated_error: { kind: "empty_answer", params: {} },
    });
    expect(r.flush).toBe("now");
    a.apply({ t: "answer", text: "x", notice: { kind: "images_ignored", params: {} } });
    expect(a.view().trace).toEqual([
      { t: "curated_error", kind: "empty_answer", params: {} },
      { t: "notice", kind: "images_ignored", params: {} },
    ]);
  });

  it("collects thinking, tool_call and tool_result in order; thinking coalesces", () => {
    const a = acc();
    expect(a.apply({ t: "thinking", text: "hmm" }).flush).toBe("coalesce");
    expect(a.apply({ t: "tool_call", name: "search_knowledge_base" }).flush).toBe("now");
    expect(a.apply({ t: "tool_result", name: "search_knowledge_base" }).flush).toBe("now");
    expect(a.view().trace.map((e) => e.t)).toEqual(["thinking", "tool_call", "tool_result"]);
  });

  it("moves exactly the retracted narration from the answer to the reasoning, now", () => {
    const a = acc();
    a.apply({ t: "thinking", text: "plan. " });
    a.apply({ t: "answer", text: "It is " });
    a.apply({ t: "answer", text: "about 1000." });
    const r = a.apply({ t: "answer_retracted", text: "It is about 1000." });
    expect(r).toEqual({ flush: "now", immediate: false, done: false });
    a.apply({ t: "tool_call", name: "calculator", args: { expression: "4 + 5" } });
    a.apply({ t: "tool_result", name: "calculator", text: "9" });
    expect(a.view().content).toBe("");
    // The next answer text paints at once again: the answer starts over.
    expect(a.apply({ t: "answer", text: "Nine." }).immediate).toBe(true);
    const view = a.view();
    expect(view.content).toBe("Nine.");
    expect(view.trace).toEqual([
      { t: "thinking", text: "plan. " },
      { t: "thinking", text: "It is about 1000." },
      { t: "tool_call", name: "calculator", args: { expression: "4 + 5" } },
      { t: "tool_result", name: "calculator", text: "9" },
    ]);
  });

  it("retracts only the end of the answer: a notice before it stays", () => {
    const a = acc();
    a.apply({ t: "answer", text: "Note.\n\n", notice: { kind: "images_ignored", params: {} } });
    a.apply({ t: "answer", text: "Guess." });
    a.apply({ t: "answer_retracted", text: "Guess." });
    expect(a.view().content).toBe("Note.\n\n");
    expect(a.view().trace.map((e) => e.t)).toEqual(["notice", "thinking"]);
  });

  it("each hop's retraction moves its own narration, in stream order", () => {
    const a = acc();
    a.apply({ t: "answer", text: "First guess." });
    a.apply({ t: "answer_retracted", text: "First guess." });
    a.apply({ t: "tool_call", name: "calculator" });
    a.apply({ t: "tool_result", name: "calculator", text: "2" });
    a.apply({ t: "answer", text: "Second guess." });
    a.apply({ t: "answer_retracted", text: "Second guess." });
    a.apply({ t: "tool_call", name: "calculator" });
    a.apply({ t: "tool_result", name: "calculator", text: "4" });
    a.apply({ t: "answer", text: "Final." });
    expect(a.view().content).toBe("Final.");
    expect(a.view().trace.map((e) => [e.t, e.text])).toEqual([
      ["thinking", "First guess."],
      ["tool_call", undefined],
      ["tool_result", "2"],
      ["thinking", "Second guess."],
      ["tool_call", undefined],
      ["tool_result", "4"],
    ]);
  });

  it("leaves the answer alone when the retracted text is not its end", () => {
    const a = acc();
    a.apply({ t: "answer", text: "Kept answer." });
    a.apply({ t: "answer_retracted", text: "something else" });
    expect(a.view().content).toBe("Kept answer.");
    expect(a.view().trace).toEqual([]);
    expect(logMock.warn).toHaveBeenCalled();
  });

  it("maps memory_reload reasons to their copy, any unknown one to the brake's", () => {
    const a = acc();
    a.apply({ t: "memory_reload", reason: "idle" });
    expect(a.view().reloading).toBe("idle");
    a.apply({ t: "memory_reload", reason: "manual" });
    expect(a.view().reloading).toBe("manual");
    a.apply({ t: "memory_reload", reason: "something_new" });
    expect(a.view().reloading).toBe("memory");
    // The model speaking ends the reload state.
    a.apply({ t: "answer", text: "hi" });
    expect(a.view().reloading).toBe(false);
  });

  it("compaction start is transient, done joins the trace, the answer ends either", () => {
    const a = acc();
    a.apply({ t: "memory_reload", reason: "memory" });
    a.apply({ t: "compaction", phase: "start" });
    let view = a.view();
    expect(view.compacting).toBe("during");
    expect(view.reloading).toBe(false);
    a.apply({ t: "compaction", phase: "done", summarized: 4 });
    view = a.view();
    expect(view.compacting).toBe("after");
    expect(view.trace).toEqual([{ t: "compaction", phase: "done", summarized: 4 }]);
    a.apply({ t: "answer", text: "hi" });
    expect(a.view().compacting).toBe(false);
  });

  it("a memory_warning never ends the typing state and is never in the trace", () => {
    const a = acc();
    a.apply({ t: "memory_warning", reason: "bound", footprint_bytes: 123 });
    const view = a.view();
    expect(view.firstEventSeen).toBe(false);
    expect(view.sawMemoryWarning).toBe(true);
    expect(view.memoryWarning).toEqual({ reason: "bound", footprintBytes: 123 });
    expect(view.trace).toEqual([]);
  });

  it("a turn event records the persisted user row's id without ending the typing state", () => {
    const a = acc();
    a.apply({ t: "turn", user_message_id: 42, client_turn_id: "abc" });
    const view = a.view();
    expect(view.userMessageId).toBe(42);
    expect(view.firstEventSeen).toBe(false);
  });

  it("an error maps to the red bubble below the partial text, with detail and curated kind", () => {
    const a = acc();
    a.apply({ t: "answer", text: "partial" });
    const r = a.apply({
      t: "error",
      text: `${ERROR_SENTINEL} It failed.`,
      detail: "cause",
      request_id: "fe-1",
      curated_error: { kind: "timeout", params: {} },
    });
    expect(r.flush).toBe("now");
    const view = a.view();
    expect(view.sawError).toBe(true);
    expect(view.content).toBe(`partial\n\n${ERROR_SENTINEL} It failed.`);
    expect(view.trace).toEqual([
      { t: "error_detail", text: "cause", request_id: "fe-1" },
      { t: "curated_error", kind: "timeout", params: {} },
    ]);
    expect(logMock.error).toHaveBeenCalled();
  });

  it("an error without text says the interface's generic failure", () => {
    const a = acc();
    a.apply({ t: "error" });
    expect(a.view().content).toBe(GENERIC_FAILURE);
  });

  it("a curated error logs a WARNING, not an ERROR", () => {
    logMock.warn.mockClear();
    logMock.error.mockClear();
    const a = acc();
    a.apply({ t: "error", curated: true, text: `${ERROR_SENTINEL} Curated.` });
    expect(logMock.warn).toHaveBeenCalled();
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("a refused turn (its id already used) says so in the interface language, as a WARNING", () => {
    logMock.warn.mockClear();
    logMock.error.mockClear();
    const a = acc();
    a.apply({
      t: "error",
      text: `${ERROR_SENTINEL} The line the backend stored.`,
      refused: "turn_id_reused",
    });
    const view = a.view();
    expect(view.sawError).toBe(true);
    // The interface's sentence, not the stored English line.
    expect(view.content).toBe(TURN_ID_REUSED_LINE);
    expect(logMock.warn).toHaveBeenCalled();
    expect(logMock.error).not.toHaveBeenCalled();
    expect(view.engineFailure).toBe(null);
  });

  it("a message refused while the conversation is busy says so, as an INFO", () => {
    logMock.info.mockClear();
    logMock.error.mockClear();
    const a = acc();
    a.apply({
      t: "error",
      text: `${ERROR_SENTINEL} The line the backend stored.`,
      refused: "turn_in_progress",
    });
    const view = a.view();
    expect(view.sawError).toBe(true);
    expect(view.content).toBe(
      `${ERROR_SENTINEL} The conversation is still busy; this message was not sent. Try again in a moment.`
    );
    expect(logMock.info).toHaveBeenCalled();
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("refusedTurnReuse (the 409 path) replaces the bubble with the refusal and erases the trace", () => {
    const a = acc();
    // A compaction is what an error turn's trace would keep (finalView below).
    a.apply({ t: "compaction", phase: "done", summarized: 2 });
    a.refusedTurnReuse();
    const final = a.finalView();
    expect(final.sawError).toBe(true);
    expect(final.content).toBe(TURN_ID_REUSED_LINE);
    expect(final.trace).toBe(null);
  });

  it("an engine code raises the failure the store's dialog acts on", () => {
    const a = acc();
    a.apply({ t: "error", code: "GPU_TOO_OLD", raw: "raw line" });
    expect(a.view().engineFailure).toEqual({ code: "GPU_TOO_OLD", raw: "raw line" });
  });

  it("done is terminal and carries the persisted ids when the backend sends them", () => {
    const a = acc();
    const result = a.apply({ t: "done", user_message_id: 7, assistant_message_id: 8 });
    expect(result.done).toBe(true);
    const view = a.view();
    expect(view.sawDone).toBe(true);
    expect(view.userMessageId).toBe(7);
    expect(view.assistantMessageId).toBe(8);
    // Without ids (today's backend): coverage falls back to content matching.
    const b = acc();
    b.apply({ t: "done" });
    expect(b.view().userMessageId).toBe(null);
    expect(b.view().assistantMessageId).toBe(null);
  });

  it("ignores unknown events and malformed ones", () => {
    const a = acc();
    a.apply({ t: "someday" });
    a.apply(null);
    a.apply("answer");
    expect(a.view().content).toBe("");
    expect(a.view().trace).toEqual([]);
    // An unknown event still ends the pre-answer wait, as it always has.
    expect(a.view().firstEventSeen).toBe(true);
  });

  it("finalView keeps only an error turn's compactions, cause and notices", () => {
    const a = acc();
    a.apply({ t: "thinking", text: "hmm" });
    a.apply({ t: "compaction", phase: "done", summarized: 2 });
    a.apply({ t: "error", text: `${ERROR_SENTINEL} failed`, detail: "why" });
    const final = a.finalView();
    expect(final.trace).toEqual([
      { t: "compaction", phase: "done", summarized: 2 },
      { t: "error_detail", text: "why", request_id: null },
    ]);
    expect(final.reloading).toBe(false);
    expect(final.compacting).toBe(false);
  });

  it("finalView keeps the whole trace of a successful turn", () => {
    const a = acc();
    a.apply({ t: "thinking", text: "hmm" });
    a.apply({ t: "answer", text: "hi" });
    a.apply({ t: "done" });
    expect(a.finalView().trace.map((e) => e.t)).toEqual(["thinking"]);
  });

  it("connectionLost writes the red line below what streamed", () => {
    const a = acc();
    a.apply({ t: "answer", text: "partial" });
    a.connectionLost();
    const view = a.view();
    expect(view.sawError).toBe(true);
    expect(view.content).toBe(`partial\n\n${CONNECTION_LOST}`);
  });

  it("httpFailure replaces the bubble with the generic failure and erases the trace", () => {
    const a = acc();
    a.apply({ t: "compaction", phase: "done", summarized: 2 });
    a.httpFailure();
    const final = a.finalView();
    expect(final.sawError).toBe(true);
    expect(final.content).toBe(GENERIC_FAILURE);
    expect(final.trace).toBe(null);
  });
});

describe("permission events", () => {
  const request = {
    t: "approval_request",
    approval_id: "a1",
    mode: "ask",
    calls: [
      { tool_call_id: "c1", tool: "web_search", tool_key: "web_search", args: { query: "q" } },
    ],
  };
  const decided = {
    t: "approval_decision",
    approval_id: "a1",
    decision: "allowed",
    by: "user",
    scope: "once",
    reason: null,
  };

  it("keeps a request and the turn's end in the trace, painting at once", () => {
    const a = acc();
    a.apply({ t: "turn", user_message_id: 4, client_turn_id: "x" });
    expect(a.apply(request)).toEqual({ flush: "now", immediate: false, done: false });
    expect(a.apply({ t: "done", user_message_id: 4, assistant_message_id: 5 }).done).toBe(true);
    const final = a.finalView();
    expect(final.trace).toEqual([request]);
    expect(final.assistantMessageId).toBe(5);
    expect(final.firstEventSeen).toBe(true);
  });

  it("reads a resumed stream: its decision, then the turn as usual", () => {
    const a = acc();
    a.apply({ t: "turn", user_message_id: 4, client_turn_id: null, resumed: true });
    expect(a.view().firstEventSeen).toBe(false);
    a.apply(decided);
    a.apply({ t: "tool_call", name: "web_search", args: { query: "q" }, permission: "auto" });
    a.apply({ t: "answer", text: "Found it." });
    a.apply({ t: "done", user_message_id: 4, assistant_message_id: 5 });
    const final = a.finalView();
    expect(final.userMessageId).toBe(4);
    expect(final.content).toBe("Found it.");
    expect(final.trace.map((e) => e.t)).toEqual(["approval_decision", "tool_call"]);
    expect(final.trace[1].permission).toBe("auto");
  });

  it("keeps the permission events of a turn that failed after them", () => {
    const a = acc();
    a.apply(decided);
    a.apply({ t: "thinking", text: "hm" });
    a.apply({ t: "error", text: `${ERROR_SENTINEL} boom` });
    expect(a.finalView().trace).toEqual([decided]);
  });
});
