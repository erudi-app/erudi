import { describe, it, expect } from "vitest";
import {
  automaticCompactions,
  errorDetailOf,
  errorTurnTrace,
  hasApprovalDecision,
  hasStripEvents,
  manualCompactions,
  openApprovalRequest,
  permissionItemsOf,
  serversMissedBy,
} from "./traceEvents";

const done = (summarized) => ({
  t: "compaction",
  phase: "done",
  summarized,
  reason: "length",
  summary: "S.",
});

describe("trace events (#614)", () => {
  it("finds the strip's events among a turn's trace", () => {
    expect(hasStripEvents([{ t: "thinking", text: "hm" }])).toBe(true);
    expect(hasStripEvents([{ t: "tool_call", name: "x" }])).toBe(true);
    expect(hasStripEvents([{ t: "tool_result", text: "4" }])).toBe(true);
    // A trace holding only a compaction (and a truncated marker) has none.
    expect(hasStripEvents([done(3)])).toBe(false);
    expect(hasStripEvents([done(3), { t: "truncated" }])).toBe(false);
    expect(hasStripEvents(null)).toBe(false);
    expect(hasStripEvents(undefined)).toBe(false);
  });

  it("lists the automatic compaction markers in order, done events only", () => {
    const trace = [done(1), { t: "thinking", text: "hm" }, { t: "compaction", phase: "start" }];
    trace.push(done(2));

    expect(automaticCompactions(trace)).toEqual([done(1), done(2)]);
    expect(automaticCompactions(null)).toEqual([]);
    expect(automaticCompactions([null, "x", { t: "answer" }])).toEqual([]);
  });

  it("sorts a /compact separator (manual: true) apart from the automatic ones (#585)", () => {
    const manual = { ...done(4), manual: true };
    const trace = [done(1), { t: "thinking", text: "hm" }, manual];

    expect(automaticCompactions(trace)).toEqual([done(1)]);
    expect(manualCompactions(trace)).toEqual([manual]);
    expect(manualCompactions([done(1)])).toEqual([]);
    expect(manualCompactions(undefined)).toEqual([]);
  });

  it("keeps only the compactions and the cause of an error turn, or nothing", () => {
    const cause = { t: "error_detail", text: "boom", request_id: "be-1" };
    expect(errorTurnTrace([done(1), { t: "thinking", text: "hm" }])).toEqual([done(1)]);
    expect(errorTurnTrace([{ t: "thinking", text: "hm" }])).toBeNull();
    expect(errorTurnTrace([])).toBeNull();
    expect(errorTurnTrace([done(1), { t: "thinking", text: "hm" }, cause])).toEqual([
      done(1),
      cause,
    ]);
    expect(errorTurnTrace([cause])).toEqual([cause]);
    // A /compact run on a failed turn is kept beside its cause (#585).
    const manual = { ...done(2), manual: true };
    expect(errorTurnTrace([done(1), cause, { t: "thinking", text: "hm" }, manual])).toEqual([
      done(1),
      cause,
      manual,
    ]);
  });

  it("reads the cause of a failed turn from its trace (#615)", () => {
    const cause = { t: "error_detail", text: "boom", request_id: "be-1" };
    expect(errorDetailOf([done(1), cause])).toEqual(cause);
    expect(errorDetailOf([done(1)])).toBeNull();
    expect(errorDetailOf([{ t: "error_detail", text: "" }])).toBeNull();
    expect(errorDetailOf(null)).toBeNull();
    // An error_detail never mounts the reasoning strip.
    expect(hasStripEvents([cause])).toBe(false);
  });
});

describe("permission events", () => {
  const call = {
    tool_call_id: "c1",
    tool: "web_search",
    tool_key: "web_search",
    args: { query: "q" },
  };
  const request = (id) => ({ t: "approval_request", approval_id: id, mode: "ask", calls: [call] });
  const decision = (id, extra = {}) => ({
    t: "approval_decision",
    approval_id: id,
    decision: "allowed",
    by: "user",
    scope: "once",
    reason: null,
    ...extra,
  });

  it("pairs each request with its decision, in trace order, notes between them", () => {
    const note = {
      t: "tool_call",
      name: "calculator",
      args: { expression: "1+1" },
      permission: "auto",
    };
    const trace = [
      { t: "thinking", text: "hm" },
      note,
      request("a1"),
      decision("a1"),
      { t: "tool_call", name: "web_search", args: {} },
      request("a2"),
    ];
    expect(permissionItemsOf(trace)).toEqual([
      { kind: "note", permission: "auto", event: note },
      { kind: "approval", request: request("a1"), decision: decision("a1") },
      { kind: "approval", request: request("a2"), decision: null },
    ]);
  });

  it("leaves a tool call without a known permission out", () => {
    expect(
      permissionItemsOf([{ t: "tool_call", name: "x", args: {}, permission: "other" }])
    ).toEqual([]);
    expect(permissionItemsOf(null)).toEqual([]);
  });

  it("names the request still waiting for its answer", () => {
    expect(openApprovalRequest([request("a1"), decision("a1"), request("a2")])).toEqual(
      request("a2")
    );
    expect(openApprovalRequest([request("a1"), decision("a1")])).toBeNull();
    expect(openApprovalRequest(undefined)).toBeNull();
  });

  it("finds the decision of one request", () => {
    expect(hasApprovalDecision([request("a1"), decision("a1")], "a1")).toBe(true);
    expect(hasApprovalDecision([request("a1")], "a1")).toBe(false);
    expect(hasApprovalDecision(null, "a1")).toBe(false);
  });

  it("keeps the permission events of an error turn", () => {
    expect(errorTurnTrace([request("a1"), decision("a1"), { t: "thinking", text: "x" }])).toEqual([
      request("a1"),
      decision("a1"),
    ]);
  });
});

describe("serversMissedBy", () => {
  it("names each MCP server the answer went without, once", () => {
    const missed = (...names) => ({
      t: "mcp_unavailable",
      servers: names.map((server) => ({ server, state: "failed" })),
    });
    expect(serversMissedBy([missed("A", "B"), { t: "answer" }, null, missed("B", "C")])).toEqual([
      "A",
      "B",
      "C",
    ]);
    expect(serversMissedBy(null)).toEqual([]);
  });
});
