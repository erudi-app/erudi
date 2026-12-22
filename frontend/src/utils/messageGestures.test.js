// What a conversation's messages offer (1.5.0): Edit on every message of the
// user, Regenerate on every answer, the take-back on the last exchange, none
// of them in the summarized part; the confirmation of an edit or a regenerate
// when another message of the user follows; the "Summary" separator above the
// first message the last automatic compaction kept.
import { describe, it, expect } from "vitest";
import { anotherMessageFollows, keptFromSeparator, messageGestures } from "./messageGestures";

const user = (id, extra = {}) => ({
  id,
  sender: "user",
  content: `m${id}`,
  client_turn_id: `turn-${id}`,
  summarized: false,
  ...extra,
});
const answer = (id, extra = {}) => ({
  id,
  sender: "llm",
  content: `a${id}`,
  summarized: false,
  ...extra,
});
const compaction = (extra = {}) => ({
  t: "compaction",
  phase: "done",
  summarized: 4,
  reason: "length",
  summary: "S",
  ...extra,
});

describe("anotherMessageFollows (when the confirmation shows)", () => {
  const rows = [user(1), answer(2), user(3), answer(4), user(5), answer(6)];

  it("is true when a later message of the user follows the source message", () => {
    expect(anotherMessageFollows(rows, 1)).toBe(true);
    expect(anotherMessageFollows(rows, 3)).toBe(true);
  });

  it("is false for the last message: only its answer follows", () => {
    expect(anotherMessageFollows(rows, 5)).toBe(false);
  });

  it("is false for a last message with no answer", () => {
    expect(anotherMessageFollows([user(1), answer(2), user(3)], 3)).toBe(false);
  });

  it("counts a message with no answer of its own as a following message", () => {
    expect(anotherMessageFollows([user(1), user(2)], 1)).toBe(true);
  });

  it("is false for a row the thread does not show", () => {
    expect(anotherMessageFollows(rows, 99)).toBe(false);
  });
});

describe("messageGestures", () => {
  it("offers Edit on every message of the user and Regenerate on every answer", () => {
    const gestures = messageGestures([user(1), answer(2), user(3), answer(4)]);
    expect(gestures.get(1).edit).toBe(true);
    expect(gestures.get(3).edit).toBe(true);
    expect(gestures.get(2).edit).toBe(false);
    expect(gestures.get(2).regenerate).toBe(1);
    expect(gestures.get(4).regenerate).toBe(3);
    // A message that has its answer regenerates from that answer.
    expect(gestures.get(1).regenerate).toBe(null);
  });

  it("offers Regenerate on a message of the user that has no answer, in the middle too", () => {
    const gestures = messageGestures([user(1), user(2), answer(3), user(4)]);
    expect(gestures.get(1).regenerate).toBe(1);
    expect(gestures.get(2).regenerate).toBe(null);
    expect(gestures.get(3).regenerate).toBe(2);
    expect(gestures.get(4).regenerate).toBe(4);
  });

  it("offers the take-back on the last answer, for the last message of the user", () => {
    const gestures = messageGestures([user(1), answer(2), user(3), answer(4)]);
    expect(gestures.get(4).takeBack).toEqual({
      clientTurnId: "turn-3",
      sourceRowId: 3,
      answered: true,
    });
    for (const id of [1, 2, 3]) expect(gestures.get(id).takeBack).toBe(null);
  });

  it("offers the take-back on the last message itself when it has no answer", () => {
    const gestures = messageGestures([user(1), answer(2), user(3)]);
    expect(gestures.get(3).takeBack).toEqual({
      clientTurnId: "turn-3",
      sourceRowId: 3,
      answered: false,
    });
    expect(gestures.get(2).takeBack).toBe(null);
  });

  it("hides every gesture on the rows of the summarized part", () => {
    const gestures = messageGestures([
      user(1, { summarized: true }),
      answer(2, { summarized: true }),
      user(3),
      answer(4),
    ]);
    expect(gestures.get(1)).toEqual({ edit: false, regenerate: null, takeBack: null });
    expect(gestures.get(2)).toEqual({ edit: false, regenerate: null, takeBack: null });
    expect(gestures.get(3).edit).toBe(true);
    expect(gestures.get(4).regenerate).toBe(3);
    expect(gestures.get(4).takeBack).not.toBe(null);
  });

  it("hides the take-back when the last message of the user is in the summarized part", () => {
    // After a /compact, or after the take-back that reached the boundary.
    const gestures = messageGestures([
      user(1, { summarized: true }),
      answer(2, { summarized: true }),
    ]);
    expect(gestures.get(2).takeBack).toBe(null);
    expect(gestures.get(2).regenerate).toBe(null);
  });

  it("offers neither Edit nor the take-back on a message without a turn name", () => {
    const gestures = messageGestures([user(1, { client_turn_id: null }), answer(2)]);
    expect(gestures.get(1).edit).toBe(false);
    expect(gestures.get(2).takeBack).toBe(null);
    // Regenerate reads the message's row: the backend aligns an old one itself.
    expect(gestures.get(2).regenerate).toBe(1);
  });

  it("offers no Regenerate from a message without a turn name that another message follows", () => {
    // The backend matches such a message by its text, as the last one only:
    // anywhere else it answers history_unclear.
    const gestures = messageGestures([
      user(1, { client_turn_id: null }),
      answer(2),
      user(3),
      answer(4),
    ]);
    expect(gestures.get(2).regenerate).toBe(null);
    expect(gestures.get(4).regenerate).toBe(3);
    // Unanswered and followed: the same.
    const unanswered = messageGestures([user(1, { client_turn_id: null }), user(2), answer(3)]);
    expect(unanswered.get(1).regenerate).toBe(null);
  });

  it("offers nothing on rows the store still holds (no persisted id)", () => {
    const gestures = messageGestures([
      user(1),
      answer(2),
      { id: "turn-x-user", sender: "user", content: "live", local: true },
    ]);
    expect(gestures.has("turn-x-user")).toBe(false);
    expect(gestures.get(2).takeBack).toBe(null);
  });

  it("offers nothing on an answer with no message of the user before it", () => {
    const gestures = messageGestures([answer(1), user(2), answer(3)]);
    expect(gestures.get(1)).toEqual({ edit: false, regenerate: null, takeBack: null });
  });
});

describe("keptFromSeparator (where the last compaction's separator is drawn)", () => {
  it("is above the first message the last automatic compaction kept", () => {
    const event = compaction({ kept_from: "turn-5" });
    const rows = [user(1), answer(2), user(3), answer(4), user(5), answer(6, { trace: [event] })];
    expect(keptFromSeparator(rows)).toEqual({ event, aboveRowId: 5, carrierRowId: 6 });
  });

  it("follows a message the store still holds, by its turn name", () => {
    const event = compaction({ kept_from: "abc" });
    const rows = [
      user(1),
      answer(2),
      { id: "turn-abc-user", sender: "user", content: "live", clientTurnId: "abc" },
      { id: "turn-abc-assistant", sender: "llm", content: "", trace: [event] },
    ];
    expect(keptFromSeparator(rows)).toEqual({
      event,
      aboveRowId: "turn-abc-user",
      carrierRowId: "turn-abc-assistant",
    });
  });

  it("only the last compaction moves: an earlier one stays where it was drawn", () => {
    const first = compaction({ kept_from: "turn-3" });
    const last = compaction({ kept_from: "turn-5" });
    const rows = [
      user(1),
      answer(2),
      user(3),
      answer(4, { trace: [first] }),
      user(5),
      answer(6, { trace: [last] }),
    ];
    expect(keptFromSeparator(rows).event).toBe(last);
  });

  it("reads the trace order within the last row that holds compactions", () => {
    const a = compaction({ kept_from: "turn-1" });
    const b = compaction({ kept_from: "turn-3" });
    const rows = [user(1), answer(2), user(3), answer(4, { trace: [a, { t: "thinking" }, b] })];
    expect(keptFromSeparator(rows).event).toBe(b);
  });

  it("is null when kept_from names no message on screen (today's placement)", () => {
    const event = compaction({ kept_from: "gone" });
    expect(keptFromSeparator([user(1), answer(2, { trace: [event] })])).toBe(null);
  });

  it("is null for a compaction without kept_from (1.4.x, or a marker moved by a truncation)", () => {
    const event = compaction({ removed_from: 9 });
    expect(keptFromSeparator([user(1), answer(2, { trace: [event] })])).toBe(null);
  });

  it("is null when the last compaction is a /compact run", () => {
    const auto = compaction({ kept_from: "turn-1" });
    const manual = compaction({ manual: true, kept_from: "turn-3" });
    const rows = [user(1), answer(2, { trace: [auto] }), user(3), answer(4, { trace: [manual] })];
    expect(keptFromSeparator(rows)).toBe(null);
  });

  it("is null in a conversation that never compacted", () => {
    expect(keptFromSeparator([user(1), answer(2, { trace: [{ t: "thinking" }] })])).toBe(null);
  });

  it("reads a marker parked on a message of the user", () => {
    // A truncation that left no answer parks the marker on the last row.
    const event = compaction({ kept_from: "turn-1" });
    expect(keptFromSeparator([user(1, { trace: [event] })])).toEqual({
      event,
      aboveRowId: 1,
      carrierRowId: 1,
    });
  });
});
