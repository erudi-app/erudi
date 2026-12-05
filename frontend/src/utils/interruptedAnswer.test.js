import fs from "node:fs";
import { describe, it, expect } from "vitest";
import { INTERRUPTED_ANSWER_MARKER, splitInterruptedAnswer } from "./interruptedAnswer";

// A turn stopped before the model wrote a word is stored with the line the
// backend's thread closure writes; the interface shows "Answer interrupted"
// in its place. The line must be the backend's, byte for byte, or it is never
// found.
const RUNNER = fs.readFileSync(
  new URL("../../../backend/src/agents/runner.py", import.meta.url),
  "utf-8"
);

describe("the interrupted marker", () => {
  it("is the backend's INTERRUPTED_ANSWER_MESSAGE", () => {
    const declared = RUNNER.match(/^INTERRUPTED_ANSWER_MESSAGE = "(.*)"$/m);
    expect(declared?.[1]).toBe(INTERRUPTED_ANSWER_MARKER);
  });
});

describe("splitInterruptedAnswer", () => {
  it("recognises an answer that is the marker alone", () => {
    expect(splitInterruptedAnswer(INTERRUPTED_ANSWER_MARKER)).toEqual({
      interrupted: true,
      content: "",
    });
  });

  it("keeps the notices that open the answer and drops the marker after them", () => {
    const notice = "*This model doesn't support images — your image was ignored.*";
    expect(splitInterruptedAnswer(`${notice}\n\n${INTERRUPTED_ANSWER_MARKER}`)).toEqual({
      interrupted: true,
      content: notice,
    });
  });

  it("leaves any other answer as stored", () => {
    for (const content of [
      "A normal answer.",
      "The partial answer",
      `${INTERRUPTED_ANSWER_MARKER} and then more`,
      "",
      null,
    ]) {
      expect(splitInterruptedAnswer(content)).toEqual({
        interrupted: false,
        content: String(content || ""),
      });
    }
  });
});
