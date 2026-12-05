import fs from "node:fs";
import { describe, it, expect } from "vitest";
import { INTERRUPTED_ANSWER_MARKER, splitInterruptedAnswer } from "./interruptedAnswer";

// A turn stopped before the model wrote a word is stored with the line the
// backend's thread closure writes, alone or after the notes that opened the
// answer (each `*<line>*\n\n`, one per `notice` event of the trace). The
// interface shows "Answer interrupted" in its place. The line must be the
// backend's, byte for byte, or it is never found; any other content -- an
// answer that merely ends with the line -- is shown as stored.
const RUNNER = fs.readFileSync(
  new URL("../../../backend/src/agents/runner.py", import.meta.url),
  "utf-8"
);

const NOTICE = "*This model doesn't support images — your image was ignored.*";
const notice = { t: "notice", kind: "images_ignored", params: {} };
const unreadable = { t: "notice", kind: "attachments_unreadable", params: {} };

describe("the interrupted marker", () => {
  it("is the backend's INTERRUPTED_ANSWER_MESSAGE", () => {
    const declared = RUNNER.match(/^INTERRUPTED_ANSWER_MESSAGE = "(.*)"$/m);
    expect(declared?.[1]).toBe(INTERRUPTED_ANSWER_MARKER);
  });
});

describe("splitInterruptedAnswer", () => {
  it("recognises an answer that is the marker alone", () => {
    expect(splitInterruptedAnswer(INTERRUPTED_ANSWER_MARKER, null)).toEqual({
      interrupted: true,
      content: "",
    });
  });

  it("keeps the notes that open the answer and drops the marker after them", () => {
    expect(splitInterruptedAnswer(`${NOTICE}\n\n${INTERRUPTED_ANSWER_MARKER}`, [notice])).toEqual({
      interrupted: true,
      content: NOTICE,
    });
  });

  it("recognises several notes, one per notice of the trace", () => {
    const content = `${NOTICE}\n\n*Some attachments could not be read: a.pdf.*\n\n${INTERRUPTED_ANSWER_MARKER}`;
    expect(splitInterruptedAnswer(content, [notice, unreadable, { t: "thinking" }])).toEqual({
      interrupted: true,
      content: `${NOTICE}\n\n*Some attachments could not be read: a.pdf.*`,
    });
  });

  it("leaves an answer that merely ends with the line as stored", () => {
    for (const [content, trace] of [
      [`Here is the log:\n\n${INTERRUPTED_ANSWER_MARKER}`, null],
      [`Some text ${INTERRUPTED_ANSWER_MARKER}`, null],
      // A note-shaped paragraph without a notice in the trace.
      [`*An italic paragraph.*\n\n${INTERRUPTED_ANSWER_MARKER}`, null],
      // More paragraphs than notices.
      [`${NOTICE}\n\nAnd prose.\n\n${INTERRUPTED_ANSWER_MARKER}`, [notice]],
      [`${NOTICE}\n\n${INTERRUPTED_ANSWER_MARKER}`, [notice, unreadable]],
    ]) {
      expect(splitInterruptedAnswer(content, trace)).toEqual({ interrupted: false, content });
    }
  });

  it("leaves any other answer as stored", () => {
    for (const content of [
      "A normal answer.",
      "The partial answer",
      `${INTERRUPTED_ANSWER_MARKER} and then more`,
      "",
      null,
    ]) {
      expect(splitInterruptedAnswer(content, null)).toEqual({
        interrupted: false,
        content: String(content || ""),
      });
    }
  });
});
