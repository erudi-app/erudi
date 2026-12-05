import { answerNoticesOf } from "./traceEvents";

// An interrupted answer (1.4.0): a turn the user stopped (or whose window
// closed) before the model wrote a word is stored with this line
// (`INTERRUPTED_ANSWER_MESSAGE` in backend/src/agents/runner.py, the line its
// thread closure writes too; interruptedAnswer.test.js holds the two to one
// wording). The backend writes it alone, or after the notes that opened the
// answer: one `*<line>*` paragraph per `notice` event of the trace, each
// followed by a blank line. The thread shows `chat:message.interrupted` in
// its place, small and muted: a stop the user asked for, not a failure. Any
// other content -- an answer that merely ends with the line -- is an answer.

export const INTERRUPTED_ANSWER_MARKER = "[The answer was interrupted.]";

// One note, as the backend writes it: a single line in italics.
const NOTE = /^\*[^\n]+\*$/;

/**
 * Whether a stored answer is an interrupted one, and the notes before it.
 *
 * @param {string|null|undefined} content - Raw message content as stored.
 * @param {Array|null|undefined} trace - The message's trace.
 * @returns {{interrupted: boolean, content: string}} `content` is the notes
 *   that opened the answer ("" when there were none) when interrupted, the
 *   content as stored otherwise.
 */
export function splitInterruptedAnswer(content, trace) {
  const stored = String(content || "");
  const text = stored.trim();
  if (text === INTERRUPTED_ANSWER_MARKER) {
    return { interrupted: true, content: "" };
  }
  const separator = `\n\n${INTERRUPTED_ANSWER_MARKER}`;
  const notices = answerNoticesOf(trace);
  if (!text.endsWith(separator) || notices.length === 0) {
    return { interrupted: false, content: stored };
  }
  const notes = text.slice(0, -separator.length);
  const paragraphs = notes.split("\n\n");
  if (paragraphs.length !== notices.length || !paragraphs.every((p) => NOTE.test(p))) {
    return { interrupted: false, content: stored };
  }
  return { interrupted: true, content: notes };
}
