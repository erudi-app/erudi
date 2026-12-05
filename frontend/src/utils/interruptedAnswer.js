// An interrupted answer (1.4.0): a turn the user stopped (or whose window
// closed) before the model wrote a word is stored with this line, the one the
// backend's thread closure gives the model too (`INTERRUPTED_ANSWER_MESSAGE`
// in backend/src/agents/runner.py; interruptedAnswer.test.js holds the two to
// one wording). It comes last in the stored content, after the notes that
// opened the answer, if any. The thread shows `chat:message.interrupted` in
// its place, small and muted: a stop the user asked for, not a failure.

export const INTERRUPTED_ANSWER_MARKER = "[The answer was interrupted.]";

/**
 * Whether a stored answer is an interrupted one, and what it says besides.
 *
 * @param {string|null|undefined} content - Raw message content as stored.
 * @returns {{interrupted: boolean, content: string}} `content` is the stored
 *   content less the marker (the notes before it) when interrupted, the
 *   content as stored otherwise.
 */
export function splitInterruptedAnswer(content) {
  const stored = String(content || "");
  const text = stored.trimEnd();
  if (!text.endsWith(INTERRUPTED_ANSWER_MARKER)) {
    return { interrupted: false, content: stored };
  }
  return {
    interrupted: true,
    content: text.slice(0, -INTERRUPTED_ANSWER_MARKER.length).trimEnd(),
  };
}
