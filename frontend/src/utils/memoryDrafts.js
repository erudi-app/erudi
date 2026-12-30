// The edit of a memory the user has not saved, one per folder (a conversation's
// notes, or the global memory for `null`): kept until they save, cancel or
// forget it, so leaving the page or the window loses nothing. In the window's
// memory only: nothing is written before Save.
const drafts = new Map();

/** `{id, read, title, detail}`, or null. */
export const draftOf = (conversationId) => drafts.get(String(conversationId)) ?? null;

export function keepDraft(conversationId, draft) {
  if (draft) drafts.set(String(conversationId), draft);
  else drafts.delete(String(conversationId));
}
