// The conversations' names as the history list last held them (a session
// memory, like composerDrafts.js): the sidebar records every list it renders,
// and a system notification reads the name from here when an answer ends,
// instead of requesting the conversation. A conversation's answer is sent from
// its page, which lists it, so its name is known; a rename or a generated
// title reaches the list, and so this memory, with the list's next refresh.

const names = new Map();

/** Records the names of the listed conversations (`{id, name}` rows). */
export function rememberConversationTitles(conversations) {
  if (!Array.isArray(conversations)) {
    return;
  }
  conversations.forEach((conversation) => {
    if (
      conversation &&
      conversation.id !== null &&
      conversation.id !== undefined &&
      typeof conversation.name === "string"
    ) {
      names.set(String(conversation.id), conversation.name);
    }
  });
}

/** The stored name of a conversation, or null when no list carried it. */
export function conversationName(id) {
  return names.get(String(id)) ?? null;
}

/** Test helper: forget every name. */
export function resetConversationTitles() {
  names.clear();
}
