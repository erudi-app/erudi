// "New conversation" asked for while the home page is already shown (the
// sidebar's entry): the page starts over in place (an empty composer, the
// ephemeral switch off) instead of navigating to where it already is.
const listeners = new Set();

/** Asks the home page on screen to start a new conversation over. */
export function requestNewConversation() {
  listeners.forEach((listener) => listener());
}

/** Hears those requests; returns the unsubscribe function. */
export function onNewConversationRequest(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
