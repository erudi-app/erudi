// The conversation list the sidebar's "Recents" shows, shared by every page
// (a session store, like turns/turnStore.js). One writer reads it from the
// backend (`refreshConversations`, called by the sidebar on the changes that
// move it); a rename or a delete from the sidebar changes it in place.
// Newest activity first.
//
// A read never brings back what a change since removed: a read that started
// before the last rename or delete is dropped (its answer may predate the
// change), and so is a read overtaken by a newer one.
import { useSyncExternalStore } from "react";
import apiClient from "../services/api/client";
import { rememberConversationTitles } from "./conversationTitles";
import { noteConversation } from "./turns/cloudConversations";
import { approvalReadMark, syncApprovalsFromList } from "./turns/turnStore";

const EMPTY = Object.freeze({ items: Object.freeze([]), loaded: false });

let state = EMPTY;
// Bumped by every rename and delete applied in place.
let changes = 0;
// The reads, numbered as they start, and the newest one shown.
let readsStarted = 0;
let newestShown = 0;
const listeners = new Set();

const byActivity = (a, b) => new Date(b.last_message_time) - new Date(a.last_message_time);

function commit(items) {
  state = Object.freeze({ items: Object.freeze(items), loaded: true });
  // The names listed are what a system notification is titled with when an
  // answer ends (shared/attention), read from memory instead of a request.
  rememberConversationTitles(items);
  listeners.forEach((listener) => listener());
}

/**
 * Reads the list again from the backend and shows it. Rejects when the read
 * fails (the list on screen stays). An answer is dropped when a newer read was
 * shown; when a rename or a delete happened since the read started, it is
 * dropped too and the list is read once more, after the change.
 */
export async function refreshConversations() {
  const read = ++readsStarted;
  const changesAtStart = changes;
  const approvalsSince = approvalReadMark();
  const rows = await apiClient.get("/conversations/");
  if (read < newestShown || !Array.isArray(rows)) return;
  if (changes !== changesAtStart) {
    await refreshConversations();
    return;
  }
  newestShown = read;
  rows.forEach(noteConversation);
  commit([...rows].sort(byActivity));
  // Which conversations wait for an approval: a card the backend no longer
  // holds goes.
  syncApprovalsFromList(rows, { since: approvalsSince });
}

/** A conversation was renamed (its PATCH succeeded): its row shows the new name. */
export function renameInList(id, name) {
  changes += 1;
  commit(state.items.map((c) => (String(c.id) === String(id) ? { ...c, name } : c)));
}

/** A conversation went to another model: its row says where that one runs. */
export function moveInList(id, provider) {
  if (!state.items.some((c) => String(c.id) === String(id))) return;
  changes += 1;
  commit(state.items.map((c) => (String(c.id) === String(id) ? { ...c, provider } : c)));
}

/** A conversation was deleted (its DELETE succeeded): its row goes. */
export function removeFromList(id) {
  changes += 1;
  commit(state.items.filter((c) => String(c.id) !== String(id)));
}

const subscribe = (listener) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};
const snapshot = () => state;

/** `{ items, loaded }`: the list and whether a read has filled it yet. */
export function useConversationList() {
  return useSyncExternalStore(subscribe, snapshot);
}

/** Test helper: forget the list; a read in flight lands nowhere. */
export function resetConversationList() {
  newestShown = ++readsStarted;
  state = EMPTY;
  listeners.forEach((listener) => listener());
}
