// The conversation list the sidebar's "Recents" shows, shared by every page
// (a session store, like turns/turnStore.js): the sidebar reads it on every
// page, a conversation page publishes the list it reads with its messages (a
// first turn's new title, the new order), and a rename or a delete from the
// sidebar changes it in place. Newest activity first.
import { useSyncExternalStore } from "react";
import apiClient from "../services/api/client";
import { rememberConversationTitles } from "./conversationTitles";

const EMPTY = Object.freeze({ items: Object.freeze([]), loaded: false });

let state = EMPTY;
// Bumped by every change: a read that started before a change lands nowhere,
// so a slow refresh never brings back a deleted row or an old title.
let version = 0;
const listeners = new Set();

const byActivity = (a, b) => new Date(b.last_message_time) - new Date(a.last_message_time);

function commit(items) {
  version += 1;
  state = Object.freeze({ items: Object.freeze(items), loaded: true });
  // The names listed are what a system notification is titled with when an
  // answer ends (shared/attention), read from memory instead of a request.
  rememberConversationTitles(items);
  listeners.forEach((listener) => listener());
}

/** Shows `rows` (the `GET /conversations/` answer) as the list, newest activity first. */
export function publishConversations(rows) {
  if (!Array.isArray(rows)) return;
  commit([...rows].sort(byActivity));
}

/**
 * Reads the list again from the backend and shows it. Rejects when the read
 * fails (the list on screen stays); an answer overtaken by a newer change is
 * dropped.
 */
export async function refreshConversations() {
  const started = version;
  const rows = await apiClient.get("/conversations/");
  if (version === started) publishConversations(rows);
}

/** A conversation was renamed: its row shows the new name. */
export function renameInList(id, name) {
  commit(state.items.map((c) => (String(c.id) === String(id) ? { ...c, name } : c)));
}

/** A conversation was deleted: its row goes. */
export function removeFromList(id) {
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

/** Test helper: forget the list. */
export function resetConversationList() {
  version += 1;
  state = EMPTY;
  listeners.forEach((listener) => listener());
}
