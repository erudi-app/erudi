// Unsent composer content, kept per conversation (1.4.0). The conversation
// page stays mounted from one conversation to the next, so without this the
// text and the attachments typed in conversation A would be sent from B.
//
// In-memory only: a draft survives navigation inside the app and is lost on a
// restart (it can hold up to a few images as data URLs, which are not written
// to localStorage). Keys are strings: a conversation id, "new" for the
// new-conversation page, "arena" for the Arena.

import { baseName } from "../utils/messageContent";

// Keys of the composers that are not a conversation.
export const NEW_CONVERSATION_DRAFT_KEY = "new";
export const ARENA_DRAFT_KEY = "arena";

// A draft can hold images as data URLs: only the most recently written ones
// are kept.
export const MAX_DRAFTS = 20;

const drafts = new Map();

const key = (draftKey) => String(draftKey);
const noKey = (draftKey) => draftKey === undefined || draftKey === null;

const emptyDraft = () => ({ text: "", images: [], imagePaths: [], attachments: [] });

const isEmpty = (draft) =>
  draft.text === "" &&
  draft.images.length === 0 &&
  draft.imagePaths.length === 0 &&
  draft.attachments.length === 0;

/** The draft saved under `draftKey`, or an empty one. Always a fresh copy. */
export function getDraft(draftKey) {
  const saved = noKey(draftKey) ? undefined : drafts.get(key(draftKey));
  if (!saved) return emptyDraft();
  return {
    text: saved.text,
    images: [...saved.images],
    imagePaths: [...saved.imagePaths],
    attachments: saved.attachments.map((a) => ({ ...a })),
  };
}

/** Save a draft; an empty one forgets the key. */
export function setDraft(draftKey, draft) {
  if (noKey(draftKey)) return;
  const next = {
    text: draft.text ?? "",
    images: [...(draft.images ?? [])],
    imagePaths: [...(draft.imagePaths ?? [])],
    attachments: (draft.attachments ?? []).map((a) => ({ ...a })),
  };
  if (isEmpty(next)) {
    drafts.delete(key(draftKey));
  } else {
    // Delete first so the key moves to the end: the Map's order is the order
    // of the last write, and the oldest write is evicted past the bound.
    drafts.delete(key(draftKey));
    drafts.set(key(draftKey), next);
    while (drafts.size > MAX_DRAFTS) {
      drafts.delete(drafts.keys().next().value);
    }
  }
}

/** Forget a draft (the conversation is gone). */
export function dropDraft(draftKey) {
  if (noKey(draftKey)) return;
  drafts.delete(key(draftKey));
}

/** Test helper: forget every draft. */
export function resetComposerDrafts() {
  drafts.clear();
  pendingRestores.clear();
}

/**
 * The text a restore leaves in the composer: the restored text goes above what
 * is already typed, separated by a blank line. Nothing is lost.
 */
export function mergeRestoredText(existing, restored) {
  const current = existing ?? "";
  const incoming = restored ?? "";
  if (current.trim() === "") return incoming;
  if (incoming.trim() === "") return current;
  return `${incoming}\n\n${current}`;
}

/**
 * What a composer's restore takes for messages put back, in order (each as
 * the turn store returns it: `{question, images, imagePaths, attachments}`,
 * the attachments as paths): the texts joined by a blank line, the images and
 * the documents appended.
 */
export function composerContentOf(items) {
  return {
    text: items
      .map((item) => item.question)
      .filter((text) => text.trim() !== "")
      .join("\n\n"),
    images: items.flatMap((item) => item.images),
    imagePaths: items.flatMap((item) => item.imagePaths),
    attachments: items.flatMap((item) =>
      item.attachments.map((path) => ({ name: baseName(path), path }))
    ),
  };
}

// Messages put back in a composer (taking a message back, queued messages
// returning) wait here until a composer for that conversation takes them: the
// composer that was on screen when the request went out may be gone by the
// time it answers (the user left and came back, and the new composer has
// already read its draft), and a restore written into a draft behind a live
// composer is overwritten by its next keystroke. Whichever composer is alive
// for the key drains the queue, now or when it mounts.
const pendingRestores = new Map();
const restoreListeners = new Map();

/** Queue `content` ({text, images, imagePaths, attachments}) for the composer of `draftKey`. */
export function queueRestore(draftKey, content) {
  if (noKey(draftKey)) return;
  const k = key(draftKey);
  pendingRestores.set(k, [...(pendingRestores.get(k) ?? []), content]);
  restoreListeners.get(k)?.forEach((listener) => listener());
}

/** The contents waiting for `draftKey`, in the order they were queued; the queue empties. */
export function takeRestores(draftKey) {
  if (noKey(draftKey)) return [];
  const k = key(draftKey);
  const taken = pendingRestores.get(k) ?? [];
  pendingRestores.delete(k);
  return taken;
}

/** `listener` runs whenever something is queued for `draftKey`; returns the unsubscribe. */
export function subscribeRestore(draftKey, listener) {
  const k = key(draftKey);
  const set = restoreListeners.get(k) ?? new Set();
  set.add(listener);
  restoreListeners.set(k, set);
  return () => {
    set.delete(listener);
    if (set.size === 0) restoreListeners.delete(k);
  };
}
