// Unsent composer content, kept per conversation (1.4.0). The conversation
// page stays mounted from one conversation to the next, so without this the
// text and the attachments typed in conversation A would be sent from B.
//
// In-memory only: a draft survives navigation inside the app and is lost on a
// restart (it can hold up to a few images as data URLs, which are not written
// to localStorage). Keys are strings: a conversation id, "new" for the
// new-conversation page, "arena" for the Arena.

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
