// The memories' routes (`/memory`, backend/src/domains/memory): without a
// conversation the global memory, with one its notes.

const ROOT = "/memory/";

const scope = (conversationId) =>
  conversationId === null ? {} : { conversation_id: String(conversationId) };
const query = (params) => {
  const text = new URLSearchParams(params).toString();
  return text ? `?${text}` : "";
};

/** A page of the list; every memory at once on DELETE. */
export function memoriesPath({ conversationId = null, page = 1, search = "" } = {}) {
  return `${ROOT}${query({
    ...scope(conversationId),
    ...(page > 1 ? { page: String(page) } : {}),
    ...(search ? { search } : {}),
  })}`;
}

/** One memory. Its id is a file's name: any character. */
export function memoryPath(id, conversationId = null) {
  return `${ROOT}${encodeURIComponent(id)}${query(scope(conversationId))}`;
}

export const isMemoryPath = (path) => path.startsWith(ROOT);

/** The path as a log may write it: which route, without the id nor the search. */
export function loggedMemoryPath(path) {
  return /^\/memory\/[^?]/.test(path) ? `${ROOT}<id>` : ROOT;
}
