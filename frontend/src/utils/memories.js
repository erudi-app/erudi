import i18n from "../i18n";

// The memories' routes (`/memory`, backend/src/domains/memory): without a
// conversation the global memory, with one its notes.

const scope = (conversationId) =>
  conversationId === null ? {} : { conversation_id: String(conversationId) };
const query = (params) => {
  const text = new URLSearchParams(params).toString();
  return text ? `?${text}` : "";
};

/** A page of the list. */
export function memoriesPath({ conversationId = null, page = 1, search = "" } = {}) {
  return `/memory/${query({
    ...scope(conversationId),
    ...(page > 1 ? { page: String(page) } : {}),
    ...(search ? { search } : {}),
  })}`;
}

/** One memory. Its id is a file's name: any character. */
export function memoryPath(id, conversationId = null) {
  return `/memory/${encodeURIComponent(id)}${query(scope(conversationId))}`;
}

const REASONS = ["not_editable", "no_trash", "in_use"];

/** What a refused read, save or deletion says. */
export function memoryErrorText(error) {
  if (error?.status === 404) return i18n.t("memory:errors.gone");
  const reason = error?.detail?.reason;
  return i18n.t(`memory:errors.${REASONS.includes(reason) ? reason : "failed"}`);
}
