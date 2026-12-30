import i18n from "../i18n";

// What backend/src/memory/files.py accepts: a title of 200 characters, and a
// file of 256 KB, counted here with room for the title and the line endings.
export const MAX_TITLE_CHARS = 200;
export const MAX_DETAIL_KB = 250;

const REASONS = ["not_editable", "no_trash", "in_use"];

/** What a refused read, save or deletion says. */
export function memoryErrorText(error) {
  if (error?.status === 404) return i18n.t("memory:errors.gone");
  const reason = error?.detail?.reason;
  return i18n.t(`memory:errors.${REASONS.includes(reason) ? reason : "failed"}`);
}

/**
 * Why an edit cannot be saved, or null. What the user did not change is never
 * too long: it stays in the file as it is.
 */
export function editProblem({ title, detail }, read) {
  if (title !== read.title && [...title.trim()].length > MAX_TITLE_CHARS) {
    return i18n.t("memory:editor.titleTooLong", { count: MAX_TITLE_CHARS });
  }
  const size = new TextEncoder().encode(detail).length;
  if (detail !== read.detail && size > MAX_DETAIL_KB * 1024) {
    return i18n.t("memory:editor.detailTooLong", { size: MAX_DETAIL_KB });
  }
  return null;
}
