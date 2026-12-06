// The beginning of an answer as a system notification quotes it: plain text
// on one line, cut short with an ellipsis. The notification is a few words
// on a banner, not a renderer: the markdown marks go and what they mark stays
// (a link's text, an image's description, a code block's code).

/** Longest excerpt, in characters, ellipsis included. */
export const EXCERPT_MAX_CHARS = 100;

/**
 * @param {string|null|undefined} content - the answer's markdown
 * @returns {string} the excerpt, "" when there is nothing to quote
 */
export function answerExcerpt(content) {
  if (typeof content !== "string") {
    return "";
  }
  const text = content
    // Reasoning that reached the answer text is not the answer.
    .replace(/<think>[\s\S]*?(<\/think>|$)/g, " ")
    // Code fences (the code itself stays).
    .replace(/^\s*(```|~~~).*$/gm, " ")
    // Images and links keep their text.
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/<[^>]+>/g, "")
    // Headings, quotes, list markers at a line start.
    .replace(/^\s*(#{1,6}\s+|>\s?|[-*+]\s+|\d+[.)]\s+)/gm, "")
    // Emphasis, inline code, strike-through and table bars.
    .replace(/[*_`~|]+/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (text.length <= EXCERPT_MAX_CHARS) {
    return text;
  }
  const cut = text.slice(0, EXCERPT_MAX_CHARS - 1);
  const lastSpace = cut.lastIndexOf(" ");
  const head = lastSpace > EXCERPT_MAX_CHARS / 2 ? cut.slice(0, lastSpace) : cut;
  return `${head.trimEnd()}…`;
}
