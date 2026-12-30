const escapeRegExp = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * `text` cut into parts, each `{ text, match }`, where `match` marks every
 * case-insensitive occurrence of `query` (whitespace inside it collapsed, as
 * the search's excerpt collapses it). A blank query marks nothing.
 * @param {string} text
 * @param {string} query
 * @returns {{text: string, match: boolean}[]}
 */
export function highlightParts(text, query) {
  const source = typeof text === "string" ? text : "";
  const needle = typeof query === "string" ? query.trim().split(/\s+/).join(" ") : "";
  if (!needle || !source) return source ? [{ text: source, match: false }] : [];
  const pattern = new RegExp(escapeRegExp(needle), "gi");
  const parts = [];
  let last = 0;
  for (const found of source.matchAll(pattern)) {
    if (found.index > last) parts.push({ text: source.slice(last, found.index), match: false });
    parts.push({ text: found[0], match: true });
    last = found.index + found[0].length;
  }
  if (last < source.length) parts.push({ text: source.slice(last), match: false });
  return parts;
}
