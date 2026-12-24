// The compact parameter count of a model ("7B", "3.8B", "270M"), from the
// backend's numeric `param_size` (billions; null when unmeasured): one form
// for the search card, the catalog card and the installed card, so a model
// downloaded from the search shows the count its search card showed. A
// technical label, not copy. Null when the count is unknown.
export function paramCountLabel(paramSize) {
  if (typeof paramSize !== "number" || !(paramSize > 0)) return null;
  if (paramSize >= 1) return `${Number(paramSize.toFixed(paramSize < 10 ? 1 : 0))}B`;
  return `${Math.round(paramSize * 1000)}M`;
}
