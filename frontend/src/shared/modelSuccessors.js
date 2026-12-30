// The models an update replaced in this session, and the ones that took their
// place. A page that holds a model by its id or its name (the home page's pick,
// an Arena panel, the Knowledge Base form) moves to the new model once the old
// one has left the list, as its conversations did, instead of falling back on
// another model.

// The replaced model's id -> { name, successorId }.
const replaced = new Map();

export function rememberSuccessor({ id, name }, successorId) {
  replaced.set(id, { name, successorId });
}

/** The row of `models` that took the place of the model `{ id }` or `{ name }`. */
export function successorIn(models, { id = null, name = null }) {
  const start = id ?? [...replaced].reverse().find(([, model]) => model.name === name)?.[0] ?? null;
  const seen = new Set();
  for (let next = replaced.get(start)?.successorId; next && !seen.has(next);) {
    const row = models.find((model) => model.id === next);
    if (row) return row;
    seen.add(next);
    next = replaced.get(next)?.successorId;
  }
  return undefined;
}
