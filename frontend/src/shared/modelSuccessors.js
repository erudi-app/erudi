// The models an update replaced in this session, and the ones that took their
// place. What holds a model by its id or its name (the home page's pick, the
// Knowledge Base form, an Arena panel, a conversation not read again yet) goes
// to the new model once the old one has left the list, instead of falling back
// on another model.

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

/**
 * The row of a conversation's (or a panel's) model `id`. A conversation whose
 * model an update replaced is already on the new one: until it is read again,
 * that one answers for the id that left the list, so its model never reads as
 * missing in between.
 */
export const installedModel = (models, id) =>
  models.find((model) => model.id === id) ?? successorIn(models, { id });

/** Test helper: no model was replaced. */
export const forgetSuccessors = () => replaced.clear();
