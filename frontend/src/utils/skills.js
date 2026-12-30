import i18n from "../i18n";

// The codes of the backend (backend/src/skills), said by the catalog; one from
// a later version says the plain sentence.
const said = (group, code, otherwise) => {
  const key = `skills:${group}.${code}`;
  return i18n.t(code && i18n.exists(key) ? key : `skills:${group}.${otherwise}`);
};

/** Why a folder is no skill the agent can use. */
export const problemText = (problem) => said("problems", problem, "unknown");

/** Why an import, a switch or a deletion was refused. */
export const refusalText = (error) => said("refused", error?.detail?.reason, "failed");

/** One skill's route: its name is a folder's, any letter. */
export const skillPath = (name) => `/skills/${encodeURIComponent(name)}`;
