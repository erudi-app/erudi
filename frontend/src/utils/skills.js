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
export const refusalText = (error) => said("refused", error?.reason, "failed");

/** One skill's route: its name is a folder's, any letter. */
export const skillPath = (name) => `/skills/${encodeURIComponent(name)}`;

export const BUILT_IN = "built_in";

/**
 * What a skill does, for the user: its own words (its SKILL.md), or, for one
 * that comes with Erudi, whose SKILL.md is English for the model, the interface
 * language's.
 */
export function skillDescription({ name, origin, description }) {
  return origin === BUILT_IN
    ? i18n.t(`skills:builtIn.${name}`, { defaultValue: description })
    : description;
}
