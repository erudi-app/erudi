/**
 * Pure helpers for the model catalog UI (#86).
 *
 * Framework-free so they can be unit-tested in isolation; LandingPage wires them
 * to the fetched remote catalog and the hardware evaluation. These replace a
 * hand-maintained `baseModelNames` list and a name-regex param parser that broke
 * the moment the catalog became auto-discovered.
 */
import i18n from "../i18n";

/**
 * Split the remote catalog into curated base (foundation) vs derived/community
 * models, using the backend `is_base` flag. Anything without a truthy flag is
 * treated as community, so a missing field never empties the page.
 */
export function splitByBase(models) {
  const base = [];
  const community = [];
  for (const model of models) {
    (model.is_base ? base : community).push(model);
  }
  return { base, community };
}

/**
 * The Hugging Face repos a model answers to, lowercased.
 *
 * This is what joins an installed model back to its catalog card and to its
 * search card (#348). They are distinct records and nothing else connects
 * them: the local row's `link` is a directory on disk, which cannot match a
 * repo id. A model answers to:
 *
 * - its `Model ID:` metadata line: the repo the card stands for (a curated
 *   base card's base repo, otherwise the repo itself), which a download copies
 *   from its catalog row or, by link, writes from the repo it fetched;
 * - its `Source Repo:` metadata line: the repo an installed row's weights were
 *   downloaded from (for a curated base, the quant its catalog card fetches);
 * - its own `link` when it is a repo id (a catalog card's quant, a search hit).
 *
 * A model with none of these keys on its display name, so a row with no parsed
 * metadata still keys on something stable rather than collapsing every such
 * row onto one key.
 */
const isRepoId = (value) => /^[^/\\:]+\/[^/\\:]+$/.test(String(value).trim());

export function modelRepoKeys(model) {
  if (!model) return [];
  const repos = [model.metadata?.model_id, model.metadata?.source_repo];
  // A local row's link is a filesystem path, never a repo id.
  if (model.link && isRepoId(model.link)) repos.push(model.link);
  const keys = [...new Set(repos.filter(Boolean).map((repo) => String(repo).trim().toLowerCase()))];
  if (keys.length) return keys;
  return model.name ? [`name:${String(model.name).trim().toLowerCase()}`] : [];
}

/**
 * The set of repo keys the user already has on disk, for marking cards.
 * KB assistants are included deliberately: they run the weights of a base that
 * IS installed, so the base's catalog card should read as installed too.
 * A row whose weights are gone (`weights_available === false`: an orphaned
 * assistant whose base was deleted, a folder removed by hand) keeps its copied
 * metadata but contributes no key: the card's download is how the user gets
 * those weights back.
 */
export function installedRepoKeys(localModels) {
  const keys = new Set();
  for (const model of localModels || []) {
    if (model.weights_available === false) continue;
    for (const key of modelRepoKeys(model)) keys.add(key);
  }
  return keys;
}

/** Whether a catalog card or search hit is installed: any of its repos is. */
export function isInstalledIn(model, installedKeys) {
  return modelRepoKeys(model).some((key) => installedKeys.has(key));
}

/**
 * Capability categories (#122), mirrored from the backend catalog_classify keys.
 * `labelKey` is the translation key of the section label (resolved at call time
 * so a language switch is reflected on the next render); `order` drives section
 * order; `collapsed` marks sections hidden by default (Safety = moderation
 * classifiers, not chat models).
 */
export const CATEGORY_META = {
  general: { labelKey: "models:categories.general", order: 0 },
  reasoning: { labelKey: "models:categories.reasoning", order: 1 },
  code: { labelKey: "models:categories.code", order: 2 },
  vision: { labelKey: "models:categories.vision", order: 3 },
  math: { labelKey: "models:categories.math", order: 4 },
  medical: { labelKey: "models:categories.medical", order: 5 },
  function: { labelKey: "models:categories.function", order: 6 },
  safety: { labelKey: "models:categories.safety", order: 7, collapsed: true },
};

const _catMeta = (cat) => CATEGORY_META[cat] || CATEGORY_META.general;

/**
 * Group models by capability category into an ordered array of
 * { category, label, collapsed, models }. Unknown/missing categories fall back
 * to "general", so a stray value never drops a model. Empty categories are
 * omitted (callers render only what exists).
 */
export function groupByCategory(models) {
  const groups = {};
  for (const model of models) {
    const cat = CATEGORY_META[model.category] ? model.category : "general";
    (groups[cat] = groups[cat] || []).push(model);
  }
  return Object.keys(groups)
    .sort((a, b) => _catMeta(a).order - _catMeta(b).order)
    .map((cat) => ({
      category: cat,
      label: i18n.t(_catMeta(cat).labelKey),
      collapsed: Boolean(_catMeta(cat).collapsed),
      models: groups[cat],
    }));
}

/**
 * Recommend base models that fit the hardware's param-size window
 * ({ min, max } billions of params, from /hardware/app_startup). Largest that
 * fits first; falls back to the smallest base models when none fit, or the first
 * N when no range is available.
 */
export function recommendModels(baseModels, range, limit = 3) {
  if (!range || typeof range.min !== "number" || typeof range.max !== "number") {
    return baseModels.slice(0, limit);
  }

  const fits = baseModels
    .filter(
      (model) =>
        typeof model.param_size === "number" &&
        model.param_size >= range.min &&
        model.param_size <= range.max
    )
    .sort((a, b) => b.param_size - a.param_size);

  if (fits.length > 0) {
    return fits.slice(0, limit);
  }

  // Nothing in-window (e.g. very weak hardware): the smallest base models are the
  // least likely to overwhelm it.
  return [...baseModels]
    .sort((a, b) => (a.param_size ?? Infinity) - (b.param_size ?? Infinity))
    .slice(0, limit);
}
