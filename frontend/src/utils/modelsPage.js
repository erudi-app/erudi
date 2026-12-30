/**
 * What the Models page shows, and in which order: pure functions over the
 * catalog rows (`GET /llms/remote`), their `catalog_facts`
 * (`backend/src/database/catalog_facts.py`) and the computer's recommended
 * size window.
 */
import { fitForCatalogModel, modelFootprintGb } from "./hardwareFit";
import { modelSupportsVision } from "./modelCapabilities";

const RECOMMENDATIONS = 3;
const LATEST_RELEASES_MONTHS = 12;

/** Whether the model runs on this computer: the ideal and good fit tiers. */
export function runsHere(model, range) {
  if (model.runnable === false) return false;
  const { tier } = fitForCatalogModel(model, range);
  return tier === "ideal" || tier === "good";
}

/**
 * What to warn about before downloading the model, or null when it runs here
 * (`ConfirmationModal`, `warning`):
 *
 * - `tooBig`: it needs more than a model can use on this computer. `memoryGb`,
 *   the total it is set against, is null when the model is under it: what the
 *   system and the context take makes the difference, which the total hides.
 * - `slow`: it loads, above the size that runs comfortably (`max`, in billions
 *   of parameters).
 * - `unrated`: the computer is not assessed (yet, or its reading failed), and
 *   only the model's size is known.
 *
 * @param {object} computer
 * @param {{min: number, max: number}|null} computer.range - recommended window
 * @param {number|null} computer.largestModelGb - `largest_model_gb` of
 *   `GET /hardware/app_startup`
 * @param {number|null} computer.memoryGb - the total memory models run in, the
 *   graphics card's when `graphicsCard`
 * @param {boolean} computer.graphicsCard
 */
export function downloadWarning(model, { range, largestModelGb, memoryGb, graphicsCard = false }) {
  const footprint = modelFootprintGb(model);
  if (!footprint) return null;
  const needsGb = footprint.gb;
  const overTotal = Boolean(memoryGb) && needsGb > memoryGb;
  const tooBig = {
    kind: "tooBig",
    needsGb,
    memoryGb: overTotal ? memoryGb : null,
    graphicsCard,
  };
  const { tier } = fitForCatalogModel(model, range);
  if (tier === "unknown") return overTotal ? tooBig : { kind: "unrated", needsGb };
  if (tier === "ideal" || tier === "good") return null;
  const loads = largestModelGb ? needsGb <= largestModelGb : !overTotal;
  return loads ? { kind: "slow", max: range.max } : tooBig;
}

const releaseDate = (model) => model.catalog_facts?.release_date ?? model.publishedAt ?? null;
const releaseTime = (model) => {
  const time = Date.parse(releaseDate(model) ?? "");
  return Number.isNaN(time) ? null : time;
};

/**
 * The first models of the catalog's benchmark ranking that run on this
 * computer and are not installed. A model outside the ranking (too few
 * published results) is never recommended.
 */
export function pickRecommendations(models, range, isInstalled) {
  const position = (model) => model.catalog_facts?.ranking?.position;
  return models
    .filter((m) => position(m) && runsHere(m, range) && !isInstalled(m))
    .sort((a, b) => position(a) - position(b))
    .slice(0, RECOMMENDATIONS);
}

/** What runs on this computer first, each half newest to oldest. */
export function runnableFirst(models, range) {
  return models
    .map((model) => ({ model, runs: runsHere(model, range), time: releaseTime(model) ?? 0 }))
    .sort((a, b) => Number(b.runs) - Number(a.runs) || b.time - a.time)
    .map((entry) => entry.model);
}

/**
 * The models of the moment, unordered: the official main lineup of the
 * retained families (never a distill, a specialised model or a preview),
 * released within the twelve months before the catalog's newest such release.
 * The catalog's own dates bound it, not today's, so a computer that stays
 * offline keeps its section.
 */
export function latestReleases(models) {
  const lineup = models.filter(({ catalog_facts: facts }) => {
    return facts?.family && facts.kind === "general" && !facts.generation?.preview;
  });
  const times = lineup.map(releaseTime).filter((time) => time !== null);
  if (times.length === 0) return [];
  const since = new Date(Math.max(...times));
  since.setUTCMonth(since.getUTCMonth() - LATEST_RELEASES_MONTHS);
  return lineup.filter((m) => releaseTime(m) !== null && releaseTime(m) >= since.getTime());
}

/**
 * What a model takes and does (`models:capabilities.*`), as the catalog affirms
 * it: from its facts and from what its chat template renders
 * (`generation_hints`); what the catalog could not read is left out.
 */
export function capabilityKeys(model) {
  const facts = model.catalog_facts ?? {};
  const hints = model.generation_hints ?? {};
  return [
    "text",
    (facts.multimodal || modelSupportsVision(model)) && "images",
    hints.supports_tools && "tools",
    (hints.supports_thinking || facts.thinking) && "reasoning",
  ].filter(Boolean);
}
