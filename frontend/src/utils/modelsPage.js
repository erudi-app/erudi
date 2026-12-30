/**
 * What the Models page shows, and in which order: pure functions over the
 * catalog rows (`GET /llms/remote`), their `catalog_facts`
 * (`backend/src/database/catalog_facts.py`) and the computer's recommended
 * size window.
 */
import { fitForCatalogModel } from "./hardwareFit";
import { modelSupportsVision } from "./modelCapabilities";

const RECOMMENDATIONS = 3;
const LATEST_RELEASES_MONTHS = 12;

/** Whether the model runs on this computer: the ideal and good fit tiers. */
export function runsHere(model, range) {
  if (model.runnable === false) return false;
  const { tier } = fitForCatalogModel(model, range);
  return tier === "ideal" || tier === "good";
}

/** Whether downloading the model asks for the too-big confirmation. */
export function isTooBig(model, range) {
  const { tier } = fitForCatalogModel(model, range);
  return tier === "tight" || tier === "heavy";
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

/** What a model takes and does (`models:capabilities.*`), as the catalog affirms it. */
export function capabilityKeys(model) {
  const facts = model.catalog_facts ?? {};
  return [
    "text",
    (facts.multimodal || modelSupportsVision(model)) && "images",
    model.supports_tools && "tools",
    (model.supports_thinking || facts.thinking) && "reasoning",
  ].filter(Boolean);
}
