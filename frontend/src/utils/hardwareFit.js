/**
 * Hardware-fit logic for the explore panel (#122 redesign).
 *
 * The startup benchmark gives a recommended parameter window [min, max] for the
 * user's machine. Here we judge each model against it so the UI can show, per
 * card, whether it fits comfortably, may be slow, or needs more memory — and draw
 * a gauge positioned against the user's budget. Pure + framework-free for tests
 * (the only side effect is reading the active translation for the labels).
 */
import i18n from "../i18n";

/**
 * Tiers, ordered best→worst, with the translation key of their user-facing copy
 * and the token color they map to. `fitForModel` resolves the key at call time
 * so a language switch is reflected on the next render.
 */
export const FIT_META = {
  ideal: { labelKey: "models:fit.labels.ideal", color: "var(--fit-good)", tone: "good" },
  good: { labelKey: "models:fit.labels.good", color: "var(--fit-good)", tone: "good" },
  tight: { labelKey: "models:fit.labels.tight", color: "var(--fit-tight)", tone: "tight" },
  heavy: { labelKey: "models:fit.labels.heavy", color: "var(--fit-heavy)", tone: "heavy" },
  unknown: { labelKey: null, color: "var(--ink-faint)", tone: "unknown" },
};

const fitLabel = (tier) => (FIT_META[tier].labelKey ? i18n.t(FIT_META[tier].labelKey) : "");

const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));

/**
 * GB of weights per billion parameters at 4-bit, overhead included. The same
 * coefficient the backend uses to turn usable memory into the recommended
 * parameter window (`_GB_PER_BILLION_PARAMS_Q4`), which is what lets a measured
 * size be judged against that window.
 */
export const GB_PER_BILLION_PARAMS_Q4 = 0.6;

// The backend measures and labels sizes in decimal GB (1e9 bytes) so a model
// does not "shrink" between the catalog and its installed card.
export const BYTES_PER_GB = 1_000_000_000;

/**
 * Rough on-device footprint in GB. Catalog models are 4-bit quants (~0.6 GB per
 * billion params incl. overhead); a non-quantized model is ~2 GB/B (fp16).
 */
export function estimateFootprintGb(paramSize, quantized = true) {
  if (!paramSize || paramSize <= 0) {
    return null;
  }
  return paramSize * (quantized === false ? 2.0 : GB_PER_BILLION_PARAMS_Q4);
}

/** The measured download size in decimal GB, or null when it is not a positive number. */
export function measuredSizeGb(model) {
  const bytes = model?.artifact_size_bytes;
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes <= 0) {
    return null;
  }
  return bytes / BYTES_PER_GB;
}

/**
 * The footprint a card shows: the measured `artifact_size_bytes` when the
 * backend has it (#397), else the parameter-count estimate. `measured` tells the
 * caller whether to present the number as exact or approximate. Null when
 * neither is known.
 */
export function modelFootprintGb(model) {
  const measured = measuredSizeGb(model);
  if (measured !== null) {
    return { gb: measured, measured: true };
  }
  const estimate = estimateFootprintGb(model?.param_size, model?.quantized);
  return estimate ? { gb: estimate, measured: false } : null;
}

/**
 * Classify a model against the recommended window. Above it, "heavy" (the
 * memory is short) is said only when the weights do not load here; a model that
 * loads is "tight": it may be slow.
 * @param {number} paramSize - billions of params
 * @param {{min:number, max:number, heaviestGb?:number|null}|null} range - recommended
 *   window from the benchmark, with the heaviest weights that load here (GB; nothing
 *   when it is not known, and then no model is said to lack memory)
 * @param {number|null} footprintGb - what the model weighs, estimated by default
 * @returns {{tier:string, fraction:number, tickFraction:number, label:string} & FIT_META[tier]}
 */
export function fitForModel(paramSize, range, footprintGb = estimateFootprintGb(paramSize)) {
  const hasRange =
    range && typeof range.min === "number" && typeof range.max === "number" && range.max > 0;

  if (!paramSize || paramSize <= 0 || !hasRange) {
    return {
      tier: "unknown",
      fraction: 0,
      tickFraction: 0.5,
      ...FIT_META.unknown,
      label: fitLabel("unknown"),
    };
  }

  // The recommended max is a soft sweet-spot ceiling, not a hard limit: a model
  // marginally above it (8.03B vs an 8B window) still fits ideally. Grace bands
  // keep the 8.0-vs-8.03 boundary from flipping mint↔amber jarringly.
  const { min, max, heaviestGb } = range;
  let tier;
  if (paramSize <= max * 1.12) {
    tier = paramSize >= min ? "ideal" : "good";
  } else {
    tier = heaviestGb && footprintGb > heaviestGb ? "heavy" : "tight";
  }

  // Gauge runs 0 → 2× the comfortable ceiling; the tick sits at the ceiling (0.5).
  const fraction = clamp(paramSize / (max * 2), 0.03, 1);
  return { tier, fraction, tickFraction: 0.5, ...FIT_META[tier], label: fitLabel(tier) };
}

/**
 * Classify a catalog model against the window, from the number its card shows:
 * the measured download size when the backend has it (#397), converted back to
 * the 4-bit parameter count that much weight represents — the window itself is
 * derived from usable memory with the same coefficient — else the nominal
 * parameter count. One number drives the size label, the fill and the verdict,
 * so a 3B model whose weights really take 3.1 GB is judged as the 5B-class
 * model it costs to run.
 */
export function fitForCatalogModel(model, range) {
  const measured = measuredSizeGb(model);
  const paramSize = measured === null ? model?.param_size : measured / GB_PER_BILLION_PARAMS_Q4;
  return fitForModel(paramSize, range, modelFootprintGb(model)?.gb);
}

/**
 * Whether a model is an instruction-tuned / chat model — the variant users
 * actually want, since most don't know the IT-vs-base distinction (#182). Trusts
 * the backend `conversational` flag; falls back to the name heuristic only when
 * the flag is absent (pre-#182 rows, before the next catalog resync).
 */
export const isChatReady = (model) => {
  // Trust an explicit backend boolean; fall back to the name only when unknown
  // (null/undefined on pre-#182 rows, before the next catalog resync).
  if (typeof model.conversational === "boolean") {
    return model.conversational;
  }
  return /instruct|chat/i.test(model.name || "");
};

/**
 * Order models best-fit first: what fits this computer (ideal and good) leads,
 * conversational (chat) models first within each half, then ideal → good →
 * tight → heavy, then the largest first within what fits and the smallest first
 * above it: the closest to what runs comfortably. The size is the one the tier
 * is judged on (`modelFootprintGb`).
 */
const TIER_RANK = { ideal: 0, good: 1, tight: 2, heavy: 3, unknown: 4 };
export function rankByFit(models, range) {
  const fits = ({ tier }) => tier === "ideal" || tier === "good";
  return [...models]
    .map((m) => ({ m, fit: fitForCatalogModel(m, range), gb: modelFootprintGb(m)?.gb ?? 0 }))
    .sort(
      (a, b) =>
        Number(fits(b.fit)) - Number(fits(a.fit)) ||
        Number(isChatReady(b.m)) - Number(isChatReady(a.m)) ||
        TIER_RANK[a.fit.tier] - TIER_RANK[b.fit.tier] ||
        (b.gb - a.gb) * (fits(a.fit) ? 1 : -1)
    )
    .map((x) => x.m);
}
