import { describe, it, expect } from "vitest";
import {
  SAMPLING_SOURCE_NONE,
  defaultsFor,
  hasNoPublisherRecommendation,
} from "./samplingDefaults";

// Per-model sampling defaults (#388): the backend resolves them per row
// (`sampling_defaults`: base generation_config > quant generation_config >
// model card, else "none") and the UI seeds its sliders from that block.
// Without one, the fallback is the exact pair the backend uses (0.2 / 0.95).
//
// The block also carries `max_tokens` / `max_tokens_cap`, which this helper
// deliberately drops: the output budget is computed by the backend from the
// running context window, not chosen in the interface.

const QWEN3 = {
  id: 1,
  name: "Qwen3 0.6B",
  sampling_defaults: {
    temperature: 0.6,
    top_p: 0.95,
    max_tokens: 1024,
    max_tokens_cap: 8192,
    top_k: 20,
    source: "base_generation_config",
  },
};

describe("defaultsFor", () => {
  it("reads the model's resolved block into the UI's camelCase shape", () => {
    // Exactly these two keys: the block's output-budget keys stay on the wire
    // (the backend still uses them as its fallback), unread by the interface.
    expect(defaultsFor(QWEN3)).toEqual({ temperature: 0.6, topP: 0.95 });
  });

  it("falls back to the backend constants without a model or a block", () => {
    // The literal pair of backend/src/database/generation_hints.py, not the
    // module's own constant: a drift from the backend must fail here.
    const backend = { temperature: 0.2, topP: 0.95 };
    expect(defaultsFor(null)).toEqual(backend);
    expect(defaultsFor(undefined)).toEqual(backend);
    expect(defaultsFor({ id: 2, name: "no hints" })).toEqual(backend);
    expect(defaultsFor({ sampling_defaults: null })).toEqual(backend);
  });

  it("falls back per key when a value is missing or not a number", () => {
    expect(defaultsFor({ sampling_defaults: { temperature: "0.6", top_p: 0.5 } })).toEqual({
      temperature: 0.2,
      topP: 0.5,
    });
    expect(defaultsFor({ sampling_defaults: { temperature: 0.7 } })).toEqual({
      temperature: 0.7,
      topP: 0.95,
    });
  });
});

describe("hasNoPublisherRecommendation", () => {
  it("is true only on the backend's explicit 'none' verdict", () => {
    expect(
      hasNoPublisherRecommendation({ sampling_defaults: { source: SAMPLING_SOURCE_NONE } })
    ).toBe(true);
    expect(hasNoPublisherRecommendation({ sampling_defaults: { source: "none" } })).toBe(true);
  });

  it("is false when a recommendation exists, whatever the stage", () => {
    for (const source of ["base_generation_config", "quant_generation_config", "model_card"]) {
      expect(hasNoPublisherRecommendation({ sampling_defaults: { source } })).toBe(false);
    }
  });

  it("is false when nothing is known (no model, no block, no source)", () => {
    expect(hasNoPublisherRecommendation(null)).toBe(false);
    expect(hasNoPublisherRecommendation(undefined)).toBe(false);
    expect(hasNoPublisherRecommendation({ name: "hf search hit" })).toBe(false);
    expect(hasNoPublisherRecommendation({ sampling_defaults: null })).toBe(false);
    expect(hasNoPublisherRecommendation({ sampling_defaults: { temperature: 0.2 } })).toBe(false);
  });
});
