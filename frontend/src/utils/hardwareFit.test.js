import { describe, it, expect } from "vitest";
import {
  fitForModel,
  fitForCatalogModel,
  modelFootprintGb,
  rankByFit,
  isChatReady,
} from "./hardwareFit";

const range = { min: 4, max: 8 };

// The catalog card used to show the footprint ESTIMATE (param_size x 0.6 GB)
// while the info modal and the installed card showed the measured
// artifact_size_bytes (#397): "~2.3 GB" on the face, "3.1 GB" everywhere else.
// The measured size now drives both the number and the verdict, the estimate
// stays the fallback.
describe("modelFootprintGb", () => {
  it("prefers the measured artifact size, in decimal GB", () => {
    expect(modelFootprintGb({ param_size: 3, artifact_size_bytes: 3_100_000_000 })).toEqual({
      gb: 3.1,
      measured: true,
    });
  });

  it("falls back to the parameter estimate", () => {
    const quant = modelFootprintGb({ param_size: 3, quantized: true });
    expect(quant.measured).toBe(false);
    expect(quant.gb).toBeCloseTo(1.8, 10);
    const fp16 = modelFootprintGb({ param_size: 3, quantized: false });
    expect(fp16.measured).toBe(false);
    expect(fp16.gb).toBeCloseTo(6, 10);
  });

  it("ignores a non-positive or non-numeric measured size", () => {
    expect(modelFootprintGb({ param_size: 3, artifact_size_bytes: 0 }).measured).toBe(false);
    expect(modelFootprintGb({ param_size: 3, artifact_size_bytes: null }).measured).toBe(false);
    expect(modelFootprintGb({ param_size: 3, artifact_size_bytes: "big" }).measured).toBe(false);
  });

  it("is null when neither a size nor a parameter count is known", () => {
    expect(modelFootprintGb({})).toBeNull();
    expect(modelFootprintGb(null)).toBeNull();
  });
});

describe("fitForCatalogModel", () => {
  const window = { min: 2, max: 4 };

  it("judges a measured model by its real size, not its parameter count", () => {
    // 3B looks ideal for a 2-4B window, but 3.1 GB of weights is what a
    // 5.2B 4-bit model costs: the verdict must say so.
    expect(fitForModel(3, window).tier).toBe("ideal");
    const fit = fitForCatalogModel({ param_size: 3, artifact_size_bytes: 3_100_000_000 }, window);
    expect(fit.tier).toBe("tight");
    expect(fit.fraction).toBeCloseTo(3.1 / 0.6 / 8, 5);
  });

  it("is the parameter verdict when no size is measured", () => {
    expect(fitForCatalogModel({ param_size: 3 }, window)).toEqual(fitForModel(3, window));
    expect(fitForCatalogModel({ param_size: 3, artifact_size_bytes: null }, window)).toEqual(
      fitForModel(3, window)
    );
  });

  it("returns unknown without a range or any size", () => {
    expect(fitForCatalogModel({ artifact_size_bytes: 3_100_000_000 }, null).tier).toBe("unknown");
    expect(fitForCatalogModel({}, window).tier).toBe("unknown");
  });
});

describe("fitForModel", () => {
  it("classifies within the window as ideal", () => {
    expect(fitForModel(7, range).tier).toBe("ideal");
    expect(fitForModel(4, range).tier).toBe("ideal");
    expect(fitForModel(8, range).tier).toBe("ideal");
  });

  it("classifies below the window as good (headroom)", () => {
    expect(fitForModel(1.5, range).tier).toBe("good");
  });

  it("keeps a model marginally over the ceiling ideal (soft sweet-spot)", () => {
    expect(fitForModel(8.03, range).tier).toBe("ideal"); // within the 12% grace band
  });

  it("is heavy above the ceiling only when the weights do not load here", () => {
    // 13B is 7.8 GB at 4-bit, 30B is 18 GB.
    const with12Gb = { ...range, heaviestGb: 12 };
    expect(fitForModel(13, with12Gb).tier).toBe("tight");
    expect(fitForModel(30, with12Gb).tier).toBe("heavy");
    expect(fitForModel(30, { ...range, heaviestGb: 24 }).tier).toBe("tight");
    expect(fitForModel(13, { ...range, heaviestGb: 6 }).tier).toBe("heavy");
    // Nothing says what loads here: no claim about the memory.
    expect(fitForModel(30, range).tier).toBe("tight");
  });

  it("weighs a model that is not quantized at its own size", () => {
    const fit = fitForCatalogModel(
      { param_size: 10, quantized: false },
      { ...range, heaviestGb: 12 }
    );
    expect(fit.tier).toBe("heavy"); // 20 GB
  });

  it("places the tick at the ceiling and scales the fill 0..2x", () => {
    const f = fitForModel(8, range);
    expect(f.tickFraction).toBe(0.5);
    expect(f.fraction).toBeCloseTo(0.5, 5); // 8 / (8*2)
  });

  it("returns unknown without a param size or a range", () => {
    expect(fitForModel(undefined, range).tier).toBe("unknown");
    expect(fitForModel(7, null).tier).toBe("unknown");
  });
});

describe("rankByFit", () => {
  it("orders ideal first, the largest first, then the closest above the window", () => {
    const models = [
      { name: "huge", param_size: 70 },
      { name: "ideal-small", param_size: 4 },
      { name: "ideal-big", param_size: 8 },
      { name: "tight", param_size: 12 },
    ];
    expect(rankByFit(models, range).map((m) => m.name)).toEqual([
      "ideal-big",
      "ideal-small",
      "tight",
      "huge",
    ]);
  });

  it("sorts on the measured size, parameters known or not", () => {
    const models = [
      { name: "big", artifact_size_bytes: 12e9 },
      { name: "small", artifact_size_bytes: 6e9, param_size: 40 },
    ];
    expect(rankByFit(models, range).map((m) => m.name)).toEqual(["small", "big"]);
  });

  it("puts what fits first, then chat models before non-chat ones (#182)", () => {
    const models = [
      { name: "chat-tight", param_size: 12, conversational: true },
      { name: "base-ideal", param_size: 8, conversational: false },
      { name: "chat-good", param_size: 1, conversational: true },
    ];
    expect(rankByFit(models, range).map((m) => m.name)).toEqual([
      "chat-good",
      "base-ideal",
      "chat-tight",
    ]);
  });
});

describe("isChatReady", () => {
  it("trusts the backend flag over the name", () => {
    expect(isChatReady({ name: "DeepSeek-V3", conversational: true })).toBe(true);
    expect(isChatReady({ name: "Foo-Instruct", conversational: false })).toBe(false);
  });
  it("falls back to the name heuristic when the flag is absent", () => {
    expect(isChatReady({ name: "Llama-3.2-1B-Instruct" })).toBe(true);
    expect(isChatReady({ name: "Llama-3.2-1B" })).toBe(false);
  });
});
