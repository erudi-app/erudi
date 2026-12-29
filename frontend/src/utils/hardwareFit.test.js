import { describe, it, expect } from "vitest";
import {
  fitForModel,
  fitForCatalogModel,
  modelFootprintGb,
  rankByFit,
  pickFlagships,
  applyCatalogFilters,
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

  it("classifies clearly over as tight, far over as heavy", () => {
    expect(fitForModel(13, range).tier).toBe("tight"); // > 8.96, <= 15.2
    expect(fitForModel(30, range).tier).toBe("heavy");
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
  it("orders ideal first, then larger-within-tier", () => {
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

  it("puts conversational (chat) models first, non-chat below (#182)", () => {
    const models = [
      { name: "base-ideal", param_size: 8, conversational: false },
      { name: "chat-tight", param_size: 12, conversational: true },
    ];
    // Even though base-ideal fits better, the chat model leads the list.
    expect(rankByFit(models, range).map((m) => m.name)).toEqual(["chat-tight", "base-ideal"]);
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

describe("pickFlagships", () => {
  const M = (name, type, param_size, category = "general") => ({
    name,
    type,
    param_size,
    category,
    link: name,
    runnable: true,
  });

  it("picks one instruct model per flagship family, in family order, that fits", () => {
    const models = [
      M("Llama 3.1 8B Instruct", "llama", 8),
      M("Llama 3.2 3B Instruct", "llama", 3),
      M("Qwen2.5 7B Instruct", "qwen", 7.6),
      M("Gemma 2 2B Instruct", "gemma", 2.6),
      M("Mistral 7B Instruct v0.2", "mistral", 7.2),
    ];
    const picks = pickFlagships(models, { min: 4, max: 8 }, 3);
    expect(picks.map((m) => m.type)).toEqual(["llama", "qwen", "gemma"]);
    // largest fitting Llama instruct chosen
    expect(picks[0].name).toBe("Llama 3.1 8B Instruct");
  });

  it("never recommends a model that needs more memory", () => {
    const models = [M("Llama 3.3 70B Instruct", "llama", 70)];
    expect(pickFlagships(models, { min: 4, max: 8 }, 3)).toHaveLength(0);
  });

  it("never recommends a model whose size is unmeasured (#201)", () => {
    const models = [
      M("Mystery Instruct", "llama", null),
      M("Mystery Instruct 2", "qwen", undefined),
    ];
    expect(pickFlagships(models, { min: 4, max: 8 }, 3)).toHaveLength(0);
  });

  it("recommends a suffix-less chat model by its flag and never a base model (#182)", () => {
    // DeepSeek-V3 has no 'instruct'/'chat' in its name: only the backend flag
    // makes it a chat model. A base model without the flag stays out.
    const models = [
      { ...M("DeepSeek V3", "deepseek", 7), conversational: true },
      M("Meta Llama 3 8B", "llama", 8),
    ];
    const picks = pickFlagships(models, { min: 4, max: 8 }, 3);
    expect(picks.map((m) => m.name)).toEqual(["DeepSeek V3"]);
  });

  it("does not recommend a non-conversational model even if its name looks chatty", () => {
    const models = [{ ...M("Weird Chat Base", "llama", 7), conversational: false }];
    expect(pickFlagships(models, { min: 4, max: 8 }, 3)).toHaveLength(0);
  });
});

describe("applyCatalogFilters", () => {
  const models = [
    { name: "tiny", param_size: 1 },
    { name: "mid", param_size: 7 },
    { name: "big", param_size: 14 },
    { name: "huge", param_size: 70 },
  ];

  it("filters by size bucket", () => {
    expect(applyCatalogFilters(models, { size: "small" }, null).map((m) => m.name)).toEqual([
      "mid",
    ]);
    expect(applyCatalogFilters(models, { size: "large" }, null).map((m) => m.name)).toEqual([
      "huge",
    ]);
  });

  it("'fits my computer' drops models that need more memory", () => {
    const kept = applyCatalogFilters(models, { size: "any", fitOnly: true }, { min: 4, max: 8 });
    expect(kept.map((m) => m.name)).not.toContain("huge"); // 70B is heavy
    expect(kept.map((m) => m.name)).toContain("mid");
  });

  it("'fits my computer' judges a measured model by its real size, like its card", () => {
    // 12 GB of weights is what a 20B 4-bit model costs: heavy for an 8B window,
    // whatever the nominal parameter count says.
    const fat = [{ name: "fat", param_size: 7, artifact_size_bytes: 12_000_000_000 }];
    expect(applyCatalogFilters(fat, { size: "any", fitOnly: true }, { min: 4, max: 8 })).toEqual(
      []
    );
  });
});
