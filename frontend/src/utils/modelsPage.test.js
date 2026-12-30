import { describe, it, expect } from "vitest";
import {
  capabilityKeys,
  latestReleases,
  pickRecommendations,
  runnableFirst,
  runsHere,
} from "./modelsPage";

// The computer of every case: a 5-10B window, so 11.2B is the last size that runs.
const RANGE = { min: 5, max: 10 };
const never = () => false;

const model = (name, over = {}) => {
  const { facts, ...rest } = over;
  return {
    id: name,
    name,
    is_base: true,
    param_size: 8,
    catalog_facts: {
      family: "Qwen",
      kind: "general",
      generation: { version: [3], date: null, preview: false },
      release_date: "2026-06-01T00:00:00+00:00",
      ranking: null,
      ...facts,
    },
    ...rest,
  };
};
const ranked = (name, position, over = {}) =>
  model(name, { ...over, facts: { ranking: { position }, ...over.facts } });
const names = (models) => models.map((m) => m.name);

describe("runsHere", () => {
  it.each([
    ["ideal", 8, true],
    ["good, below the window", 1, true],
    ["tight", 12, false],
    ["heavy", 40, false],
    ["an unknown size", null, false],
  ])("a model that fits %s", (_, param_size, expected) => {
    expect(runsHere(model("m", { param_size }), RANGE)).toBe(expected);
  });

  it("is false for a model the engine cannot load, and without a hardware window", () => {
    expect(runsHere(model("m", { runnable: false }), RANGE)).toBe(false);
    expect(runsHere(model("m"), null)).toBe(false);
  });
});

describe("pickRecommendations", () => {
  it("takes the first three of the ranking that run here and are not installed", () => {
    const models = [
      ranked("fourth", 40),
      ranked("too-big", 1, { param_size: 30 }),
      ranked("tight", 2, { param_size: 12 }),
      ranked("installed", 3),
      ranked("third", 30),
      ranked("first", 10),
      ranked("second", 20),
      model("unranked"),
    ];
    expect(names(pickRecommendations(models, RANGE, (m) => m.name === "installed"))).toEqual([
      "first",
      "second",
      "third",
    ]);
  });

  it("shows what there is when fewer than three qualify", () => {
    expect(
      names(pickRecommendations([ranked("only", 5), model("unranked")], RANGE, never))
    ).toEqual(["only"]);
    expect(pickRecommendations([model("unranked")], RANGE, never)).toEqual([]);
    expect(pickRecommendations([ranked("only", 5)], null, never)).toEqual([]);
  });
});

describe("runnableFirst", () => {
  it("puts what runs here first, each half newest to oldest, unknown dates last", () => {
    const on = (name, release_date, over = {}) => model(name, { ...over, facts: { release_date } });
    const models = [
      on("big-new", "2026-12-01T00:00:00+00:00", { param_size: 40 }),
      on("runs-undated", null),
      on("runs-old", "2025-01-01T00:00:00+00:00"),
      on("big-old", "2025-12-01T00:00:00+00:00", { param_size: 40 }),
      on("runs-new", "2026-02-01T00:00:00+00:00"),
    ];
    expect(names(runnableFirst(models, RANGE))).toEqual([
      "runs-new",
      "runs-old",
      "runs-undated",
      "big-new",
      "big-old",
    ]);
  });
});

describe("latestReleases", () => {
  it("keeps the main lineup of the retained families only", () => {
    const models = [
      model("main"),
      model("distill", { facts: { kind: "distill" } }),
      model("other-publisher", { facts: { family: null } }),
      model("preview", { facts: { generation: { version: [4], date: null, preview: true } } }),
      model("no-version", { facts: { generation: null } }),
      model("community", { catalog_facts: null }),
    ];
    expect(names(latestReleases(models))).toEqual(["main", "no-version"]);
  });

  it("keeps the releases of the twelve months before the newest one", () => {
    const on = (name, release_date) => model(name, { facts: { release_date } });
    const models = [
      on("newest", "2026-12-22T10:00:00+00:00"),
      on("same-day-a-year-before", "2025-12-22T10:00:00+00:00"),
      on("older", "2025-12-21T10:00:00+00:00"),
      on("undated", null),
    ];
    expect(names(latestReleases(models))).toEqual(["newest", "same-day-a-year-before"]);
  });

  it("is empty for a catalog without dates", () => {
    expect(latestReleases([model("undated", { facts: { release_date: null } })])).toEqual([]);
    expect(latestReleases([])).toEqual([]);
  });
});

describe("capabilityKeys", () => {
  it("lists text, then only what the catalog affirms", () => {
    expect(capabilityKeys(model("m"))).toEqual(["text"]);
    expect(
      capabilityKeys(
        model("m", {
          supports_tools: true,
          supports_thinking: true,
          facts: { multimodal: true },
        })
      )
    ).toEqual(["text", "images", "tools", "reasoning"]);
    expect(capabilityKeys(model("m", { facts: { thinking: true } }))).toEqual([
      "text",
      "reasoning",
    ]);
  });
});
