import { describe, it, expect } from "vitest";
import {
  splitByBase,
  recommendModels,
  groupByCategory,
  modelRepoKeys,
  installedRepoKeys,
  isInstalledIn,
} from "./modelCatalog";

const m = (name, is_base, param_size) => ({ name, is_base, param_size });

describe("splitByBase", () => {
  it("splits remote models on the backend is_base flag", () => {
    const { base, community } = splitByBase([m("A", true, 7), m("B", false, 3), m("C", true, 12)]);
    expect(base.map((x) => x.name)).toEqual(["A", "C"]);
    expect(community.map((x) => x.name)).toEqual(["B"]);
  });

  it("treats missing/falsey is_base as community (never crashes)", () => {
    const { base, community } = splitByBase([m("A"), m("B", undefined, 1)]);
    expect(base).toEqual([]);
    expect(community).toHaveLength(2);
  });
});

describe("recommendModels", () => {
  const base = [
    m("S", true, 1),
    m("M", true, 4),
    m("L", true, 8),
    m("XL", true, 12),
    m("XXL", true, 70),
  ];

  it("returns in-window base models, largest first", () => {
    expect(recommendModels(base, { min: 4, max: 8 }, 3).map((x) => x.name)).toEqual(["L", "M"]);
  });

  it("caps the result at the limit", () => {
    expect(recommendModels(base, { min: 1, max: 70 }, 2).map((x) => x.name)).toEqual(["XXL", "XL"]);
  });

  it("falls back to the smallest base models when nothing fits the window", () => {
    expect(recommendModels(base, { min: 100, max: 200 }, 2).map((x) => x.name)).toEqual(["S", "M"]);
  });

  it("falls back to the first N base models when the range is missing", () => {
    expect(recommendModels(base, null, 2).map((x) => x.name)).toEqual(["S", "M"]);
  });
});

describe("groupByCategory", () => {
  const c = (name, category) => ({ name, category });

  it("groups by category in defined order, omitting empties", () => {
    const groups = groupByCategory([
      c("A", "code"),
      c("B", "general"),
      c("C", "vision"),
      c("D", "code"),
    ]);
    expect(groups.map((g) => g.category)).toEqual(["general", "code", "vision"]);
    expect(groups.find((g) => g.category === "code").models.map((x) => x.name)).toEqual(["A", "D"]);
  });

  it("falls back unknown/missing category to general", () => {
    const groups = groupByCategory([c("A", "bogus"), c("B", undefined)]);
    expect(groups).toHaveLength(1);
    expect(groups[0].category).toBe("general");
    expect(groups[0].models.map((x) => x.name)).toEqual(["A", "B"]);
  });

  it("marks safety as collapsed by default", () => {
    const groups = groupByCategory([c("Guard", "safety"), c("Chat", "general")]);
    expect(groups.find((g) => g.category === "safety").collapsed).toBe(true);
    expect(groups.find((g) => g.category === "general").collapsed).toBe(false);
  });
});

describe("installed-model join (#348)", () => {
  // A curated base card: its Model ID is the base, its link the quant the
  // catalog downloads.
  const baseCard = {
    id: 20,
    name: "Qwen2.5 7B Instruct",
    link: "Qwen/Qwen2.5-7B-Instruct-GGUF",
    metadata: { model_id: "Qwen/Qwen2.5-7B-Instruct" },
  };
  const quantHit = { name: "Qwen2.5-7B-Instruct-GGUF", link: "Qwen/Qwen2.5-7B-Instruct-GGUF" };

  it("keys a card on its Model ID and on a repo-shaped link", () => {
    expect(modelRepoKeys(baseCard)).toEqual([
      "qwen/qwen2.5-7b-instruct",
      "qwen/qwen2.5-7b-instruct-gguf",
    ]);
    expect(modelRepoKeys(quantHit)).toEqual(["qwen/qwen2.5-7b-instruct-gguf"]);
  });

  it("keys an installed row on its Model ID and its Source Repo, never on its folder", () => {
    const localRow = {
      id: 617,
      name: "Qwen2.5 7B Instruct",
      link: String.raw`C:\Users\me\AppData\Local\erudi\backend\prod\data\models\617`,
      metadata: {
        model_id: "Qwen/Qwen2.5-7B-Instruct",
        source_repo: "Qwen/Qwen2.5-7B-Instruct-GGUF",
      },
    };
    expect(modelRepoKeys(localRow)).toEqual([
      "qwen/qwen2.5-7b-instruct",
      "qwen/qwen2.5-7b-instruct-gguf",
    ]);
  });

  it("falls back to the name only when no repo is known, never to a disk path", () => {
    expect(modelRepoKeys({ name: "Local Only", link: String.raw`C:\models\42` })).toEqual([
      "name:local only",
    ]);
    expect(modelRepoKeys({ name: "Posix", link: "/var/models/42" })).toEqual(["name:posix"]);
    expect(modelRepoKeys(null)).toEqual([]);
  });

  it("a base installed from the catalog marks its card and its quant's search card", () => {
    const keys = installedRepoKeys([
      {
        link: "/data/models/7",
        metadata: {
          model_id: "Qwen/Qwen2.5-7B-Instruct",
          source_repo: "Qwen/Qwen2.5-7B-Instruct-GGUF",
        },
      },
    ]);
    expect(isInstalledIn(baseCard, keys)).toBe(true);
    expect(isInstalledIn(quantHit, keys)).toBe(true);
    expect(isInstalledIn({ link: "google/gemma-3-4b-it-qat-GGUF" }, keys)).toBe(false);
  });

  it("a quant downloaded by link marks its search card and the base card that downloads it", () => {
    const keys = installedRepoKeys([
      {
        link: "/data/models/8",
        metadata: {
          model_id: "Qwen/Qwen2.5-7B-Instruct-GGUF",
          source_repo: "Qwen/Qwen2.5-7B-Instruct-GGUF",
        },
      },
    ]);
    expect(isInstalledIn(quantHit, keys)).toBe(true);
    expect(isInstalledIn(baseCard, keys)).toBe(true);
  });

  it("counts a KB assistant as installing its base model's weights", () => {
    // An assistant shares its base's weights, so the base's catalog card is
    // installed too: its metadata is a copy of its base's.
    const keys = installedRepoKeys([
      {
        name: "Nimbus Docs Assistant",
        kb_id: 9,
        is_attached_to_kb: true,
        metadata: { model_id: "Qwen/Qwen2.5-7B-Instruct" },
      },
    ]);
    expect(isInstalledIn(baseCard, keys)).toBe(true);
  });

  it("leaves a card downloadable when the row naming it has lost its weights", () => {
    // An orphaned assistant (its base deleted) and a row whose folder is gone
    // keep their copied metadata; the card's download is how the user gets
    // the weights back, so it must stay offered.
    const metadata = {
      model_id: "Qwen/Qwen2.5-7B-Instruct",
      source_repo: "Qwen/Qwen2.5-7B-Instruct-GGUF",
    };
    const keys = installedRepoKeys([
      {
        name: "Nimbus Docs Assistant",
        kb_id: 9,
        is_attached_to_kb: true,
        link: "/data/models/7",
        weights_available: false,
        metadata,
      },
      { name: "Qwen2.5 7B Instruct", link: "/data/models/7", weights_available: false, metadata },
    ]);
    expect(keys.size).toBe(0);
    expect(isInstalledIn(baseCard, keys)).toBe(false);
    expect(isInstalledIn(quantHit, keys)).toBe(false);
  });
});
