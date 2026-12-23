import { afterEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { keepForRelaunch, keptFromFirstLaunch, onLaunch } from "./relaunch";

const roots = [];
afterEach(() => {
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

function dataRoot() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "erudi-e2e-relaunch-"));
  roots.push(root);
  return root;
}

describe("what a first launch keeps for the second", () => {
  it("is read back by name from the data root", () => {
    const root = dataRoot();
    keepForRelaunch(root, "persistence", { conversationId: 7, rows: [1, 2] });
    keepForRelaunch(root, "settings", { language: "fr" });
    expect(keptFromFirstLaunch(root, "persistence")).toEqual({ conversationId: 7, rows: [1, 2] });
    expect(keptFromFirstLaunch(root, "settings")).toEqual({ language: "fr" });
    expect(fs.existsSync(path.join(root, "e2e-relaunch", "persistence.json"))).toBe(true);
  });

  it("fails naming the first launch when it kept nothing", () => {
    expect(() => keptFromFirstLaunch(dataRoot(), "persistence")).toThrow(
      /first launch kept no "persistence"/
    );
  });

  it("refuses a name that is not a plain word", () => {
    expect(() => keepForRelaunch(dataRoot(), "../x", {})).toThrow(/name/);
  });
});

describe("onLaunch", () => {
  it("declares a block only on its own launch", () => {
    const ran = [];
    onLaunch({ launch: 1, launches: 2 }, 1, () => ran.push("first"));
    onLaunch({ launch: 1, launches: 2 }, 2, () => ran.push("second"));
    onLaunch({ launch: 2, launches: 2 }, 2, () => ran.push("second"));
    expect(ran).toEqual(["first", "second"]);
  });

  it("refuses a launch the group does not have", () => {
    expect(() => onLaunch({ launch: 1, launches: 1 }, 2, () => {})).toThrow(
      /launch 2 in a group of launches: 1/
    );
  });
});
