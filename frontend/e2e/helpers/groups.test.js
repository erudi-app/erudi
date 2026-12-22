import { describe, expect, it } from "vitest";
import path from "node:path";
import { DEFAULT_GLOBAL_TIMEOUT_MS, globalTimeoutFor, testMatchFor } from "./groups";

const E2E = path.join("/repo", "frontend", "e2e");
const MANIFEST = {
  groups: {
    "fresh-install": { description: "d", specs: ["boot.spec.js"] },
    chat: { description: "d", specs: ["chat.spec.js", "chat/queue.spec.js"] },
  },
};

const matches = (patterns, file) => patterns.some((p) => p.test(file));

describe("testMatchFor", () => {
  it("runs exactly the specs of the group the launcher names", () => {
    const patterns = testMatchFor(MANIFEST, "chat", E2E);
    expect(matches(patterns, path.join(E2E, "chat.spec.js"))).toBe(true);
    expect(matches(patterns, path.join(E2E, "chat", "queue.spec.js"))).toBe(true);
    expect(matches(patterns, path.join(E2E, "boot.spec.js"))).toBe(false);
    // A name is a path under e2e/, never a suffix of another.
    expect(matches(patterns, path.join(E2E, "other", "chat.spec.js"))).toBe(false);
    expect(matches(patterns, path.join(E2E, "xchat.spec.js"))).toBe(false);
  });

  it("runs every spec when no group is named (a local run)", () => {
    expect(testMatchFor(MANIFEST, undefined, E2E)).toBe("**/*.spec.js");
    expect(testMatchFor(MANIFEST, "", E2E)).toBe("**/*.spec.js");
  });

  it("refuses a group the manifest does not have", () => {
    expect(() => testMatchFor(MANIFEST, "arena", E2E)).toThrow(/arena/);
  });
});

describe("globalTimeoutFor", () => {
  it("takes the global timeout the runner computed from the group's budget", () => {
    expect(globalTimeoutFor({ ERUDI_E2E_GLOBAL_TIMEOUT_MS: "270000" })).toBe(270000);
  });

  it("keeps a bound of its own on a run without the runner", () => {
    expect(globalTimeoutFor({})).toBe(DEFAULT_GLOBAL_TIMEOUT_MS);
  });

  it("refuses a value that is not a whole positive number of milliseconds", () => {
    for (const value of ["", "0", "-5", "1.5", "soon"]) {
      expect(() => globalTimeoutFor({ ERUDI_E2E_GLOBAL_TIMEOUT_MS: value })).toThrow(
        /ERUDI_E2E_GLOBAL_TIMEOUT_MS/
      );
    }
  });
});
