import { describe, expect, it } from "vitest";
import path from "node:path";
import { testMatchFor } from "./groups";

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
