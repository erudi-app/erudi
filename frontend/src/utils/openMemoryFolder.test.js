import { describe, expect, it, vi } from "vitest";
import path from "node:path";
import { createMemoryFolderOpener } from "./openMemoryFolder";

const HOME = path.resolve("/home/me/.erudi");
const MEMORY = path.join(HOME, "memory");
const folder = { isDirectory: () => true, isSymbolicLink: () => false };

const opener = (overrides = {}) => {
  const deps = {
    makeFolder: async () => ({ path: MEMORY }),
    erudiHome: HOME,
    lstat: () => folder,
    shell: { openPath: vi.fn(async () => "") },
    logWarn: vi.fn(),
    ...overrides,
  };
  return { deps, open: createMemoryFolderOpener(deps) };
};

describe("the memory's folder", () => {
  it("opens once the backend made it", async () => {
    const { deps, open } = opener();
    expect(await open()).toBe(true);
    expect(deps.shell.openPath).toHaveBeenCalledWith(MEMORY);
  });

  it.each([
    ["another folder", { makeFolder: async () => ({ path: "/etc" }) }],
    [
      "a folder inside it",
      { makeFolder: async () => ({ path: path.join(MEMORY, "..", "skills") }) },
    ],
    ["a link", { lstat: () => ({ isDirectory: () => false, isSymbolicLink: () => true }) }],
    [
      "no answer",
      {
        makeFolder: async () => {
          throw new Error("HTTP 500");
        },
      },
    ],
  ])("never opens %s", async (_name, overrides) => {
    const { deps, open } = opener(overrides);
    expect(await open()).toBe(false);
    expect(deps.shell.openPath).not.toHaveBeenCalled();
    expect(deps.logWarn).toHaveBeenCalledOnce();
  });
});
