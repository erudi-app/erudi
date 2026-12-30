import { describe, expect, it, vi } from "vitest";
import path from "node:path";
import { createMemoryFolderOpener, createSkillsFolderOpener } from "./openHomeFolder";

const HOME = path.resolve("/home/me/.erudi");
const MEMORY = path.join(HOME, "memory");
const WORKDIR = path.join(HOME, "conversations", "1b4e28ba-2fa1-41d2-883f-0016d3cca427");

const opener = (overrides = {}) => {
  const deps = {
    makeFolder: async () => ({ path: MEMORY }),
    dataLocations: { erudiHome: HOME, platform: process.platform },
    stat: () => ({ isDirectory: () => true }),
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

  it("is a conversation's own when the window names one", async () => {
    const makeFolder = vi.fn(async () => ({ path: path.join(WORKDIR, "notes") }));
    const { deps, open } = opener({ makeFolder });
    expect(await open("7")).toBe(true);
    expect(makeFolder).toHaveBeenCalledWith("?conversation_id=7");
    expect(deps.shell.openPath).toHaveBeenCalledWith(path.join(WORKDIR, "notes"));
  });

  it.each([
    ["another folder", { makeFolder: async () => ({ path: "/etc" }) }],
    [
      "a folder inside it",
      { makeFolder: async () => ({ path: path.join(MEMORY, "..", "skills") }) },
    ],
    ["a conversation's work folder", { makeFolder: async () => ({ path: WORKDIR }) }],
    ["a file", { stat: () => ({ isDirectory: () => false }) }],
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

describe("the skills folder", () => {
  const skills = (target) => {
    const deps = {
      ask: async () => ({ path: target }),
      dataLocations: { erudiHome: HOME, platform: process.platform },
      stat: () => ({ isDirectory: () => true }),
      shell: { openPath: vi.fn(async () => "") },
      logWarn: vi.fn(),
    };
    return { deps, open: createSkillsFolderOpener(deps) };
  };

  it("opens, and no other folder of the home does", async () => {
    const own = skills(path.join(HOME, "skills"));
    expect(await own.open()).toBe(true);
    expect(own.deps.shell.openPath).toHaveBeenCalledWith(path.join(HOME, "skills"));
    for (const target of [MEMORY, HOME, path.join(HOME, "skills", "report")]) {
      const other = skills(target);
      expect(await other.open()).toBe(false);
      expect(other.deps.shell.openPath).not.toHaveBeenCalled();
    }
  });
});
