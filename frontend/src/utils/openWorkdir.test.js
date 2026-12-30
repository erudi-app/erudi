import { describe, expect, it, vi } from "vitest";
import { createWorkdirOpener } from "./openWorkdir";

// "Open the folder" (#541): main reads the path itself; the window only names
// a conversation.
const folder = { isDirectory: () => true, isSymbolicLink: () => false };

function opener({ workdir, stat = folder, own = false, platform = "win32" } = {}) {
  const deps = {
    readWorkdir: vi.fn(async () => workdir),
    isOwnWorkdir: () => own,
    lstat: vi.fn(() => stat),
    shell: { openPath: vi.fn(async () => ""), showItemInFolder: vi.fn() },
    platform,
    logWarn: vi.fn(),
  };
  return { open: createWorkdirOpener(deps), ...deps };
}

const chosen = (path) => ({ path, exists: true, chosen: true });

describe("opening a conversation's folder", () => {
  it("opens the folder the user chose", async () => {
    const o = opener({ workdir: chosen("/Users/u/Rapport-Q4") });
    expect(await o.open(7)).toEqual({ opened: true, chosen: true });
    expect(o.readWorkdir).toHaveBeenCalledWith(7);
    expect(o.shell.openPath).toHaveBeenCalledWith("/Users/u/Rapport-Q4");
  });

  it("takes no path from the window", async () => {
    const o = opener({ workdir: chosen("/x") });
    for (const said of ["/Applications/Calculator.app", "7", -1, null, { id: 7 }]) {
      expect((await o.open(said)).opened).toBe(false);
    }
    expect(o.readWorkdir).not.toHaveBeenCalled();
  });

  it("opens an unchosen folder only inside the agent's home", async () => {
    const workdir = { path: "/etc", exists: true, chosen: false };
    expect((await opener({ workdir }).open(1)).opened).toBe(false);
    expect((await opener({ workdir, own: true }).open(1)).opened).toBe(true);
  });

  it("never opens a file, a link, or what is gone", async () => {
    const file = { isDirectory: () => false, isSymbolicLink: () => false };
    const link = { isDirectory: () => true, isSymbolicLink: () => true };
    for (const stat of [file, link]) {
      const o = opener({ workdir: chosen("/a"), stat });
      expect(await o.open(1)).toEqual({ opened: false, chosen: true });
      expect(o.shell.openPath).not.toHaveBeenCalled();
    }
    const gone = opener({ workdir: { path: "/a", exists: false, chosen: true } });
    expect(await gone.open(1)).toEqual({ opened: false, chosen: true });
  });

  it("shows a macOS bundle instead of running it", async () => {
    const o = opener({ workdir: chosen("/Users/u/Tool.app"), platform: "darwin" });
    expect((await o.open(1)).opened).toBe(true);
    expect(o.shell.openPath).not.toHaveBeenCalled();
    expect(o.shell.showItemInFolder).toHaveBeenCalledWith("/Users/u/Tool.app");
  });

  it("says a backend that does not answer opened nothing", async () => {
    const o = opener({});
    o.readWorkdir.mockRejectedValue(new Error("HTTP 404"));
    expect((await o.open(1)).opened).toBe(false);
    expect(o.logWarn).toHaveBeenCalled();
  });
});
