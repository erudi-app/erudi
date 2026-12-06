/**
 * System notifications and OS badges: the wiring.
 *
 * The behaviour (quiet rule, coalescing, click, badge) is pinned in
 * `utils/attentionNotifier.test.js` against fakes. main.js and preload.js run
 * in Electron and cannot be imported here, so this file pins the links: the
 * preload bridge, run against a fake `electron`; main.js, read for the
 * handlers, the window events and the Windows AppUserModelID; the packaging
 * config the notifications and the Linux badge depend on.
 */
import { describe, it, expect, vi } from "vitest";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const read = (name) => readFileSync(fileURLToPath(new URL(name, import.meta.url)), "utf8");
const main = read("./main.js");

function runPreload() {
  const exposed = {};
  const listeners = new Map();
  const ipcRenderer = {
    invoke: vi.fn(async () => ({ source: "conversation", key: "7" })),
    send: vi.fn(),
    on: vi.fn((channel, handler) => listeners.set(channel, handler)),
    removeListener: vi.fn((channel) => listeners.delete(channel)),
  };
  const fakeElectron = {
    contextBridge: { exposeInMainWorld: (name, api) => (exposed[name] = api) },
    ipcRenderer,
    webUtils: {},
  };
  const fakeRequire = (id) => {
    if (id === "electron") return fakeElectron;
    throw new Error(`unexpected require(${id})`);
  };
  new Function("require", "console", read("./preload.js"))(fakeRequire, { log: () => {} });
  return { api: exposed.attentionAPI, ipcRenderer, listeners };
}

describe("the attention bridge (preload)", () => {
  it("exposes the five calls the renderer needs and nothing else", () => {
    const { api } = runPreload();
    expect(Object.keys(api).sort()).toEqual(
      ["answerEnded", "onOpen", "setNotificationsEnabled", "setUnseen", "takePendingOpen"].sort()
    );
  });

  it("sends an ended answer with its five fields only", () => {
    const { api, ipcRenderer } = runPreload();
    const payload = {
      target: { source: "conversation", key: "7" },
      title: "Trip",
      excerpt: "Pack light",
      outcome: "answered",
      displayed: false,
      extra: "dropped",
    };
    api.answerEnded(payload);
    const sent = { ...payload };
    delete sent.extra;
    expect(ipcRenderer.send).toHaveBeenCalledWith("attention:answer-ended", sent);
  });

  it("sends the unseen answers and the switch on their channels", async () => {
    const { api, ipcRenderer } = runPreload();
    api.setUnseen([{ source: "conversation", key: "7" }]);
    api.setNotificationsEnabled(false);
    expect(ipcRenderer.send).toHaveBeenCalledWith("attention:set-unseen", [
      { source: "conversation", key: "7" },
    ]);
    expect(ipcRenderer.send).toHaveBeenCalledWith("attention:set-enabled", false);
    expect(await api.takePendingOpen()).toEqual({ source: "conversation", key: "7" });
    expect(ipcRenderer.invoke).toHaveBeenCalledWith("attention:take-pending-open");
  });

  it("hands a click's target to the renderer and removes only its own listener", () => {
    const { api, listeners, ipcRenderer } = runPreload();
    const callback = vi.fn();
    const unsubscribe = api.onOpen(callback);
    const handler = listeners.get("attention-event");
    handler({}, { event: "open", target: { source: "conversation", key: "7" } });
    handler({}, { event: "something-else" });
    expect(callback).toHaveBeenCalledTimes(1);
    expect(callback).toHaveBeenCalledWith({ source: "conversation", key: "7" });
    unsubscribe();
    expect(ipcRenderer.removeListener).toHaveBeenCalledWith("attention-event", handler);
  });
});

describe("the attention wiring (main)", () => {
  it("sets the AppUserModelID of the installer's shortcuts, packaged Windows only", () => {
    expect(main).toMatch(/const WINDOWS_APP_USER_MODEL_ID = "com\.erudi\.app";/);
    expect(main).toMatch(
      /if \(process\.platform === "win32" && app\.isPackaged\) \{\s*app\.setAppUserModelId\(WINDOWS_APP_USER_MODEL_ID\);/
    );
    // Before the app is ready: no toast can go out under another ID.
    expect(main.indexOf("app.setAppUserModelId(")).toBeLessThan(main.indexOf(".whenReady()"));
  });

  it("uses electron-builder's appId, which the NSIS installer writes on its shortcuts", () => {
    const builder = read("../electron-builder.yml");
    expect(builder).toMatch(/^appId: com\.erudi\.app$/m);
  });

  it("builds the notifier on Electron's Notification, the window and the translator", () => {
    expect(main).toMatch(/const attention = createAttentionNotifier\(\{/);
    expect(main).toMatch(/Notification,\n/);
    expect(main).toMatch(/getWindow: \(\) => mainWindow,/);
    expect(main).toMatch(/appName: APP_DISPLAY_NAME,/);
  });

  it.each([
    ["attention:answer-ended", "answerEnded"],
    ["attention:set-unseen", "setUnseen"],
    ["attention:set-enabled", "setEnabled"],
  ])("forwards %s from the app window only", (channel, method) => {
    const handler = main.match(new RegExp(`ipcMain\\.on\\("${channel}",[\\s\\S]*?\\n\\}\\);`));
    expect(handler).not.toBeNull();
    expect(handler[0]).toMatch(/isAppWindowEvent\(event, mainWindow\)/);
    expect(handler[0]).toMatch(new RegExp(`attention\\.${method}\\(`));
  });

  it("hands a pending click to the app window", () => {
    expect(main).toMatch(/ipcMain\.handle\("attention:take-pending-open"/);
  });

  it("tells the notifier when the window gains the focus and when it closes", () => {
    expect(main).toMatch(/mainWindow\.on\("focus", \(\) => attention\.windowFocused\(\)\);/);
    const closed = main.match(/mainWindow\.on\("closed", \(\) => \{[\s\S]*?\n {4}\}\);/);
    expect(closed[0]).toMatch(/attention\.windowClosed\(\);/);
  });
});

describe("the Linux launcher badge (best effort)", () => {
  it("names the .desktop entry Electron reports, so a LauncherEntry count reaches the launcher", () => {
    const pkg = JSON.parse(read("../package.json"));
    expect(pkg.desktopName).toBe("erudi.desktop");
    expect(read("../electron-builder.yml")).toMatch(/^ {2}syncDesktopName: true$/m);
  });
});
