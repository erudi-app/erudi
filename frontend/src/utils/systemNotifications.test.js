import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";

const { logMock } = vi.hoisted(() => ({
  logMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
}));
vi.mock("./logger", () => ({ createLogger: () => logMock, log: logMock }));

import { notifySystemNotifications, syncSystemNotificationsWithMain } from "./systemNotifications";

// The "System notifications" switch lives in the user settings, which only the
// renderer reads; the main process shows the notifications, so the renderer
// hands it the switch at launch and on every change.

let setNotificationsEnabled;
beforeEach(() => {
  setNotificationsEnabled = vi.fn();
  globalThis.window = { attentionAPI: { setNotificationsEnabled } };
  vi.clearAllMocks();
});
afterEach(() => {
  delete globalThis.window;
});

describe("the System notifications switch, handed to main", () => {
  it("sends the persisted value at launch", async () => {
    // false: true is main's own default, so only an off switch changes anything.
    const client = { get: vi.fn(async () => ({ system_notifications_enabled: false })) };
    await syncSystemNotificationsWithMain(client);
    expect(client.get).toHaveBeenCalledWith("/user_settings/");
    expect(setNotificationsEnabled).toHaveBeenCalledWith(false);
  });

  it("sends nothing when the settings cannot be read (main keeps its default, on)", async () => {
    const client = {
      get: vi.fn(async () => {
        throw new Error("offline");
      }),
    };
    await syncSystemNotificationsWithMain(client);
    expect(setNotificationsEnabled).not.toHaveBeenCalled();
    expect(logMock.warn).toHaveBeenCalledTimes(1);
  });

  it("sends nothing for a value that is not a boolean", async () => {
    const client = { get: vi.fn(async () => ({})) };
    await syncSystemNotificationsWithMain(client);
    expect(setNotificationsEnabled).not.toHaveBeenCalled();
  });

  it("sends a change at once", () => {
    notifySystemNotifications(false);
    expect(setNotificationsEnabled).toHaveBeenCalledWith(false);
  });

  it("does nothing without the bridge", () => {
    delete globalThis.window.attentionAPI;
    expect(() => notifySystemNotifications(true)).not.toThrow();
  });
});
