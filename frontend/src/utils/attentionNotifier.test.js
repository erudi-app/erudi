import { describe, it, expect, vi, beforeEach } from "vitest";
import {
  COALESCE_WINDOW_MS,
  NOTIFICATION_GROUP,
  SUMMARY_NOTIFICATION_ID,
  createAttentionNotifier,
  notificationIdFor,
} from "./attentionNotifier";
import { createMainTranslator } from "../i18n/mainTranslator";

// The main-process half of "an answer ended out of sight": the system
// notification, its click, and the OS badge. The renderer says what ended and
// whether its page shows it; main owns the window state and the OS surfaces.
// Everything Electron is injected, so these run against fakes.

function fakeNotificationClass({ supported = true } = {}) {
  const instances = [];
  class FakeNotification {
    constructor(options) {
      this.options = options;
      this.handlers = {};
      this.shown = false;
      this.closed = false;
      instances.push(this);
    }

    on(event, handler) {
      this.handlers[event] = handler;
      return this;
    }

    show() {
      this.shown = true;
    }

    close() {
      this.closed = true;
    }

    emit(event, ...args) {
      this.handlers[event]?.({}, ...args);
    }
  }
  FakeNotification.isSupported = vi.fn(() => supported);
  FakeNotification.remove = vi.fn();
  return { FakeNotification, instances };
}

function fakeWindow({ focused = true, visible = true, minimized = false } = {}) {
  const state = { focused, visible, minimized, destroyed: false };
  return {
    state,
    isDestroyed: () => state.destroyed,
    isVisible: () => state.visible,
    isMinimized: () => state.minimized,
    isFocused: () => state.focused,
    restore: vi.fn(() => {
      state.minimized = false;
    }),
    show: vi.fn(),
    focus: vi.fn(),
    setOverlayIcon: vi.fn(),
    webContents: { send: vi.fn() },
  };
}

let clock;
function setup({
  platform = "darwin",
  supported = true,
  win = fakeWindow(),
  language = "en",
} = {}) {
  const { FakeNotification, instances } = fakeNotificationClass({ supported });
  const translator = createMainTranslator(language);
  const app = { setBadgeCount: vi.fn(() => true), focus: vi.fn() };
  const deps = {
    Notification: FakeNotification,
    app,
    getWindow: vi.fn(() => win),
    openWindow: vi.fn(),
    platform,
    t: (key, vars) => translator.t(key, vars),
    appName: "Erudi",
    overlayIcon: vi.fn(() => "dot-image"),
    logWarn: vi.fn(),
    now: () => clock,
  };
  const notifier = createAttentionNotifier(deps);
  const live = () => instances.filter((n) => n.shown && !n.closed);
  return { notifier, deps, app, win, instances, live, Notification: FakeNotification };
}

const conversation = (key) => ({ source: "conversation", key });
const ended = (key, extra = {}) => ({
  target: conversation(key),
  title: `Conversation ${key}`,
  excerpt: `The beginning of answer ${key}…`,
  outcome: "answered",
  displayed: false,
  ...extra,
});

beforeEach(() => {
  clock = 1_000_000;
});

describe("when a notification shows (the quiet rule)", () => {
  it("stays quiet for the conversation displayed in the focused window", () => {
    const { notifier, instances } = setup();
    expect(notifier.answerEnded(ended("7", { displayed: true }))).toBe("quiet");
    expect(instances).toHaveLength(0);
  });

  it.each([
    ["the window is not focused", { focused: false }],
    ["the window is minimized", { minimized: true }],
    ["the window is hidden", { visible: false }],
  ])("notifies for the displayed conversation when %s", (_label, windowState) => {
    const { notifier, live } = setup({ win: fakeWindow(windowState) });
    expect(notifier.answerEnded(ended("7", { displayed: true }))).toBe("shown");
    expect(live()).toHaveLength(1);
  });

  it("notifies for another conversation or page while the window is focused", () => {
    const { notifier, live } = setup();
    expect(notifier.answerEnded(ended("7"))).toBe("shown");
    expect(live()).toHaveLength(1);
  });

  it("notifies when the window is gone", () => {
    const win = fakeWindow();
    win.state.destroyed = true;
    const { notifier, live } = setup({ win });
    expect(notifier.answerEnded(ended("7", { displayed: true }))).toBe("shown");
    expect(live()).toHaveLength(1);
  });

  it("shows nothing for an answer the user stopped (only answered and failed are announced)", () => {
    const { notifier, instances } = setup();
    expect(notifier.answerEnded(ended("7", { outcome: "stopped" }))).toBe("invalid");
    expect(instances).toHaveLength(0);
  });

  it("shows nothing when the switch is off, and again once it is back on", () => {
    const { notifier, instances, live } = setup();
    notifier.setEnabled(false);
    expect(notifier.answerEnded(ended("7"))).toBe("disabled");
    expect(instances).toHaveLength(0);
    notifier.setEnabled(true);
    expect(notifier.answerEnded(ended("8"))).toBe("shown");
    expect(live()).toHaveLength(1);
  });

  it("ignores a switch value that is not a boolean", () => {
    const { notifier } = setup();
    notifier.setEnabled("no");
    expect(notifier.answerEnded(ended("7"))).toBe("shown");
  });

  it("shows nothing where the system has no notifications", () => {
    const { notifier, instances } = setup({ supported: false });
    expect(notifier.answerEnded(ended("7"))).toBe("unsupported");
    expect(instances).toHaveLength(0);
  });

  it.each([
    ["no payload", null],
    ["an unknown source shape", { ...ended("7"), target: { source: "Conversation!", key: "7" } }],
    ["a key that is not an id", { ...ended("7"), target: conversation("../7") }],
    ["a key too long for a toast tag", { ...ended("7"), target: conversation("x".repeat(41)) }],
    ["a displayed flag that is not a boolean", { ...ended("7"), displayed: "yes" }],
  ])("refuses %s", (_label, payload) => {
    const { notifier, instances, deps } = setup();
    expect(notifier.answerEnded(payload)).toBe("invalid");
    expect(instances).toHaveLength(0);
    expect(deps.logWarn).toHaveBeenCalledTimes(1);
  });
});

describe("what a notification says", () => {
  it("names the conversation and quotes the beginning of the answer", () => {
    const { notifier, instances } = setup();
    notifier.answerEnded(ended("7"));
    expect(instances[0].options).toMatchObject({
      id: notificationIdFor("conversation:7"),
      groupId: NOTIFICATION_GROUP,
      title: "Conversation 7",
      body: "The beginning of answer 7…",
    });
  });

  it("says the answer failed, without the error, on a failure", () => {
    const { notifier, instances } = setup();
    notifier.answerEnded(ended("7", { outcome: "failed", excerpt: "[ERROR] engine crashed" }));
    expect(instances[0].options.body).toBe("The answer failed");
  });

  it("falls back to the app name and a generic body", () => {
    const { notifier, instances } = setup();
    notifier.answerEnded(ended("7", { title: "  ", excerpt: null }));
    expect(instances[0].options.title).toBe("Erudi");
    expect(instances[0].options.body).toBe("Your answer is ready");
  });

  it("keeps the title on one short line", () => {
    const { notifier, instances } = setup();
    notifier.answerEnded(ended("7", { title: `A\nvery ${"long ".repeat(40)}title` }));
    const { title } = instances[0].options;
    expect(title.startsWith("A very long")).toBe(true);
    expect(title).not.toMatch(/\n/);
    expect(title.length).toBeLessThanOrEqual(80);
    expect(title.endsWith("…")).toBe(true);
  });

  it("says Erudi waits for the user's approval, never in a summary", () => {
    const { notifier, instances, live } = setup({ language: "fr" });
    notifier.answerEnded(ended("1"));
    notifier.answerEnded(ended("2"));
    expect(notifier.answerEnded(ended("3", { outcome: "approval", excerpt: null }))).toBe("shown");
    expect(instances.at(-1).options).toMatchObject({
      id: notificationIdFor("conversation:3"),
      title: "Conversation 3",
      body: "Erudi attend votre accord",
    });
    expect(live()).toHaveLength(3);
  });

  it("stays quiet for a card on the conversation displayed in the focused window", () => {
    const { notifier, instances } = setup();
    expect(notifier.answerEnded(ended("7", { outcome: "approval", displayed: true }))).toBe(
      "quiet"
    );
    expect(instances).toHaveLength(0);
  });

  it("writes in the interface language", () => {
    const { notifier, instances } = setup({ language: "fr" });
    notifier.answerEnded(ended("7", { outcome: "failed" }));
    notifier.answerEnded(ended("8", { excerpt: "" }));
    expect(instances[0].options.body).toBe("La réponse a échoué");
    expect(instances[1].options.body).toBe("Votre réponse est prête");
  });
});

describe("one notification per answer, one summary for a burst", () => {
  it("replaces a conversation's notification with its next one", () => {
    const { notifier, instances, live } = setup();
    notifier.answerEnded(ended("7"));
    clock += 60_000;
    notifier.answerEnded(ended("7", { excerpt: "Second" }));
    expect(instances[0].closed).toBe(true);
    expect(live()).toHaveLength(1);
    expect(live()[0].options.body).toBe("Second");
  });

  it("replaces three answers ended within ten seconds by one summary", () => {
    const { notifier, instances, live } = setup();
    expect(notifier.answerEnded(ended("1"))).toBe("shown");
    clock += 4_000;
    expect(notifier.answerEnded(ended("2"))).toBe("shown");
    clock += 4_000;
    expect(notifier.answerEnded(ended("3"))).toBe("summarized");
    expect(instances[0].closed).toBe(true);
    expect(instances[1].closed).toBe(true);
    expect(live()).toHaveLength(1);
    expect(live()[0].options).toMatchObject({
      id: SUMMARY_NOTIFICATION_ID,
      title: "3 answers are ready",
    });
  });

  it("counts a fourth answer into the summary it replaces", () => {
    const { notifier, live } = setup();
    ["1", "2", "3"].forEach((key) => notifier.answerEnded(ended(key)));
    clock += 2_000;
    expect(notifier.answerEnded(ended("4"))).toBe("summarized");
    expect(live()).toHaveLength(1);
    expect(live()[0].options.title).toBe("4 answers are ready");
  });

  it("counts a conversation once in a burst", () => {
    const { notifier, live } = setup();
    notifier.answerEnded(ended("1"));
    notifier.answerEnded(ended("1"));
    notifier.answerEnded(ended("2"));
    expect(live()).toHaveLength(2);
  });

  it("does not summarize answers spread over more than ten seconds", () => {
    const { notifier, live } = setup();
    notifier.answerEnded(ended("1"));
    clock += COALESCE_WINDOW_MS;
    notifier.answerEnded(ended("2"));
    clock += 1_000;
    expect(notifier.answerEnded(ended("3"))).toBe("shown");
    expect(live().map((n) => n.options.title)).toEqual([
      "Conversation 1",
      "Conversation 2",
      "Conversation 3",
    ]);
  });

  it("opens the most recent answer from the summary", () => {
    const { notifier, live, win } = setup();
    ["1", "2", "3"].forEach((key) => notifier.answerEnded(ended(key)));
    live()[0].emit("click");
    expect(win.webContents.send).toHaveBeenCalledWith("attention-event", { event: "open" });
    expect(notifier.takePendingOpen()).toEqual(conversation("3"));
  });

  // The A, B, C, D example: the summary counts every answer it announced that
  // is still waiting, not only the last ten seconds of them.
  it("keeps counting the answers of the summary it replaces (A, B, C, then D)", () => {
    const { notifier, live } = setup();
    notifier.setUnseen(["A", "B", "C"].map(conversation));
    notifier.answerEnded(ended("A"));
    clock += 4_000;
    notifier.answerEnded(ended("B"));
    clock += 4_000;
    expect(notifier.answerEnded(ended("C"))).toBe("summarized");
    clock += 5_000; // A ended 13 s ago, outside the window, and is still unseen.
    notifier.setUnseen(["A", "B", "C", "D"].map(conversation));
    expect(notifier.answerEnded(ended("D"))).toBe("summarized");
    expect(live()).toHaveLength(1);
    expect(live()[0].options.title).toBe("4 answers are ready");
  });

  it("drops from the count an answer seen in the meantime", () => {
    const { notifier, live } = setup();
    notifier.setUnseen(["A", "B", "C"].map(conversation));
    ["A", "B", "C"].forEach((key) => notifier.answerEnded(ended(key)));
    clock += 5_000;
    notifier.setUnseen(["B", "C", "D"].map(conversation)); // A was opened.
    expect(notifier.answerEnded(ended("D"))).toBe("summarized");
    expect(live()[0].options.title).toBe("3 answers are ready");
  });

  it("does not count an answer already seen when the burst starts", () => {
    const { notifier, live } = setup();
    notifier.setUnseen(["A"].map(conversation));
    notifier.answerEnded(ended("A"));
    notifier.setUnseen([]); // A was opened: its notification is withdrawn.
    notifier.setUnseen(["B", "C"].map(conversation));
    notifier.answerEnded(ended("B"));
    expect(notifier.answerEnded(ended("C"))).toBe("shown");
    expect(live()).toHaveLength(2);
  });

  it("never calls a failure ready: a burst with failures says how many failed", () => {
    const { notifier, live } = setup();
    notifier.answerEnded(ended("A"));
    notifier.answerEnded(ended("B", { outcome: "failed" }));
    notifier.answerEnded(ended("C"));
    expect(live()[0].options).toMatchObject({
      title: "3 answers have ended",
      body: "Failed: 1. Click to open the most recent one.",
    });
  });

  it("starts afresh once the summary's answers were seen", () => {
    const { notifier, live } = setup();
    notifier.setUnseen(["A", "B", "C"].map(conversation));
    ["A", "B", "C"].forEach((key) => notifier.answerEnded(ended(key)));
    notifier.setUnseen([]);
    clock += 2_000;
    notifier.setUnseen(["D"].map(conversation));
    expect(notifier.answerEnded(ended("D"))).toBe("shown");
    expect(live().map((n) => n.options.title)).toEqual(["Conversation D"]);
  });

  it("keeps every shown notification referenced until it is closed", () => {
    // A Notification held by nothing can be collected, and its click is lost.
    const { notifier, live } = setup();
    notifier.answerEnded(ended("1"));
    notifier.answerEnded(ended("2"));
    expect(notifier.liveNotificationCount()).toBe(live().length);
  });
});

describe("a click on a notification", () => {
  it("brings the window to the front on that conversation (macOS steals focus)", () => {
    const win = fakeWindow({ focused: false, minimized: true });
    const { notifier, instances, app } = setup({ win });
    notifier.answerEnded(ended("7"));
    instances[0].emit("click");
    expect(win.restore).toHaveBeenCalled();
    expect(win.show).toHaveBeenCalled();
    expect(win.focus).toHaveBeenCalled();
    expect(app.focus).toHaveBeenCalledWith({ steal: true });
    // The target waits in main: the page takes it when told, or when its
    // bridge mounts (a click during the loading screen is not lost).
    expect(win.webContents.send).toHaveBeenCalledWith("attention-event", { event: "open" });
    expect(notifier.takePendingOpen()).toEqual(conversation("7"));
    expect(notifier.takePendingOpen()).toBe(null);
  });

  it("keeps the target of a click for a page that is not listening yet", () => {
    const { notifier, instances } = setup();
    notifier.answerEnded(ended("7"));
    notifier.answerEnded(ended("8"));
    instances[0].emit("click");
    instances[1].emit("click");
    // The latest click wins.
    expect(notifier.takePendingOpen()).toEqual(conversation("8"));
  });

  it("does not restore a window that is not minimized, nor steal focus off macOS", () => {
    const win = fakeWindow({ focused: false });
    const { notifier, instances, app } = setup({ win, platform: "win32" });
    notifier.answerEnded(ended("7"));
    instances[0].emit("click");
    expect(win.restore).not.toHaveBeenCalled();
    expect(win.focus).toHaveBeenCalled();
    expect(app.focus).not.toHaveBeenCalled();
  });

  it("opens a new window when the window was closed, and hands it the conversation once", () => {
    const win = fakeWindow();
    win.state.destroyed = true;
    const { notifier, instances, deps } = setup({ win });
    notifier.answerEnded(ended("7"));
    instances[0].emit("click");
    expect(deps.openWindow).toHaveBeenCalledTimes(1);
    expect(notifier.takePendingOpen()).toEqual(conversation("7"));
    expect(notifier.takePendingOpen()).toBe(null);
  });

  it("logs a notification the system refused once, at WARNING", () => {
    const { notifier, instances, deps } = setup();
    notifier.answerEnded(ended("7"));
    notifier.answerEnded(ended("8"));
    instances[0].emit("failed", "not authorized");
    instances[1].emit("failed", "not authorized");
    expect(deps.logWarn).toHaveBeenCalledTimes(1);
    expect(deps.logWarn.mock.calls[0][0]).toMatch(/not authorized/);
    // The title is the user's content: never in a log line.
    expect(deps.logWarn.mock.calls[0][0]).not.toMatch(/Conversation 7/);
  });
});

describe("withdrawing what has been seen", () => {
  it("closes a conversation's notification once it is no longer unseen", () => {
    const { notifier, instances, Notification } = setup();
    notifier.setUnseen([conversation("7")]);
    notifier.answerEnded(ended("7"));
    notifier.setUnseen([]);
    expect(instances[0].closed).toBe(true);
    expect(Notification.remove).toHaveBeenCalledWith(notificationIdFor("conversation:7"));
  });

  it("closes the notification of a displayed conversation when the window comes back", () => {
    const win = fakeWindow({ focused: false });
    const { notifier, instances } = setup({ win });
    notifier.answerEnded(ended("7", { displayed: true }));
    win.state.focused = true;
    notifier.windowFocused();
    expect(instances[0].closed).toBe(true);
  });

  it("keeps the notification of a conversation still unseen when the window comes back", () => {
    const win = fakeWindow({ focused: false });
    const { notifier, instances } = setup({ win });
    notifier.setUnseen([conversation("7")]);
    notifier.answerEnded(ended("7"));
    win.state.focused = true;
    notifier.windowFocused();
    expect(instances[0].closed).toBe(false);
  });

  it("closes the summary once every answer in it was seen", () => {
    const { notifier, live } = setup();
    notifier.setUnseen(["1", "2", "3"].map(conversation));
    ["1", "2", "3"].forEach((key) => notifier.answerEnded(ended(key)));
    notifier.setUnseen(["1"].map(conversation));
    expect(live()).toHaveLength(1);
    notifier.setUnseen([]);
    expect(live()).toHaveLength(0);
  });
});

describe("the OS badge", () => {
  it("counts the unseen answers on the macOS Dock and clears at zero", () => {
    const { notifier, app } = setup({ platform: "darwin" });
    notifier.setUnseen([conversation("1"), conversation("2"), { source: "arena", key: "arena" }]);
    expect(app.setBadgeCount).toHaveBeenLastCalledWith(3);
    notifier.setUnseen([conversation("2")]);
    expect(app.setBadgeCount).toHaveBeenLastCalledWith(1);
    notifier.setUnseen([]);
    expect(app.setBadgeCount).toHaveBeenLastCalledWith(0);
  });

  it("counts the badge whatever the notification switch says", () => {
    const { notifier, app } = setup({ platform: "darwin" });
    notifier.setEnabled(false);
    notifier.setUnseen([conversation("1")]);
    expect(app.setBadgeCount).toHaveBeenLastCalledWith(1);
  });

  it("asks a Linux launcher for the count too (best effort)", () => {
    const { notifier, app } = setup({ platform: "linux" });
    notifier.setUnseen([conversation("1")]);
    expect(app.setBadgeCount).toHaveBeenLastCalledWith(1);
  });

  it("puts a dot on the Windows taskbar button while answers are unseen", () => {
    const { notifier, app, win } = setup({ platform: "win32" });
    notifier.setUnseen([conversation("1"), conversation("2")]);
    expect(win.setOverlayIcon).toHaveBeenLastCalledWith("dot-image", "Unseen answers: 2");
    notifier.setUnseen([]);
    expect(win.setOverlayIcon).toHaveBeenLastCalledWith(null, "");
    expect(app.setBadgeCount).not.toHaveBeenCalled();
  });

  it("does not touch the badge when the count did not change", () => {
    const { notifier, app } = setup();
    notifier.setUnseen([conversation("1")]);
    notifier.setUnseen([conversation("1")]);
    expect(app.setBadgeCount).toHaveBeenCalledTimes(1);
  });

  it("ignores malformed entries and a list that is not one", () => {
    const { notifier, app } = setup();
    notifier.setUnseen("7");
    expect(app.setBadgeCount).not.toHaveBeenCalled();
    notifier.setUnseen([conversation("1"), { source: "conversation", key: "a/b" }, null]);
    expect(app.setBadgeCount).toHaveBeenLastCalledWith(1);
  });

  it("clears the count when the window closes (its page and what it had seen are gone)", () => {
    const { notifier, app, live } = setup({ platform: "darwin" });
    notifier.setUnseen([conversation("1")]);
    notifier.answerEnded(ended("1"));
    notifier.windowClosed();
    expect(app.setBadgeCount).toHaveBeenLastCalledWith(0);
    // The notification stays: clicking it opens a new window on that conversation.
    expect(live()).toHaveLength(1);
  });
});
