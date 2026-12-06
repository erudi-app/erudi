import { describe, it, expect, vi } from "vitest";
import { connectAttention } from "./attentionBridge";

// The renderer half of the system notifications and OS badges: every source
// of answers (the conversations' turn store, the Arena's) reports through one
// bridge to the main process, and a click on a notification comes back here
// to open the answer's page.

function fakeSource(name, { displayed = () => false } = {}) {
  const changeListeners = new Set();
  const endListeners = new Set();
  let unseen = [];
  return {
    source: name,
    subscribe: vi.fn((listener) => {
      changeListeners.add(listener);
      return () => changeListeners.delete(listener);
    }),
    unseenKeys: () => unseen,
    isDisplayed: vi.fn(displayed),
    pathFor: (key) => `/${name}/${key}`,
    onAnswerEnded: vi.fn((listener) => {
      endListeners.add(listener);
      return () => endListeners.delete(listener);
    }),
    // Test controls.
    setUnseen(keys) {
      unseen = keys;
      changeListeners.forEach((listener) => listener());
    },
    end(answer) {
      endListeners.forEach((listener) => listener(answer));
    },
    listenerCount: () => changeListeners.size + endListeners.size,
  };
}

// Main's side of a click: it keeps the target and says "open"; the page takes it.
function fakeApi({ pending = null } = {}) {
  let openListener = null;
  let pendingTarget = pending;
  return {
    answerEnded: vi.fn(),
    setUnseen: vi.fn(),
    takePendingOpen: vi.fn(async () => {
      const target = pendingTarget;
      pendingTarget = null;
      return target;
    }),
    onOpen: vi.fn((listener) => {
      openListener = listener;
      return () => {
        openListener = null;
      };
    }),
    click: (target) => {
      pendingTarget = target;
      openListener?.();
    },
    hasOpenListener: () => openListener !== null,
  };
}

function connect({
  sources = [fakeSource("conversation")],
  api = fakeApi(),
  attended = true,
} = {}) {
  const navigate = vi.fn();
  const disconnect = connectAttention({
    sources,
    api,
    navigate,
    isDocumentAttended: () => attended,
    log: { warn: vi.fn() },
  });
  return { sources, api, navigate, disconnect };
}

describe("the unseen answers (the OS badge)", () => {
  it("pushes the unseen answers at connect and on every change, once per change", () => {
    const { sources, api } = connect();
    expect(api.setUnseen).toHaveBeenLastCalledWith([]);
    sources[0].setUnseen(["7", "9"]);
    expect(api.setUnseen).toHaveBeenLastCalledWith([
      { source: "conversation", key: "7" },
      { source: "conversation", key: "9" },
    ]);
    sources[0].setUnseen(["7", "9"]);
    expect(api.setUnseen).toHaveBeenCalledTimes(2);
  });

  it("counts every source together (the Arena plugs in as one more source)", () => {
    const conversations = fakeSource("conversation");
    const arena = fakeSource("arena");
    const { api } = connect({ sources: [conversations, arena] });
    conversations.setUnseen(["7"]);
    arena.setUnseen(["arena"]);
    expect(api.setUnseen).toHaveBeenLastCalledWith([
      { source: "conversation", key: "7" },
      { source: "arena", key: "arena" },
    ]);
  });
});

describe("an answer that ended", () => {
  const answer = { key: "7", title: "Trip", excerpt: "Pack light…", outcome: "answered" };

  it("is handed to main with whether its page is displayed", () => {
    const source = fakeSource("conversation", { displayed: (key) => key === "7" });
    const { api } = connect({ sources: [source] });
    source.end(answer);
    expect(api.answerEnded).toHaveBeenCalledWith({
      target: { source: "conversation", key: "7" },
      title: "Trip",
      excerpt: "Pack light…",
      outcome: "answered",
      displayed: true,
    });
  });

  it("is not displayed on another page", () => {
    const source = fakeSource("conversation", { displayed: () => false });
    const { api } = connect({ sources: [source] });
    source.end({ ...answer, outcome: "failed", excerpt: null });
    expect(api.answerEnded).toHaveBeenCalledWith(
      expect.objectContaining({ displayed: false, outcome: "failed", excerpt: null })
    );
  });

  it("is not displayed when the window is hidden or unfocused, even on its page", () => {
    const source = fakeSource("conversation", { displayed: () => true });
    const { api } = connect({ sources: [source], attended: false });
    source.end(answer);
    expect(api.answerEnded).toHaveBeenCalledWith(expect.objectContaining({ displayed: false }));
  });
});

describe("a click on a notification", () => {
  it("opens the answer's page, taking the target once", async () => {
    const { api, navigate } = connect();
    await vi.waitFor(() => expect(api.takePendingOpen).toHaveBeenCalledTimes(1));
    api.click({ source: "conversation", key: "7" });
    await vi.waitFor(() => expect(navigate).toHaveBeenCalledWith("/conversation/7"));
    expect(navigate).toHaveBeenCalledTimes(1);
  });

  it("opens nothing for a source it does not know", async () => {
    const { api, navigate } = connect();
    api.click({ source: "unknown", key: "7" });
    api.click(null);
    await vi.waitFor(() => expect(api.takePendingOpen).toHaveBeenCalledTimes(3));
    expect(navigate).not.toHaveBeenCalled();
  });

  it("opens the page a click asked for while no bridge listened (loading screen, new window)", async () => {
    const api = fakeApi({ pending: { source: "conversation", key: "4" } });
    const { navigate } = connect({ api });
    await vi.waitFor(() => expect(navigate).toHaveBeenCalledWith("/conversation/4"));
  });

  it("opens nothing once disconnected", async () => {
    const api = fakeApi();
    const { navigate, disconnect } = connect({ api });
    const listener = api.onOpen.mock.calls[0][0];
    disconnect();
    api.click({ source: "conversation", key: "7" });
    listener();
    await vi.waitFor(() => expect(api.takePendingOpen).toHaveBeenCalledTimes(2));
    expect(navigate).not.toHaveBeenCalled();
  });
});

describe("disconnecting", () => {
  it("stops listening to the sources and to main", () => {
    const { sources, api, disconnect } = connect();
    disconnect();
    expect(sources[0].listenerCount()).toBe(0);
    expect(api.hasOpenListener()).toBe(false);
  });

  it("does nothing without the bridge (a browser, a test)", () => {
    const source = fakeSource("conversation");
    const disconnect = connectAttention({ sources: [source], api: undefined, navigate: vi.fn() });
    expect(source.subscribe).not.toHaveBeenCalled();
    expect(() => disconnect()).not.toThrow();
  });
});
