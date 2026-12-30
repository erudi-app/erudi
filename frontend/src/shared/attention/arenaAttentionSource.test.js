import { describe, it, expect, vi } from "vitest";
import { ARENA_KEY, createArenaAttentionSource } from "./arenaAttentionSource";
import { ARENA_PATH } from "../../utils/routes";

// The Arena as a source of answers for the system notifications and the OS
// badges: one key ("arena"), titled "Arena", opening the Arena page, quoting
// the first panel's answer that finished.

function fakeArenaStore({ status = "idle", viewing = false } = {}) {
  const store = {
    status,
    viewing,
    endListener: null,
    subscribe: vi.fn(() => () => {}),
    getStatus: () => store.status,
    isViewing: () => store.viewing,
    onEnded: (listener) => {
      store.endListener = listener;
      return () => {
        store.endListener = null;
      };
    },
  };
  return store;
}

function setup(storeOptions) {
  const store = fakeArenaStore(storeOptions);
  const source = createArenaAttentionSource({ store });
  const answers = [];
  const unsubscribe = source.onAnswerEnded((answer) => answers.push(answer));
  return { store, source, answers, unsubscribe };
}

describe("the Arena as a source of answers", () => {
  it.each([
    ["done-unseen", [ARENA_KEY]],
    ["error-unseen", [ARENA_KEY]],
    ["streaming", []],
    ["approval", []],
  ])("reports itself unseen only when a comparison ended unseen (%s)", (status, keys) => {
    const { source } = setup({ status });
    expect(source.source).toBe("arena");
    expect(source.unseenKeys()).toEqual(keys);
  });

  it("is displayed while its page is shown, and opens the Arena page", () => {
    const { source, store } = setup({ viewing: true });
    expect(source.isDisplayed(ARENA_KEY)).toBe(true);
    store.viewing = false;
    expect(source.isDisplayed(ARENA_KEY)).toBe(false);
    expect(source.pathFor(ARENA_KEY)).toBe(ARENA_PATH);
    expect(ARENA_PATH).toBe("/erudi/arena");
  });

  it("follows the store's changes", () => {
    const { source, store } = setup();
    const listener = vi.fn();
    source.subscribe(listener);
    expect(store.subscribe).toHaveBeenCalledWith(listener);
  });

  it("quotes the first panel's answer that finished, under the Arena's title", () => {
    const { answers, store } = setup();
    store.endListener({
      outcome: "answered",
      answers: [
        { content: "[ERROR_MESSAGE_SYSTEM] boom", failed: true },
        { content: "**Paris** is the capital.", failed: false },
        { content: "Lyon, then Paris.", failed: false },
      ],
    });
    expect(answers).toEqual([
      { key: ARENA_KEY, title: "Arena", excerpt: "Paris is the capital.", outcome: "answered" },
    ]);
  });

  it("falls back on the generic line when no answer has text", () => {
    const { answers, store } = setup();
    store.endListener({
      outcome: "answered",
      answers: [{ content: "", failed: false }],
    });
    // An empty excerpt: main writes "Your answer is ready".
    expect(answers[0].excerpt).toBe("");
  });

  it("says a comparison failed when every panel failed, without the error", () => {
    const { answers, store } = setup();
    store.endListener({
      outcome: "failed",
      answers: [{ content: "[ERROR_MESSAGE_SYSTEM] boom", failed: true }],
    });
    expect(answers[0]).toMatchObject({ outcome: "failed", excerpt: null });
  });

  it("says a panel waits for an approval, with no excerpt", () => {
    const { answers, store } = setup();
    store.endListener({ outcome: "approval", answers: [] });
    expect(answers).toEqual([
      { key: ARENA_KEY, title: "Arena", excerpt: null, outcome: "approval" },
    ]);
  });

  it("stops announcing once unsubscribed", () => {
    const { unsubscribe, store } = setup();
    unsubscribe();
    expect(store.endListener).toBe(null);
  });
});
