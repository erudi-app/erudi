import { describe, it, expect, vi, beforeEach } from "vitest";

// The conversations as a source of answers for the system notifications and
// the OS badges: the turn store says what ended and what waits to be seen,
// this source adds the conversation's title and the beginning of the answer.

const store = vi.hoisted(() => ({
  statuses: new Map(),
  viewing: null,
  endListener: null,
  subscribe: null,
}));
vi.mock("../turns/turnStore", () => ({
  getStatuses: () => store.statuses,
  viewedConversation: () => store.viewing,
  subscribe: (...args) => store.subscribe(...args),
  onTurnEnded: (listener) => {
    store.endListener = listener;
    return () => {
      store.endListener = null;
    };
  },
}));

const { logMock } = vi.hoisted(() => ({
  logMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
}));
vi.mock("../../utils/logger", () => ({ createLogger: () => logMock, log: logMock }));

import { createConversationAttentionSource } from "./conversationAttentionSource";

function setup(getImpl = async () => ({ name: "Trip to Lyon" })) {
  const client = { get: vi.fn(getImpl) };
  const source = createConversationAttentionSource({ client });
  const answers = [];
  const unsubscribe = source.onAnswerEnded((answer) => answers.push(answer));
  return { client, source, answers, unsubscribe };
}

const ended = (extra = {}) => ({
  id: "7",
  outcome: "answered",
  content: "## Plan\nTake the **train**.",
  queued: 0,
  titleDraft: null,
  ...extra,
});

beforeEach(() => {
  store.statuses = new Map();
  store.viewing = null;
  store.subscribe = vi.fn(() => () => {});
  vi.clearAllMocks();
});

describe("the conversations as a source of answers", () => {
  it("reports the conversations whose answer is ready or failed and unseen", () => {
    store.statuses = new Map([
      ["1", { status: "done-unseen" }],
      ["2", { status: "streaming" }],
      ["3", { status: "error-unseen" }],
      ["4", { status: "idle" }],
      ["5", { status: "queued" }],
    ]);
    const { source } = setup();
    expect(source.source).toBe("conversation");
    expect(source.unseenKeys()).toEqual(["1", "3"]);
  });

  it("knows the conversation displayed and the route of each", () => {
    store.viewing = "7";
    const { source } = setup();
    expect(source.isDisplayed("7")).toBe(true);
    expect(source.isDisplayed("8")).toBe(false);
    expect(source.pathFor("7")).toBe("/erudi/conversations/7");
  });

  it("announces an answer with the conversation's title and its beginning", async () => {
    const { answers, client } = setup();
    await store.endListener(ended());
    expect(client.get).toHaveBeenCalledWith("/conversations/7", { silentFailure: true });
    expect(answers).toEqual([
      { key: "7", title: "Trip to Lyon", excerpt: "Plan Take the train.", outcome: "answered" },
    ]);
  });

  it("quotes nothing of a failed answer", async () => {
    const { answers } = setup();
    await store.endListener(ended({ outcome: "failed", content: "[ERROR_MESSAGE_SYSTEM] boom" }));
    expect(answers[0]).toMatchObject({ outcome: "failed", excerpt: null });
  });

  it("waits for a conversation's queue to drain: one notification for its answers", async () => {
    const { answers, client } = setup();
    await store.endListener(ended({ queued: 2 }));
    expect(answers).toEqual([]);
    expect(client.get).not.toHaveBeenCalled();
  });

  it("titles an untitled conversation with the title being written, else 'New Conversation'", async () => {
    const { answers } = setup(async () => ({ name: "New Conversation" }));
    await store.endListener(ended({ titleDraft: "Lyon by train" }));
    await store.endListener(ended());
    expect(answers.map((answer) => answer.title)).toEqual(["Lyon by train", "New Conversation"]);
  });

  it("falls back on the title being written when the conversation cannot be read", async () => {
    const { answers } = setup(async () => {
      throw new Error("offline");
    });
    await store.endListener(ended({ titleDraft: "Lyon by train" }));
    expect(answers[0].title).toBe("Lyon by train");
    expect(logMock.warn).toHaveBeenCalledTimes(1);
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("stops announcing once unsubscribed", () => {
    const { unsubscribe } = setup();
    unsubscribe();
    expect(store.endListener).toBe(null);
  });
});
