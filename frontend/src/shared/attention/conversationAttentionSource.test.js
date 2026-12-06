import { describe, it, expect, vi, beforeEach } from "vitest";

// The conversations as a source of answers for the system notifications and
// the OS badges: the turn store says what ended and what waits to be seen,
// this source adds the conversation's title (from the names the sidebar
// listed, never a request) and the beginning of the answer.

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

const { getMock, tracedFetchMock } = vi.hoisted(() => ({
  getMock: vi.fn(),
  tracedFetchMock: vi.fn(),
}));
vi.mock("../../services/api/client", () => ({
  default: { get: getMock },
  apiClient: { get: getMock },
  tracedFetch: tracedFetchMock,
}));

import { createConversationAttentionSource } from "./conversationAttentionSource";
import { rememberConversationTitles, resetConversationTitles } from "../conversationTitles";

function setup() {
  const source = createConversationAttentionSource();
  const answers = [];
  const unsubscribe = source.onAnswerEnded((answer) => answers.push(answer));
  return { source, answers, unsubscribe };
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
  resetConversationTitles();
  rememberConversationTitles([{ id: 7, name: "Trip to Lyon" }]);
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

  it("announces an answer with the conversation's title and its beginning, with no request", () => {
    const { answers } = setup();
    store.endListener(ended());
    expect(answers).toEqual([
      { key: "7", title: "Trip to Lyon", excerpt: "Plan Take the train.", outcome: "answered" },
    ]);
    expect(getMock).not.toHaveBeenCalled();
    expect(tracedFetchMock).not.toHaveBeenCalled();
  });

  it("quotes nothing of a failed answer", () => {
    const { answers } = setup();
    store.endListener(ended({ outcome: "failed", content: "[ERROR_MESSAGE_SYSTEM] boom" }));
    expect(answers[0]).toMatchObject({ outcome: "failed", excerpt: null });
  });

  it("waits for a conversation's queue to drain: one notification for its answers", () => {
    const { answers } = setup();
    store.endListener(ended({ queued: 2 }));
    expect(answers).toEqual([]);
  });

  it("titles an untitled conversation with the title being written, else 'New Conversation'", () => {
    rememberConversationTitles([{ id: 7, name: "New Conversation" }]);
    const { answers } = setup();
    store.endListener(ended({ titleDraft: "Lyon by train" }));
    store.endListener(ended());
    expect(answers.map((answer) => answer.title)).toEqual(["Lyon by train", "New Conversation"]);
  });

  it("takes a renamed conversation's new name over the title written earlier", () => {
    rememberConversationTitles([{ id: 7, name: "Lyon, final plan" }]);
    const { answers } = setup();
    store.endListener(ended({ titleDraft: "Lyon by train" }));
    expect(answers[0].title).toBe("Lyon, final plan");
  });

  it("uses the title being written for a conversation no list carried yet", () => {
    resetConversationTitles();
    const { answers } = setup();
    store.endListener(ended({ titleDraft: "Lyon by train" }));
    expect(answers[0].title).toBe("Lyon by train");
  });

  it("stops announcing once unsubscribed", () => {
    const { unsubscribe } = setup();
    unsubscribe();
    expect(store.endListener).toBe(null);
  });
});
