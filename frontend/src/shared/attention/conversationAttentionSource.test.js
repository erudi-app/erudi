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
  store.change = null;
  store.subscribe = vi.fn((listener) => {
    store.change = listener;
    return () => {
      store.change = null;
    };
  });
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

  it("announces at once an answer paused on a permission card, queue or not, quoting nothing", () => {
    const { answers } = setup();
    store.endListener(ended({ outcome: "approval", content: "", queued: 2 }));
    expect(answers).toEqual([
      { key: "7", title: "Trip to Lyon", excerpt: null, outcome: "approval" },
    ]);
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
    expect(store.change).toBe(null);
  });
});

describe("an answer withheld while its conversation's queue goes on", () => {
  const status = (entry) => {
    store.statuses = new Map([["7", entry]]);
    store.change();
  };

  it("is announced once its queue empties without a turn ending", () => {
    const { answers } = setup();
    store.endListener(ended({ queued: 1 }));
    expect(answers).toEqual([]);
    // The queue was handed back to the composer (an engine failure
    // elsewhere), or its last message was no longer queued.
    status({ status: "done-unseen", queued: 0 });
    expect(answers).toEqual([
      { key: "7", title: "Trip to Lyon", excerpt: "Plan Take the train.", outcome: "answered" },
    ]);
    store.change();
    expect(answers).toHaveLength(1);
  });

  it("waits while the next queued message runs, then announces that one's end", () => {
    const { answers } = setup();
    store.endListener(ended({ queued: 1 }));
    status({ status: "streaming", queued: 0 });
    expect(answers).toEqual([]);
    store.endListener(ended({ content: "Second answer" }));
    expect(answers.map((answer) => answer.excerpt)).toEqual(["Second answer"]);
    status({ status: "done-unseen", queued: 0 });
    expect(answers).toHaveLength(1);
  });

  it("is dropped when the conversation was seen meanwhile, or is gone", () => {
    const { answers } = setup();
    store.endListener(ended({ queued: 1 }));
    status({ status: "idle", queued: 0 });
    store.endListener(ended({ id: "8", queued: 1 }));
    store.statuses = new Map();
    store.change();
    expect(answers).toEqual([]);
  });

  it("keeps the failure of a withheld failed answer", () => {
    const { answers } = setup();
    store.endListener(ended({ queued: 1, outcome: "failed" }));
    status({ status: "error-unseen", queued: 0 });
    expect(answers[0]).toMatchObject({ outcome: "failed", excerpt: null });
  });
});
