// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, waitFor, act } from "@testing-library/react";

// A turn stopped while the model still loads (cold start): the backend writes
// the question row at once and the interrupted answer once it sees the
// disconnect, which can be after the page's refetch at the turn's end. The
// page keeps reading the rows, on a bounded backoff starting a third of a
// second after the stop, while the settled turn has no covering assistant
// row, and stops once it is covered, on a conversation change, on unmount, or
// after the cap.

const { tracedFetchMock, navigateMock, locationMock, loggerMock, routeMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  locationMock: { pathname: "/conversation/7", state: null },
  loggerMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
  routeMock: { id: "7" },
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("../utils/logger", async (importOriginal) => {
  const mod = await importOriginal();
  return { ...mod, createLogger: () => loggerMock };
});

vi.mock("react-router-dom", () => ({
  useParams: () => ({ id: routeMock.id }),
  useNavigate: () => navigateMock,
  useLocation: () => locationMock,
}));

vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ChatCollapsibleSection", () => ({ default: () => null }));
vi.mock("../components/ConversationHeader", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({
  default: () => <span data-testid="typing" />,
}));
vi.mock("../components/TraceStrip", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));

import ConversationPage from "./ConversationPage.jsx";
import apiClient from "../services/api/client";
import {
  resetTurnStore,
  send as sendTurn,
  stop as stopTurn,
  getSnapshot,
} from "../shared/turns/turnStore";
import { resetComposerDrafts } from "../shared/composerDrafts";

const MARKER = "[The answer was interrupted.]";
const INTERRUPTED = "Answer interrupted";
const USER_ROW = { id: 11, sender: "user", content: "hello", starred: false };
const MARKER_ROW = { id: 12, sender: "llm", content: MARKER, starred: false };

const detail = (id) => ({
  id,
  name: "Named chat",
  messages: [],
  llm_id: 1,
  temperature: 0.7,
  top_p: 0.9,
  max_tokens: 512,
  custom_prompt: "",
});

const encoder = new TextEncoder();

const eventLine = (e) => ({ done: false, value: encoder.encode(`${JSON.stringify(e)}\n`) });

// How /query answers: "loading" delivers the `turn` event then stays open
// until aborted (the model is loading); "done" is a normal finished answer;
// "doneNoRows" ends with done carrying no row ids; "lost" fails before any
// event.
let queryMode;
const queryStream = (signal) => {
  if (queryMode === "lost") {
    return {
      ok: true,
      body: { getReader: () => ({ read: () => Promise.reject(new Error("socket closed")) }) },
    };
  }
  const queue = {
    loading: [{ t: "turn", user_message_id: 11 }],
    done: [
      { t: "turn", user_message_id: 11 },
      { t: "answer", text: "Hi" },
      { t: "done", user_message_id: 11, assistant_message_id: 12 },
    ],
    doneNoRows: [{ t: "done", user_message_id: null, assistant_message_id: null }],
  }[queryMode].map(eventLine);
  const open = queryMode === "loading";
  return {
    ok: true,
    body: {
      getReader: () => ({
        read: () =>
          queue.length
            ? Promise.resolve(queue.shift())
            : open
              ? new Promise((_, reject) =>
                  signal.addEventListener("abort", () =>
                    reject(Object.assign(new Error("Aborted"), { name: "AbortError" }))
                  )
                )
              : Promise.resolve({ done: true, value: undefined }),
      }),
    },
  };
};

let rows;
let queryStatus;
let rowsGate = null;
const fetchCount = () =>
  tracedFetchMock.mock.calls.filter(([u]) => String(u).includes("fetch_messages")).length;

const routeFetch = async (url, options = {}) => {
  const u = String(url);
  if (u.includes("/query")) {
    if (queryStatus !== 200) return { ok: false, status: queryStatus, json: async () => ({}) };
    return queryStream(options.signal);
  }
  const conv = u.match(/conversations\/(\d+)$/);
  if (conv) return { ok: true, json: async () => detail(Number(conv[1])) };
  if (u.includes("fetch_messages")) {
    if (rowsGate) await rowsGate;
    return { ok: true, json: async () => rows };
  }
  return { ok: true, json: async () => [] };
};

// The turn is sent and stopped before any word; fake timers take over after
// the stop so the page's own polling is the only clock under test.
const stopWhileLoading = async (beforeStop = () => {}) => {
  const view = render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByRole("combobox");
  act(() => sendTurn("7", { question: "hello" }));
  await waitFor(() =>
    expect(tracedFetchMock.mock.calls.some(([u]) => String(u).includes("/query"))).toBe(true)
  );
  await act(async () => {});
  vi.useFakeTimers();
  beforeStop();
  await act(async () => {
    stopTurn("7");
  });
  await act(async () => {});
  return view;
};

const tick = (ms) => act(async () => vi.advanceTimersByTimeAsync(ms));

beforeEach(() => {
  resetTurnStore();
  resetComposerDrafts();
  vi.clearAllMocks();
  routeMock.id = "7";
  rows = [USER_ROW];
  queryStatus = 200;
  queryMode = "loading";
  rowsGate = null;
  Element.prototype.scrollTo = () => {};
  apiClient.get.mockImplementation(async () => []);
  tracedFetchMock.mockImplementation(routeFetch);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("a stop while the model loads", () => {
  it("shows a row the backend writes right after the stop within a third of a second", async () => {
    await stopWhileLoading();
    expect(screen.queryByText(INTERRUPTED)).toBeNull();

    rows = [USER_ROW, MARKER_ROW];
    await tick(300);
    expect(screen.getAllByText(INTERRUPTED)).toHaveLength(1);
  });

  it("shows the interrupted line once the late row appears, then stops polling", async () => {
    await stopWhileLoading();
    expect(screen.queryByText(INTERRUPTED)).toBeNull();

    await tick(1000);
    expect(screen.queryByText(INTERRUPTED)).toBeNull();

    rows = [USER_ROW, MARKER_ROW];
    await tick(2000);
    expect(screen.getAllByText(INTERRUPTED)).toHaveLength(1);

    const settledCount = fetchCount();
    await tick(60000);
    expect(fetchCount()).toBe(settledCount);
    expect(screen.getAllByText(INTERRUPTED)).toHaveLength(1);
  });

  it("stops polling when the conversation changes", async () => {
    const view = await stopWhileLoading();
    await tick(1000);
    routeMock.id = "9";
    view.rerender(<ConversationPage />);
    await tick(0);
    const before = fetchCount();
    await tick(60000);
    expect(fetchCount()).toBe(before);
  });

  it("stops polling when the page unmounts", async () => {
    await stopWhileLoading();
    await tick(1000);
    cleanup();
    const before = fetchCount();
    await tick(60000);
    expect(fetchCount()).toBe(before);
  });

  it("gives up after the cap with a single warning", async () => {
    await stopWhileLoading();
    await tick(130000);
    const warnings = loggerMock.warn.mock.calls.filter(([m]) =>
      String(m).includes("no longer waiting")
    );
    expect(warnings).toHaveLength(1);
    expect(warnings[0][0]).toContain("Conversation 7");
    expect(warnings[0][0]).toContain("message 11");
    const before = fetchCount();
    await tick(60000);
    expect(fetchCount()).toBe(before);
  });
});

// Fake timers first, so a poll the page would start is on the clock under test.
const sendUnderFakeTimers = async () => {
  render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByRole("combobox");
  vi.useFakeTimers();
  act(() => sendTurn("7", { question: "hello" }));
  for (let i = 0; i < 5; i += 1) await tick(0);
};

describe("a settled turn that persisted nothing", () => {
  it("is never polled for", async () => {
    queryStatus = 500;
    await sendUnderFakeTimers();
    expect(getSnapshot("7").settled?.transient).toBe(true);
    const before = fetchCount();
    await tick(60000);
    expect(fetchCount()).toBe(before);
  });
});

describe("a settled turn that cannot get a late row", () => {
  it("does not poll after a done without row ids", async () => {
    queryMode = "doneNoRows";
    await sendUnderFakeTimers();
    expect(getSnapshot("7").settled).not.toBeNull();
    const before = fetchCount();
    await tick(130000);
    expect(fetchCount()).toBe(before);
    expect(loggerMock.warn).not.toHaveBeenCalled();
  });

  it("does not poll after a connection lost before the question was named", async () => {
    queryMode = "lost";
    await sendUnderFakeTimers();
    const before = fetchCount();
    await tick(130000);
    expect(fetchCount()).toBe(before);
    expect(loggerMock.warn).not.toHaveBeenCalled();
  });

  it("does not read again after a normal finished turn", async () => {
    queryMode = "done";
    rows = [USER_ROW, { id: 12, sender: "llm", content: "Hi", starred: false }];
    await sendUnderFakeTimers();
    await tick(1000);
    const before = fetchCount();
    await tick(130000);
    expect(fetchCount()).toBe(before);
  });
});

describe("the polling never pre-empts a read in flight", () => {
  it("skips its ticks while a read is pending, then goes on", async () => {
    let release;
    await stopWhileLoading(() => {
      rowsGate = new Promise((resolve) => {
        release = resolve;
      });
    });
    const pending = fetchCount();
    await tick(30000);
    expect(fetchCount()).toBe(pending);

    rowsGate = null;
    await act(async () => release());
    await tick(20000);
    expect(fetchCount()).toBeGreaterThan(pending);
  });
});
