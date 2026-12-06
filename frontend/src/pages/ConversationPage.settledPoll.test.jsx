// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, waitFor, act } from "@testing-library/react";

// A turn stopped while the model still loads (cold start): the backend writes
// the question row at once but the interrupted answer only when the
// non-cancellable load ends, seconds after the page's refetch. The page keeps
// reading the rows, on a bounded backoff, while the settled turn has no
// covering assistant row, and stops once it is covered, on a conversation
// change, on unmount, or after the cap.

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
import { resetTurnStore, send as sendTurn, stop as stopTurn } from "../shared/turns/turnStore";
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

// A /query stream that delivers the `turn` event then stays open (the model
// is loading) until its request aborts.
const loadingStream = (signal) => {
  const queue = [
    {
      done: false,
      value: encoder.encode(`${JSON.stringify({ t: "turn", user_message_id: 11 })}\n`),
    },
  ];
  return {
    ok: true,
    body: {
      getReader: () => ({
        read: () =>
          queue.length
            ? Promise.resolve(queue.shift())
            : new Promise((_, reject) =>
                signal.addEventListener("abort", () =>
                  reject(Object.assign(new Error("Aborted"), { name: "AbortError" }))
                )
              ),
      }),
    },
  };
};

let rows;
let queryStatus;
const fetchCount = () =>
  tracedFetchMock.mock.calls.filter(([u]) => String(u).includes("fetch_messages")).length;

const routeFetch = async (url, options = {}) => {
  const u = String(url);
  if (u.includes("/query")) {
    if (queryStatus !== 200) return { ok: false, status: queryStatus, json: async () => ({}) };
    return loadingStream(options.signal);
  }
  const conv = u.match(/conversations\/(\d+)$/);
  if (conv) return { ok: true, json: async () => detail(Number(conv[1])) };
  if (u.includes("fetch_messages")) return { ok: true, json: async () => rows };
  return { ok: true, json: async () => [] };
};

// The turn is sent and stopped before any word; fake timers take over after
// the stop so the page's own polling is the only clock under test.
const stopWhileLoading = async () => {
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
  Element.prototype.scrollTo = () => {};
  apiClient.get.mockImplementation(async () => []);
  tracedFetchMock.mockImplementation(routeFetch);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("a stop while the model loads", () => {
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
    expect(
      loggerMock.warn.mock.calls.filter(([m]) => String(m).includes("no longer waiting"))
    ).toHaveLength(1);
    const before = fetchCount();
    await tick(60000);
    expect(fetchCount()).toBe(before);
  });
});

describe("a settled turn that persisted nothing", () => {
  it("is never polled for", async () => {
    queryStatus = 500;
    render(<ConversationPage />);
    await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
    await act(async () => {});
    await screen.findByRole("combobox");
    act(() => sendTurn("7", { question: "hello" }));
    await waitFor(() =>
      expect(tracedFetchMock.mock.calls.some(([u]) => String(u).includes("/query"))).toBe(true)
    );
    await act(async () => {});
    vi.useFakeTimers();
    await tick(1000);
    const before = fetchCount();
    await tick(60000);
    expect(fetchCount()).toBe(before);
  });
});
