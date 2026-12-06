// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// Stop while the first message's title is still being written (1.4.0): nothing
// of the turn is persisted yet, so the message is still posted and ended at
// the backend's first event. It then shows as a question with the muted
// "Answer interrupted", and no title is stored from this turn.

const { tracedFetchMock, navigateMock, locationMock, loggerMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  locationMock: { pathname: "/conversation/7", state: null },
  loggerMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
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
  useParams: () => ({ id: "7" }),
  useNavigate: () => navigateMock,
  useLocation: () => locationMock,
}));

vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ChatCollapsibleSection", () => ({ default: () => null }));
vi.mock("../components/ConversationHeader", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({ default: () => <span /> }));
vi.mock("../components/TraceStrip", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));

import ConversationPage from "./ConversationPage.jsx";
import apiClient from "../services/api/client";
import { resetTurnStore, getSnapshot } from "../shared/turns/turnStore";
import { resetComposerDrafts } from "../shared/composerDrafts";

const encoder = new TextEncoder();

const openStream = (signal, ...events) => {
  const queue = events.map((e) => ({
    done: false,
    value: encoder.encode(`${JSON.stringify(e)}\n`),
  }));
  return {
    ok: true,
    body: {
      getReader: () => ({
        read: () =>
          queue.length
            ? Promise.resolve(queue.shift())
            : new Promise((_, reject) => {
                // Like a real fetch: a read after the abort fails at once.
                const fail = () =>
                  reject(Object.assign(new Error("Aborted"), { name: "AbortError" }));
                if (signal.aborted) fail();
                else signal.addEventListener("abort", fail);
              }),
      }),
    },
  };
};

let rows;
let detailRows;
let queries;
let titleSignal;
let titleCalls;

beforeEach(() => {
  resetTurnStore();
  resetComposerDrafts();
  vi.clearAllMocks();
  rows = [];
  detailRows = [];
  queries = [];
  titleSignal = undefined;
  titleCalls = 0;
  Element.prototype.scrollTo = () => {};
  tracedFetchMock.mockImplementation(async (url, options = {}) => {
    const u = String(url);
    if (u.includes("generate_title")) {
      titleCalls += 1;
      titleSignal = options.signal;
      return openStream(options.signal);
    }
    if (u.match(/conversations\/(\d+)\/query/)) {
      queries.push({ body: JSON.parse(options.body), signal: options.signal });
      return openStream(options.signal, { t: "turn", user_message_id: 1 });
    }
    if (u.match(/conversations\/(\d+)$/)) {
      return {
        ok: true,
        json: async () => ({
          id: 7,
          name: "New Conversation",
          messages: detailRows,
          llm_id: 1,
          temperature: 0.7,
          top_p: 0.9,
          max_tokens: 512,
          custom_prompt: "",
        }),
      };
    }
    return { ok: true, json: async () => rows };
  });
  apiClient.get.mockImplementation(async (path) =>
    String(path).includes("fetch_messages") ? rows : []
  );
});

afterEach(cleanup);

describe("Stop while the title is being written", () => {
  it("posts the question anyway, ends it at its first event and shows it interrupted", async () => {
    render(<ConversationPage />);
    await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
    await act(async () => {});
    const box = await screen.findByRole("combobox");
    fireEvent.change(box, { target: { value: "hi there" } });
    fireEvent.keyDown(box, { key: "Enter" });
    await waitFor(() => expect(titleSignal).toBeDefined());

    // What the backend stores when the turn ends at its first event.
    rows = [
      { id: 1, sender: "user", content: "hi there" },
      { id: 2, sender: "llm", content: "[The answer was interrupted.]" },
    ];
    fireEvent.click(screen.getByRole("button", { name: "Stop — keep the answer" }));
    expect(titleSignal.aborted).toBe(true);

    await waitFor(() => expect(queries).toHaveLength(1));
    await waitFor(() => expect(queries[0].signal.aborted).toBe(true));
    await waitFor(() => expect(getSnapshot("7").live).toBeNull());
    expect(await screen.findByText("Answer interrupted")).toBeTruthy();
    expect(screen.getByText("hi there")).toBeTruthy();
    expect(getSnapshot("7").titleDraft).toBeNull();
    expect(titleCalls).toBe(1);
    expect(loggerMock.error).not.toHaveBeenCalled();
  });
});
