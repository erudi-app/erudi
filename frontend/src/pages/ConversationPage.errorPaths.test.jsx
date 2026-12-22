// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// Failure paths of the send flow:
//  - a non-OK /query response shows the apology in the tail and writes no
//    error row;
//  - an error event carrying an engine code opens the decision dialog; an
//    untyped one stays a red bubble.
// (The connection-interrupted line: ConversationPage.errorDetail.test.jsx.
// The title stream: ConversationPage.titleOrder.test.jsx. The post-delete
// navigation: ConversationPage.deleteConversation.test.jsx.)

const { tracedFetchMock, navigateMock, locationMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  locationMock: { pathname: "/conversation/7", state: null },
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", () => ({
  useParams: () => ({ id: "7" }),
  useNavigate: () => navigateMock,
  useLocation: () => locationMock,
}));

vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ChatCollapsibleSection", () => ({ default: () => null }));
vi.mock("../components/ConversationHeader", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));
vi.mock("../components/QuestionInput", () => ({
  default: ({ onSend }) => <button onClick={() => onSend("hi", [], [])}>SEND</button>,
}));

import ConversationPage from "./ConversationPage.jsx";
import { resetTurnStore } from "../shared/turns/turnStore";
import apiClient from "../services/api/client";

const conversationDetail = {
  id: 7,
  // Still at the default name, with no rows: a first message titles it.
  name: "New Conversation",
  messages: [],
  llm_id: 1,
  temperature: 0.7,
  top_p: 0.9,
  max_tokens: 512,
  custom_prompt: "",
};

const doneStream = () => ({
  ok: true,
  body: { getReader: () => ({ read: async () => ({ done: true, value: undefined }) }) },
});

const encoder = new TextEncoder();
/** Finite stream of text chunks. */
const streamOf = (...chunks) => {
  const queue = chunks.map((text) => ({ done: false, value: encoder.encode(text) }));
  queue.push({ done: true, value: undefined });
  return { ok: true, body: { getReader: () => ({ read: async () => queue.shift() }) } };
};

/** Base URL routing shared by the suite; individual tests override /query. */
const routeFetch =
  (overrides = {}) =>
  async (url) => {
    const u = String(url);
    for (const [needle, handler] of Object.entries(overrides)) {
      if (u.includes(needle)) return handler(u);
    }
    if (u.includes("generate_title")) return doneStream();
    if (u.endsWith("/conversations/7")) return { ok: true, json: async () => conversationDetail };
    if (u.includes("fetch_messages")) return { ok: true, json: async () => [] };
    return { ok: true, json: async () => [] };
  };

const renderAndSettle = async () => {
  render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByText("SEND");
};

beforeEach(() => {
  resetTurnStore();
  Element.prototype.scrollTo = () => {};
  navigateMock.mockReset();
  tracedFetchMock.mockReset();
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async () => []);
});
afterEach(() => {
  cleanup();
});

describe("ConversationPage send failure paths", () => {
  it("shows the apology in the tail alone on a non-OK /query, and writes no error row", async () => {
    // The backend refused outright: it persisted nothing — no user row, no
    // answer — so the renderer stores nothing either (an error row written
    // from here would be an orphan answer with no question). The red failure
    // lives in the store's tail, released at the first refetch that lands.
    tracedFetchMock.mockImplementation(
      routeFetch({ "/query": () => ({ ok: false, status: 500 }) })
    );
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));

    await screen.findByText(/I apologize, but I encountered an error/);
    expect(
      tracedFetchMock.mock.calls.some(([u]) => String(u).includes("store_error_message"))
    ).toBe(false);

    // A refetch lands (here: the next turn's end): the transient failure goes
    // and the real rows stand alone.
    tracedFetchMock.mockImplementation(
      routeFetch({
        "/query": () => streamOf('{"t":"answer","text":"Back."}\n', '{"t":"done"}\n'),
        fetch_messages: () => ({
          ok: true,
          json: async () => [
            { id: 21, sender: "user", content: "hi" },
            { id: 22, sender: "llm", content: "Back." },
          ],
        }),
      })
    );
    fireEvent.click(screen.getByText("SEND"));
    await waitFor(() =>
      expect(screen.queryByText(/I apologize, but I encountered an error/)).toBeNull()
    );
    expect(screen.getAllByText("Back.").length).toBeGreaterThan(0);
  });

  it("opens the decision dialog when the error event carries an engine code", async () => {
    // The engine identified the cause: the red bubble is still there, and the
    // dialog offers the remedy on top of it.
    tracedFetchMock.mockImplementation(
      routeFetch({
        "/query": () =>
          streamOf(
            JSON.stringify({
              t: "error",
              text: "[ERROR_MESSAGE_SYSTEM] the inference server exited before becoming ready",
              code: "CUDA_COMPUTE_CAPABILITY_TOO_LOW",
              raw: "CUDA error: no kernel image is available for execution on the device",
            }) + "\n",
            '{"t":"done"}\n'
          ),
      })
    );
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));

    await screen.findByText(/too old for GPU mode/i);
    expect(screen.getByText(/no kernel image is available/)).toBeTruthy();
    expect(screen.getByText(/exited before becoming ready/)).toBeTruthy();
  });

  it("leaves an untyped error as a red bubble and nothing else", async () => {
    tracedFetchMock.mockImplementation(
      routeFetch({
        "/query": () =>
          streamOf(
            '{"t":"error","text":"[ERROR_MESSAGE_SYSTEM] model exploded"}\n',
            '{"t":"done"}\n'
          ),
      })
    );
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));

    await screen.findByText(/model exploded/);
    expect(screen.queryByText(/Switch to processor mode/i)).toBeNull();
  });
});
