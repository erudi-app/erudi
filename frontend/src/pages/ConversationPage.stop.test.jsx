// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// Stop (1.4.0): while THIS conversation has a live turn the send button is a
// square Stop; Escape does the same; Stop keeps the partial answer and gives
// the messages still queued here back to the composer, in order, above what
// is typed, sending nothing.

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
  getSnapshot,
  stop as stopTurn,
} from "../shared/turns/turnStore";
import { resetComposerDrafts } from "../shared/composerDrafts";

const detail = (id) => ({
  id,
  name: "Named chat",
  messages: [{ id: 1, sender: "user", content: "earlier" }],
  llm_id: 1,
  temperature: 0.7,
  top_p: 0.9,
  max_tokens: 512,
  custom_prompt: "",
});

const encoder = new TextEncoder();

// An open /query stream that rejects its pending read when its request aborts.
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
            : new Promise((_, reject) =>
                signal.addEventListener("abort", () =>
                  reject(Object.assign(new Error("Aborted"), { name: "AbortError" }))
                )
              ),
      }),
    },
  };
};

let queries;
const routeFetch = async (url, options = {}) => {
  const u = String(url);
  const match = u.match(/conversations\/(\d+)\/query/);
  if (match) {
    queries.push({ id: match[1], body: JSON.parse(options.body), signal: options.signal });
    return openStream(options.signal, { t: "answer", text: "Partial" });
  }
  const conv = u.match(/conversations\/(\d+)$/);
  if (conv) return { ok: true, json: async () => detail(Number(conv[1])) };
  if (u.includes("fetch_messages")) return { ok: true, json: async () => [] };
  return { ok: true, json: async () => [] };
};

const box = () => screen.getByRole("combobox");
const STOP = "Stop — keep the answer";

const renderPage = async () => {
  render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByRole("combobox");
};

const sendFromComposer = (text) => {
  fireEvent.change(box(), { target: { value: text } });
  fireEvent.keyDown(box(), { key: "Enter" });
};

beforeEach(() => {
  resetTurnStore();
  resetComposerDrafts();
  vi.clearAllMocks();
  queries = [];
  Element.prototype.scrollTo = () => {};
  apiClient.get.mockImplementation(async () => []);
  tracedFetchMock.mockImplementation(routeFetch);
});

afterEach(cleanup);

describe("Stop on the conversation page", () => {
  it("shows the square only while THIS conversation answers", async () => {
    await renderPage();
    expect(screen.queryByRole("button", { name: STOP })).toBeNull();

    // Another conversation answering leaves this composer as it was.
    act(() => sendTurn("9", { question: "elsewhere" }));
    await waitFor(() => expect(getSnapshot("9").live).not.toBeNull());
    expect(screen.queryByRole("button", { name: STOP })).toBeNull();
    expect(screen.getByRole("button", { name: "Send" })).toBeTruthy();

    // Once the engine is free, this conversation's own turn shows the square.
    act(() => stopTurn("9"));
    await waitFor(() => expect(getSnapshot("9").live).toBeNull());
    act(() => sendTurn("7", { question: "here" }));
    expect(await screen.findByRole("button", { name: STOP })).toBeTruthy();
  });

  it("a click on the square aborts this turn, keeps the partial answer, logs no error", async () => {
    await renderPage();
    act(() => sendTurn("7", { question: "here" }));
    await waitFor(() => expect(queries).toHaveLength(1));
    await screen.findByText("Partial");

    fireEvent.click(screen.getByRole("button", { name: STOP }));
    expect(queries[0].signal.aborted).toBe(true);
    await waitFor(() => expect(screen.queryByRole("button", { name: STOP })).toBeNull());
    expect(screen.getByText("Partial")).toBeTruthy();
    expect(loggerMock.error).not.toHaveBeenCalled();
    expect(getSnapshot("7").status).toBe("idle");
  });

  it("Escape stops the same way, and leaves the typed text alone", async () => {
    await renderPage();
    act(() => sendTurn("7", { question: "here" }));
    await waitFor(() => expect(queries).toHaveLength(1));
    fireEvent.change(box(), { target: { value: "next one" } });

    fireEvent.keyDown(box(), { key: "Escape" });
    expect(queries[0].signal.aborted).toBe(true);
    expect(box().value).toBe("next one");
  });

  it("gives the queued messages back to the composer above the draft, and sends none", async () => {
    await renderPage();
    act(() => sendTurn("7", { question: "here" }));
    await waitFor(() => expect(queries).toHaveLength(1));

    sendFromComposer("second");
    act(() =>
      sendTurn("7", {
        question: "third",
        imagePaths: [],
        attachments: ["/docs/report.pdf"],
      })
    );
    expect(getSnapshot("7").queue).toHaveLength(2);
    fireEvent.change(box(), { target: { value: "already typed" } });

    fireEvent.click(screen.getByRole("button", { name: STOP }));

    await waitFor(() => expect(box().value).toBe("second\n\nthird\n\nalready typed"));
    expect(screen.getByText("report.pdf")).toBeTruthy();
    expect(getSnapshot("7").queue).toHaveLength(0);
    await waitFor(() => expect(getSnapshot("7").status).toBe("idle"));
    // Nothing was posted by itself: only the first turn ever reached /query.
    expect(queries).toHaveLength(1);
  });
});
