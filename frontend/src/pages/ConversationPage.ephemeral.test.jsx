// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// An ephemeral conversation (#428) on the conversation page: the header shows
// the badge, the "+" menu offers no export and a typed /export refuses it, the first message asks for no title, and
// the answer streaming when the user leaves is aborted -- without a red
// bubble or an error record, since the user asked for it.

const { tracedFetchMock, navigateMock, locationMock, logMock, exportMock } = vi.hoisted(() => ({
  exportMock: vi.fn(),
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  locationMock: { pathname: "/erudi/conversations/7", state: null },
  logMock: { error: vi.fn(), warn: vi.fn(), info: vi.fn(), log: vi.fn(), debug: vi.fn() },
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", async (importOriginal) => ({
  ...(await importOriginal()),
  useParams: () => ({ id: "7" }),
  useNavigate: () => navigateMock,
  useLocation: () => locationMock,
}));

vi.mock("../utils/logger", () => ({ createLogger: () => logMock }));
vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ChatCollapsibleSection", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));
vi.mock("../components/ConversationHeader", () => ({
  default: ({ ephemeral }) => <div>{ephemeral ? <span>HEADER_EPHEMERAL</span> : null}</div>,
}));
vi.mock("../utils/conversationExport", () => ({ exportConversation: exportMock }));
// The composer, reduced to a send and the /export its "+" menu runs.
vi.mock("../components/QuestionInput", () => ({
  default: ({ onSend, onCommand, plusMenuHidden = [] }) => (
    <>
      <span data-testid="plus-hidden">{plusMenuHidden.join(",")}</span>
      <button onClick={() => onSend("hi", [], [])}>SEND</button>
      <button onClick={() => onCommand({ name: "export", arg: null })}>EXPORT</button>
    </>
  ),
}));

import ConversationPage from "./ConversationPage.jsx";
import apiClient from "../services/api/client";
import {
  isEphemeral,
  leaveConversation,
  resetEphemeralConversations,
} from "../utils/ephemeralConversations";
import { dropConversation, getSnapshot, subscribe } from "../shared/turns/turnStore";

const detail = (ephemeral) => ({
  id: 7,
  // Still at the default name: only `ephemeral` may skip the title.
  name: "New Conversation",
  llm_id: 1,
  temperature: 0.7,
  top_p: 0.9,
  max_tokens: 512,
  custom_prompt: "",
  ephemeral,
});

const encoder = new TextEncoder();

/** A /query answer that streams one chunk, then waits until aborted. */
const hangingAnswer = (signal) => {
  let sent = false;
  const read = () => {
    if (!sent) {
      sent = true;
      return Promise.resolve({
        done: false,
        value: encoder.encode('{"t":"answer","text":"Partial"}\n'),
      });
    }
    return new Promise((_resolve, reject) => {
      const fail = () => reject(new DOMException("The user aborted a request.", "AbortError"));
      if (signal?.aborted) fail();
      else signal?.addEventListener("abort", fail);
    });
  };
  return { ok: true, body: { getReader: () => ({ read }) } };
};

const routeFetch =
  ({ ephemeral }) =>
  async (url, options = {}) => {
    const u = String(url);
    if (u.includes("generate_title")) return { ok: false, status: 500 };
    if (u.includes("/query")) return hangingAnswer(options.signal);
    if (options.method === "DELETE") return { ok: true, status: 200 };
    if (u.endsWith("/conversations/7")) return { ok: true, json: async () => detail(ephemeral) };
    return { ok: true, json: async () => [] };
  };

/** The conversation's detail answers `status` with the JSON `body`. */
const detailAnswers = (status, body) =>
  tracedFetchMock.mockImplementation(async (url, options = {}) =>
    String(url).endsWith("/conversations/7")
      ? {
          ok: false,
          status,
          json: async () => body,
          text: async () => JSON.stringify(body),
        }
      : routeFetch({ ephemeral: true })(url, options)
  );

const calls = (needle) =>
  tracedFetchMock.mock.calls.filter(([u]) => String(u).includes(needle)).length;

const renderAndSettle = async () => {
  render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByText("SEND");
};

beforeEach(() => {
  Element.prototype.scrollTo = () => {};
  resetEphemeralConversations();
  exportMock.mockReset();
  tracedFetchMock.mockReset();
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async () => []);
  Object.values(logMock).forEach((fn) => fn.mockReset());
});
afterEach(() => {
  cleanup();
});

describe("ConversationPage, ephemeral conversation", () => {
  it("shows the badge, refuses /export with a notice and remembers the conversation as ephemeral", async () => {
    tracedFetchMock.mockImplementation(routeFetch({ ephemeral: true }));
    await renderAndSettle();

    expect(await screen.findByText("HEADER_EPHEMERAL")).toBeTruthy();
    // The "+" menu leaves Export out, as the header used to.
    expect(screen.getByTestId("plus-hidden").textContent).toBe("export");
    // Typed, /export says why it exports nothing.
    fireEvent.click(screen.getByText("EXPORT"));
    expect(
      await screen.findByText(
        "An ephemeral conversation is not exported: it is deleted when you leave it."
      )
    ).toBeTruthy();
    expect(exportMock).not.toHaveBeenCalled();
    expect(isEphemeral("7")).toBe(true);
  });

  it("keeps a regular conversation exportable and unbadged", async () => {
    tracedFetchMock.mockImplementation(routeFetch({ ephemeral: false }));
    exportMock.mockResolvedValue({ status: "saved" });
    await renderAndSettle();

    expect(screen.getByTestId("plus-hidden").textContent).toBe("");
    fireEvent.click(screen.getByText("EXPORT"));
    await waitFor(() => expect(exportMock).toHaveBeenCalledTimes(1));
    expect(screen.queryByText("HEADER_EPHEMERAL")).toBeNull();
    expect(isEphemeral("7")).toBe(false);
  });

  it("asks for no title on the first message", async () => {
    tracedFetchMock.mockImplementation(routeFetch({ ephemeral: true }));
    await renderAndSettle();
    await screen.findByText("HEADER_EPHEMERAL");

    fireEvent.click(screen.getByText("SEND"));

    await waitFor(() => expect(calls("/query")).toBe(1));
    expect(calls("generate_title")).toBe(0);
  });

  it("aborts the streaming answer on leave, with no red bubble and no error record", async () => {
    tracedFetchMock.mockImplementation(routeFetch({ ephemeral: true }));
    await renderAndSettle();
    await screen.findByText("HEADER_EPHEMERAL");

    // Every state the bubble goes through is observed AS IT EXISTS: none may
    // ever carry an error line, abort included.
    const bubbleStates = [];
    const unsubscribe = subscribe(() => {
      const live = getSnapshot("7").live;
      if (live) bubbleStates.push(live.assistant.content);
      const settled = getSnapshot("7").settled;
      if (settled) bubbleStates.push(settled.assistant.content);
    });

    fireEvent.click(screen.getByText("SEND"));
    await waitFor(() => expect(screen.getAllByTestId("answer").at(-1).textContent).toBe("Partial"));
    const querySignal = tracedFetchMock.mock.calls.find(([u]) => String(u).includes("/query"))[1]
      .signal;
    expect(querySignal.aborted).toBe(false);

    await act(async () => {
      await leaveConversation("7");
    });

    expect(querySignal.aborted).toBe(true);
    expect(calls("store_error_message")).toBe(0);
    await act(async () => {});
    unsubscribe();
    // The bubble streamed, then the conversation was dropped (the route has
    // already left it in the real app): no state of it was ever red.
    expect(bubbleStates.length).toBeGreaterThan(0);
    expect(bubbleStates.join(" ")).not.toContain("ERROR");
    expect(screen.queryAllByTestId("answer")).toHaveLength(0);
    expect(logMock.error).not.toHaveBeenCalled();
  });

  it("says a conversation gone since it was left no longer exists, with no error record", async () => {
    // Back to an ephemeral conversation deleted when it was left: its detail
    // answers 404, which the user's own leave caused.
    detailAnswers(404, {
      error: { type: "CONVERSATION_NOT_FOUND", message: "Conversation with ID 7 not found" },
    });
    render(<ConversationPage />);

    expect(await screen.findByText("This conversation no longer exists.")).toBeTruthy();
    expect(screen.queryByText("This conversation could not be loaded.")).toBeNull();
    expect(screen.queryByRole("button", { name: "Retry" })).toBeNull();
    expect(logMock.error).not.toHaveBeenCalled();
    expect(logMock.info).toHaveBeenCalledWith("Conversation 7 no longer exists (HTTP 404)");
  });

  it("keeps the error with a Retry for a 404 that is not the conversation's", async () => {
    // A route the backend does not serve (a window newer than its backend)
    // answers 404 too, without the conversation's code.
    detailAnswers(404, { detail: "Not Found" });
    render(<ConversationPage />);

    expect(await screen.findByText("This conversation could not be loaded.")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Retry" })).toBeTruthy();
    expect(screen.queryByText("This conversation no longer exists.")).toBeNull();
    expect(logMock.error).toHaveBeenCalled();
  });

  it("lets a delete abort the streaming answer of a regular conversation, silently", async () => {
    tracedFetchMock.mockImplementation(routeFetch({ ephemeral: false }));
    await renderAndSettle();

    fireEvent.click(screen.getByText("SEND"));
    await waitFor(() => expect(screen.getAllByTestId("answer").at(-1).textContent).toBe("Partial"));
    const querySignal = tracedFetchMock.mock.calls.find(([u]) => String(u).includes("/query"))[1]
      .signal;

    // What the history row does before its DELETE.
    await act(async () => {
      dropConversation("7");
    });

    expect(querySignal.aborted).toBe(true);
    await act(async () => {});
    expect(calls("store_error_message")).toBe(0);
    expect(logMock.error).not.toHaveBeenCalled();
  });
});
