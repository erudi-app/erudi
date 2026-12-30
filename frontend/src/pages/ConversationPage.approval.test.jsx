// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act, within } from "@testing-library/react";

// An answer paused on a permission card, on the conversation page: the card
// in place of the stored line (also after a reload), the composer holding its
// messages, the four answers resuming the paused answer in its place, Stop
// refusing the card, and a card already answered elsewhere read again
// without a word.

const { tracedFetchMock, navigateMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", () => ({
  useParams: () => ({ id: "7" }),
  useNavigate: () => navigateMock,
  useLocation: () => ({ pathname: "/conversation/7", state: null }),
}));

vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/ConversationHeader", () => ({ default: () => null }));
vi.mock("../components/TypingIndicator", () => ({ default: () => null }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div data-testid="answer">{content}</div>,
}));
// The composer's props are what this page decides: whether a message may go
// out, and what Stop does.
vi.mock("../components/QuestionInput", () => ({
  default: ({ onSend, onStop, answering, sendBlockedReason }) => (
    <div>
      <button
        data-testid="composer-send"
        disabled={Boolean(sendBlockedReason)}
        onClick={() => onSend("hi", [], [])}
      >
        SEND
      </button>
      {sendBlockedReason && <span data-testid="composer-send-blocked">{sendBlockedReason}</span>}
      {answering && (
        <button data-testid="composer-stop" onClick={onStop}>
          STOP
        </button>
      )}
    </div>
  ),
}));

import ConversationPage from "./ConversationPage.jsx";
import { resetTurnStore } from "../shared/turns/turnStore";
import apiClient from "../services/api/client";
import { refreshConversations, resetConversationList } from "../shared/conversationList";

const CALL = {
  tool_call_id: "c1",
  tool: "web_search",
  tool_key: "web_search",
  args: { query: "llama.cpp" },
  explanation: { key: "web_search", params: { query: "llama.cpp" } },
};
const REQUEST = { t: "approval_request", approval_id: "ap-1", mode: "ask", calls: [CALL] };
const PENDING = { approval_id: "ap-1", assistant_message_id: 2, mode: "ask", calls: [CALL] };
const QUESTION = {
  id: 1,
  sender: "user",
  content: "search it",
  trace: null,
  client_turn_id: "6f1c2b7a-0000-4000-8000-000000000001",
};
const PAUSED = {
  id: 2,
  sender: "llm",
  content: "[Waiting for the user's approval.]",
  trace: [{ t: "thinking", text: "I should search." }, REQUEST],
};
const DECIDED = {
  t: "approval_decision",
  approval_id: "ap-1",
  decision: "allowed",
  by: "user",
  scope: "once",
  reason: null,
};

const detail = (pending) => ({
  id: 7,
  llm_id: 1,
  temperature: 0.7,
  top_p: 0.9,
  custom_prompt: "",
  pending_approval: pending,
});

const enc = new TextEncoder();
function controlledStream() {
  const queue = [];
  let waiting = null;
  const read = () =>
    new Promise((resolve) => {
      if (queue.length) resolve(queue.shift());
      else waiting = resolve;
    });
  const deliver = (chunk) => {
    if (waiting) {
      const resolve = waiting;
      waiting = null;
      resolve(chunk);
    } else queue.push(chunk);
  };
  return {
    response: { ok: true, body: { getReader: () => ({ read }) } },
    push: (event) => deliver({ done: false, value: enc.encode(`${JSON.stringify(event)}\n`) }),
    end: () => deliver({ done: true, value: undefined }),
  };
}

/** The backend: `state` holds what the reads answer and changes as the test goes.
 * The page reads through both `tracedFetch` (returned) and `apiClient.get`. */
function backend(state, routes = {}) {
  apiClient.get.mockImplementation(async (path) => {
    if (path.includes("fetch_messages")) return state.rows;
    if (path === "/conversations/7") return detail(state.pending);
    return [];
  });
  return async (url, options = {}) => {
    const u = String(url);
    for (const [pattern, answer] of Object.entries(routes)) {
      if (u.includes(pattern)) return answer(options);
    }
    if (u.endsWith("/conversations/7")) {
      return { ok: true, json: async () => detail(state.pending) };
    }
    if (u.includes("fetch_messages")) return { ok: true, json: async () => state.rows };
    if (u.includes("/llms/local")) {
      return { ok: true, json: async () => [{ id: 1, name: "Qwen3-4B", weights_available: true }] };
    }
    if (u.endsWith("/conversations/")) {
      return {
        ok: true,
        json: async () => [{ id: 7, name: "Named", approval_pending: state.pending !== null }],
      };
    }
    return { ok: true, json: async () => [] };
  };
}

const callsTo = (pattern) =>
  tracedFetchMock.mock.calls.filter(([url]) => String(url).includes(pattern));

const renderPage = async () => {
  render(<ConversationPage />);
  await screen.findByText("SEND");
  await act(async () => {});
};

beforeEach(() => {
  resetTurnStore();
  resetConversationList();
  Element.prototype.scrollTo = () => {};
  tracedFetchMock.mockReset();
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async () => []);
});
afterEach(() => cleanup());

describe("a conversation whose answer waits for the user's approval", () => {
  it("shows the card in place of the stored line after a reload, and holds the composer", async () => {
    const state = { pending: PENDING, rows: [QUESTION, PAUSED] };
    tracedFetchMock.mockImplementation(backend(state));
    await renderPage();

    const card = await screen.findByTestId("approval-card");
    expect(card.getAttribute("data-approval-id")).toBe("ap-1");
    expect(screen.queryByText("[Waiting for the user's approval.]")).toBeNull();
    expect(screen.queryByTestId("answer")).toBeNull();
    expect(screen.getByTestId("composer-send").disabled).toBe(true);
    expect(screen.getByTestId("composer-send-blocked").textContent).toBe(
      "Answer the permission request first"
    );
    expect(screen.getByTestId("composer-stop")).toBeTruthy();
  });

  it("reads the card the history list says waits, and drops it when the list no longer does", async () => {
    const state = { pending: null, rows: [QUESTION, PAUSED] };
    tracedFetchMock.mockImplementation(backend(state));
    await renderPage();
    expect(screen.queryByTestId("approval-card")).toBeNull();

    const listSays = (approval_pending) =>
      apiClient.get.mockImplementation(async (path) => {
        if (path === "/conversations/") return [{ id: 7, name: "Named", approval_pending }];
        if (path === "/conversations/7") return detail(state.pending);
        return state.rows;
      });
    state.pending = PENDING;
    listSays(true);
    await act(() => refreshConversations());
    expect(await screen.findByTestId("approval-card")).toBeTruthy();

    state.pending = null;
    listSays(false);
    await act(() => refreshConversations());
    await waitFor(() => expect(screen.queryByTestId("approval-card")).toBeNull());
  });

  it("resumes the paused answer in its place when the card is answered", async () => {
    const state = { pending: PENDING, rows: [QUESTION, PAUSED] };
    const resumed = controlledStream();
    tracedFetchMock.mockImplementation(
      backend(state, { "/approvals/ap-1": () => resumed.response })
    );
    await renderPage();
    fireEvent.click(await screen.findByTestId("approval-allow-once"));

    await waitFor(() => expect(callsTo("/approvals/ap-1")).toHaveLength(1));
    const [, options] = callsTo("/approvals/ap-1")[0];
    expect(options.method).toBe("POST");
    expect(JSON.parse(options.body)).toEqual({ decision: "allow_once", reason: null });

    await act(async () => {
      resumed.push({ t: "turn", user_message_id: 1, client_turn_id: null, resumed: true });
      resumed.push(DECIDED);
      resumed.push({ t: "answer", text: "Here are the results." });
    });
    // One answer: the paused row's card became its folded line, the new
    // text below it, and the composer sends (queues) again.
    await waitFor(() =>
      expect(screen.getByTestId("answer").textContent).toBe("Here are the results.")
    );
    expect(screen.queryByTestId("approval-card")).toBeNull();
    const line = screen.getByTestId("approval-line");
    expect(line.getAttribute("data-decision")).toBe("allowed");
    expect(
      screen.getAllByTestId("message").filter((m) => m.dataset.sender === "assistant")
    ).toHaveLength(1);
    expect(screen.getByTestId("composer-send").disabled).toBe(false);

    // The answer ends: the refetch holds the row with its decision, which
    // covers the store's bubble.
    state.pending = null;
    state.rows = [
      QUESTION,
      { ...PAUSED, content: "Here are the results.", trace: [...PAUSED.trace, DECIDED] },
    ];
    await act(async () => {
      resumed.push({ t: "done", user_message_id: 1, assistant_message_id: 2 });
      resumed.end();
    });
    await waitFor(() =>
      expect(
        screen.getAllByTestId("message").find((m) => m.dataset.sender === "assistant").dataset.rowId
      ).toBe("2")
    );
    expect(screen.getAllByTestId("approval-line")).toHaveLength(1);
  });

  it("refuses the card through the stop route on Stop, then reads the conversation again", async () => {
    const state = { pending: PENDING, rows: [QUESTION, PAUSED] };
    tracedFetchMock.mockImplementation(
      backend(state, {
        "/approvals/ap-1/stop": () => {
          state.pending = null;
          state.rows = [
            QUESTION,
            {
              ...PAUSED,
              content: "[The answer was interrupted.]",
              trace: [
                ...PAUSED.trace,
                { ...DECIDED, decision: "refused", by: "stop", scope: null },
              ],
            },
          ];
          return { ok: true, json: async () => ({ approval_id: "ap-1", status: "refused" }) };
        },
      })
    );
    await renderPage();
    await screen.findByTestId("approval-card");
    fireEvent.click(screen.getByTestId("composer-stop"));

    const line = await screen.findByTestId("approval-line");
    expect(line.getAttribute("data-by")).toBe("stop");
    expect(line.textContent).toContain("Refused: you stopped the answer");
    expect(callsTo("/approvals/ap-1/stop")).toHaveLength(1);
    expect(callsTo("/query")).toHaveLength(0);
    expect(screen.getByTestId("message-interrupted")).toBeTruthy();
    expect(screen.queryByTestId("composer-send-blocked")).toBeNull();
  });

  it("reads the conversation again, without an error, when the card was answered elsewhere", async () => {
    const state = { pending: PENDING, rows: [QUESTION, PAUSED] };
    tracedFetchMock.mockImplementation(
      backend(state, {
        "/approvals/ap-1": () => {
          state.pending = null;
          state.rows = [
            QUESTION,
            { ...PAUSED, content: "Done.", trace: [...PAUSED.trace, DECIDED] },
          ];
          return {
            ok: false,
            status: 409,
            json: async () => ({ error: { detail: { reason: "approval_not_pending" } } }),
          };
        },
      })
    );
    await renderPage();
    fireEvent.click(await screen.findByTestId("approval-refuse"));

    await screen.findByTestId("approval-line");
    expect(screen.getByTestId("answer").textContent).toBe("Done.");
    expect(screen.queryByRole("alert")).toBeNull();
    const assistant = screen
      .getAllByTestId("message")
      .find((m) => m.dataset.sender === "assistant");
    expect(within(assistant).queryByTestId("approval-card")).toBeNull();
  });

  it("shows the notices that open a paused answer, never its stored line", async () => {
    const paused = {
      ...PAUSED,
      content: "*Your image was ignored.*\n\n[Waiting for the user's approval.]",
    };
    const state = { pending: PENDING, rows: [QUESTION, paused] };
    tracedFetchMock.mockImplementation(backend(state));
    await renderPage();

    await screen.findByTestId("approval-card");
    const answer = screen.getByTestId("answer").textContent;
    expect(answer).toContain("Your image was ignored.");
    expect(answer).not.toContain("Waiting for the user");
  });

  it("reads the conversation again, without an error, when the stream says the card was answered", async () => {
    const state = { pending: PENDING, rows: [QUESTION, PAUSED] };
    const resumed = controlledStream();
    tracedFetchMock.mockImplementation(
      backend(state, { "/approvals/ap-1": () => resumed.response })
    );
    await renderPage();
    fireEvent.click(await screen.findByTestId("approval-allow-once"));
    await waitFor(() => expect(callsTo("/approvals/ap-1")).toHaveLength(1));

    state.pending = null;
    state.rows = [QUESTION, { ...PAUSED, content: "Done.", trace: [...PAUSED.trace, DECIDED] }];
    await act(async () => {
      resumed.push({
        t: "error",
        text: "[ERROR_MESSAGE_SYSTEM] This request was already answered; nothing was changed.",
        refused: "approval_not_pending",
      });
      resumed.push({ t: "done", user_message_id: null, assistant_message_id: null });
      resumed.end();
    });

    await screen.findByTestId("approval-line");
    expect(screen.getByTestId("answer").textContent).toBe("Done.");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("turns a streamed request into the card once the answer pauses", async () => {
    const state = { pending: null, rows: [] };
    const query = controlledStream();
    tracedFetchMock.mockImplementation(backend(state, { "/query": () => query.response }));
    await renderPage();
    fireEvent.click(screen.getByText("SEND"));
    await waitFor(() => expect(callsTo("/query")).toHaveLength(1));

    state.pending = PENDING;
    state.rows = [QUESTION, PAUSED];
    await act(async () => {
      query.push({ t: "turn", user_message_id: 1, client_turn_id: "x" });
      query.push(REQUEST);
      query.push({ t: "done", user_message_id: 1, assistant_message_id: 2 });
      query.end();
    });
    await waitFor(() => expect(screen.getByTestId("approval-allow-once").disabled).toBe(false));
    expect(screen.getAllByTestId("approval-card")).toHaveLength(1);
    // The paused answer has no bubble of its own: the card stands for it.
    const assistant = screen
      .getAllByTestId("message")
      .find((m) => m.dataset.sender === "assistant");
    expect(within(assistant).queryByTestId("message-bubble")).toBeNull();
    expect(screen.queryByTestId("answer")).toBeNull();
    expect(screen.getByTestId("composer-send").disabled).toBe(true);
  });

  it("disables Edit and Regenerate while the card waits, leaving the last exchange's Delete", async () => {
    const state = { pending: PENDING, rows: [QUESTION, PAUSED] };
    tracedFetchMock.mockImplementation(backend(state));
    await renderPage();
    await screen.findByTestId("approval-card");

    const edit = await screen.findByTestId("message-edit");
    const regenerate = screen.getByTestId("message-regenerate");
    for (const button of [edit, regenerate]) {
      expect(button.disabled).toBe(true);
      expect(button.title).toBe("Answer the permission request first");
    }
    fireEvent.click(regenerate);
    expect(callsTo("/query")).toHaveLength(0);
    expect(screen.getByTestId("message-take-back-last").disabled).toBe(false);
  });
});
