// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

// The answer keeps running while the user looks elsewhere. The turn belongs
// to the session store, not to the page: switching conversation shows the new
// one AT ONCE (the old thread is never frozen under the new URL), coming back
// reattaches to the accumulated text and the live stream, and a turn that
// ended out of sight is read from the DB at the next display — no ghost
// answer, and never another conversation's bubbles.

const { tracedFetchMock, navigateMock, paramsMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  paramsMock: { id: "7" },
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  apiClient: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", () => ({
  useParams: () => paramsMock,
  useNavigate: () => navigateMock,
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
import apiClient from "../services/api/client";
import { resetTurnStore } from "../shared/turns/turnStore";

const encoder = new TextEncoder();

function controlledStream() {
  const queue = [];
  let waiting = null;
  let ended = false;
  const deliver = (chunk) => {
    if (waiting) {
      const resolve = waiting;
      waiting = null;
      resolve(chunk);
    } else {
      queue.push(chunk);
    }
  };
  return {
    response: {
      ok: true,
      body: {
        getReader: () => ({
          read: () =>
            new Promise((resolve) => {
              if (queue.length) resolve(queue.shift());
              else if (ended) resolve({ done: true, value: undefined });
              else waiting = resolve;
            }),
        }),
      },
    },
    push: (line) => deliver({ done: false, value: encoder.encode(line + "\n") }),
    end: () => {
      ended = true;
      deliver({ done: true, value: undefined });
    },
  };
}

// Per-conversation rows and details; A is conversation 7, B is 8.
let rows;
const DETAILS = {
  7: { id: 7, name: "A conversation", llm_id: 1, temperature: 0.7, top_p: 0.9, custom_prompt: "" },
  8: { id: 8, name: "B conversation", llm_id: 1, temperature: 0.7, top_p: 0.9, custom_prompt: "" },
};

let queryStream;
const routeFetch = async (url) => {
  const u = String(url);
  const match = u.match(/\/conversations\/(\d+)(\/\w+)?/);
  if (match?.[2] === "/query") return queryStream.response;
  if (match?.[2] === "/fetch_messages") return { ok: true, json: async () => rows[match[1]] };
  if (match && !match[2]) return { ok: true, json: async () => DETAILS[match[1]] };
  return { ok: true, json: async () => [] };
};

const answers = () => screen.queryAllByTestId("answer").map((n) => n.textContent);

const renderAndSettle = async () => {
  const view = render(<ConversationPage />);
  await waitFor(() => expect(apiClient.get).toHaveBeenCalled());
  await act(async () => {});
  await screen.findByText("SEND");
  return view;
};

const switchTo = (rerender, id) => {
  paramsMock.id = id;
  rerender(<ConversationPage />);
};

beforeEach(() => {
  Element.prototype.scrollTo = () => {};
  resetTurnStore();
  paramsMock.id = "7";
  queryStream = controlledStream();
  rows = {
    7: [{ id: 1, sender: "user", content: "earlier in A" }],
    8: [{ id: 2, sender: "user", content: "B's own message" }],
  };
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(routeFetch);
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async (path) => {
    const match = String(path).match(/\/conversations\/(\d+)\/fetch_messages/);
    return match ? rows[match[1]] : [];
  });
});
afterEach(cleanup);

describe("the answer keeps running while I look elsewhere", () => {
  it("shows the new conversation at once while the old one's turn runs, without its bubbles", async () => {
    const { rerender } = await renderAndSettle();
    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      queryStream.push('{"t":"answer","text":"A streams"}');
    });
    await waitFor(() => expect(answers()).toContain("A streams"));

    switchTo(rerender, "8");

    // B's rows show at once — the load is never frozen by A's turn.
    await screen.findByText("B's own message");
    expect(screen.queryByText("earlier in A")).toBeNull();
    // And none of A's bubbles leak into B.
    expect(answers()).not.toContain("A streams");
    queryStream.end();
  });

  it("reattaches on return: the accumulated text shows, then keeps growing live", async () => {
    const { rerender } = await renderAndSettle();
    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      queryStream.push('{"t":"answer","text":"written before leaving"}');
    });
    await waitFor(() => expect(answers()).toContain("written before leaving"));

    switchTo(rerender, "8");
    await screen.findByText("B's own message");
    // The turn keeps accumulating while the page shows B.
    await act(async () => {
      queryStream.push('{"t":"answer","text":" and while away"}');
    });

    switchTo(rerender, "7");
    // Everything written so far is there...
    await waitFor(() => expect(answers()).toContain("written before leaving and while away"));
    // ...and the rest arrives live.
    await act(async () => {
      queryStream.push('{"t":"answer","text":" and after returning"}');
    });
    await waitFor(() =>
      expect(answers()).toContain("written before leaving and while away and after returning")
    );

    // The end refetches: the persisted rows cover the tail, with one copy.
    rows[7] = [
      { id: 1, sender: "user", content: "earlier in A" },
      { id: 3, sender: "user", content: "hi" },
      {
        id: 4,
        sender: "llm",
        content: "written before leaving and while away and after returning",
      },
    ];
    await act(async () => {
      queryStream.push('{"t":"done"}');
      queryStream.end();
    });
    await waitFor(() =>
      expect(
        answers().filter((t) => t === "written before leaving and while away and after returning")
      ).toHaveLength(1)
    );
  });

  it("a turn that ended out of sight is read from the DB at the next display (no ghost answer)", async () => {
    const { rerender } = await renderAndSettle();
    fireEvent.click(screen.getByText("SEND"));
    await act(async () => {
      queryStream.push('{"t":"answer","text":"finished while away"}');
    });
    await waitFor(() => expect(answers()).toContain("finished while away"));

    switchTo(rerender, "8");
    await screen.findByText("B's own message");

    // The turn ends while B is shown; the DB now holds the exchange.
    rows[7] = [
      { id: 1, sender: "user", content: "earlier in A" },
      { id: 3, sender: "user", content: "hi" },
      { id: 4, sender: "llm", content: "finished while away" },
    ];
    await act(async () => {
      queryStream.push('{"t":"done"}');
      queryStream.end();
    });

    switchTo(rerender, "7");
    // The store's settled tail answers at once; the rows come from a read
    // that lands later. Wait for that read (the first row of A's thread)
    // before judging the copies, so the check does not depend on the order
    // the two arrive in.
    await screen.findByText("earlier in A");
    // One copy: the persisted row, the store's settled tail acknowledged.
    await waitFor(() =>
      expect(answers().filter((t) => t === "finished while away")).toHaveLength(1)
    );
  });
});
