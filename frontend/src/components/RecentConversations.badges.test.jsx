// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, waitFor, act } from "@testing-library/react";

// The history list reads the turn store itself (no prop threading): a row
// whose conversation is being answered shows a small "answering" indicator,
// wherever the user is, and the title shows as it streams while the row is
// still at the default name.

const { tracedFetchMock, navigateMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", () => ({
  // A row opens its conversation through a link.
  Link: ({ to, children, ...rest }) => (
    <a href={to} {...rest}>
      {children}
    </a>
  ),
  useNavigate: () => navigateMock,
}));

import RecentConversations from "./RecentConversations.jsx";
import {
  configureTurnStore,
  resetTurnStore,
  send,
  setPendingApproval,
  setViewing,
} from "../shared/turns/turnStore";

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

// The store's own traffic goes through an injected fetch; `title` and `query`
// are controlled streams.
const storeRoutes =
  ({ detail, rows = [], query, title }) =>
  async (url) => {
    const u = String(url);
    if (u.includes("/query")) return query.response;
    if (u.includes("generate_title")) return title ? title.response : { ok: false, status: 500 };
    if (u.includes("fetch_messages")) return { ok: true, json: async () => rows };
    // The detail endpoint carries the rows: the store's probe reads it alone.
    return { ok: true, json: async () => ({ ...detail, messages: rows }) };
  };

const items = [
  { id: 7, name: "Named chat" },
  { id: 9, name: "Another chat" },
];

beforeEach(() => {
  resetTurnStore();
  tracedFetchMock.mockReset();
  tracedFetchMock.mockImplementation(async () => ({ ok: true, json: async () => [] }));
});
afterEach(cleanup);

describe("the history rows' answering indicator", () => {
  it("shows answering, then answer-ready until the conversation is seen", async () => {
    const query = controlledStream();
    configureTurnStore({
      fetcher: storeRoutes({
        detail: { id: 7, name: "Named chat" },
        rows: [{ id: 1, sender: "user", content: "earlier" }],
        query,
      }),
    });
    render(<RecentConversations items={items} />);
    expect(screen.queryByRole("status")).toBeNull();

    await act(async () => {
      send("7", { question: "hi" });
    });
    const badge = await screen.findByRole("status");
    expect(badge.getAttribute("aria-label")).toBe("Answering");
    expect(badge.getAttribute("data-badge")).toBe("answering");
    // On the answering row only.
    expect(
      screen.getByText("Named chat").closest('[data-testid="conversation-row"]').contains(badge)
    ).toBe(true);
    expect(screen.getAllByRole("status")).toHaveLength(1);

    // The turn ends while nobody views the conversation: the dot says an
    // answer waits, until the conversation is opened.
    await act(async () => {
      query.push('{"t":"answer","text":"ok"}');
      query.push('{"t":"done"}');
      query.end();
    });
    await waitFor(() =>
      expect(screen.getByRole("status").getAttribute("aria-label")).toBe("Answer ready")
    );
    await act(async () => {
      setViewing("7");
    });
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("shows a card waiting for the user's approval, from the store or the history list", async () => {
    configureTurnStore({ fetcher: storeRoutes({ detail: { id: 7, name: "Named chat" } }) });
    // Just opened: the list alone knows conversation 9 waits.
    render(
      <RecentConversations
        items={[
          { id: 7, name: "Named chat", approval_pending: false },
          { id: 9, name: "Another chat", approval_pending: true },
        ]}
      />
    );
    const listed = screen.getByRole("status");
    expect(listed.getAttribute("data-badge")).toBe("approval");
    expect(listed.getAttribute("aria-label")).toBe("Waiting for your approval");
    expect(
      screen.getByText("Another chat").closest('[data-testid="conversation-row"]').contains(listed)
    ).toBe(true);

    // The store learns conversation 7 waits too, and that 9 no longer does.
    await act(async () => {
      setPendingApproval("7", { approval_id: "ap", assistant_message_id: 2, calls: [] });
      setPendingApproval("9", null);
    });
    const badge = screen.getByRole("status");
    expect(badge.getAttribute("data-badge")).toBe("approval");
    expect(
      screen.getByText("Named chat").closest('[data-testid="conversation-row"]').contains(badge)
    ).toBe(true);
  });

  it("shows answer-failed after an error, and seeing the window again clears it", async () => {
    const query = controlledStream();
    configureTurnStore({
      fetcher: storeRoutes({
        detail: { id: 7, name: "Named chat" },
        rows: [{ id: 1, sender: "user", content: "earlier" }],
        query,
      }),
    });
    render(<RecentConversations items={items} />);

    // The page shows the conversation, but the window is hidden: the end
    // still marks it unseen.
    setViewing("7");
    Object.defineProperty(document, "hidden", { configurable: true, value: true });
    try {
      await act(async () => {
        send("7", { question: "hi" });
      });
      await screen.findByRole("status");
      await act(async () => {
        query.push('{"t":"error","text":"[ERROR_MESSAGE_SYSTEM] failed"}');
        query.push('{"t":"done"}');
        query.end();
      });
      await waitFor(() =>
        expect(screen.getByRole("status").getAttribute("aria-label")).toBe("Answer failed")
      );

      // The window comes back to it: the answer is seen.
      Object.defineProperty(document, "hidden", { configurable: true, value: false });
      await act(async () => {
        document.dispatchEvent(new Event("visibilitychange"));
      });
      expect(screen.queryByRole("status")).toBeNull();
    } finally {
      Object.defineProperty(document, "hidden", { configurable: true, value: false });
    }
  });

  it("shows the title as it streams on a row still at the default name; a real name wins", async () => {
    const query = controlledStream();
    const title = controlledStream();
    configureTurnStore({
      fetcher: storeRoutes({
        detail: { id: 7, name: "New Conversation" },
        rows: [],
        query,
        title,
      }),
    });
    const untitled = [
      { id: 7, name: "New Conversation" },
      { id: 9, name: "Another chat" },
    ];
    const { rerender } = render(<RecentConversations items={untitled} />);
    // The default name shows translated ("New Conversation" in English).
    expect(screen.getByText("New Conversation")).toBeTruthy();

    await act(async () => {
      send("7", { question: "hi" });
    });
    await act(async () => {
      title.push("Sun facts");
    });
    await screen.findByText("Sun facts");

    // The refetch brought the stored name: the draft yields to it.
    rerender(
      <RecentConversations
        items={[
          { id: 7, name: "Renamed by hand" },
          { id: 9, name: "Another chat" },
        ]}
      />
    );
    expect(screen.getByText("Renamed by hand")).toBeTruthy();
    expect(screen.queryByText("Sun facts")).toBeNull();
    await act(async () => {
      title.end();
      query.push('{"t":"done"}');
      query.end();
    });
  });

  it("shows a conversation whose message waits behind another as waiting", async () => {
    const query = controlledStream();
    configureTurnStore({
      fetcher: storeRoutes({
        detail: { id: 7, name: "Named chat" },
        rows: [{ id: 1, sender: "user", content: "earlier" }],
        query,
      }),
    });
    render(<RecentConversations items={items} />);
    await act(async () => {
      send("7", { question: "hi" });
    });
    await screen.findByRole("status");
    await act(async () => {
      send("9", { question: "me next" });
    });
    const label = (name) =>
      screen
        .getByText(name)
        .closest('[data-testid="conversation-row"]')
        .querySelector('[role="status"]')
        ?.getAttribute("aria-label");
    // The conversation being answered shows as answering, the other waits.
    expect(label("Named chat")).toBe("Answering");
    expect(label("Another chat")).toBe("Waiting");
    await act(async () => {
      query.end();
    });
  });

  it("yields to the row's action icons on hover or focus (CSS classes carry it)", async () => {
    const query = controlledStream();
    configureTurnStore({
      fetcher: storeRoutes({
        detail: { id: 7, name: "Named chat" },
        rows: [{ id: 1, sender: "user", content: "earlier" }],
        query,
      }),
    });
    render(<RecentConversations items={items} />);
    await act(async () => {
      send("7", { question: "hi" });
    });
    const badge = await screen.findByRole("status");
    expect(badge.className).toContain("group-hover:opacity-0");
    expect(badge.className).toContain("group-focus-within:opacity-0");
    // The row stays in the Tab order while answering: its actions are
    // reachable (the section is never inert during a turn).
    const action = screen.getAllByLabelText("Delete conversation")[0];
    expect(action.getAttribute("tabindex")).toBe("0");
    expect(action.closest("[inert]")).toBeNull();
    await act(async () => {
      query.end();
    });
  });
});
