// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, waitFor, act, fireEvent } from "@testing-library/react";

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
  useNavigate: () => navigateMock,
}));

import ChatCollapsibleSection from "./ChatCollapsibleSection.jsx";
import { configureTurnStore, resetTurnStore, send } from "../shared/turns/turnStore";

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
    return { ok: true, json: async () => detail };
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
  it("shows on the answering conversation's row, with its translated label, and ends with the turn", async () => {
    const query = controlledStream();
    configureTurnStore({
      fetcher: storeRoutes({
        detail: { id: 7, name: "Named chat" },
        rows: [{ id: 1, sender: "user", content: "earlier" }],
        query,
      }),
    });
    render(<ChatCollapsibleSection title="Previous Chats" items={items} />);
    expect(screen.queryByRole("status")).toBeNull();

    await act(async () => {
      send("7", { question: "hi" });
    });
    const badge = await screen.findByRole("status");
    expect(badge.getAttribute("aria-label")).toBe("Answering");
    // On the answering row only.
    expect(screen.getByText("Named chat").parentElement.contains(badge)).toBe(true);
    expect(screen.getAllByRole("status")).toHaveLength(1);

    await act(async () => {
      query.push('{"t":"answer","text":"ok"}');
      query.push('{"t":"done"}');
      query.end();
    });
    await waitFor(() => expect(screen.queryByRole("status")).toBeNull());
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
    const { rerender } = render(<ChatCollapsibleSection title="Previous Chats" items={untitled} />);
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
      <ChatCollapsibleSection
        title="Previous Chats"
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

  it("yields to the row's action icons on hover or focus (CSS classes carry it)", async () => {
    const query = controlledStream();
    configureTurnStore({
      fetcher: storeRoutes({
        detail: { id: 7, name: "Named chat" },
        rows: [{ id: 1, sender: "user", content: "earlier" }],
        query,
      }),
    });
    render(<ChatCollapsibleSection title="Previous Chats" items={items} />);
    await act(async () => {
      send("7", { question: "hi" });
    });
    const badge = await screen.findByRole("status");
    expect(badge.className).toContain("group-hover:opacity-0");
    expect(badge.className).toContain("group-focus-within:opacity-0");
    // The row stays in the Tab order while answering: its actions are
    // reachable (the section is never inert during a turn).
    fireEvent.focus(screen.getAllByLabelText("Delete conversation")[0]);
    await act(async () => {
      query.end();
    });
  });
});
