// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor } from "@testing-library/react";

// Non-mutating interactions of RecentConversations: opening a conversation,
// the open one marked, refresh (success + failure) and the empty state.
// The DELETE and PATCH mutations are pinned in their own test files.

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
  // A row opens its conversation through a link.
  Link: ({ to, children, ...rest }) => (
    <a href={to} {...rest}>
      {children}
    </a>
  ),
  useNavigate: () => navigateMock,
}));

import RecentConversations from "./RecentConversations.jsx";

const items = [
  { id: "7", name: "My chat" },
  { id: "8", name: "Other chat" },
];

beforeEach(() => {
  tracedFetchMock.mockReset();
  navigateMock.mockReset();
});
afterEach(() => {
  cleanup();
});

describe("RecentConversations interactions", () => {
  it("makes each row a link to its conversation", () => {
    render(<RecentConversations items={items} selectedId="8" />);

    const link = screen.getByRole("link", { name: "My chat" });
    expect(link.getAttribute("href")).toBe("/erudi/conversations/7");
  });

  it("marks the open conversation, whatever the type of its id", () => {
    render(<RecentConversations items={items} selectedId={8} />);

    const rows = screen.getAllByTestId("conversation-row");
    expect(rows[1].querySelector("a").getAttribute("aria-current")).toBe("page");
    expect(rows[1].className).toContain("bg-white/10");
    expect(rows[0].querySelector("a").getAttribute("aria-current")).toBeNull();
  });

  it("shows the read error it is given above the list", () => {
    render(<RecentConversations items={items} loadError="Could not load" />);
    expect(screen.getByRole("alert").textContent).toBe("Could not load");
    expect(screen.getByText("My chat")).toBeDefined();
  });

  it("shows the empty state when there are no conversations", () => {
    render(<RecentConversations items={[]} />);
    expect(screen.getByText("Nothing here…")).toBeDefined();
  });

  it("refresh awaits onRefresh, showing a spinner meanwhile", async () => {
    let resolveRefresh;
    const onRefresh = vi.fn(() => new Promise((resolve) => (resolveRefresh = resolve)));
    render(<RecentConversations items={items} onRefresh={onRefresh} />);

    fireEvent.click(screen.getByLabelText("Refresh conversations"));

    // The list is replaced by a spinner while the refresh is in flight.
    await waitFor(() => expect(screen.queryByText("My chat")).toBeNull());
    await waitFor(() => expect(onRefresh).toHaveBeenCalledTimes(1));

    resolveRefresh();
    await waitFor(() => expect(screen.getByText("My chat")).toBeDefined());
  });

  it("a failing refresh surfaces an error modal that can be closed", async () => {
    const onRefresh = vi.fn(async () => {
      throw new Error("backend gone");
    });
    render(<RecentConversations items={items} onRefresh={onRefresh} />);

    fireEvent.click(screen.getByLabelText("Refresh conversations"));
    await waitFor(() =>
      expect(screen.getByText(/Failed to refresh conversations: backend gone/)).toBeDefined()
    );

    fireEvent.click(screen.getByRole("button", { name: /close/i }));
    await waitFor(() => expect(screen.queryByText(/Failed to refresh conversations/)).toBeNull());
  });
});
