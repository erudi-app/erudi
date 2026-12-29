// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

// The heading's controls are real buttons (#766): the "Recents" toggle and
// the refresh button are reachable with Tab and work with Enter / Space, and
// refreshing never folds the list. A row is a link: Tab reaches it, Enter
// follows it.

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
  useNavigate: () => navigateMock,
  // A row opens its conversation through a link.
  Link: ({ to, children, ...rest }) => (
    <a href={to} {...rest}>
      {children}
    </a>
  ),
}));

import RecentConversations from "./RecentConversations.jsx";

const items = [{ id: "7", name: "My chat" }];

beforeEach(() => {
  tracedFetchMock.mockReset();
  navigateMock.mockReset();
});
afterEach(cleanup);

const toggleButton = () => screen.getByRole("button", { name: /Recents/ });

describe("RecentConversations keyboard access (#766)", () => {
  it("reaches the toggle, the refresh button, the row and its actions with Tab", async () => {
    const user = userEvent.setup();
    render(<RecentConversations items={items} />);
    await user.tab();
    expect(document.activeElement).toBe(toggleButton());
    await user.tab();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Refresh conversations" })
    );
    await user.tab();
    // The row itself: a link to its conversation, which Enter follows.
    expect(document.activeElement).toBe(screen.getByRole("link", { name: "My chat" }));
    expect(document.activeElement.getAttribute("href")).toBe("/erudi/conversations/7");
    await user.tab();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Export as Markdown" }));
  });

  it("refreshes with Space without folding the list", async () => {
    const user = userEvent.setup();
    const onRefresh = vi.fn(async () => {});
    render(<RecentConversations items={items} onRefresh={onRefresh} />);
    screen.getByRole("button", { name: "Refresh conversations" }).focus();
    await user.keyboard(" ");
    await waitFor(() => expect(onRefresh).toHaveBeenCalledTimes(1));
    expect(toggleButton().getAttribute("aria-expanded")).toBe("true");
  });

  it("folds and unfolds the list with aria-expanded", async () => {
    const user = userEvent.setup();
    render(<RecentConversations items={items} />);
    const toggle = toggleButton();
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(screen.queryByText("My chat")).toBeTruthy();
    toggle.focus();
    await user.keyboard("{Enter}");
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText("My chat")).toBeNull();
    await user.keyboard("{Enter}");
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
  });
});
