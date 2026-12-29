// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, cleanup } from "@testing-library/react";

// Each row is named for the end-to-end suite: the conversation's id and its
// name are read from the row.

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  tracedFetch: vi.fn(),
}));

vi.mock("react-router-dom", () => ({
  // A row opens its conversation through a link.
  Link: ({ to, children, ...rest }) => (
    <a href={to} {...rest}>
      {children}
    </a>
  ),
  useNavigate: () => vi.fn(),
}));

import RecentConversations from "./RecentConversations.jsx";
afterEach(() => {
  cleanup();
});

describe("RecentConversations — the names it lists", () => {
  it("names each row and its title for the end-to-end suite", () => {
    const { getAllByTestId } = render(
      <RecentConversations items={[{ id: "7", name: "Trip to Lyon", title: "Trip to Lyon" }]} />
    );
    const [row] = getAllByTestId("conversation-row");
    expect(row.getAttribute("data-conversation-id")).toBe("7");
    expect(row.querySelector('[data-testid="conversation-row-name"]').textContent).toBe(
      "Trip to Lyon"
    );
  });
});
