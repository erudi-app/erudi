// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, cleanup } from "@testing-library/react";

// The history list records the names it shows: a system notification is
// titled from them when an answer ends, without asking the backend.

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn(async () => []) },
  tracedFetch: vi.fn(),
}));

vi.mock("react-router-dom", () => ({
  useNavigate: () => vi.fn(),
}));

import ChatCollapsibleSection from "./ChatCollapsibleSection.jsx";
import { conversationName, resetConversationTitles } from "../shared/conversationTitles";

beforeEach(() => {
  resetConversationTitles();
});
afterEach(() => {
  cleanup();
});

describe("ChatCollapsibleSection — the names it lists", () => {
  it("records every listed conversation's name, and a rename the list carries", () => {
    const { rerender } = render(
      <ChatCollapsibleSection
        title="History"
        items={[
          { id: "7", name: "Trip to Lyon", title: "Trip to Lyon" },
          { id: "8", name: "Taxes", title: "Taxes" },
        ]}
      />
    );
    expect(conversationName("7")).toBe("Trip to Lyon");
    expect(conversationName("8")).toBe("Taxes");

    rerender(
      <ChatCollapsibleSection
        title="History"
        items={[{ id: "7", name: "Lyon, final plan", title: "Lyon, final plan" }]}
      />
    );
    expect(conversationName("7")).toBe("Lyon, final plan");
  });

  it("names each row and its title for the end-to-end suite", () => {
    const { getAllByTestId } = render(
      <ChatCollapsibleSection
        title="History"
        items={[{ id: "7", name: "Trip to Lyon", title: "Trip to Lyon" }]}
      />
    );
    const [row] = getAllByTestId("conversation-row");
    expect(row.getAttribute("data-conversation-id")).toBe("7");
    expect(row.querySelector('[data-testid="conversation-row-name"]').textContent).toBe(
      "Trip to Lyon"
    );
  });
});
