// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

// The home page's greeting is longer than the composer's column in the large
// type it is set in: it takes the page's width, so it stays on one line
// whenever the page has room for it. jsdom lays nothing out, so the test
// reads the structure that decides the width.

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn().mockResolvedValue([]) },
  tracedFetch: vi.fn(),
}));
vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ open: vi.fn(), completionCount: 0 }),
}));
vi.mock("../components/QuestionInput", () => ({ default: () => <div data-testid="composer" /> }));
vi.mock("../components/WelcomeDialog", () => ({ default: () => null }));
vi.mock("../components/modals/ErrorModal", () => ({ default: () => null }));

import ChatPage from "./ChatPage.jsx";

afterEach(cleanup);

describe("ChatPage greeting", () => {
  it("is not held to the composer's column", () => {
    render(
      <MemoryRouter>
        <ChatPage />
      </MemoryRouter>
    );
    const greeting = screen.getByTestId("home-greeting");
    const column = screen.getByTestId("composer").closest('[class*="w-[700px]"]');
    expect(column).not.toBeNull();
    expect(column.contains(greeting)).toBe(false);
  });

  it("wraps as one centred paragraph, its icon in the text", () => {
    render(
      <MemoryRouter>
        <ChatPage />
      </MemoryRouter>
    );
    const greeting = screen.getByTestId("home-greeting");
    expect(greeting.classList).toContain("text-center");
    expect(greeting.classList).toContain("text-balance");
    // A flex row would keep the icon in a column of its own beside a
    // wrapped, narrower block of text.
    expect(greeting.classList).not.toContain("flex");
    expect(greeting.querySelector("svg").classList).toContain("inline-block");
  });
});
