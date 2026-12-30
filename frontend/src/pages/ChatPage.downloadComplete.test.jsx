// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, cleanup, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

// A completed download is surfaced by the DownloadModalContext as an
// incrementing completionCount (context STATE). A user sitting on the Chat
// page during a download must see the model list refresh when that counter
// ticks — otherwise the page keeps showing "No current local models found"
// until they navigate away and back (#303). Mirrors the LandingPage
// downloadComplete coverage (#205).

const { ctx } = vi.hoisted(() => ({ ctx: { completionCount: 0 } }));

// The context value carries completionCount; the test drives it via `ctx`.
vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ open: vi.fn(), completionCount: ctx.completionCount }),
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn() },
  apiClient: { get: vi.fn() },
  tracedFetch: vi.fn(),
}));

// Stub the heavy children — none are needed to observe the refresh fetch.
vi.mock("../components/QuestionInput", () => ({ default: () => null }));
vi.mock("../components/modals/ErrorModal", () => ({ default: () => null }));

import apiClient from "../services/api/client";
import ChatPage from "./ChatPage.jsx";
import { rememberSuccessor } from "../shared/modelSuccessors";

const MODELS = [{ id: 7, name: "Alpha Model" }];

const localCalls = () =>
  apiClient.get.mock.calls.filter(([path]) => String(path).includes("/llms/local"));

const renderPage = () =>
  render(
    <MemoryRouter initialEntries={["/erudi/chat"]}>
      <ChatPage />
    </MemoryRouter>
  );

beforeEach(() => {
  ctx.completionCount = 0;
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async (path) => (path === "/llms/local" ? [] : []));
});
afterEach(() => {
  cleanup();
});

describe("ChatPage refresh on download completion (#303)", () => {
  it("replaces the no-model line with the model line once the refreshed list has models", async () => {
    const { rerender, queryByText, queryByTestId } = renderPage();

    await waitFor(() => expect(queryByText(/No model on this computer/)).toBeTruthy());

    apiClient.get.mockImplementation(async (path) => (path === "/llms/local" ? MODELS : []));
    ctx.completionCount = 1;
    rerender(
      <MemoryRouter initialEntries={["/erudi/chat"]}>
        <ChatPage />
      </MemoryRouter>
    );

    await waitFor(() => expect(queryByText(/No model on this computer/)).toBeNull());
    expect(queryByTestId("home-model-line")).toBeTruthy();
  });

  it("moves the pick to the model an update replaced it with", async () => {
    apiClient.get.mockImplementation(async (path) =>
      path === "/llms/local" ? [MODELS[0], { id: 1, name: "Qwen3 4B" }] : {}
    );
    const page = () => (
      <MemoryRouter initialEntries={["/erudi/chat?model=1"]}>
        <ChatPage />
      </MemoryRouter>
    );
    const { rerender, getByTestId } = render(page());
    await waitFor(() => expect(getByTestId("home-model-line").textContent).toContain("Qwen3 4B"));

    rememberSuccessor({ id: 1, name: "Qwen3 4B" }, 71);
    apiClient.get.mockImplementation(async (path) =>
      path === "/llms/local" ? [MODELS[0], { id: 71, name: "Qwen3.5 4B" }] : {}
    );
    ctx.completionCount = 1;
    rerender(page());
    await waitFor(() => expect(getByTestId("home-model-line").textContent).toContain("Qwen3.5 4B"));
  });

  it("does not refresh on mount when no download has completed", async () => {
    renderPage();
    await waitFor(() => expect(localCalls().length).toBeGreaterThan(0));
    // The mount fetch hits /llms/local exactly once; the completion effect
    // stays inert while completionCount is 0.
    expect(localCalls().length).toBe(1);
  });
});
