// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter, Routes, Route } from "react-router-dom";

// The home page has three states: no installed model at all, only KB
// assistants whose base model was deleted (nothing can answer: guidance, not
// a picker asking for a pick with nothing to pick), and a selectable model
// (#690). Without a model the composer stays, disabled, and one line leads to
// the Models page instead of the model line. The list may also become empty
// after a refresh.

const { downloadState } = vi.hoisted(() => ({ downloadState: { completionCount: 0 } }));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn() },
  tracedFetch: vi.fn(),
}));

vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ open: vi.fn(), completionCount: downloadState.completionCount }),
}));

vi.mock("../components/QuestionInput", () => ({
  default: ({ disabled }) => <div data-testid="composer" data-disabled={String(disabled)} />,
}));
// The first-launch dialog has its own tests (WelcomeDialog.test.jsx).
vi.mock("../components/WelcomeDialog", () => ({
  default: ({ active }) => <div data-testid="welcome-dialog" data-active={String(active)} />,
}));
vi.mock("../components/modals/ErrorModal", () => ({ default: () => null }));

import apiClient from "../services/api/client";
import ChatPage from "./ChatPage.jsx";

const ORPHAN = {
  id: 9,
  name: "Nimbus Assistant",
  kb_id: 3,
  is_attached_to_kb: true,
  weights_available: false,
};
const HEALTHY = { id: 42, name: "Beta Model", weights_available: true };

const useModels = (models) => {
  apiClient.get.mockImplementation(async (path) => (path === "/llms/local" ? models : []));
};

const tree = () => (
  <MemoryRouter initialEntries={["/erudi/chat"]}>
    <Routes>
      <Route path="/erudi/chat" element={<ChatPage />} />
      <Route path="/erudi/models" element={<div>models page</div>} />
    </Routes>
  </MemoryRouter>
);

beforeEach(() => {
  apiClient.get.mockReset();
  downloadState.completionCount = 0;
});
afterEach(() => {
  cleanup();
});

const composerDisabled = () => screen.getByTestId("composer").dataset.disabled === "true";

describe("ChatPage empty states (#690)", () => {
  it("disables the composer and leads to the Models page when nothing is installed", async () => {
    useModels([]);
    render(tree());
    const line = await screen.findByTestId("home-no-model");
    expect(line.textContent).toBe("No model on this computer — Choose a model");
    expect(composerDisabled()).toBe(true);
    expect(screen.queryByTestId("home-model-line")).toBeNull();
    // The greeting stays.
    expect(screen.getByTestId("home-greeting").textContent).toMatch(/what can I do for you\?/);
  });

  it("opens the welcome dialog over the home page only while no model is installed", async () => {
    useModels([]);
    const view = render(tree());
    await screen.findByTestId("home-no-model");
    expect(screen.getByTestId("welcome-dialog").dataset.active).toBe("true");
    view.unmount();

    useModels([HEALTHY]);
    render(tree());
    await screen.findByTestId("home-model-line");
    expect(screen.getByTestId("welcome-dialog").dataset.active).toBe("false");
  });

  it("shows guidance, not the red picker, when only orphaned assistants exist", async () => {
    useModels([ORPHAN]);
    render(tree());
    expect(await screen.findByText(/was deleted/)).toBeTruthy();
    expect(screen.getByTestId("home-no-model").textContent).toContain(
      "Your assistants have no model to run on — Download a model"
    );
    expect(screen.queryByRole("button", { name: "Please select a model" })).toBeNull();
    expect(composerDisabled()).toBe(true);
    expect(screen.queryByRole("button", { name: "Re-bind the assistant" })).toBeNull();
  });

  it("falls back to the no-model line when a plain model lost its weights", async () => {
    useModels([{ id: 5, name: "Gone Model", weights_available: false }]);
    render(tree());
    expect(await screen.findByText(/No model on this computer/)).toBeTruthy();
    expect(screen.queryByText(/was deleted/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Please select a model" })).toBeNull();
  });

  it("falls back to the no-model line when a plain model and an assistant both lack weights", async () => {
    useModels([ORPHAN, { id: 5, name: "Gone Model", weights_available: false }]);
    render(tree());
    expect(await screen.findByText(/No model on this computer/)).toBeTruthy();
  });

  it.each([
    ["no model", [], "Choose a model"],
    ["only orphaned assistants", [ORPHAN], "Download a model"],
  ])("opens the Models page from the line's link, with %s", async (_label, models, name) => {
    useModels(models);
    render(tree());
    fireEvent.click(await screen.findByRole("link", { name }));
    expect(await screen.findByText("models page")).toBeTruthy();
  });

  it("shows the model line once a model is installed, and drops it when a refresh returns none", async () => {
    useModels([HEALTHY]);
    const view = render(tree());
    expect(await screen.findByTestId("home-model-line")).toBeTruthy();
    expect(composerDisabled()).toBe(false);

    useModels([]);
    downloadState.completionCount = 1;
    view.rerender(tree());
    await waitFor(() => expect(screen.getByText(/No model on this computer/)).toBeTruthy());
    expect(composerDisabled()).toBe(true);
    expect(screen.queryByTestId("home-model-line")).toBeNull();
  });

  it.each([
    ["without a model", []],
    ["with a model", [HEALTHY]],
  ])("shows no note about the language to chat in, %s", async (_label, models) => {
    useModels(models);
    render(tree());
    if (models.length) await screen.findByTestId("home-model-line");
    else await screen.findByTestId("home-no-model");
    // The keys are gone: a restored note would show them raw.
    expect(screen.queryByText(/languageNote/)).toBeNull();
  });
});
