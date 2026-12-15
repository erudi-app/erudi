// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor } from "@testing-library/react";

// #136 C: attached images must reach the arena request payload (they were
// silently dropped: handleAsk ignored QuestionInput's images argument).
// Stopping a comparison: ArenaPage.fluid.test.jsx. Live settings (#218):
// ArenaPage.samplingDefaults.test.jsx.

const { tracedFetchMock } = vi.hoisted(() => ({ tracedFetchMock: vi.fn() }));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn() },
  apiClient: { get: vi.fn() },
  tracedFetch: tracedFetchMock,
}));

vi.mock("../components/Sidebar", () => ({ default: () => null }));
vi.mock("../components/GradientBox", () => ({ default: ({ children }) => <div>{children}</div> }));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div>{content}</div>,
}));
vi.mock("../components/modals/CustomizePromptModal", () => ({ default: () => null }));
vi.mock("../components/HeaderBar", () => ({
  default: ({ currentModel }) => <div>{`panel:${currentModel}`}</div>,
}));
// The composer is exercised through its contract: onSend(question, images,
// imagePaths) and the canAttachImages vision gate.
vi.mock("../components/QuestionInput", () => ({
  default: ({ onSend, canAttachImages }) => (
    <div>
      <div data-testid="can-attach">{String(canAttachImages)}</div>
      <button onClick={() => onSend("what is this?", ["data:image/png;base64,AAA"], [""])}>
        SEND_WITH_IMAGE
      </button>
    </div>
  ),
}));

import apiClient from "../services/api/client";
import ArenaPage from "./ArenaPage.jsx";
import { resetArenaStore } from "../shared/turns/arenaStore";

/** Minimal streaming Response stub: an already-finished, empty body. */
const doneStream = () => ({
  ok: true,
  body: { getReader: () => ({ read: async () => ({ done: true, value: undefined }) }) },
});

const renderWithModels = async (models) => {
  apiClient.get.mockResolvedValue(models);
  render(<ArenaPage />);
  // Both initial panels are built once the models list resolves.
  await screen.findAllByText(`panel:${models[0].name}`);
};

beforeEach(() => {
  // The comparison lives in the app-level Arena store: each test starts
  // from a fresh Arena.
  resetArenaStore();
  tracedFetchMock.mockReset();
  tracedFetchMock.mockResolvedValue(doneStream());
  apiClient.get.mockReset();
});
afterEach(() => {
  cleanup();
});

describe("ArenaPage images (#136 C)", () => {
  it("sends attached images in every panel's request payload", async () => {
    await renderWithModels([{ id: 1, name: "m1", supports_vision: true }]);

    fireEvent.click(screen.getByText("SEND_WITH_IMAGE"));

    await waitFor(() => expect(tracedFetchMock).toHaveBeenCalledTimes(2));
    for (const [, options] of tracedFetchMock.mock.calls) {
      expect(JSON.parse(options.body).images).toEqual(["data:image/png;base64,AAA"]);
    }
    // The attachment stays visible in the user bubble of both panels.
    expect(screen.getAllByAltText("attachment 1")).toHaveLength(2);
  });

  it("enables image attach when at least one panel model supports vision", async () => {
    await renderWithModels([
      { id: 1, name: "m1", supports_vision: false },
      { id: 2, name: "m2", supports_vision: true },
    ]);
    expect(screen.getByTestId("can-attach").textContent).toBe("true");
  });

  it("disables image attach when every panel model is text-only", async () => {
    await renderWithModels([
      { id: 1, name: "m1", supports_vision: false },
      { id: 2, name: "m2", supports_vision: false },
    ]);
    expect(screen.getByTestId("can-attach").textContent).toBe("false");
  });
});

describe("ArenaPage animation timers (#532)", () => {
  it("clears the add-panel animation timers when the page unmounts", async () => {
    apiClient.get.mockResolvedValue([{ id: 1, name: "m1" }]);
    const { unmount } = render(<ArenaPage />);
    await screen.findAllByText("panel:m1");
    vi.useFakeTimers();
    try {
      fireEvent.click(screen.getByTitle("Add chat panel"));
      const pending = vi.getTimerCount();
      expect(pending).toBeGreaterThan(0);
      unmount();
      // Every animation timer the click scheduled is gone with the page: none
      // can fire into an unmounted tree after the test environment is torn down.
      expect(vi.getTimerCount()).toBeLessThan(pending);
      vi.runOnlyPendingTimers();
    } finally {
      vi.useRealTimers();
    }
  });
});
