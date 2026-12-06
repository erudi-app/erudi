// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, act, waitFor } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import AttentionBridge from "./AttentionBridge";

// Mounted once inside the Router: connects the answer sources to the main
// process and opens the page a notification click asks for.

function LocationProbe() {
  return <div data-testid="location">{useLocation().pathname}</div>;
}

function fakeApi({ pending = null } = {}) {
  const api = {
    open: null,
    answerEnded: vi.fn(),
    setUnseen: vi.fn(),
    takePendingOpen: vi.fn(async () => pending),
    onOpen: vi.fn((listener) => {
      api.open = listener;
      return () => {
        api.open = null;
      };
    }),
  };
  return api;
}

const source = {
  source: "conversation",
  subscribe: () => () => {},
  unseenKeys: () => ["3"],
  isDisplayed: () => false,
  pathFor: (key) => `/erudi/conversations/${key}`,
  onAnswerEnded: () => () => {},
};

function renderBridge(api) {
  window.attentionAPI = api;
  return render(
    <MemoryRouter initialEntries={["/erudi/models"]}>
      <AttentionBridge sources={[source]} />
      <LocationProbe />
    </MemoryRouter>
  );
}

afterEach(() => {
  cleanup();
  delete window.attentionAPI;
});

describe("AttentionBridge", () => {
  it("hands main the unseen answers when it mounts", () => {
    const api = fakeApi();
    renderBridge(api);
    expect(api.setUnseen).toHaveBeenCalledWith([{ source: "conversation", key: "3" }]);
  });

  it("opens the conversation a notification click names", () => {
    const api = fakeApi();
    renderBridge(api);
    act(() => api.open({ source: "conversation", key: "7" }));
    expect(screen.getByTestId("location").textContent).toBe("/erudi/conversations/7");
  });

  it("keeps one connection across navigations", () => {
    const api = fakeApi();
    renderBridge(api);
    act(() => api.open({ source: "conversation", key: "7" }));
    act(() => api.open({ source: "conversation", key: "8" }));
    expect(screen.getByTestId("location").textContent).toBe("/erudi/conversations/8");
    expect(api.onOpen).toHaveBeenCalledTimes(1);
  });

  it("opens the conversation clicked while there was no window", async () => {
    renderBridge(fakeApi({ pending: { source: "conversation", key: "5" } }));
    await waitFor(() =>
      expect(screen.getByTestId("location").textContent).toBe("/erudi/conversations/5")
    );
  });

  it("disconnects when it unmounts", () => {
    const api = fakeApi();
    const { unmount } = renderBridge(api);
    unmount();
    expect(api.open).toBe(null);
  });
});
