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

// Main's side of a click: it keeps the target and says "open"; the page takes it.
function fakeApi({ pending = null } = {}) {
  let pendingTarget = pending;
  const api = {
    listener: null,
    answerEnded: vi.fn(),
    setUnseen: vi.fn(),
    takePendingOpen: vi.fn(async () => {
      const target = pendingTarget;
      pendingTarget = null;
      return target;
    }),
    onOpen: vi.fn((listener) => {
      api.listener = listener;
      return () => {
        api.listener = null;
      };
    }),
    click: (target) => {
      pendingTarget = target;
      api.listener?.();
    },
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

  const location = () => screen.getByTestId("location").textContent;

  it("opens the conversation a notification click names", async () => {
    const api = fakeApi();
    renderBridge(api);
    await act(async () => api.click({ source: "conversation", key: "7" }));
    await waitFor(() => expect(location()).toBe("/erudi/conversations/7"));
  });

  it("keeps one connection across navigations", async () => {
    const api = fakeApi();
    renderBridge(api);
    await act(async () => api.click({ source: "conversation", key: "7" }));
    await waitFor(() => expect(location()).toBe("/erudi/conversations/7"));
    await act(async () => api.click({ source: "conversation", key: "8" }));
    await waitFor(() => expect(location()).toBe("/erudi/conversations/8"));
    expect(api.onOpen).toHaveBeenCalledTimes(1);
  });

  it("opens the conversation clicked while it was not mounted (the loading screen)", async () => {
    renderBridge(fakeApi({ pending: { source: "conversation", key: "5" } }));
    await waitFor(() =>
      expect(screen.getByTestId("location").textContent).toBe("/erudi/conversations/5")
    );
  });

  it("disconnects when it unmounts", () => {
    const api = fakeApi();
    const { unmount } = renderBridge(api);
    unmount();
    expect(api.listener).toBe(null);
  });
});
