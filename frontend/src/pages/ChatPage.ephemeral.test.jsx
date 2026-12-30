// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

// The ephemeral switch of the home page (#428), the ghost icon at its top
// right: off by default, and when switched on the conversation is created
// with `ephemeral: true` and remembered as ephemeral, so leaving it deletes it.

const { tracedFetchMock, navigateMock, sendMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  sendMock: vi.fn(),
}));

vi.mock("../shared/turns/turnStore", async (importOriginal) => ({
  ...(await importOriginal()),
  send: sendMock,
}));

vi.mock("../services/api/client", () => ({
  default: { get: vi.fn() },
  tracedFetch: tracedFetchMock,
}));

vi.mock("react-router-dom", async (importOriginal) => ({
  ...(await importOriginal()),
  useNavigate: () => navigateMock,
}));

vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ open: vi.fn(), completionCount: 0 }),
}));
vi.mock("../components/QuestionInput", () => ({
  default: ({ onSend }) => <button onClick={() => onSend("Secret plans", [], [])}>SEND</button>,
}));

import apiClient from "../services/api/client";
import ChatPage from "./ChatPage.jsx";
import { requestNewConversation } from "../shared/newConversation";
import { isEphemeral, resetEphemeralConversations } from "../utils/ephemeralConversations";

const MODELS = [{ id: 7, name: "Alpha Model" }];

const defaults = {
  reasoning_effort: { value: "medium", source: "settings" },
  temperature: { value: 0.2, source: "fallback" },
  top_p: { value: 0.95, source: "fallback" },
  compaction_threshold: { value: 80, source: "settings" },
  web_search_enabled: { value: false, source: "settings" },
  custom_prompt: { value: "", source: "fallback" },
};

const renderPage = () =>
  render(
    <MemoryRouter initialEntries={["/erudi/chat"]}>
      <ChatPage />
    </MemoryRouter>
  );

const created = () => JSON.parse(tracedFetchMock.mock.calls[0][1].body);

beforeEach(() => {
  resetEphemeralConversations();
  navigateMock.mockReset();
  sendMock.mockReset();
  tracedFetchMock.mockReset();
  apiClient.get.mockReset();
  apiClient.get.mockImplementation(async (path) => {
    if (path === "/llms/local") return MODELS;
    if (path.endsWith("/conversation_defaults")) return defaults;
    return [];
  });
});
afterEach(cleanup);

describe("ChatPage ephemeral switch", () => {
  it("creates an ephemeral conversation when switched on, and says what that means", async () => {
    tracedFetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({ id: 124, ephemeral: true }),
    });
    renderPage();
    const toggle = await screen.findByRole("button", { name: "Ephemeral conversation" });
    // Off by default (a regular creation: ChatPage.send.test.jsx).
    expect(toggle.getAttribute("aria-pressed")).toBe("false");
    expect(screen.queryByTestId("home-ephemeral-notice")).toBeNull();
    await waitFor(() =>
      expect(apiClient.get).toHaveBeenCalledWith("/llms/7/conversation_defaults")
    );

    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-pressed")).toBe("true");
    expect(toggle.className).toContain("text-emerald-300");
    expect(screen.getByTestId("home-ephemeral-notice").textContent).toBe(
      "Ephemeral conversation: nothing will be kept"
    );

    fireEvent.click(screen.getByText("SEND"));
    await waitFor(() => expect(navigateMock).toHaveBeenCalled());

    expect(created()).toEqual({ llm_id: 7, ephemeral: true });
    expect(isEphemeral(124)).toBe(true);
    // Its first message goes like any other: queued behind another answer,
    // it is mirrored, and may slip into the answer being written.
    expect(sendMock).toHaveBeenCalledWith("124", expect.not.objectContaining({ ephemeral: true }));
    expect(navigateMock.mock.calls[0][0]).toBe("/erudi/conversations/124");
  });

  it("turns off again on a second click, and the conversation is a regular one", async () => {
    tracedFetchMock.mockResolvedValue({ ok: true, json: async () => ({ id: 125 }) });
    renderPage();
    const toggle = await screen.findByRole("button", { name: "Ephemeral conversation" });
    await waitFor(() =>
      expect(apiClient.get).toHaveBeenCalledWith("/llms/7/conversation_defaults")
    );
    fireEvent.click(toggle);
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-pressed")).toBe("false");
    expect(screen.queryByTestId("home-ephemeral-notice")).toBeNull();

    fireEvent.click(screen.getByText("SEND"));
    await waitFor(() => expect(navigateMock).toHaveBeenCalled());
    expect(created()).toEqual({ llm_id: 7 });
    expect(isEphemeral(125)).toBe(false);
  });

  it("turns off when the home page starts a new conversation over", async () => {
    renderPage();
    const toggle = await screen.findByRole("button", { name: "Ephemeral conversation" });
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-pressed")).toBe("true");
    act(() => requestNewConversation());
    expect(toggle.getAttribute("aria-pressed")).toBe("false");
  });
});
