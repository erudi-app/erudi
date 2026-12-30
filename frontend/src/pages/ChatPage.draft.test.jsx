// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, within, act } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

// The home page, a new conversation (#585, #609): the same commands as a
// conversation and a model line under the composer, editing a draft. The picked model's defaults are resolved by
// the backend; the creation sends only the values the user set, and the first
// turn reads the conversation as created (nothing rides in the router state).

const { tracedFetchMock, navigateMock, getMock, putMock, sendMock } = vi.hoisted(() => ({
  tracedFetchMock: vi.fn(),
  navigateMock: vi.fn(),
  getMock: vi.fn(),
  putMock: vi.fn(),
  sendMock: vi.fn(),
}));

vi.mock("../services/api/client", () => ({
  default: { get: getMock, put: putMock, patch: vi.fn() },
  tracedFetch: tracedFetchMock,
}));

// The store is the turn's owner; this suite pins the creation payloads.
vi.mock("../shared/turns/turnStore", () => ({
  send: sendMock,
}));

vi.mock("react-router-dom", async (importOriginal) => ({
  ...(await importOriginal()),
  useNavigate: () => navigateMock,
}));

vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ open: vi.fn(), completionCount: 0 }),
}));

import ChatPage from "./ChatPage.jsx";
import { requestNewConversation } from "../shared/newConversation";
import { getDraft, NEW_CONVERSATION_DRAFT_KEY } from "../shared/composerDrafts";

// Both run tools (web search can be switched on for them).
const TOOLS = { supports_tools: true, supports_tools_wire: true };
const MODELS = [
  { id: 7, name: "Alpha Model", sampling_defaults: { temperature: 0.7, top_p: 0.8 }, ...TOOLS },
  { id: 42, name: "Beta Model", sampling_defaults: { temperature: 0.3, top_p: 0.9 }, ...TOOLS },
];

const resolved = (overrides = {}) => ({
  llm_id: 7,
  reasoning_effort: { value: "medium", source: "settings" },
  temperature: { value: 0.7, source: "model" },
  top_p: { value: 0.8, source: "model" },
  compaction_threshold: { value: 80, source: "settings" },
  web_search_enabled: { value: false, source: "settings" },
  custom_prompt: { value: "", source: "fallback" },
  ...overrides,
});

let defaultsByModel;
let models;

const composer = () => document.querySelector("textarea");
const typeAndEnter = (value) => {
  fireEvent.change(composer(), { target: { value } });
  fireEvent.keyDown(composer(), { key: "Enter" });
};
// The model line under the composer names the draft's model.
const picked = () => screen.getByTestId("home-model-picker");
const createCalls = () => tracedFetchMock.mock.calls.filter(([, opts]) => opts?.method === "POST");
const createBody = () => JSON.parse(createCalls()[0][1].body);

const renderPage = async () => {
  render(
    <MemoryRouter initialEntries={["/erudi/chat"]}>
      <ChatPage />
    </MemoryRouter>
  );
  await waitFor(() => expect(picked().textContent).toContain("Alpha Model"));
  await waitFor(() => expect(getMock).toHaveBeenCalledWith("/llms/7/conversation_defaults"));
};

// The settings window opens from the model line's icon; its Model section picks
// the model, and the window is closed after.
const openSettingsAndPickModel = async (name) => {
  fireEvent.click(screen.getByTestId("conversation-settings-button"));
  const dialog = await screen.findByRole("dialog");
  fireEvent.click(within(dialog).getByTestId("conversation-settings-model-picker"));
  fireEvent.click(within(dialog).getByRole("option", { name }));
  fireEvent.keyDown(dialog, { key: "Escape" });
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
};

beforeEach(() => {
  Element.prototype.scrollTo = () => {};
  models = MODELS;
  defaultsByModel = { 7: resolved(), 42: resolved({ llm_id: 42 }) };
  navigateMock.mockReset();
  tracedFetchMock.mockReset();
  tracedFetchMock.mockResolvedValue({ ok: true, json: async () => ({ id: 123 }) });
  putMock.mockReset();
  getMock.mockReset();
  getMock.mockImplementation(async (path) => {
    if (path === "/llms/local") return models;
    const match = path.match(/^\/llms\/(\d+)\/conversation_defaults$/);
    if (match) return defaultsByModel[match[1]];
    return [];
  });
});

afterEach(cleanup);

describe("the new-conversation page", () => {
  it("offers to unload the loaded model from the settings window, whichever it is", async () => {
    const answer = getMock.getMockImplementation();
    getMock.mockImplementation(async (path) =>
      path === "/llms/loaded" ? { llm_id: 42, name: "Beta Model" } : answer(path)
    );
    await renderPage();
    expect(getMock).not.toHaveBeenCalledWith("/llms/loaded");
    fireEvent.click(screen.getByRole("button", { name: "Conversation settings" }));
    const dialog = await screen.findByRole("dialog");
    expect(await within(dialog).findByRole("button", { name: "Unload Beta Model" })).toBeTruthy();
  });

  it("creates the conversation with the values set through /effort and /config", async () => {
    await renderPage();
    typeAndEnter("/effort");
    let dialog = await screen.findByRole("dialog");
    fireEvent.change(within(dialog).getByRole("slider", { name: "Reasoning effort" }), {
      target: { value: "3" },
    });
    fireEvent.keyDown(dialog, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    typeAndEnter("/config");
    dialog = await screen.findByRole("dialog");
    fireEvent.change(within(dialog).getByRole("textbox", { name: "Custom instructions" }), {
      target: { value: "Answer like a pirate" },
    });
    fireEvent.click(within(dialog).getByRole("button", { name: "Save instructions" }));
    fireEvent.keyDown(dialog, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    typeAndEnter("Ahoy?");
    await waitFor(() => expect(createCalls()).toHaveLength(1));
    expect(createBody()).toEqual({
      llm_id: 7,
      reasoning_effort: "high",
      custom_prompt: "Answer like a pirate",
    });
  });

  it("creates the conversation with the permission mode picked in the settings window", async () => {
    const answer = getMock.getMockImplementation();
    getMock.mockImplementation(async (path) =>
      path === "/permissions/" ? { mode: "ask", rules: [] } : answer(path)
    );
    await renderPage();
    typeAndEnter("/config");
    const dialog = await screen.findByRole("dialog");
    fireEvent.click(await within(dialog).findByTestId("conversation-permission-mode-never_ask"));
    fireEvent.keyDown(dialog, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    typeAndEnter("Ahoy?");
    await waitFor(() => expect(createCalls()).toHaveLength(1));
    expect(createBody()).toEqual({ llm_id: 7, permission_mode: "never_ask" });
  });

  it("on a model switch, the new model brings its values and a set switch stays", async () => {
    defaultsByModel[42] = resolved({
      llm_id: 42,
      reasoning_effort: { value: "low", source: "saved" },
      temperature: { value: 0.3, source: "model" },
    });
    await renderPage();
    typeAndEnter("/config");
    const dialog = await screen.findByRole("dialog");
    fireEvent.click(within(dialog).getByRole("switch", { name: "Web search" }));
    fireEvent.keyDown(dialog, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    await openSettingsAndPickModel("Beta Model");
    await waitFor(() => expect(picked().textContent).toBe("Beta Model"));
    await waitFor(() => expect(getMock).toHaveBeenCalledWith("/llms/42/conversation_defaults"));

    typeAndEnter("/config");
    const reopened = await screen.findByRole("dialog");
    expect(within(reopened).getByRole("slider", { name: "Creativity" }).value).toBe("0.3");
    expect(
      within(reopened)
        .getByRole("slider", { name: "Reasoning effort" })
        .getAttribute("aria-valuetext")
    ).toBe("Low");
    fireEvent.keyDown(reopened, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    typeAndEnter("Hi");
    await waitFor(() => expect(createCalls()).toHaveLength(1));
    expect(createBody()).toEqual({ llm_id: 42, web_search_enabled: true });
  });

  it("a send right after a model switch waits for the new model's defaults", async () => {
    let releaseBeta;
    defaultsByModel[42] = new Promise((resolve) => {
      releaseBeta = () => resolve(resolved({ llm_id: 42 }));
    });
    await renderPage();
    typeAndEnter("/config");
    const dialog = await screen.findByRole("dialog");
    fireEvent.change(within(dialog).getByRole("slider", { name: "Creativity" }), {
      target: { value: "1.5" },
    });
    fireEvent.keyDown(dialog, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    await openSettingsAndPickModel("Beta Model");
    await waitFor(() => expect(picked().textContent).toBe("Beta Model"));
    typeAndEnter("Now");
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(createCalls()).toHaveLength(0);

    releaseBeta();
    await waitFor(() => expect(createCalls()).toHaveLength(1));
    // Alpha's creativity is never sent for Beta: Beta's own applies.
    expect(createBody()).toEqual({ llm_id: 42 });
  });

  it("the model line's model name switches the draft's model like the Model button (#704)", async () => {
    defaultsByModel[42] = resolved({
      llm_id: 42,
      reasoning_effort: { value: "low", source: "saved" },
    });
    await renderPage();
    fireEvent.click(screen.getByRole("button", { name: /Alpha Model/ }));
    fireEvent.click(screen.getByRole("option", { name: "Beta Model" }));
    await waitFor(() => expect(picked().textContent).toBe("Beta Model"));
    await waitFor(() => expect(getMock).toHaveBeenCalledWith("/llms/42/conversation_defaults"));
  });

  it("the model line says where the model runs and its effort, which opens the effort popup", async () => {
    await renderPage();
    const line = screen.getByTestId("home-model-line");
    expect(line.textContent).toContain("On this computer");
    const effort = within(line).getByTestId("home-effort");
    expect(effort.textContent).toBe("Medium effort");
    fireEvent.click(effort);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getAllByText("Reasoning effort").length).toBeGreaterThan(0);
  });

  it("starts over in place when New conversation is asked for again: an empty, focused composer", async () => {
    await renderPage();
    fireEvent.change(composer(), { target: { value: "half a question" } });
    expect(getDraft(NEW_CONVERSATION_DRAFT_KEY).text).toBe("half a question");
    act(() => requestNewConversation());
    expect(composer().value).toBe("");
    expect(document.activeElement).toBe(composer());
    expect(getDraft(NEW_CONVERSATION_DRAFT_KEY).text).toBe("");
    // The model stays the one picked.
    expect(picked().textContent).toContain("Alpha Model");
  });

  it("the settings window's Save as defaults button saves the draft values", async () => {
    putMock.mockResolvedValue(resolved());
    await renderPage();
    typeAndEnter("/config");
    fireEvent.click(
      await screen.findByRole("button", { name: "Save as defaults for Alpha Model" })
    );
    await screen.findByText("Saved as defaults for Alpha Model.");
    expect(putMock).toHaveBeenCalledWith("/llms/7/conversation_defaults", expect.any(Object));
    expect(createCalls()).toHaveLength(0);
  });

  it("/config global saves the draft values for the picked model", async () => {
    putMock.mockResolvedValue(resolved());
    await renderPage();
    typeAndEnter("/config global");
    await screen.findByText("Saved as defaults for Alpha Model.");
    expect(putMock).toHaveBeenCalledWith("/llms/7/conversation_defaults", {
      reasoning_effort: "medium",
      temperature: 0.7,
      top_p: 0.8,
      compaction_threshold: 80,
      web_search_enabled: false,
      custom_prompt: "",
    });
    expect(createCalls()).toHaveLength(0);
  });
});

describe("/compact and /context before the conversation exists (#585)", () => {
  it("offers neither in the drop-up nor in the + menu, which holds the attach item alone", async () => {
    await renderPage();
    fireEvent.change(composer(), { target: { value: "/" } });
    const names = screen.getAllByRole("option").map((o) => o.getAttribute("data-command"));
    expect(names).toEqual(["config", "effort", "model"]);
    fireEvent.change(composer(), { target: { value: "" } });
    fireEvent.click(screen.getByTestId("plus-menu-button"));
    const items = within(screen.getByTestId("plus-menu")).getAllByRole("menuitem");
    expect(items.map((item) => item.getAttribute("data-testid"))).toEqual(["plus-menu-attach"]);
    // Below the message box, as on the home page's design.
    expect(screen.getByTestId("plus-menu").getAttribute("data-placement")).toBe("below");
  });

  // One command is enough: /compact and /context take the same branch
  // (utils/slashCommands.test.js scopes each command per page).
  it.each(["/context", "/export"])(
    "sends nothing for an exact %s, and says it works once the conversation exists",
    async (command) => {
      await renderPage();
      typeAndEnter(command);
      expect(
        await screen.findByText(
          `${command} works once the conversation exists: send a first message.`
        )
      ).toBeTruthy();
      expect(createCalls()).toHaveLength(0);
      expect(navigateMock).not.toHaveBeenCalled();
      expect(composer().value).toBe("");
    }
  );
});

describe("arriving from a conversation that no longer exists", () => {
  it("shows the notice the conversation page handed over", async () => {
    render(
      <MemoryRouter
        initialEntries={[
          {
            pathname: "/erudi/chat",
            state: { notice: { tone: "error", text: "This conversation no longer exists." } },
          },
        ]}
      >
        <ChatPage />
      </MemoryRouter>
    );
    const notice = await screen.findByText("This conversation no longer exists.");
    expect(notice.closest('[role="alert"]')).toBeTruthy();
    // The history entry forgets it, so a reload never shows it again.
    await waitFor(() =>
      expect(navigateMock).toHaveBeenCalledWith("/erudi/chat", { replace: true, state: null })
    );
  });

  it("leaves the history entry alone when nothing was handed over", async () => {
    await renderPage();
    expect(navigateMock).not.toHaveBeenCalled();
  });
});

describe("a model whose weights are missing (#376)", () => {
  const ORPHAN = { id: 9, name: "Orphan assistant", weights_available: false };

  it("is never offered by /model nor auto-selected", async () => {
    models = [ORPHAN, ...MODELS];
    await renderPage();
    typeAndEnter("/model");
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).queryByText("Orphan assistant")).toBeNull();
    expect(within(dialog).getByRole("button", { name: /Alpha Model/ })).toBeTruthy();
  });
});
