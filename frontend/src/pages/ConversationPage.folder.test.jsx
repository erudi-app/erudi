// @vitest-environment jsdom
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";

// A conversation that works in a folder the user chose (#541), over the real
// thread hook and header: the folder named and opened, and what is said when
// it is not there.

const { client } = vi.hoisted(() => ({ client: {} }));
vi.mock("../services/api/client", () => {
  const api = { get: (...args) => client.get(...args), patch: vi.fn(), put: vi.fn() };
  return { default: api, apiClient: api, tracedFetch: (...args) => client.fetch(...args) };
});
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div>{content}</div>,
}));

import { resources } from "../i18n/resources";
import ConversationPage from "./ConversationPage.jsx";
import { resetTurnStore } from "../shared/turns/turnStore";
import { resetComposerDrafts } from "../shared/composerDrafts";
import { makeConversationBackend } from "../test/conversationBackend";

const FOLDER = { path: "/Users/me/Work/notes", name: "notes", parent: "~/Work" };
const GONE = resources.en.chat.trace.folderGone;
const COMMAND = { t: "tool_call", id: "c1", name: "bash", args: { command: "ls" } };

let folderOf;
let exists;
let open;

async function openConversation({ folder = FOLDER } = {}) {
  const backend = makeConversationBackend({
    models: [{ id: 1, name: "alpha", supports_tools: true, supports_tools_wire: true }],
  });
  const { id } = await backend.post("/conversations/", { llm_id: 1 });
  backend.conversations.get(String(id)).rows = [
    { id: 1, sender: "user", content: "list", trace: null, client_turn_id: "t1" },
    {
      id: 2,
      sender: "llm",
      content: "Done.",
      trace: [COMMAND, { t: "tool_result", id: "c1", name: "bash", content: "a.txt" }],
    },
  ];
  folderOf = folder;
  client.get = async (path) =>
    path.endsWith("/workdir")
      ? { path: folderOf?.path ?? "/home", exists, chosen: Boolean(folderOf) }
      : backend.get(path);
  client.fetch = async (url, options) => {
    const res = await backend.fetch(url, options);
    if (!String(url).endsWith(`/conversations/${id}`)) return res;
    return { ...res, json: async () => ({ ...(await res.json()), folder: folderOf }) };
  };
  render(
    <MemoryRouter initialEntries={[`/erudi/conversations/${id}`]}>
      <Routes>
        <Route path="/erudi/conversations/:id" element={<ConversationPage />} />
      </Routes>
    </MemoryRouter>
  );
  await settle();
  return id;
}
const settle = () =>
  act(async () => {
    for (let i = 0; i < 15; i += 1) await new Promise((resolve) => setTimeout(resolve, 0));
  });

beforeEach(() => {
  resetTurnStore();
  resetComposerDrafts();
  exists = true;
  open = vi.fn(async () => ({ opened: exists, chosen: Boolean(folderOf) }));
  window.workdirAPI = { open };
  Element.prototype.scrollTo = () => {};
});
afterEach(() => {
  cleanup();
  delete window.workdirAPI;
});

describe("a conversation in a folder of the user's", () => {
  it("names its folder in the header, which opens it by the conversation", async () => {
    const id = await openConversation();
    const folder = screen.getByTestId("conversation-folder");
    expect(folder.textContent).toContain("notes");
    expect(screen.queryByTestId("folder-missing")).toBe(null);
    fireEvent.click(folder);
    expect(open).toHaveBeenCalledWith(id);
  });

  it("says its folder is not found, and still lets the user write", async () => {
    exists = false;
    await openConversation();
    expect(screen.getByTestId("conversation-folder").disabled).toBe(true);
    expect(screen.getByTestId("folder-missing").textContent).toContain(FOLDER.path);
    expect(screen.getByTestId("composer-input").disabled).toBe(false);
  });

  it("says so too when it went since it was last looked for", async () => {
    await openConversation();
    exists = false;
    fireEvent.click(screen.getByTestId("trace-strip").querySelector("button"));
    fireEvent.click(await screen.findByTestId("trace-open-folder"));
    await settle();
    expect(screen.getByTestId("trace-no-folder").textContent).toBe(GONE);
    expect(screen.getByTestId("folder-missing")).toBeTruthy();
  });

  it("shows no folder on a free conversation", async () => {
    await openConversation({ folder: null });
    expect(screen.queryByTestId("conversation-folder")).toBe(null);
    expect(screen.queryByTestId("folder-missing")).toBe(null);
  });
});
