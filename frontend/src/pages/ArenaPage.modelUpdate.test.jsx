// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

// A comparison open while the model of a panel is updated (#560). Without the
// old model kept, the backend moves the panel's conversation, an ephemeral one,
// to the new model: the panel follows, and nothing starts over. Over the real
// stores and hooks, on an in-memory backend.

const { ctx, client } = vi.hoisted(() => ({ ctx: { completionCount: 0 }, client: {} }));
vi.mock("../services/api/client", () => {
  const api = {
    get: (...args) => client.backend.get(...args),
    patch: (...args) => client.backend.patch(...args),
    put: (...args) => client.backend.put(...args),
  };
  return {
    default: api,
    apiClient: api,
    tracedFetch: (...args) => client.backend.fetch(...args),
  };
});
vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => ({ completionCount: ctx.completionCount }),
}));
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div>{content}</div>,
}));

import ArenaPage from "./ArenaPage.jsx";
import { rememberSetting, resetArenaStore, getArenaSnapshot } from "../shared/turns/arenaStore";
import { resetTurnStore } from "../shared/turns/turnStore";
import { resetComposerDrafts } from "../shared/composerDrafts";
import { forgetSuccessors, rememberSuccessor } from "../shared/modelSuccessors";
import { makeConversationBackend } from "../test/conversationBackend";

const OLD = { id: 1, name: "Qwen3 4B" };
const OTHER = { id: 2, name: "Gemma" };
const THIRD = { id: 3, name: "Llama" };
const NEW = { id: 71, name: "Qwen3.5 4B" };

let backend;
let view;
const settle = () =>
  act(async () => {
    for (let i = 0; i < 12; i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  });
const page = () => (
  <MemoryRouter>
    <ArenaPage />
  </MemoryRouter>
);
const panels = () => screen.getAllByTestId("arena-panel");
const names = () => panels().map((panel) => panel.dataset.model);
const ids = () => panels().map((panel) => panel.dataset.conversationId);
const sideOf = (index) => backend.conversations.get(ids()[index]);
const step = async (change) => {
  change();
  ctx.completionCount += 1;
  view.rerender(page());
  await settle();
};
const ask = async (text) => {
  const box = screen.getByTestId("composer-input");
  fireEvent.change(box, { target: { value: text } });
  fireEvent.keyDown(box, { key: "Enter" });
  await settle();
};
const finish = async (text) => {
  await act(async () => backend.turns.at(-1).finish(text));
  await settle();
};
// What the backend does to the conversations of the old model.
const move = (values = {}) => {
  for (const conversation of backend.conversations.values()) {
    if (conversation.llm_id !== OLD.id) continue;
    conversation.llm_id = NEW.id;
    conversation.settings = { ...conversation.settings, ...values };
  }
};
const modelChanges = () =>
  backend.calls.filter((call) => call.method === "PATCH" && call.body.llm_id !== undefined);
const created = () =>
  backend.calls
    .filter((call) => call.method === "POST" && call.path === "/conversations/")
    .map((call) => call.body);

beforeEach(async () => {
  resetTurnStore();
  resetArenaStore();
  resetComposerDrafts();
  forgetSuccessors();
  ctx.completionCount = 4;
  backend = makeConversationBackend({ models: [OLD, OTHER] });
  client.backend = backend;
  Element.prototype.scrollTo = () => {};
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    }
  );
  view = render(page());
  await settle();
});
afterEach(() => {
  cleanup();
  resetTurnStore();
  resetArenaStore();
  vi.unstubAllGlobals();
});

describe("an Arena comparison while a panel's model is updated", () => {
  it("follows its conversation to the new model, the comparison going on", async () => {
    expect(names()).toEqual(["Qwen3 4B", "Gemma"]);
    const before = ids();
    await ask("first");
    await finish("one");

    // Moved and deleted between two reads, the other side still answering. The
    // new model is not at the panel's place, which a model that is gone takes.
    // The list of the models lands before the conversation.
    rememberSuccessor(OLD, NEW.id);
    const read = backend.get;
    let release;
    const held = new Promise((resolve) => {
      release = resolve;
    });
    backend.get = async (path) => {
      if (path.startsWith("/conversations/")) await held;
      return read(path);
    };
    await step(() => {
      move({ temperature: 0.6 });
      backend.state.models = [THIRD, OTHER, NEW];
    });
    expect(within(panels()[0]).getByRole("button", { name: "Qwen3.5 4B" })).toBeTruthy();
    expect(modelChanges()).toEqual([]);
    release();
    await settle();
    expect(names()).toEqual(["Qwen3.5 4B", "Gemma"]);
    expect(ids()).toEqual(before);
    expect(within(panels()[0]).getByText("one")).toBeTruthy();
    // The backend moved it: the window changes nobody's model.
    expect(modelChanges()).toEqual([]);
    expect(sideOf(0).llm_id).toBe(NEW.id);

    await finish("two");
    await ask("second");
    expect(backend.turns.at(-1)).toMatchObject({ conversationId: before[0], llmId: NEW.id });
  });

  it("starts the next comparison on the new model, with what the conversation still holds", async () => {
    const [{ id }] = getArenaSnapshot().panels;
    // Set by the user, all of them. The backend gives the new model's creativity
    // to a conversation on the old one's recommendation, and leaves the rest.
    Object.assign(sideOf(0).settings, { temperature: 0.7, top_p: 0.4, custom_prompt: "Short." });
    rememberSetting(id, "temperature", 0.7);
    rememberSetting(id, "top_p", 0.4);
    rememberSetting(id, "custom_prompt", "Short.");
    await ask("first");
    await finish("one");
    await finish("two");
    rememberSuccessor(OLD, NEW.id);
    await step(() => {
      move({ temperature: 0.6 });
      backend.state.models = [OTHER, NEW];
    });
    backend.calls.length = 0;
    fireEvent.click(screen.getByTestId("arena-new-comparison"));
    await settle();
    expect(created()).toEqual([
      { llm_id: NEW.id, ephemeral: true, top_p: 0.4, custom_prompt: "Short." },
      { llm_id: OTHER.id, ephemeral: true },
    ]);
  });

  it("stays on the old model when it was kept", async () => {
    await step(() => {
      backend.state.models = [NEW, OLD, OTHER];
    });
    expect(names()).toEqual(["Qwen3 4B", "Gemma"]);
    expect(modelChanges()).toEqual([]);
  });
});
