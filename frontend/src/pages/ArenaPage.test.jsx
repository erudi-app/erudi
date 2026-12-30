// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act, within } from "@testing-library/react";

// The Arena page over the real stores, hooks and thread, on an in-memory
// backend: each panel is a conversation of its own (history, settings, cards,
// gestures), the composer serves them all.

const { client } = vi.hoisted(() => ({ client: {} }));
vi.mock("../services/api/client", () => {
  const api = {
    get: (...args) => client.backend.get(...args),
    patch: (...args) => client.backend.patch(...args),
  };
  return {
    default: api,
    apiClient: api,
    tracedFetch: (...args) => client.backend.fetch(...args),
  };
});
vi.mock("../components/MarkdownRenderer", () => ({
  default: ({ content }) => <div>{content}</div>,
}));

import ArenaPage from "./ArenaPage.jsx";
import { reopenArenaAfterRestart, resetArenaStore, sendArena } from "../shared/turns/arenaStore";
import { resetTurnStore } from "../shared/turns/turnStore";
import { resetComposerDrafts } from "../shared/composerDrafts";
import { makeConversationBackend } from "../test/conversationBackend";

const MODELS = [
  { id: 1, name: "alpha", supports_vision: false },
  { id: 2, name: "beta", supports_vision: true },
  { id: 3, name: "gamma", supports_vision: false },
];
const CALL = {
  tool_call_id: "c1",
  tool: "web_search",
  tool_key: "web_search",
  args: { query: "llama.cpp" },
  explanation: { key: "web_search", params: { query: "llama.cpp" } },
};

let backend;
const panels = () => screen.getAllByTestId("arena-panel");
const inPanel = (index) => within(panels()[index]);
const composer = () => screen.getByTestId("composer-input");
const settle = () =>
  act(async () => {
    for (let i = 0; i < 12; i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  });
// What the backend does with the turn it was asked last.
const turn = async (run) => {
  await act(async () => run(backend.turns.at(-1)));
  await settle();
};
const ask = async (text) => {
  fireEvent.change(composer(), { target: { value: text } });
  fireEvent.keyDown(composer(), { key: "Enter" });
  await settle();
};

async function openArena(models = MODELS) {
  backend.state.models = models;
  render(<ArenaPage />);
  await settle();
}

beforeEach(() => {
  resetTurnStore();
  resetArenaStore();
  resetComposerDrafts();
  backend = makeConversationBackend();
  client.backend = backend;
  Element.prototype.scrollTo = () => {};
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    }
  );
});

afterEach(() => {
  cleanup();
  resetTurnStore();
  resetArenaStore();
  vi.unstubAllGlobals();
});

describe("the panels", () => {
  it("shows two panels on the first two models", async () => {
    await openArena();
    expect(panels().map((panel) => panel.dataset.model)).toEqual(["alpha", "beta"]);
    expect(panels().every((panel) => panel.dataset.conversationId)).toBe(true);
  });

  it("adds panels up to four and removes one with its conversation", async () => {
    await openArena();
    const add = screen.getByTitle("Add chat panel");
    fireEvent.click(add);
    await settle();
    fireEvent.click(add);
    await settle();
    expect(panels()).toHaveLength(4);
    expect(screen.getByTitle("Maximum 4 panels").disabled).toBe(true);
    const gone = panels()[0].dataset.conversationId;
    fireEvent.click(inPanel(0).getByTitle("Delete this panel"));
    await waitFor(() => expect(panels()).toHaveLength(3));
    await settle();
    expect(backend.conversations.has(gone)).toBe(false);
  });

  it("saves a panel's model, sliders and instructions in its own conversation", async () => {
    await openArena();
    const [first, second] = panels().map((panel) =>
      backend.conversations.get(panel.dataset.conversationId)
    );
    fireEvent.click(inPanel(0).getByLabelText("Select model"));
    fireEvent.click(inPanel(0).getByRole("button", { name: "gamma" }));
    await settle();
    expect(first.llm_id).toBe(3);
    expect(panels()[0].dataset.model).toBe("gamma");

    fireEvent.click(inPanel(0).getByLabelText("Toggle settings"));
    fireEvent.change(inPanel(0).getAllByRole("slider")[0], { target: { value: "1.5" } });
    // Sent before the slider's save delay: the turn runs on it all the same.
    await ask("hello");
    expect(first.settings.temperature).toBe(1.5);
    expect(first.settings.top_p).toBe(0.9);
    expect(second.settings.temperature).toBe(0.2);
  });

  it("moves a panel whose model is gone to the model at its place", async () => {
    await openArena();
    cleanup();
    await openArena([MODELS[1], MODELS[2]]);
    await settle();
    expect(panels().map((panel) => panel.dataset.model)).toEqual(["beta", "beta"]);
    const first = backend.conversations.get(panels()[0].dataset.conversationId);
    expect(first.llm_id).toBe(2);
  });

  it("offers a retry when a conversation could not be created", async () => {
    backend.state.failCreate = true;
    await openArena();
    expect(composer().disabled).toBe(true);
    backend.state.failCreate = false;
    fireEvent.click(inPanel(0).getByRole("button", { name: "Retry" }));
    fireEvent.click(inPanel(1).getByRole("button", { name: "Retry" }));
    await settle();
    expect(composer().disabled).toBe(false);
  });

  it("locks the composer without any model", async () => {
    await openArena([]);
    expect(composer().disabled).toBe(true);
  });
});

describe("a comparison", () => {
  it("answers in each panel in turn and keeps the history over several questions", async () => {
    await openArena();
    await ask("first");
    await turn((t) => {
      t.start();
      t.say("alpha is writing");
    });
    expect(inPanel(0).getByText("alpha is writing")).toBeTruthy();
    expect(inPanel(1).getByTestId("queued-message").textContent).toContain("first");
    await turn((t) => t.finish(" its answer"));
    await turn((t) => t.finish("beta one"));
    await ask("second");
    await turn((t) => t.finish("alpha two"));
    await turn((t) => t.finish("beta two"));
    expect(
      inPanel(1)
        .getAllByTestId("message")
        .map((m) => m.dataset.sender)
    ).toEqual(["user", "assistant", "user", "assistant"]);
    expect(inPanel(0).getByText("alpha two")).toBeTruthy();
  });

  it("shows a compaction and the reasoning in the panel they happen in", async () => {
    await openArena();
    await ask("first");
    await turn((t) => {
      const compaction = { t: "compaction", phase: "done", summarized: 4, summary: "Earlier." };
      const thinking = { t: "thinking", text: "Let me think." };
      t.start();
      t.event(compaction);
      t.event(thinking);
      t.say("done");
      t.done(t.store("done", [compaction, thinking]));
    });
    expect(inPanel(0).getByTestId("trace-strip")).toBeTruthy();
    expect(inPanel(0).getByText(/summarized/i)).toBeTruthy();
    expect(inPanel(1).queryByTestId("trace-strip")).toBe(null);
    expect(inPanel(1).queryByText(/summarized/i)).toBe(null);
  });

  it("survives leaving the page", async () => {
    await openArena();
    await ask("first");
    cleanup();
    await turn((t) => t.finish("written while away"));
    await openArena();
    expect(inPanel(0).getByText("written while away")).toBeTruthy();
    expect(backend.turns).toHaveLength(2);
  });

  it("stops both panels with the square and with Escape", async () => {
    await openArena();
    await ask("first");
    await turn((t) => {
      t.start();
      t.say("partial");
    });
    fireEvent.keyDown(document, { key: "Escape" });
    await settle();
    expect(backend.turns[0].signal.aborted).toBe(true);
    await turn((t) => t.start());
    expect(backend.turns[1].signal.aborted).toBe(true);
    expect(screen.queryByTestId("composer-stop")).toBe(null);
  });

  it("takes the running prompt back from both panels into the composer", async () => {
    await openArena();
    await ask("mistake");
    await turn((t) => t.start());
    fireEvent.click(inPanel(0).getByTestId("message-take-back"));
    await settle();
    expect(composer().value).toBe("mistake");
    expect(screen.queryAllByTestId("message")).toHaveLength(0);
    expect(screen.queryAllByTestId("queued-message")).toHaveLength(0);
  });

  it("answers again in one panel alone", async () => {
    await openArena();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    fireEvent.click(inPanel(1).getByTestId("message-regenerate"));
    await settle();
    expect(backend.turns.at(-1).conversationId).toBe(panels()[1].dataset.conversationId);
    await turn((t) => t.finish("beta again"));
    expect(inPanel(1).getByText("beta again")).toBeTruthy();
    expect(inPanel(1).queryByText("beta one")).toBe(null);
    expect(inPanel(0).getByText("alpha one")).toBeTruthy();
  });

  it("starts a new one, empty, on the same models", async () => {
    await openArena();
    expect(screen.queryByTestId("arena-new-comparison")).toBe(null);
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    fireEvent.click(screen.getByTestId("arena-new-comparison"));
    await settle();
    expect(screen.queryAllByTestId("message")).toHaveLength(0);
    expect(panels().map((panel) => panel.dataset.model)).toEqual(["alpha", "beta"]);
    expect(backend.conversations.size).toBe(2);
  });
});

describe("a panel waiting on a permission card", () => {
  it("shows its card, lets the other panel answer, and holds the next prompt", async () => {
    await openArena();
    await ask("search it");
    await turn((t) => t.pause("ap-1", CALL));
    expect(inPanel(0).getByTestId("approval-card")).toBeTruthy();
    await turn((t) => t.finish("beta answers"));
    expect(inPanel(1).getByText("beta answers")).toBeTruthy();
    expect(inPanel(1).queryByTestId("approval-card")).toBe(null);
    expect(screen.getByTestId("composer-send").disabled).toBe(true);

    fireEvent.click(inPanel(0).getByTestId("approval-allow-once"));
    await settle();
    await turn((t) => {
      t.start();
      t.finish("found it");
    });
    expect(inPanel(0).getByText("found it")).toBeTruthy();
    expect(screen.queryByTestId("approval-card")).toBe(null);
  });
});

describe("a backend restarted under the page", () => {
  it("says the comparison was cleared", async () => {
    await openArena();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    backend.restart();
    act(() => reopenArenaAfterRestart());
    await settle();
    expect(
      screen.getByText("The engine restarted: the previous comparison was deleted.")
    ).toBeTruthy();
    act(() => sendArena({ question: "again" }));
    await settle();
    expect(screen.queryByText(/The engine restarted/)).toBe(null);
  });
});
