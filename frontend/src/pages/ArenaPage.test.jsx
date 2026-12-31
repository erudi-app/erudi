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
    put: (...args) => client.backend.put(...args),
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

import { MemoryRouter } from "react-router-dom";
import ArenaPage from "./ArenaPage.jsx";
import {
  getArenaSnapshot,
  initArena,
  reopenArenaAfterRestart,
  resetArenaStore,
  sendArena,
} from "../shared/turns/arenaStore";
import { isCompacting, resetCompacting } from "../shared/compactingConversations";
import { getSnapshot, resetTurnStore, send } from "../shared/turns/turnStore";
import { resetComposerDrafts } from "../shared/composerDrafts";
import { makeConversationBackend } from "../test/conversationBackend";

const MODELS = [
  { id: 1, name: "alpha", supports_vision: false },
  { id: 2, name: "beta", supports_vision: true },
  { id: 3, name: "gamma", supports_vision: false },
].map((model) => ({ ...model, supports_tools: true, supports_tools_wire: true }));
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
  render(
    <MemoryRouter>
      <ArenaPage />
    </MemoryRouter>
  );
  await settle();
}

const conversationOf = (index) => backend.conversations.get(panels()[index].dataset.conversationId);
const run = async (command) => {
  fireEvent.change(composer(), { target: { value: command } });
  fireEvent.keyDown(composer(), { key: "Enter" });
  await settle();
};
const dialog = () => within(screen.getByRole("dialog"));
const closeDialog = async () => {
  fireEvent.click(dialog().getByRole("button", { name: "Close" }));
  await waitFor(() => expect(screen.queryByRole("dialog")).toBe(null));
};
const openSettings = async (index) => {
  fireEvent.click(inPanel(index).getByTestId("conversation-settings-button"));
  await settle();
};
// The bodies the next comparison creates its conversations with.
const newComparison = async () => {
  backend.calls.length = 0;
  fireEvent.click(screen.getByTestId("arena-new-comparison"));
  await settle();
  return backend.calls
    .filter((call) => call.method === "POST" && call.path === "/conversations/")
    .map((call) => call.body);
};
const pickModel = async (scope, name) => {
  fireEvent.click(scope.getByRole("button", { name: /alpha|beta|gamma/, expanded: false }));
  fireEvent.click(screen.getByRole("option", { name: new RegExp(name) }));
  await settle();
};

beforeEach(() => {
  resetCompacting();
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

  it("changes a panel's model and settings in its own conversation", async () => {
    await openArena();
    const [first, second] = [conversationOf(0), conversationOf(1)];
    await pickModel(inPanel(0), "gamma");
    expect(first.llm_id).toBe(3);
    expect(panels()[0].dataset.model).toBe("gamma");

    await openSettings(0);
    fireEvent.change(dialog().getByRole("slider", { name: "Creativity" }), {
      target: { value: "1.5" },
    });
    fireEvent.change(dialog().getByRole("slider", { name: "Reasoning effort" }), {
      target: { value: "3" },
    });
    fireEvent.change(dialog().getByRole("combobox", { name: "Compaction threshold" }), {
      target: { value: "60" },
    });
    fireEvent.click(dialog().getByTestId("conversation-permission-mode-never_ask"));
    await closeDialog();
    // Sent before the slider's save delay: the turn runs on it all the same.
    await ask("hello");
    expect(first.settings).toMatchObject({
      temperature: 1.5,
      reasoning_effort: "high",
      compaction_threshold: 60,
      top_p: 0.9,
    });
    expect(first.permissions.mode).toBe("never_ask");
    expect(second.settings).toMatchObject({ temperature: 0.2, reasoning_effort: "medium" });
    expect(second.permissions.mode).toBe(null);
  });

  it("offers no folder of the computer", async () => {
    await openArena();
    await openSettings(0);
    for (const testId of ["folder-picker", "conversation-folder", "folder-missing"]) {
      expect(screen.queryByTestId(testId)).toBe(null);
    }
    const created = backend.calls.filter(
      (c) => c.method === "POST" && c.path === "/conversations/"
    );
    expect(created).toHaveLength(2);
    expect(created.some((c) => "folder" in c.body)).toBe(false);
    // Nor does it look for one, as a conversation in a folder does.
    expect(backend.calls.some((c) => c.path.endsWith("/workdir"))).toBe(false);
  });

  it("offers no model whose weights are gone", async () => {
    await openArena([...MODELS, { id: 4, name: "orphan", weights_available: false }]);
    fireEvent.click(inPanel(0).getByRole("button", { name: "alpha" }));
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual([
      expect.stringContaining("alpha"),
      "beta",
      "gamma",
    ]);
  });

  it("names each panel, its removal and its cards' region", async () => {
    await openArena();
    expect(screen.getByRole("region", { name: "Panel 1: alpha" })).toBe(panels()[0]);
    expect(screen.getByRole("region", { name: "Panel 2: beta" })).toBe(panels()[1]);
    expect(inPanel(0).getByRole("button", { name: "Delete this panel" })).toBeTruthy();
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

describe("a deleted model", () => {
  it("is never asked for again, whichever of the two reads answers first", async () => {
    await openArena();
    const gone = conversationOf(0);
    cleanup();
    gone.llm_id = null;
    backend.calls.length = 0;
    const { get } = backend;
    let models;
    const read = new Promise((resolve) => {
      models = resolve;
    });
    backend.get = async (path) => {
      if (path === "/llms/local") await read;
      return get(path);
    };
    await openArena([MODELS[1], MODELS[2]]);
    await act(async () => models());
    await settle();
    expect(backend.calls.filter((c) => c.method === "PATCH").map((c) => c.body)).toEqual([
      { llm_id: 2 },
    ]);
  });
});

describe("a side that cannot be asked", () => {
  it("locks the composer, says its conversation is gone, and a new comparison mends it", async () => {
    await openArena();
    cleanup();
    backend.conversations.delete(getArenaSnapshot().panels[0].conversationId);
    await openArena();
    expect(inPanel(0).getByTestId("conversation-gone")).toBeTruthy();
    expect(composer().disabled).toBe(true);
    fireEvent.click(screen.getByTestId("arena-new-comparison"));
    await settle();
    expect(screen.queryByTestId("conversation-gone")).toBe(null);
    expect(composer().disabled).toBe(false);
  });
});

describe("the composer's commands", () => {
  it("lists what a conversation offers, for every panel, but the export", async () => {
    await openArena();
    fireEvent.change(composer(), { target: { value: "/" } });
    expect(screen.getAllByRole("option").map((option) => option.dataset.command)).toEqual([
      "config",
      "context",
      "compact",
      "effort",
      "mcp",
      "model",
      "permissions",
    ]);
    expect(screen.getByText("Adjust the settings of every panel")).toBeTruthy();
  });

  it("says why the export and the defaults are not here, and sends nothing", async () => {
    await openArena();
    await run("/export");
    expect(screen.getByText(/A comparison is not exported/)).toBeTruthy();
    await run("/config global");
    expect(screen.getByText(/Each panel saves its own values/)).toBeTruthy();
    expect(backend.turns).toHaveLength(0);
  });

  it("changes a setting in every panel, and shows one they do not share as different", async () => {
    await openArena();
    conversationOf(1).settings.reasoning_effort = "high";
    cleanup();
    await openArena();
    await run("/effort");
    const slider = dialog().getByRole("slider", { name: "Reasoning effort" });
    expect(slider.getAttribute("aria-valuetext")).toBe("Different values");
    expect(slider.className).toContain("erudi-range-differs");
    expect(dialog().getByText("\u2013")).toBeTruthy();
    // The slider rests between two levels: the lowest one is a move too.
    fireEvent.change(slider, { target: { value: "0" } });
    await settle();
    expect([0, 1].map((i) => conversationOf(i).settings.reasoning_effort)).toEqual([
      "none",
      "none",
    ]);
    expect(slider.getAttribute("aria-valuetext")).toBe("None");
  });

  it("opens the settings window for every panel", async () => {
    await openArena();
    await run("/config");
    expect(dialog().getByText("Settings for every panel")).toBeTruthy();
    // The panels run different models; the instructions are shared.
    expect(dialog().getByTestId("conversation-settings-model-picker").textContent).toBe(
      "Different models"
    );
    fireEvent.change(dialog().getByRole("textbox", { name: "Custom instructions" }), {
      target: { value: "Be brief." },
    });
    fireEvent.click(dialog().getByRole("button", { name: "Save instructions" }));
    fireEvent.click(dialog().getByRole("switch", { name: "Web search" }));
    fireEvent.click(dialog().getByTestId("conversation-permission-mode-auto"));
    await settle();
    expect(dialog().queryByText(/Save as defaults/)).toBe(null);
    for (const i of [0, 1]) {
      expect(conversationOf(i).settings).toMatchObject({
        custom_prompt: "Be brief.",
        web_search_enabled: true,
      });
      expect(conversationOf(i).permissions.mode).toBe("auto");
    }
  });

  it("never erases instructions the panels do not share by closing the window", async () => {
    await openArena();
    conversationOf(1).settings.custom_prompt = "Be brief.";
    cleanup();
    await openArena();
    await run("/config");
    const editor = dialog().getByRole("textbox", { name: "Custom instructions" });
    expect(editor.placeholder).toMatch(/different instructions/);
    fireEvent.blur(editor);
    await closeDialog();
    await settle();
    expect(conversationOf(1).settings.custom_prompt).toBe("Be brief.");
  });

  // The panels hold different values of everything, and their page is new.
  const DIFFERENT = {
    temperature: 1.1,
    top_p: 0.4,
    reasoning_effort: "high",
    compaction_threshold: 60,
    web_search_enabled: true,
    custom_prompt: "Be brief.",
  };
  const differ = async () => {
    await openArena();
    Object.assign(conversationOf(1).settings, DIFFERENT);
    cleanup();
    await openArena();
    backend.calls.length = 0;
  };
  const writes = () => backend.calls.filter((call) => /PATCH|PUT/.test(call.method));
  const pause = (ms) => act(async () => new Promise((resolve) => setTimeout(resolve, ms)));

  it("writes nothing until a control is really moved", async () => {
    await differ();
    for (const command of ["/config", "/effort", "/permissions"]) {
      await run(command);
      const window = screen.getByRole("dialog");
      // A browser hands a label's click on to its control.
      window.querySelectorAll("label").forEach((label) => label.click());
      window.querySelectorAll("input, select, textarea, button").forEach((control) => {
        fireEvent.focus(control);
        fireEvent.blur(control);
      });
      window.querySelectorAll("input[type=range]").forEach((slider) => {
        fireEvent.pointerDown(slider);
        fireEvent.pointerUp(slider);
        fireEvent.click(slider);
      });
      await closeDialog();
    }
    await pause(400);
    expect(writes()).toEqual([]);
  });

  it("moves creativity and diversity in every panel, down to 0", async () => {
    await differ();
    await run("/config");
    for (const name of ["Creativity", "Diversity"]) {
      const slider = dialog().getByRole("slider", { name });
      expect(slider.getAttribute("aria-valuetext")).toBe("Different values");
      fireEvent.change(slider, { target: { value: "0" } });
    }
    await pause(400);
    for (const i of [0, 1]) {
      expect(conversationOf(i).settings).toMatchObject({ temperature: 0, top_p: 0 });
    }
  });

  it("shows a switch and a menu the panels do not share as mixed", async () => {
    await differ();
    await run("/config");
    const search = dialog().getByRole("checkbox", { name: "Web search" });
    expect(search.getAttribute("aria-checked")).toBe("mixed");
    const threshold = dialog().getByRole("combobox", { name: "Compaction threshold" });
    expect(threshold.selectedOptions[0].textContent).toBe("Different values");
    fireEvent.click(search);
    await settle();
    expect(dialog().getByRole("switch", { name: "Web search" }).getAttribute("aria-checked")).toBe(
      "true"
    );
  });

  it("clears instructions the panels do not share with Save alone", async () => {
    await differ();
    await run("/config");
    const editor = dialog().getByRole("textbox", { name: "Custom instructions" });
    const save = dialog().getByRole("button", { name: "Save instructions" });
    expect(save.disabled).toBe(true);
    fireEvent.change(editor, { target: { value: "x" } });
    fireEvent.change(editor, { target: { value: "" } });
    fireEvent.blur(editor);
    await settle();
    expect(writes()).toEqual([]);
    fireEvent.click(save);
    await settle();
    expect([0, 1].map((i) => conversationOf(i).settings.custom_prompt)).toEqual(["", ""]);
    expect(writes()).toHaveLength(2);
  });

  it("tells two panels on one model apart in the rules", async () => {
    await openArena([MODELS[0]]);
    await run("/permissions");
    expect(dialog().getByText("Panel 1: alpha")).toBeTruthy();
    expect(dialog().getByText("Panel 2: alpha")).toBeTruthy();
  });

  it("closes its window when a restart starts the panels over", async () => {
    await openArena();
    await run("/permissions");
    backend.restart();
    act(() => reopenArenaAfterRestart());
    await settle();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBe(null));
    expect(backend.calls.some((call) => call.path.includes("//"))).toBe(false);
  });

  it("closes its window under the dialog of an engine failure", async () => {
    await openArena();
    await ask("first");
    await run("/effort");
    await turn((t) => {
      t.start();
      t.event({
        t: "error",
        text: "[ERROR_MESSAGE_SYSTEM] x",
        code: "CUDA_DRIVER_TOO_OLD",
        raw: "r",
      });
      t.done(t.store("[ERROR_MESSAGE_SYSTEM] x"));
    });
    await waitFor(() => expect(screen.getAllByRole("dialog")).toHaveLength(1));
    expect(screen.queryByRole("slider")).toBe(null);
  });

  it("reads a panel again when the mode picked for all refused its card", async () => {
    await openArena();
    await ask("search");
    await turn((t) => t.pause("ap-1", CALL));
    await turn((t) => t.finish("beta"));
    const { put } = backend;
    const waiting = conversationOf(0);
    backend.put = async (path, body) => {
      const answer = await put(path, body);
      if (!path.includes(waiting.id)) return answer;
      waiting.pending = null;
      return { ...answer, settled: true };
    };
    await run("/permissions");
    fireEvent.click(dialog().getByTestId("conversation-permission-mode-auto"));
    await settle();
    expect(getSnapshot(waiting.id).pendingApproval).toBe(null);
  });

  it("says when a panel could not save a change, which that panel alone forgets", async () => {
    await openArena();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    const { patch } = backend;
    const failing = panels()[1].dataset.conversationId;
    backend.patch = async (path, body) => {
      if (path.includes(failing)) throw Object.assign(new Error("HTTP 500"), { status: 500 });
      return patch(path, body);
    };
    await run("/effort");
    fireEvent.change(dialog().getByRole("slider"), { target: { value: "4" } });
    await settle();
    expect(dialog().getByRole("alert").textContent).toBe("Your change could not be saved.");
    await closeDialog();
    backend.patch = patch;
    expect((await newComparison()).map((body) => body.reasoning_effort)).toEqual([
      "xhigh",
      undefined,
    ]);
  });

  it("asks web search only of the panels whose model can run it", async () => {
    await openArena([MODELS[0], { ...MODELS[1], supports_tools: false }]);
    await run("/config");
    const toggle = dialog().getByRole("switch", { name: "Web search" });
    fireEvent.click(toggle);
    await settle();
    expect(toggle.getAttribute("aria-checked")).toBe("true");
    expect(dialog().getByText(/only to the panels whose model can use tools/)).toBeTruthy();
    expect([0, 1].map((i) => conversationOf(i).settings.web_search_enabled)).toEqual([true, false]);
  });

  it("gives every panel the model picked", async () => {
    await openArena();
    await run("/model");
    fireEvent.click(dialog().getByRole("button", { name: "gamma" }));
    await settle();
    expect(panels().map((panel) => panel.dataset.model)).toEqual(["gamma", "gamma"]);
  });

  it("lists the rules of each panel under its model", async () => {
    await openArena();
    conversationOf(1).permissions.rules = [{ tool_key: "web_search", decision: "allow" }];
    await run("/permissions");
    const window = dialog();
    expect(window.getByText("Panel 1: alpha")).toBeTruthy();
    expect(window.getByText("Panel 2: beta")).toBeTruthy();
    expect(window.getAllByTestId("conversation-permission-rule")).toHaveLength(1);
  });

  it("shows each panel's context usage in its own thread", async () => {
    await openArena();
    await run("/context");
    expect(inPanel(0).getByRole("region", { name: "Context usage" })).toBeTruthy();
    expect(inPanel(1).getByRole("region", { name: "Context usage" })).toBeTruthy();
    await ask("next");
    expect(screen.queryByRole("region", { name: "Context usage" })).toBe(null);
  });

  it("compacts every panel, one after the other", async () => {
    await openArena();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    await run("/compact");
    fireEvent.click(dialog().getByRole("button", { name: "Summarize" }));
    await settle();
    const asked = backend.calls.filter((call) => call.path.endsWith("/compact"));
    expect(asked.map((call) => call.path)).toEqual(
      panels().map((panel) => `/conversations/${panel.dataset.conversationId}/compact`)
    );
    expect(screen.queryByText(/The model is busy/)).toBe(null);
    expect(composer().disabled).toBe(false);
  });

  // Two answered panels whose first compaction waits for `go()`.
  const holdFirstCompaction = async () => {
    await openArena();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    const { fetch } = backend;
    const asked = [];
    let go;
    const held = new Promise((resolve) => {
      go = resolve;
    });
    backend.fetch = async (url, options) => {
      if (String(url).endsWith("/compact")) {
        asked.push(String(url).match(/conversations\/(\d+)/)[1]);
        if (asked.length === 1) await held;
      }
      return fetch(url, options);
    };
    await run("/compact");
    fireEvent.click(dialog().getByRole("button", { name: "Summarize" }));
    await settle();
    const goOn = async () => {
      await act(async () => go());
      await settle();
    };
    return { asked, go: goOn };
  };

  it("locks every panel until the last one is summarized", async () => {
    const { asked, go } = await holdFirstCompaction();
    const waiting = panels()[1].dataset.conversationId;
    expect(inPanel(1).queryByTestId("message-regenerate")).toBe(null);
    expect(inPanel(1).queryByTestId("message-edit")).toBe(null);
    expect(inPanel(1).getByTestId("conversation-settings-button").disabled).toBe(true);
    expect(composer().disabled).toBe(true);
    await go();
    expect(asked).toHaveLength(2);
    expect(asked[1]).toBe(waiting);
    expect(inPanel(1).getByTestId("message-regenerate")).toBeTruthy();
    expect(composer().disabled).toBe(false);
  });

  it("skips a panel found answering, and says so in it", async () => {
    const { asked, go } = await holdFirstCompaction();
    const busy = panels()[1].dataset.conversationId;
    await act(async () => send(busy, { question: "meanwhile" }));
    await settle();
    await go();
    expect(asked).toHaveLength(1);
    expect(inPanel(1).getByText("Wait for the answer to end to use /compact.")).toBeTruthy();
    expect(isCompacting(busy)).toBe(false);
  });

  it("summarizes nothing more once a new comparison replaced the panels", async () => {
    const { asked, go } = await holdFirstCompaction();
    fireEvent.click(screen.getByTestId("arena-new-comparison"));
    await settle();
    await go();
    expect(asked).toHaveLength(1);
    expect(composer().disabled).toBe(false);
  });

  it("waits for the answers to give a model, a usage or a summary", async () => {
    await openArena();
    await ask("first");
    await run("/compact");
    expect(screen.queryByRole("dialog")).toBe(null);
    expect(screen.getByText("Wait for the answer to end to use /compact.")).toBeTruthy();
    expect(getSnapshot(panels()[0].dataset.conversationId).queue).toHaveLength(0);
  });
});

describe("a comparison", () => {
  it("keeps what the user set on a panel for the next one, and nothing else", async () => {
    await openArena();
    await openSettings(0);
    fireEvent.change(dialog().getByRole("slider", { name: "Reasoning effort" }), {
      target: { value: "4" },
    });
    fireEvent.click(dialog().getByTestId("conversation-permission-mode-auto"));
    await settle();
    await closeDialog();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    backend.calls.length = 0;
    fireEvent.click(screen.getByTestId("arena-new-comparison"));
    await settle();
    expect(
      backend.calls
        .filter((c) => c.method === "POST" && c.path === "/conversations/")
        .map((c) => c.body)
    ).toEqual([
      { llm_id: 1, ephemeral: true, reasoning_effort: "xhigh", permission_mode: "auto" },
      { llm_id: 2, ephemeral: true },
    ]);
  });

  it("keeps the mode picked for every panel", async () => {
    await openArena();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    await run("/permissions");
    fireEvent.click(dialog().getByTestId("conversation-permission-mode-auto"));
    await settle();
    await closeDialog();
    expect((await newComparison()).map((body) => body.permission_mode)).toEqual(["auto", "auto"]);
  });

  it("keeps a creativity set while the model change is on its way", async () => {
    await openArena();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    const { patch } = backend;
    let go;
    backend.patch = async (path, body) => {
      if ("llm_id" in body) {
        await new Promise((resolve) => {
          go = resolve;
        });
      }
      return patch(path, body);
    };
    await pickModel(inPanel(0), "gamma");
    await openSettings(0);
    fireEvent.change(dialog().getByRole("slider", { name: "Creativity" }), {
      target: { value: "1.5" },
    });
    await act(async () => go());
    await act(async () => new Promise((resolve) => setTimeout(resolve, 400)));
    await closeDialog();
    expect((await newComparison())[0]).toMatchObject({ llm_id: 3, temperature: 1.5 });
  });

  it("drops the creativity set for a deleted model, and keeps the rest", async () => {
    await openArena();
    await openSettings(0);
    fireEvent.change(dialog().getByRole("slider", { name: "Creativity" }), {
      target: { value: "1.5" },
    });
    fireEvent.click(dialog().getByRole("switch", { name: "Web search" }));
    await closeDialog();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    // Deleted since the panel opened, which still names it.
    act(() => initArena([MODELS[1], MODELS[2]]));
    const [body] = await newComparison();
    expect(body).toEqual({ llm_id: 2, ephemeral: true, web_search_enabled: true });
  });

  it("does not keep a setting that could not be saved", async () => {
    await openArena();
    const { patch } = backend;
    backend.patch = async () => {
      throw Object.assign(new Error("HTTP 500"), { status: 500 });
    };
    await openSettings(0);
    fireEvent.change(dialog().getByRole("slider", { name: "Reasoning effort" }), {
      target: { value: "4" },
    });
    await settle();
    backend.patch = patch;
    await closeDialog();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    fireEvent.click(screen.getByTestId("arena-new-comparison"));
    await settle();
    expect(conversationOf(0).settings.reasoning_effort).toBe("medium");
  });

  it("locks the model of the panel that answers, not its settings window", async () => {
    await openArena();
    await ask("first");
    await turn((t) => t.start());
    expect(inPanel(0).getByRole("button", { name: "alpha" }).disabled).toBe(true);
    expect(inPanel(0).getByTestId("conversation-settings-button").disabled).toBe(false);
    expect(inPanel(1).getByRole("button", { name: "beta" }).disabled).toBe(false);
  });

  it("brings each view back to the bottom on a new prompt, and offers the way back", async () => {
    await openArena();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.finish("beta one"));
    const scroller = panels()[0].querySelector(".overflow-y-auto.min-h-0");
    const scrolledTo = vi.fn();
    scroller.scrollTo = scrolledTo;
    Object.defineProperty(scroller, "scrollHeight", { value: 2000, configurable: true });
    Object.defineProperty(scroller, "clientHeight", { value: 400, configurable: true });
    scroller.scrollTop = 500;
    fireEvent.scroll(scroller);
    scroller.scrollTop = 100;
    fireEvent.scroll(scroller);
    await act(async () => new Promise((resolve) => setTimeout(resolve, 150)));
    const back = () => inPanel(0).queryByRole("button", { name: "Back to the latest message" });
    expect(back()).toBeTruthy();
    expect(inPanel(1).queryByRole("button", { name: "Back to the latest message" })).toBe(null);
    scrolledTo.mockClear();
    await ask("second");
    expect(back()).toBe(null);
    expect(scrolledTo).toHaveBeenCalledWith({ top: 2000, behavior: "smooth" });
  });

  it("drops a panel's memory warning when its model changes", async () => {
    await openArena();
    await ask("first");
    await turn((t) => {
      t.start();
      t.event({ t: "memory_warning", reason: "gpu_contention" });
      t.finish("alpha one");
    });
    await turn((t) => t.finish("beta one"));
    expect(inPanel(0).getByRole("alert").textContent).toMatch(/graphics card/);
    await pickModel(inPanel(0), "gamma");
    expect(inPanel(0).queryByRole("alert")).toBe(null);
  });

  it("shows one dialog when its panels fail for the same engine reason", async () => {
    await openArena();
    await ask("first");
    for (let i = 0; i < 2; i += 1) {
      await turn((t) => {
        t.start();
        t.event({
          t: "error",
          text: "[ERROR_MESSAGE_SYSTEM] x",
          code: "CUDA_DRIVER_TOO_OLD",
          raw: "r",
        });
        t.done(t.store("[ERROR_MESSAGE_SYSTEM] x"));
      });
    }
    expect(screen.getAllByRole("dialog")).toHaveLength(1);
    fireEvent.click(dialog().getByRole("button", { name: "Not now" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBe(null));
  });

  it("says a take-back could not be confirmed, in the panel it was asked in", async () => {
    await openArena();
    await ask("mistake");
    await turn((t) => t.start());
    const { fetch } = backend;
    backend.fetch = (url, options) =>
      String(url).endsWith("/retract")
        ? Promise.resolve({ ok: false, status: 500, json: async () => ({}) })
        : fetch(url, options);
    fireEvent.click(inPanel(0).getByTestId("message-take-back"));
    await settle();
    expect(inPanel(0).getByText(/The take-back could not be confirmed/)).toBeTruthy();
    expect(composer().value).toBe("mistake");
  });

  it("cancels a waiting edit with Stop and gives its text back", async () => {
    await openArena();
    await ask("first");
    await turn((t) => t.finish("alpha one"));
    await turn((t) => t.start());
    fireEvent.click(inPanel(0).getByTestId("message-edit"));
    await settle();
    const editor = inPanel(0).getAllByRole("textbox")[0];
    fireEvent.change(editor, { target: { value: "first, reworded" } });
    fireEvent.keyDown(editor, { key: "Enter" });
    await settle();
    expect(inPanel(0).getByText(/Waiting/)).toBeTruthy();
    fireEvent.click(screen.getByTestId("composer-stop"));
    await settle();
    expect(composer().value).toBe("first, reworded");
    expect(backend.turnsOf(panels()[0].dataset.conversationId)).toHaveLength(1);
  });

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
