// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import i18n from "../i18n";

// One installed model: its facts, its update state, its actions, and what a KB
// assistant or missing weights change (#225/#208).

import InstalledModelRow from "./InstalledModelRow.jsx";

const local = {
  id: 1,
  name: "Local Model",
  size: "1 GB",
  parameters: "8B",
  lastUpdate: "2026-01-01",
  publishedAt: "2026-03-04T10:00:00+00:00",
  weights_available: true,
};
const orphan = { id: 12, name: "Support Assistant", kb_id: 3, weights_available: false };
const targets = [
  { id: 1, name: "Base A" },
  { id: 2, name: "Base B" },
];

const setup = (model = local, props = {}) => {
  const handlers = {
    onUpdate: vi.fn(),
    onRebind: vi.fn(),
    onKnowledgeBase: vi.fn(),
    onChat: vi.fn(),
    onInfo: vi.fn(),
    onDelete: vi.fn(),
  };
  render(<InstalledModelRow model={model} rebindTargets={[]} {...handlers} {...props} />);
  return handlers;
};

afterEach(async () => {
  cleanup();
  await i18n.changeLanguage("en");
});

describe("InstalledModelRow facts and actions", () => {
  it("shows the facts and hands the model to each action", () => {
    const handlers = setup();
    expect(screen.getByText("Size: 1 GB")).toBeTruthy();
    expect(screen.getByText("Published March 2026")).toBeTruthy();
    expect(screen.getByText("Parameters: 8B")).toBeTruthy();
    expect(screen.getByText("Last update: 2026-01-01")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Delete model: Local Model" }));
    expect(handlers.onDelete).toHaveBeenCalledWith(local);
    fireEvent.click(screen.getByTitle("Chat"));
    expect(handlers.onChat).toHaveBeenCalledWith(local);
    fireEvent.click(screen.getByTitle("Knowledge bases"));
    expect(handlers.onKnowledgeBase).toHaveBeenCalledWith(local);
    fireEvent.click(screen.getByTitle("Info"));
    expect(handlers.onInfo).toHaveBeenCalledWith(local);
  });

  it("names the model in each button, so a list of rows does not read the same", () => {
    setup();
    expect(screen.getAllByRole("button").map((el) => el.getAttribute("aria-label"))).toEqual([
      "Delete model: Local Model",
      "Knowledge bases: Local Model",
      "Chat: Local Model",
      "Info: Local Model",
    ]);
  });

  it("shows no line for a detail nobody knows", () => {
    setup({ ...local, lastUpdate: "Unknown", parameters: "Unknown", publishedAt: null });
    expect(screen.queryByText(/^Last update:/)).toBeNull();
    expect(screen.queryByText(/^Parameters:/)).toBeNull();
    expect(screen.queryByText(/^Published/)).toBeNull();
  });

  it("cuts a long name with an ellipsis and exposes it on hover", () => {
    const name = "Qwen2.5-Coder-32B-Instruct-Abliterated-Distilled-Reasoning-Edition-GGUF-Q4_K_M";
    setup({ ...local, name });
    const title = screen.getByRole("heading", { name });
    expect(title.getAttribute("title")).toBe(name);
    expect(title.className).toContain("truncate");
  });

  it("notes a very small model, and only that one (#381)", () => {
    setup({ ...local, parameters: "0.6B" });
    expect(screen.getByTestId("small-model-note").textContent).toMatch(/below ~4B/);
    cleanup();
    setup({ ...local, parameters: "4B" });
    expect(screen.queryByTestId("small-model-note")).toBeNull();
  });

  it("marks a team-tested model", () => {
    setup({ ...local, name: "Llama 3.1 8B Instruct" });
    expect(screen.getByTitle(/Tested by the Erudi team/)).toBeTruthy();
  });

  it("writes the size in the interface language, measured first, then stated, then estimated (#387)", async () => {
    await i18n.changeLanguage("fr");
    setup({ ...local, size: "~0.7 GB", artifact_size_bytes: 760_000_000 });
    expect(screen.getByText("Taille : 0,8 Go")).toBeTruthy();
    cleanup();
    setup({ ...local, size: "~0.7 GB" });
    expect(screen.getByText("Taille : ~0,7 Go")).toBeTruthy();
    cleanup();
    setup({ ...local, size: "Inconnu", param_size: 7 });
    expect(screen.getByText("Taille : ~4,2 Go")).toBeTruthy();
    cleanup();
    setup({ ...local, size: "Inconnu" });
    expect(screen.getByText("Taille : Inconnu")).toBeTruthy();
  });
});

describe("InstalledModelRow update state", () => {
  const available = (target) => ({
    ...local,
    update: { state: "available", target: { name: "Gemma 4 12B", ...target } },
  });
  const state = () => screen.getByTestId("installed-model-state").querySelector("p").textContent;

  it.each([
    [
      { release_date: "2026-05-23T00:00:00+00:00", artifact_size_bytes: 6_700_000_000 },
      "A newer version exists: Gemma 4 12B (May 2026, 6.7 GB)",
    ],
    [
      { release_date: "2026-05-23T00:00:00+00:00", artifact_size_bytes: null },
      "A newer version exists: Gemma 4 12B (May 2026)",
    ],
    [
      { release_date: null, artifact_size_bytes: 6_700_000_000 },
      "A newer version exists: Gemma 4 12B (6.7 GB)",
    ],
    [{ release_date: null, artifact_size_bytes: null }, "A newer version exists: Gemma 4 12B"],
  ])("names the newer release with what is known of it", (target, sentence) => {
    setup(available(target));
    expect(state()).toBe(sentence);
  });

  it("says it is up to date, or that nothing newer fits", () => {
    setup({ ...local, update: { state: "up_to_date", target: null } });
    expect(state()).toBe("Up to date");
    cleanup();
    setup({ ...local, update: { state: "no_fit", target: null } });
    expect(state()).toBe("No newer version that fits on this computer");
  });

  it("says nothing when there is nothing to say", () => {
    setup({ ...local, update: { state: "none", target: null } });
    expect(screen.queryByTestId("installed-model-state")).toBeNull();
  });
});

describe("InstalledModelRow for a KB assistant (#225/#208)", () => {
  it("names the base whose weights it uses, with neither size nor date of its own", () => {
    setup({ ...local, kb_id: 1 }, { baseModelName: "Qwen3 0.6B" });
    expect(screen.getByText("Uses the weights of Qwen3 0.6B")).toBeTruthy();
    expect(screen.queryByText(/^Size:/)).toBeNull();
    expect(screen.queryByText(/^Published/)).toBeNull();
  });

  it("without its weights, says so, blocks Chat and offers to re-bind", () => {
    const { onChat } = setup(orphan);
    expect(screen.getByText("Model weights missing")).toBeTruthy();
    const chat = screen.getByTitle("Model weights missing - re-bind to chat");
    expect(chat.disabled).toBe(true);
    fireEvent.click(chat);
    expect(onChat).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTitle("Re-bind to another installed model"));
    expect(screen.getByText("No installed base model available")).toBeTruthy();
  });

  it("a plain model whose folder is gone says so too, with nothing to re-bind", () => {
    setup({ ...local, weights_available: false });
    expect(screen.getByText("Model weights missing")).toBeTruthy();
    expect(screen.queryByText("Re-bind")).toBeNull();
  });
});

describe("InstalledModelRow re-bind list from the keyboard (#766)", () => {
  const open = async () => {
    const user = userEvent.setup();
    const { onRebind } = setup(orphan, { rebindTargets: targets });
    const trigger = screen.getByRole("button", { name: /Re-bind/ });
    expect(trigger.getAttribute("aria-expanded")).toBe("false");
    trigger.focus();
    await user.keyboard("{Enter}");
    return { user, trigger, onRebind };
  };

  it("announces the list it controls, and Tab then Enter picks an entry", async () => {
    const { user, trigger, onRebind } = await open();
    expect(trigger.getAttribute("aria-expanded")).toBe("true");
    const list = document.getElementById(trigger.getAttribute("aria-controls"));
    expect(list.textContent).toBe("Base ABase B");
    await user.tab();
    await user.tab();
    await user.keyboard("{Enter}");
    expect(onRebind).toHaveBeenCalledWith(orphan, targets[1]);
    expect(screen.queryByText("Base A")).toBeNull();
  });

  it("closes when Tab leaves the list, and on a click outside", async () => {
    const { user, trigger } = await open();
    await user.tab();
    await user.tab();
    await user.tab();
    expect(screen.queryByText("Base A")).toBeNull();
    await user.click(trigger);
    expect(screen.getByText("Base A")).toBeTruthy();
    await user.click(document.body);
    expect(screen.queryByText("Base A")).toBeNull();
  });

  it("closes on Escape from an entry and gives the focus back to its button", async () => {
    const { user, trigger } = await open();
    await user.tab();
    await user.keyboard("{Escape}");
    expect(screen.queryByText("Base A")).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });
});
