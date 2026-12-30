// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

// The conversation header (#585, #704): a line naming the model, whose name
// is a picker, and a settings icon that opens the conversation settings
// window directly (the page's /config).

import ConversationHeader from "./ConversationHeader.jsx";

afterEach(cleanup);

const MODELS = [
  { id: 1, name: "Qwen3-4B" },
  { id: 2, name: "Gemma-3-4B" },
];

const noop = () => {};

describe("ConversationHeader", () => {
  it("names the folder the conversation works in and opens it; missing, it says so", () => {
    const folder = {
      path: "/Users/u/Documents/Rapport-Q4",
      name: "Rapport-Q4",
      parent: "~/Documents",
    };
    const onOpenFolder = vi.fn();
    const header = (more) => (
      <ConversationHeader
        modelName="Qwen3-4B"
        onOpenSettings={noop}
        models={MODELS}
        onPickModel={noop}
        onOpenFolder={onOpenFolder}
        {...more}
      />
    );
    const { rerender } = render(header({ folder }));
    expect(screen.getByTestId("conversation-folder").textContent).toBe("Rapport-Q4 ~/Documents");
    fireEvent.click(screen.getByTestId("conversation-folder"));
    expect(onOpenFolder).toHaveBeenCalledTimes(1);

    rerender(header({ folder, folderMissing: true }));
    expect(screen.getByTestId("conversation-folder").textContent).toContain("Folder not found");
    expect(screen.getByTestId("conversation-folder").disabled).toBe(true);

    rerender(header({}));
    expect(screen.queryByTestId("conversation-folder")).toBeNull();
  });

  it("picks a model from the name, through onPickModel", () => {
    const onPickModel = vi.fn();
    render(
      <ConversationHeader
        modelName="Qwen3-4B"
        onOpenSettings={noop}
        models={MODELS}
        currentModelId={1}
        onPickModel={onPickModel}
      />
    );
    fireEvent.click(screen.getByRole("button", { name: /Qwen3-4B/ }));
    fireEvent.click(screen.getByRole("option", { name: "Gemma-3-4B" }));
    expect(onPickModel).toHaveBeenCalledWith(MODELS[1]);
  });

  it("locks the name picker when the page locks the model", () => {
    render(
      <ConversationHeader
        modelName="Qwen3-4B"
        modelLocked
        onOpenSettings={noop}
        models={MODELS}
        onPickModel={vi.fn()}
      />
    );
    expect(screen.getByRole("button", { name: /Qwen3-4B/ }).disabled).toBe(true);
    expect(screen.getByTestId("conversation-settings-button").disabled).toBe(false);
  });

  it("opens the settings window from the settings icon, with no panel of commands", () => {
    const onOpenSettings = vi.fn();
    render(
      <ConversationHeader
        models={MODELS}
        onPickModel={noop}
        modelName="Qwen3-4B"
        onOpenSettings={onOpenSettings}
      />
    );
    const icon = screen.getByRole("button", { name: "Conversation settings" });
    expect(icon.getAttribute("data-testid")).toBe("conversation-settings-button");
    expect(icon.getAttribute("aria-haspopup")).toBe("dialog");
    fireEvent.click(icon);
    expect(onOpenSettings).toHaveBeenCalledTimes(1);
    // The header holds the picker and the icon alone.
    expect(screen.getAllByRole("button")).toHaveLength(2);
    expect(document.body.textContent).not.toMatch(/\/(model|config|effort|compact|context|export)/);
  });

  it("greys the settings icon while the page says so (a compaction runs)", () => {
    const onOpenSettings = vi.fn();
    render(
      <ConversationHeader
        models={MODELS}
        onPickModel={noop}
        modelName="Qwen3-4B"
        onOpenSettings={onOpenSettings}
        settingsDisabled
      />
    );
    const icon = screen.getByTestId("conversation-settings-button");
    expect(icon.disabled).toBe(true);
    fireEvent.click(icon);
    expect(onOpenSettings).not.toHaveBeenCalled();
  });

  it("shows the red attention state for an orphaned conversation, its settings icon still working", () => {
    const onOpenSettings = vi.fn();
    render(
      <ConversationHeader
        models={MODELS}
        onPickModel={noop}
        modelName=""
        attention
        onOpenSettings={onOpenSettings}
      />
    );
    expect(screen.getByRole("button", { name: "Please select a model" })).toBeTruthy();
    const icon = screen.getByTestId("conversation-settings-button");
    expect(icon.className).toContain("border-red-500/60");
    fireEvent.click(icon);
    expect(onOpenSettings).toHaveBeenCalledTimes(1);
  });

  it("shows a failed save", () => {
    render(
      <ConversationHeader
        models={MODELS}
        onPickModel={noop}
        modelName="Qwen3-4B"
        onOpenSettings={noop}
        saveFailed
      />
    );
    expect(screen.getByRole("alert").textContent).toBe("Your change could not be saved.");
  });

  it("reads a line naming the model, whose name opens the list outside the heading", () => {
    render(
      <ConversationHeader
        models={MODELS}
        onPickModel={noop}
        modelName="Qwen3-4B"
        currentModelId={1}
        onOpenSettings={noop}
      />
    );
    expect(screen.getByRole("heading").textContent).toBe("You are chatting with Qwen3-4B");
    expect(screen.queryByRole("listbox")).toBeNull();
    fireEvent.click(within(screen.getByRole("heading")).getByRole("button", { name: /Qwen3-4B/ }));
    const listbox = screen.getByRole("listbox");
    expect(listbox.closest("h3")).toBeNull();
    expect(screen.getByRole("heading").textContent).toBe("You are chatting with Qwen3-4B");
  });

  it("announces the orphaned state in a polite live region, outside the button", () => {
    const { rerender } = render(
      <ConversationHeader
        models={MODELS}
        onPickModel={noop}
        modelName=""
        attention
        onOpenSettings={noop}
      />
    );
    const status = document.querySelector('[aria-live="polite"]');
    expect(status.textContent).toBe("Please select a model");
    expect(status.className).toContain("sr-only");
    expect(status.closest("button")).toBeNull();
    rerender(
      <ConversationHeader
        models={MODELS}
        onPickModel={noop}
        modelName="Qwen3-4B"
        currentModelId={1}
        onOpenSettings={noop}
      />
    );
    expect(document.querySelector('[aria-live="polite"]').textContent).toBe("");
  });

  it("keeps the focus on the picker when a pick ends the orphaned state", async () => {
    const user = userEvent.setup();
    function Harness() {
      const [model, setModel] = React.useState(null);
      return (
        <ConversationHeader
          models={MODELS}
          modelName={model?.name ?? ""}
          attention={!model}
          currentModelId={model?.id}
          onPickModel={setModel}
          onOpenSettings={noop}
        />
      );
    }
    render(<Harness />);
    const slot = screen.getByRole("button", { name: "Please select a model" });
    slot.focus();
    await user.keyboard("{Enter}");
    await user.keyboard("{ArrowDown}{Enter}");
    const trigger = screen.getByRole("button", { name: /Gemma-3-4B/ });
    expect(trigger).toBe(slot);
    expect(document.activeElement).toBe(trigger);
  });

  it("moves the focus to the settings icon when the picker is locked while open", () => {
    const props = {
      models: MODELS,
      onPickModel: noop,
      modelName: "Qwen3-4B",
      currentModelId: 1,
      onOpenSettings: noop,
    };
    const { rerender } = render(<ConversationHeader {...props} />);
    fireEvent.click(screen.getByRole("button", { name: /Qwen3-4B/ }));
    screen.getByRole("listbox").focus();
    rerender(<ConversationHeader {...props} modelLocked />);
    expect(screen.queryByRole("listbox")).toBeNull();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Conversation settings" })
    );
  });

  it("shows the ephemeral badge, saying what happens, only on an ephemeral conversation", () => {
    const { rerender } = render(
      <ConversationHeader
        models={MODELS}
        onPickModel={noop}
        modelName="Qwen3-4B"
        onOpenSettings={noop}
      />
    );
    expect(screen.queryByText("Ephemeral")).toBeNull();

    rerender(
      <ConversationHeader
        models={MODELS}
        onPickModel={noop}
        modelName="Qwen3-4B"
        onOpenSettings={noop}
        ephemeral
      />
    );
    const badge = screen.getByText("Ephemeral");
    expect(badge.getAttribute("title")).toBe(
      "This conversation is deleted when you leave it. It is not in your history."
    );
    // The heading still reads the model line alone.
    expect(screen.getByRole("heading").textContent).toBe("You are chatting with Qwen3-4B");
  });
});
