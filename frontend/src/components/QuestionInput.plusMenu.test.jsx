// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

// The composer's "+" menu: adding photos and files, then the conversation's
// /compact, /context and /export, each run exactly as typing it does. On the
// new-conversation page and in the Arena it holds the attach item alone.

import QuestionInput from "./QuestionInput.jsx";
import { COMMAND_SCOPES, commandsFor } from "../utils/slashCommands";
import { resetComposerDrafts } from "../shared/composerDrafts";

const CONVERSATION = commandsFor(COMMAND_SCOPES.CONVERSATION);
const DRAFT = commandsFor(COMMAND_SCOPES.DRAFT);

let onCommand;

const renderComposer = (props = {}) =>
  render(
    <QuestionInput
      draftKey="7"
      placeholder="ask"
      onSend={vi.fn()}
      onCommand={onCommand}
      commands={CONVERSATION}
      canAttachImages
      {...props}
    />
  );

const plus = () => screen.getByTestId("plus-menu-button");
const menu = () => screen.queryByTestId("plus-menu");
const itemIds = () =>
  within(menu())
    .getAllByRole("menuitem")
    .map((item) => item.getAttribute("data-testid"));

beforeEach(() => {
  resetComposerDrafts();
  onCommand = vi.fn();
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("the + menu", () => {
  it("replaces the attach icon: a + left of the message box, closed at first", () => {
    renderComposer();
    expect(plus().getAttribute("aria-label")).toBe("Add files and more");
    expect(plus().getAttribute("aria-haspopup")).toBe("menu");
    expect(plus().getAttribute("aria-expanded")).toBe("false");
    expect(menu()).toBeNull();
    expect(
      plus().compareDocumentPosition(screen.getByTestId("composer-input")) &
        Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy();
  });

  it("offers, in a conversation, the attach item then compact, context and export with their slash forms", () => {
    renderComposer();
    fireEvent.click(plus());
    expect(plus().getAttribute("aria-expanded")).toBe("true");
    expect(itemIds()).toEqual([
      "plus-menu-attach",
      "plus-menu-compact",
      "plus-menu-context",
      "plus-menu-export",
    ]);
    expect(screen.getByTestId("plus-menu-attach").textContent).toBe("Add photos and files");
    expect(screen.getByTestId("plus-menu-compact").textContent).toBe(
      "Compact the conversation/compact"
    );
    expect(screen.getByTestId("plus-menu-context").textContent).toBe("Context used/context");
    expect(screen.getByTestId("plus-menu-export").textContent).toBe("Export as Markdown/export");
    // No keyboard shortcut is advertised.
    expect(menu().textContent).not.toMatch(/⌘|Ctrl/);
  });

  it.each([
    ["compact", "plus-menu-compact"],
    ["context", "plus-menu-context"],
    ["export", "plus-menu-export"],
  ])("runs /%s like the typed command, leaving the composer's text alone", (name, testId) => {
    renderComposer();
    fireEvent.change(screen.getByTestId("composer-input"), { target: { value: "draft text" } });
    fireEvent.click(plus());
    fireEvent.click(screen.getByTestId(testId));
    expect(onCommand).toHaveBeenCalledWith({ name, arg: null });
    expect(menu()).toBeNull();
    expect(screen.getByTestId("composer-input").value).toBe("draft text");
  });

  it("opens the file picker from the attach item, naming files alone for a model without vision", () => {
    const clickSpy = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => {});
    renderComposer({ canAttachImages: false });
    fireEvent.click(plus());
    const attach = screen.getByTestId("plus-menu-attach");
    expect(attach.textContent).toBe("Add files");
    fireEvent.click(attach);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(onCommand).not.toHaveBeenCalled();
    expect(menu()).toBeNull();
    // The picker takes documents alone, as the attach icon did.
    expect(document.querySelector('input[type="file"]').accept).not.toContain("image/");
  });

  it("holds the attach item alone on the new-conversation page", () => {
    renderComposer({ draftKey: "new", commands: DRAFT });
    fireEvent.click(plus());
    expect(itemIds()).toEqual(["plus-menu-attach"]);
    expect(within(menu()).queryByRole("separator")).toBeNull();
  });

  it("holds the attach item alone in the Arena, which offers no command", () => {
    render(<QuestionInput draftKey="arena" placeholder="ask" onSend={vi.fn()} />);
    fireEvent.click(plus());
    expect(itemIds()).toEqual(["plus-menu-attach"]);
  });

  it("follows what the page offers while it answers: no compact nor context then", () => {
    renderComposer({
      commands: CONVERSATION.filter((c) => !["model", "context", "compact"].includes(c.name)),
    });
    fireEvent.click(plus());
    expect(itemIds()).toEqual(["plus-menu-attach", "plus-menu-export"]);
  });

  it("is greyed with the composer", () => {
    renderComposer({ disabled: true });
    expect(plus().disabled).toBe(true);
  });

  it("closes on a press outside, and on a second press of the +", () => {
    renderComposer();
    fireEvent.click(plus());
    fireEvent.mouseDown(document.body);
    expect(menu()).toBeNull();
    fireEvent.click(plus());
    fireEvent.click(plus());
    expect(menu()).toBeNull();
  });

  it("is driven by the keyboard: arrows move, Enter runs, Escape closes back on the +", async () => {
    const user = userEvent.setup();
    renderComposer();
    plus().focus();
    await user.keyboard("{ArrowDown}");
    expect(document.activeElement).toBe(screen.getByTestId("plus-menu-attach"));
    await user.keyboard("{ArrowDown}{ArrowDown}");
    expect(document.activeElement).toBe(screen.getByTestId("plus-menu-context"));
    await user.keyboard("{End}");
    expect(document.activeElement).toBe(screen.getByTestId("plus-menu-export"));
    await user.keyboard("{ArrowDown}");
    expect(document.activeElement).toBe(screen.getByTestId("plus-menu-attach"));
    await user.keyboard("{Escape}");
    expect(menu()).toBeNull();
    expect(document.activeElement).toBe(plus());

    await user.keyboard("{ArrowUp}");
    expect(document.activeElement).toBe(screen.getByTestId("plus-menu-export"));
    await user.keyboard("{ArrowUp}{Enter}");
    expect(onCommand).toHaveBeenCalledWith({ name: "context", arg: null });
    expect(menu()).toBeNull();
    expect(document.activeElement).toBe(plus());
  });
});
