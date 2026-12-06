// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";

// Arrow Up in an EMPTY composer asks for the last queued message of the
// conversation (`onRecallQueued`); anything typed or attached, an open slash
// drop-up or an input method composing keeps the key for itself.

import QuestionInput from "./QuestionInput.jsx";
import { resetComposerDrafts, setDraft } from "../shared/composerDrafts";

const COMMANDS = [{ name: "config", args: [] }];

beforeEach(() => resetComposerDrafts());
afterEach(cleanup);

describe("Arrow Up recalls the last queued message", () => {
  it("asks for it from an empty composer, and leaves the key alone when nothing came back", () => {
    const onRecallQueued = vi.fn(() => true);
    render(<QuestionInput draftKey="7" onSend={vi.fn()} onRecallQueued={onRecallQueued} />);
    const event = fireEvent.keyDown(screen.getByRole("textbox"), { key: "ArrowUp" });
    expect(onRecallQueued).toHaveBeenCalledTimes(1);
    // Handled: the caret does not move.
    expect(event).toBe(false);

    onRecallQueued.mockReturnValue(false);
    expect(fireEvent.keyDown(screen.getByRole("textbox"), { key: "ArrowUp" })).toBe(true);
  });

  it("does nothing with text typed", () => {
    const onRecallQueued = vi.fn(() => true);
    render(<QuestionInput draftKey="7" onSend={vi.fn()} onRecallQueued={onRecallQueued} />);
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "draft" } });
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "ArrowUp" });
    expect(onRecallQueued).not.toHaveBeenCalled();
  });

  it("does nothing with an attachment or an image waiting", () => {
    const onRecallQueued = vi.fn(() => true);
    setDraft("7", { text: "", attachments: [{ name: "a.pdf", path: "/a.pdf" }] });
    render(<QuestionInput draftKey="7" onSend={vi.fn()} onRecallQueued={onRecallQueued} />);
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "ArrowUp" });
    cleanup();
    setDraft("8", { text: "", images: ["data:x"], imagePaths: ["/x.png"] });
    render(<QuestionInput draftKey="8" onSend={vi.fn()} onRecallQueued={onRecallQueued} />);
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "ArrowUp" });
    expect(onRecallQueued).not.toHaveBeenCalled();
  });

  it("leaves Arrow Up to the slash drop-up while it is open, and to an input method", () => {
    const onRecallQueued = vi.fn(() => true);
    render(
      <QuestionInput
        draftKey="7"
        onSend={vi.fn()}
        commands={COMMANDS}
        onCommand={vi.fn()}
        onRecallQueued={onRecallQueued}
      />
    );
    const box = screen.getByRole("combobox");
    fireEvent.keyDown(box, { key: "ArrowUp", keyCode: 229 });
    expect(onRecallQueued).not.toHaveBeenCalled();
    fireEvent.change(box, { target: { value: "/" } });
    expect(screen.getByRole("listbox")).toBeTruthy();
    fireEvent.keyDown(box, { key: "ArrowUp" });
    expect(onRecallQueued).not.toHaveBeenCalled();
  });
});
