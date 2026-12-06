// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";

// Escape stops this conversation's answer, but only when nothing else claims
// the key: a menu, popup, modal, rename or search field, the slash drop-up.
// It never clears what is typed.

import QuestionInput from "../../components/QuestionInput.jsx";
import UpdateNoticeDialog from "../../components/modals/UpdateNoticeDialog.jsx";
import { resetComposerDrafts } from "../composerDrafts";
import useStopOnEscape from "./useStopOnEscape";

const COMMANDS = [{ name: "compact", args: [] }];

function Harness({ enabled = true, onStop, children }) {
  useStopOnEscape(enabled, onStop);
  return (
    <div>
      <input aria-label="rename" />
      <input type="search" aria-label="search" />
      <ul role="listbox" aria-label="models">
        <li role="option" tabIndex={0} aria-selected="false">
          model
        </li>
      </ul>
      <QuestionInput
        draftKey="A"
        onSend={vi.fn()}
        onStop={onStop}
        answering={enabled}
        commands={COMMANDS}
      />
      {children}
    </div>
  );
}

const box = () => screen.getByRole("combobox");
const press = (el) => fireEvent.keyDown(el, { key: "Escape" });

beforeEach(() => resetComposerDrafts());
afterEach(cleanup);

describe("useStopOnEscape", () => {
  it("stops from the composer, and never clears the typed text", () => {
    const onStop = vi.fn();
    render(<Harness onStop={onStop} />);
    fireEvent.change(box(), { target: { value: "half a thought" } });
    box().focus();
    press(box());
    expect(onStop).toHaveBeenCalledTimes(1);
    expect(box().value).toBe("half a thought");
  });

  it("stops with the focus on the page body", () => {
    const onStop = vi.fn();
    render(<Harness onStop={onStop} />);
    press(document.body);
    expect(onStop).toHaveBeenCalledTimes(1);
  });

  it("does nothing when this conversation is not answering", () => {
    const onStop = vi.fn();
    render(<Harness enabled={false} onStop={onStop} />);
    press(box());
    expect(onStop).not.toHaveBeenCalled();
  });

  it("with the slash drop-up open, closes it only", () => {
    const onStop = vi.fn();
    render(<Harness onStop={onStop} />);
    fireEvent.change(box(), { target: { value: "/" } });
    expect(
      screen.queryByRole("listbox", { name: /command/i }) ?? box().getAttribute("aria-expanded")
    ).toBeTruthy();
    expect(box().getAttribute("aria-expanded")).toBe("true");
    press(box());
    expect(onStop).not.toHaveBeenCalled();
    expect(box().getAttribute("aria-expanded")).toBe("false");
    // The next Escape, with the drop-up closed, stops.
    press(box());
    expect(onStop).toHaveBeenCalledTimes(1);
    expect(box().value).toBe("/");
  });

  it("ignores Escape in a rename field, a search field and a listbox", () => {
    const onStop = vi.fn();
    render(<Harness onStop={onStop} />);
    const rename = screen.getByLabelText("rename");
    rename.focus();
    press(rename);
    const search = screen.getByLabelText("search");
    search.focus();
    press(search);
    const option = screen.getByRole("option");
    option.focus();
    press(option);
    expect(onStop).not.toHaveBeenCalled();
  });

  it("ignores an Escape another handler already consumed", () => {
    const onStop = vi.fn();
    render(<Harness onStop={onStop} />);
    const handler = (e) => e.preventDefault();
    document.body.addEventListener("keydown", handler);
    press(document.body);
    document.body.removeEventListener("keydown", handler);
    expect(onStop).not.toHaveBeenCalled();
  });

  it("ignores Escape while a dialog is open", () => {
    const onStop = vi.fn();
    render(
      <Harness onStop={onStop}>
        <div role="dialog" aria-modal="true">
          dialog
        </div>
      </Harness>
    );
    press(document.body);
    expect(onStop).not.toHaveBeenCalled();
  });

  it("ignores Escape pressed to dismiss the update notice", () => {
    const onStop = vi.fn();
    const onDismiss = vi.fn();
    render(
      <Harness onStop={onStop}>
        <UpdateNoticeDialog notice={{ kind: "updated", version: "1.4.0" }} onDismiss={onDismiss} />
      </Harness>
    );
    // The dialog consumes the key (preventDefault), so nobody else acts on it.
    expect(press(document.body)).toBe(false);
    expect(onDismiss).toHaveBeenCalledTimes(1);
    expect(onStop).not.toHaveBeenCalled();
  });

  it("ignores an input method composing", () => {
    const onStop = vi.fn();
    render(<Harness onStop={onStop} />);
    fireEvent.keyDown(box(), { key: "Escape", isComposing: true });
    fireEvent.keyDown(box(), { key: "Escape", keyCode: 229 });
    expect(onStop).not.toHaveBeenCalled();
  });
});
