// @vitest-environment jsdom
import { createRoot } from "react-dom/client";
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";

import ConfirmDialog from "./ConfirmDialog.jsx";

// A generic confirmation in the command popups' shell (#585): it explains,
// then the user confirms or backs out; backing out is the safe default.

let onConfirm;
let onClose;

const renderDialog = (props = {}) =>
  render(
    <ConfirmDialog
      isOpen
      title="Do the thing?"
      message="The thing cannot be undone."
      confirmLabel="Do it"
      onConfirm={onConfirm}
      onClose={onClose}
      {...props}
    />
  );

beforeEach(() => {
  onConfirm = vi.fn();
  onClose = vi.fn();
});

afterEach(cleanup);

describe("ConfirmDialog", () => {
  it("explains what confirming does", () => {
    renderDialog();
    const dialog = screen.getByRole("dialog", { name: "Do the thing?" });
    expect(dialog.getAttribute("aria-describedby")).toBeTruthy();
    expect(document.getElementById(dialog.getAttribute("aria-describedby")).textContent).toBe(
      "The thing cannot be undone."
    );
  });

  it("confirms once from its confirm button", () => {
    renderDialog();
    fireEvent.click(screen.getByRole("button", { name: "Do it" }));
    expect(onConfirm).toHaveBeenCalledTimes(1);
    expect(onClose).not.toHaveBeenCalled();
  });

  it("confirms once per opening, whatever the clicks during its closing", () => {
    const { rerender } = renderDialog();
    const confirm = screen.getByRole("button", { name: "Do it" });
    fireEvent.click(confirm);
    fireEvent.click(confirm);
    rerender(
      <ConfirmDialog
        isOpen={false}
        title="Do the thing?"
        message="The thing cannot be undone."
        confirmLabel="Do it"
        onConfirm={onConfirm}
        onClose={onClose}
      />
    );
    // The closing dialog may still be on screen for its exit animation.
    if (confirm.isConnected) fireEvent.click(confirm);
    expect(onConfirm).toHaveBeenCalledTimes(1);

    rerender(
      <ConfirmDialog
        isOpen
        title="Do the thing?"
        message="The thing cannot be undone."
        confirmLabel="Do it"
        onConfirm={onConfirm}
        onClose={onClose}
      />
    );
    fireEvent.click(screen.getByRole("button", { name: "Do it" }));
    expect(onConfirm).toHaveBeenCalledTimes(2);
  });

  it("puts the focus on Cancel, so Enter right away backs out", () => {
    renderDialog();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Cancel" }));
  });

  // How the shell closes (Escape, its close button) is ModalShell.test.jsx's;
  // Escape here proves the dialog hands the shell its onClose.
  it.each([
    ["Cancel", () => fireEvent.click(screen.getByRole("button", { name: "Cancel" }))],
    ["Escape", () => fireEvent.keyDown(document, { key: "Escape" })],
  ])("closes without confirming on %s", (_label, dismiss) => {
    renderDialog();
    dismiss();
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it("paints the confirm button red when what it does destroys something", () => {
    renderDialog({ danger: true });
    expect(screen.getByRole("button", { name: "Do it" }).className).toContain("bg-red-500");
  });

  it("keeps the confirm button green otherwise", () => {
    renderDialog();
    expect(screen.getByRole("button", { name: "Do it" }).className).toContain("bg-emerald-500");
  });

  it("takes a click made as soon as it is on screen", async () => {
    const onConfirm = vi.fn();
    const clicked = new Promise((resolve) => {
      // Told right after the commit, before the browser gives back control.
      const observer = new MutationObserver(() => {
        const button = document.querySelector('[data-testid="early-confirm"]');
        if (!button) return;
        observer.disconnect();
        button.click();
        resolve();
      });
      observer.observe(document.body, { childList: true, subtree: true });
    });
    const container = document.body.appendChild(document.createElement("div"));
    const root = createRoot(container);
    globalThis.IS_REACT_ACT_ENVIRONMENT = false;
    try {
      const dialog = (isOpen) => (
        <ConfirmDialog
          isOpen={isOpen}
          title="Delete it?"
          message="For good."
          confirmLabel="Delete"
          onConfirm={onConfirm}
          onClose={() => {}}
          testId="early"
        />
      );
      root.render(dialog(false));
      await new Promise((resolve) => setTimeout(resolve, 20));
      root.render(dialog(true));
      await clicked;
      expect(onConfirm).toHaveBeenCalledTimes(1);
    } finally {
      root.unmount();
      container.remove();
      globalThis.IS_REACT_ACT_ENVIRONMENT = true;
    }
  });
});
