// @vitest-environment jsdom
import React, { useState } from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import DialogPanel from "./DialogPanel";

// The panel of the questions about a model: the keyboard stays in it, and goes
// back where it was. (ModalShell.test.jsx holds the same behaviour of the
// command popups, from the same hook.)

const onClose = vi.fn();

function Harness({ asked = 1 }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button onClick={() => setOpen(true)}>opener</button>
      <DialogPanel
        isOpen={open}
        onClose={() => {
          onClose();
          setOpen(false);
        }}
        titleId="title"
        describedBy="facts"
        focusKey={asked}
      >
        <h2 id="title">Question</h2>
        <p id="facts">The old model goes.</p>
        <button>first</button>
        <button data-initial-focus>Cancel</button>
      </DialogPanel>
    </>
  );
}

const open = () => {
  const opener = screen.getByText("opener");
  opener.focus();
  fireEvent.click(opener);
  return opener;
};

afterEach(() => {
  cleanup();
  onClose.mockReset();
});

describe("DialogPanel", () => {
  it("says what it is about, and gives the focus to its marked button", () => {
    render(<Harness />);
    open();
    const dialog = screen.getByRole("dialog", { name: "Question" });
    expect(dialog.getAttribute("aria-describedby")).toBe("facts");
    expect(document.activeElement).toBe(screen.getByText("Cancel"));
  });

  it("keeps Tab inside", () => {
    render(<Harness />);
    open();
    fireEvent.keyDown(document.activeElement, { key: "Tab" });
    expect(document.activeElement).toBe(screen.getByText("first"));
    fireEvent.keyDown(document.activeElement, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(screen.getByText("Cancel"));
  });

  it("closes on Escape and gives the focus back to what opened it", () => {
    render(<Harness />);
    const opener = open();
    fireEvent.keyDown(document.activeElement, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(document.activeElement).toBe(opener);
  });

  it("takes the focus again when it asks something else", () => {
    const { rerender } = render(<Harness />);
    const opener = open();
    document.activeElement.blur();
    rerender(<Harness asked={2} />);
    expect(document.activeElement).toBe(screen.getByText("Cancel"));
    fireEvent.keyDown(document.activeElement, { key: "Escape" });
    expect(document.activeElement).toBe(opener);
  });
});
