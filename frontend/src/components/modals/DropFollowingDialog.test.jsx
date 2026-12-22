// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";

import DropFollowingDialog from "./DropFollowingDialog.jsx";
import i18n from "../../i18n";

// The one confirmation an edit and a regenerate ask before the messages that
// follow leave (1.5.0): a fixed title, a fixed sentence and "Confirm". It
// names nothing — no count, no message, no star, no title — so it takes no
// content at all.

let onConfirm;
let onClose;

beforeEach(() => {
  onConfirm = vi.fn();
  onClose = vi.fn();
});

afterEach(async () => {
  cleanup();
  await i18n.changeLanguage("en");
});

const renderDialog = () =>
  render(<DropFollowingDialog isOpen onConfirm={onConfirm} onClose={onClose} />);

describe("DropFollowingDialog", () => {
  it("asks with its fixed title and sentence, and confirms with Confirm", () => {
    renderDialog();
    const dialog = screen.getByRole("dialog", { name: "Delete what follows?" });
    const description = document.getElementById(dialog.getAttribute("aria-describedby"));
    expect(description.textContent).toBe("The messages that follow will be deleted.");

    fireEvent.click(screen.getByTestId("drop-following-confirm"));
    expect(onConfirm).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("drop-following-confirm").textContent).toBe("Confirm");
  });

  it("backs out with Cancel, which holds the focus", () => {
    renderDialog();
    const cancel = screen.getByTestId("drop-following-cancel");
    expect(document.activeElement).toBe(cancel);
    fireEvent.click(cancel);
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(onConfirm).not.toHaveBeenCalled();
  });

  it("names nothing: its whole text is the title, the sentence and the two buttons", () => {
    renderDialog();
    const dialog = screen.getByRole("dialog");
    expect(dialog.textContent).toBe(
      "Delete what follows?The messages that follow will be deleted.CancelConfirm"
    );
    expect(dialog.textContent).not.toMatch(/\d/);
  });

  it("takes no content: the same props for an edit and for a regenerate", () => {
    expect(Object.keys(DropFollowingDialog.propTypes).sort()).toEqual([
      "isOpen",
      "onClose",
      "onConfirm",
    ]);
  });

  it.each([
    ["fr", "Supprimer la suite ?", "Les messages qui suivent seront supprimés.", "Confirmer"],
    ["es", "¿Eliminar lo que sigue?", "Los mensajes que siguen se eliminarán.", "Confirmar"],
    ["zh", "删除后续内容？", "后面的消息将被删除。", "确认"],
  ])("is translated (%s)", async (lang, title, body, confirm) => {
    await i18n.changeLanguage(lang);
    renderDialog();
    expect(screen.getByRole("dialog", { name: title })).toBeTruthy();
    expect(screen.getByText(body)).toBeTruthy();
    expect(screen.getByTestId("drop-following-confirm").textContent).toBe(confirm);
  });
});
