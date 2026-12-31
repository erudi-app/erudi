// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent } from "@testing-library/react";
import i18n from "../../i18n";
import UpdateModelModal from "./UpdateModelModal";

// The confirmation of a model update: what the preview says, and only that.

const GB = 1e9;
const PREVIEW = {
  llm_id: 1,
  name: "Qwen3 4B",
  target: {
    llm_id: 7,
    name: "Qwen3.5 4B",
    base_repo: "Qwen/Qwen3.5-4B",
    release_date: "2026-03-02T00:00:00+00:00",
    artifact_size_bytes: 2.6 * GB,
  },
  to_download: true,
  size_difference_bytes: 0.3 * GB,
  conversation_count: 7,
  assistant_count: 1,
  assistant_conversation_count: 2,
  disk_free_bytes: 120 * GB,
  disk_required_bytes: 3.7 * GB,
  enough_disk: true,
};
const with_ = (over, target = {}) => ({
  ...PREVIEW,
  ...over,
  target: { ...PREVIEW.target, ...target },
});

const setup = (preview = PREVIEW, props = {}) => {
  const onConfirm = vi.fn();
  const onCancel = vi.fn();
  render(
    <UpdateModelModal preview={preview} onConfirm={onConfirm} onCancel={onCancel} {...props} />
  );
  return { onConfirm, onCancel };
};
const lines = () =>
  [...screen.getByTestId("update-facts").querySelectorAll("p")].map((p) => p.textContent);

afterEach(async () => {
  cleanup();
  await i18n.changeLanguage("en");
});

describe("UpdateModelModal", () => {
  it("says the new model, the download, what moves and what goes", () => {
    const { onConfirm, onCancel } = setup();
    expect(screen.getByRole("dialog", { name: "Update Qwen3 4B?" })).toBeTruthy();
    expect(lines()).toEqual([
      "Qwen3.5 4B (March 2026) replaces Qwen3 4B: 2.6 GB to download.",
      "Your 7 conversations with Qwen3 4B will move to Qwen3.5 4B.",
      "The Knowledge Base assistant that uses Qwen3 4B will use Qwen3.5 4B.",
      "Qwen3 4B will be deleted once the update has succeeded: the new model takes 0.3 GB more than the old one.",
    ]);
    expect(document.activeElement).toBe(screen.getByTestId("update-cancel"));
    fireEvent.click(screen.getByTestId("update-confirm"));
    expect(onConfirm).toHaveBeenCalledWith(false);
    fireEvent.click(screen.getByTestId("update-cancel"));
    expect(onCancel).toHaveBeenCalled();
  });

  it("changes its sentences when the old model is kept", () => {
    const { onConfirm } = setup();
    const keep = screen.getByRole("switch", { name: "Keep Qwen3 4B too" });
    expect(keep.getAttribute("aria-checked")).toBe("false");
    fireEvent.click(keep);
    expect(lines()[0]).toBe(
      "Qwen3.5 4B (March 2026) is a newer version of Qwen3 4B: 2.6 GB to download."
    );
    expect(lines().at(-1)).toBe("Qwen3 4B will stay in your models, next to Qwen3.5 4B.");
    fireEvent.click(screen.getByTestId("update-confirm"));
    expect(onConfirm).toHaveBeenCalledWith(true);
  });

  it.each([
    [-0.3 * GB, "the new model takes 0.3 GB less than the old one."],
    [0.01 * GB, "the new model takes about as much space as the old one."],
    [null, "once the update has succeeded."],
  ])("a size difference of %s: %s", (size_difference_bytes, end) => {
    setup(with_({ size_difference_bytes }));
    expect(lines().at(-1).endsWith(end)).toBe(true);
  });

  it("leaves no hole for what is not known, nor a line about nothing", () => {
    setup(
      with_(
        { conversation_count: 0, assistant_count: 0, size_difference_bytes: null },
        { release_date: null, artifact_size_bytes: null }
      )
    );
    expect(lines()).toEqual([
      "Qwen3.5 4B replaces Qwen3 4B.",
      "Qwen3 4B will be deleted once the update has succeeded.",
    ]);
  });

  it("has nothing to download when the new model is already installed", () => {
    setup(with_({ to_download: false, disk_required_bytes: null }));
    expect(lines()[0]).toBe(
      "Qwen3.5 4B (March 2026) is already installed: there is nothing to download. The last update stopped before it was done; this one finishes it."
    );
    expect(screen.getByTestId("update-confirm")).toBeTruthy();
  });

  it("says the missing room with its numbers, and offers no start", () => {
    setup(with_({ enough_disk: false, disk_free_bytes: 1.2 * GB }));
    expect(screen.getByRole("alert").textContent).toContain("3.7 GB free");
    expect(screen.getByRole("alert").textContent).toContain("1.2 GB is free");
    expect(screen.queryByTestId("update-confirm")).toBeNull();
    expect(screen.queryByRole("switch")).toBeNull();
    expect(screen.getByTestId("update-cancel").textContent).toBe("Close");
  });

  it("never shows as much free as needed when the room is short", () => {
    const short = {
      enough_disk: false,
      disk_required_bytes: 3.74 * GB,
      disk_free_bytes: 3.69 * GB,
    };
    setup(with_(short));
    expect(screen.getByRole("alert").textContent).toContain("needs 3.8 GB free");
    expect(screen.getByRole("alert").textContent).toContain("3.6 GB is free");
  });

  it("says that the release changed since the question", () => {
    setup(PREVIEW, { changed: true });
    expect(screen.getByRole("alert").textContent).toContain("has changed in the meantime");
  });

  it("reads its facts to a screen reader, and asks again from Cancel", () => {
    const props = { onConfirm: vi.fn(), onCancel: vi.fn() };
    const { rerender } = render(<UpdateModelModal preview={PREVIEW} {...props} />);
    const described = screen.getByRole("dialog").getAttribute("aria-describedby");
    expect(document.getElementById(described)).toBe(screen.getByTestId("update-facts"));
    // The start disables the buttons, which drops the focus.
    rerender(<UpdateModelModal preview={PREVIEW} starting {...props} />);
    document.activeElement.blur();
    rerender(<UpdateModelModal preview={with_({})} changed {...props} />);
    expect(document.activeElement).toBe(screen.getByTestId("update-cancel"));
  });

  it("starts once: the buttons wait for the answer", () => {
    const { onCancel } = setup(PREVIEW, { starting: true });
    expect(screen.getByTestId("update-confirm").disabled).toBe(true);
    fireEvent.keyDown(document, { key: "Escape" });
    expect(onCancel).not.toHaveBeenCalled();
  });

  it.each([
    ["fr", 1, "Votre conversation avec Qwen3 4B passera sur Qwen3.5 4B."],
    ["fr", 7, "Vos 7 conversations avec Qwen3 4B passeront sur Qwen3.5 4B."],
    ["es", 1, "Tu conversación con Qwen3 4B pasará a Qwen3.5 4B."],
    ["es", 7, "Tus 7 conversaciones con Qwen3 4B pasarán a Qwen3.5 4B."],
    ["zh", 1, "您与 Qwen3 4B 的 1 个对话将转到 Qwen3.5 4B。"],
    ["en", 1, "Your conversation with Qwen3 4B will move to Qwen3.5 4B."],
  ])("%s, %i conversation(s)", async (language, conversation_count, sentence) => {
    await i18n.changeLanguage(language);
    setup(with_({ conversation_count }));
    expect(lines()[1]).toBe(sentence);
  });
});
