// @vitest-environment jsdom
/**
 * The Settings card of the Knowledge Base's embedding model (#929): whether it
 * is on this computer, what it takes on disk, and its deletion, confirmed with
 * the number of knowledge bases that will need it again.
 */
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";

const { getMock, deleteMock } = vi.hoisted(() => ({ getMock: vi.fn(), deleteMock: vi.fn() }));

vi.mock("../services/api/client", () => ({
  default: { get: getMock, delete: deleteMock },
}));

import EmbeddingModelCard from "./EmbeddingModelCard.jsx";
import i18n from "../i18n";
import { apiErrorMessage } from "../utils/apiErrors";

const PATH = "/knowledge_base/embedding-model";

const PRESENT = {
  available: true,
  downloading: false,
  bundled: false,
  size_bytes: 470 * 1024 * 1024,
  knowledge_bases: 2,
};
const ABSENT = { ...PRESENT, available: false, size_bytes: 0 };

const status = () => screen.getByTestId("embedding-model-status");
const state = () => status().getAttribute("data-state");
const deleteButton = () => screen.queryByTestId("embedding-model-delete");

async function renderWith(details) {
  getMock.mockResolvedValue(details);
  render(<EmbeddingModelCard />);
  await screen.findByTestId("embedding-model-status");
}

const confirm = () =>
  act(async () => fireEvent.click(screen.getByTestId("embedding-model-dialog-confirm")));

async function openConfirmation() {
  fireEvent.click(deleteButton());
  return screen.findByRole("dialog");
}

beforeEach(async () => {
  getMock.mockReset();
  deleteMock.mockReset();
  await act(() => i18n.changeLanguage("en"));
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("EmbeddingModelCard", () => {
  it("shows a model on this computer with its size and a Delete button", async () => {
    await renderWith(PRESENT);

    expect(getMock).toHaveBeenCalledWith(PATH, expect.anything());
    expect(state()).toBe("present");
    expect(status().textContent).toBe("On this computer, 470 MB on disk.");
    expect(deleteButton()).not.toBeNull();
  });

  it("says a model is not on this computer, with nothing to delete", async () => {
    await renderWith(ABSENT);

    expect(status().textContent).toBe(
      "Not on this computer. The Knowledge Base page offers to download it."
    );
    expect(deleteButton()).toBeNull();
  });

  it("offers to delete the files of an incomplete model", async () => {
    await renderWith({ ...PRESENT, available: false, size_bytes: 3 * 1024 * 1024 });

    expect(status().textContent).toBe(
      "Not complete on this computer: 3 MB of files are on disk. The Knowledge Base page offers to download it."
    );
    expect(deleteButton()).not.toBeNull();
  });

  it("says in one line that the model is part of the app, with no button", async () => {
    await renderWith({ ...PRESENT, bundled: true, size_bytes: 126 * 1024 * 1024 });

    expect(status().textContent).toBe("Part of Erudi on this computer, 126 MB on disk.");
    expect(deleteButton()).toBeNull();
  });

  it("says a bundled model missing from the installation needs a reinstall", async () => {
    await renderWith({ ...ABSENT, bundled: true });

    expect(status().textContent).toBe(
      "Part of Erudi, but missing from this installation. Reinstall Erudi to restore it."
    );
    expect(deleteButton()).toBeNull();
  });

  it("waits out a download and shows its end", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    getMock.mockResolvedValueOnce({ ...ABSENT, downloading: true }).mockResolvedValue(PRESENT);
    render(<EmbeddingModelCard />);

    await waitFor(() => expect(status().textContent).toBe("Downloading…"));
    expect(deleteButton()).toBeNull();
    await act(() => vi.advanceTimersByTimeAsync(2000));

    await waitFor(() => expect(status().textContent).toBe("On this computer, 470 MB on disk."));
  });

  it("confirms with the size and the knowledge bases, then deletes", async () => {
    await renderWith(PRESENT);
    deleteMock.mockResolvedValue(ABSENT);

    const dialog = await openConfirmation();
    expect(dialog.textContent).toContain(
      "This frees 470 MB. 2 knowledge bases will need the model again; they and their documents stay."
    );
    expect(deleteMock).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("embedding-model-dialog-confirm"));

    await waitFor(() => expect(status().textContent).toMatch(/^Not on this computer/));
    expect(deleteMock).toHaveBeenCalledWith(PATH, expect.anything());
  });

  it.each([
    [0, "This frees 470 MB. No knowledge base uses it yet."],
    [
      1,
      "This frees 470 MB. 1 knowledge base will need the model again; it and its documents stay.",
    ],
  ])("words the confirmation for %i knowledge bases", async (count, sentence) => {
    await renderWith({ ...PRESENT, knowledge_bases: count });

    expect((await openConfirmation()).textContent).toContain(sentence);
  });

  it("counts the knowledge bases again when Delete is pressed", async () => {
    await renderWith({ ...PRESENT, knowledge_bases: 0 });
    getMock.mockResolvedValue({ ...PRESENT, knowledge_bases: 3 });

    expect((await openConfirmation()).textContent).toContain("3 knowledge bases");
  });

  it("deletes nothing when cancelled", async () => {
    await renderWith(PRESENT);

    await openConfirmation();
    fireEvent.click(screen.getByTestId("embedding-model-dialog-cancel"));

    expect(deleteMock).not.toHaveBeenCalled();
  });

  it.each([
    [
      "EMBEDDING_MODEL_INDEXING",
      "Documents are being indexed. Delete the model once indexing has finished.",
    ],
    [
      "EMBEDDING_MODEL_DOWNLOADING",
      "The model is being downloaded. Delete it once the download has finished.",
    ],
    ["EMBEDDING_MODEL_BUNDLED", "This model is part of Erudi and cannot be deleted."],
    [
      "EMBEDDING_MODEL_DELETE_FAILED",
      "Not every file of the model could be deleted. This card shows what is left.",
    ],
  ])("says why the deletion failed (%s) while the model is there", async (code, sentence) => {
    await renderWith(PRESENT);
    deleteMock.mockRejectedValue(new Error(apiErrorMessage(409, { error: { type: code } })));
    await openConfirmation();

    await confirm();

    expect((await screen.findByRole("alert")).textContent).toBe(sentence);
    expect(state()).toBe("present");
  });

  it.each([
    ["a timeout", new Error("Request timeout")],
    ["a failed deletion", new Error("Not every file of the model could be deleted.")],
  ])("shows no error after %s when the model is gone", async (_, failure) => {
    await renderWith(PRESENT);
    deleteMock.mockRejectedValue(failure);
    await openConfirmation();
    getMock.mockResolvedValue(ABSENT);

    await confirm();

    await waitFor(() => expect(state()).toBe("absent"));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("gives the deletion its own time, longer than the client's default", async () => {
    await renderWith(PRESENT);
    deleteMock.mockResolvedValue(ABSENT);
    await openConfirmation();

    await confirm();

    expect(deleteMock.mock.calls[0][1].timeoutMs).toBeGreaterThan(30000);
  });

  it("drops a read error at the next successful read", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    getMock
      .mockResolvedValueOnce({ ...ABSENT, downloading: true })
      .mockRejectedValueOnce(new Error("Backend hiccup"))
      .mockResolvedValue(PRESENT);
    render(<EmbeddingModelCard />);
    await waitFor(() => expect(state()).toBe("downloading"));

    await act(() => vi.advanceTimersByTimeAsync(2000));
    expect(screen.getByRole("alert").textContent).toBe("Backend hiccup");
    await act(() => vi.advanceTimersByTimeAsync(2000));

    await waitFor(() => expect(state()).toBe("present"));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("reads again after a first load that failed", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    getMock.mockRejectedValueOnce(new Error("Backend hiccup")).mockResolvedValue(PRESENT);
    render(<EmbeddingModelCard />);
    await screen.findByRole("alert");

    await act(() => vi.advanceTimersByTimeAsync(2000));

    await waitFor(() => expect(state()).toBe("present"));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("asks nothing when the model is gone by the time Delete is pressed", async () => {
    await renderWith(PRESENT);
    getMock.mockResolvedValue(ABSENT);

    fireEvent.click(deleteButton());

    await waitFor(() => expect(state()).toBe("absent"));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("disables Delete while it reads the state for the confirmation", async () => {
    await renderWith(PRESENT);
    let answer;
    getMock.mockReturnValue(new Promise((resolve) => (answer = resolve)));

    fireEvent.click(deleteButton());

    expect(deleteButton().getAttribute("aria-disabled")).toBe("true");
    const reads = getMock.mock.calls.length;
    fireEvent.click(deleteButton());
    expect(getMock.mock.calls.length).toBe(reads);
    await act(async () => answer(PRESENT));
    await screen.findByRole("dialog");
  });

  it("confirms with a red button", async () => {
    await renderWith(PRESENT);
    await openConfirmation();

    expect(screen.getByTestId("embedding-model-dialog-confirm").className).toContain("bg-red-500");
  });

  it("announces its state, names its button and takes the focus back after a deletion", async () => {
    await renderWith(PRESENT);
    deleteMock.mockResolvedValue(ABSENT);
    expect(screen.getByRole("status")).toBe(status());
    deleteButton().focus();
    expect(screen.getByRole("button", { name: "Delete the embedding model" })).toBe(deleteButton());
    await openConfirmation();

    await confirm();

    await waitFor(() => expect(document.activeElement).toBe(status()));
  });
});
