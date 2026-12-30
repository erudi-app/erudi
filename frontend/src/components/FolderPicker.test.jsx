// @vitest-environment jsdom
import React, { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import i18n from "../i18n";
import apiClient from "../services/api/client";
import FolderPicker from "./FolderPicker";

// Where a new conversation works (#541): free, a recent folder, or one the
// user picks in the system's dialog and the backend accepts or refuses.
const RECENT = [
  { path: "/Users/u/Documents/Rapport-Q4", name: "Rapport-Q4", parent: "~/Documents" },
  { path: "/Users/u/Études/Notes de cours", name: "Notes de cours", parent: "~/Études" },
];

function Page({ onChange = () => {}, initial = null }) {
  const [folder, setFolder] = useState(initial);
  return (
    <FolderPicker
      value={folder}
      onChange={(next) => {
        setFolder(next);
        onChange(next);
      }}
    />
  );
}

const openMenu = async () => {
  await act(async () => fireEvent.click(screen.getByTestId("folder-picker")));
};

describe("FolderPicker", () => {
  beforeEach(async () => {
    await i18n.changeLanguage("fr");
    vi.spyOn(apiClient, "get").mockResolvedValue(RECENT);
    vi.spyOn(apiClient, "post").mockImplementation(async (_path, { path }) => ({
      path,
      name: "Choisi",
      parent: "~",
    }));
    window.electron = { openDirectory: vi.fn(async () => "/Users/u/Choisi") };
  });
  afterEach(async () => {
    cleanup();
    vi.restoreAllMocks();
    delete window.electron;
    await i18n.changeLanguage("en");
  });

  it("starts free, and lists the recent folders with where they are", async () => {
    render(<Page />);
    expect(screen.getByTestId("folder-picker").textContent).toBe("Conversation libre");
    await openMenu();
    expect(screen.getByTestId("folder-free").textContent).toContain("Sans accès à vos fichiers");
    const rows = await screen.findAllByTestId("folder-recent");
    expect(rows.map((r) => r.textContent)).toEqual([
      "Rapport-Q4 ~/Documents",
      "Notes de cours ~/Études",
    ]);
  });

  it("takes a recent folder, then goes back to a free conversation", async () => {
    const onChange = vi.fn();
    render(<Page onChange={onChange} />);
    await openMenu();
    fireEvent.click((await screen.findAllByTestId("folder-recent"))[0]);
    expect(onChange).toHaveBeenLastCalledWith(RECENT[0]);
    expect(screen.getByTestId("folder-picker").textContent).toBe("Rapport-Q4");
    expect(screen.queryByTestId("folder-menu")).toBeNull();
    await openMenu();
    expect(screen.getAllByTestId("folder-recent")[0].getAttribute("aria-checked")).toBe("true");
    fireEvent.click(screen.getByTestId("folder-free"));
    expect(onChange).toHaveBeenLastCalledWith(null);
  });

  it("asks the system for a folder and takes what the backend answers", async () => {
    const onChange = vi.fn();
    render(<Page onChange={onChange} />);
    await openMenu();
    await act(async () => fireEvent.click(screen.getByTestId("folder-choose")));
    expect(apiClient.post).toHaveBeenCalledWith("/conversations/folders/check", {
      path: "/Users/u/Choisi",
    });
    expect(onChange).toHaveBeenCalledWith({ path: "/Users/u/Choisi", name: "Choisi", parent: "~" });
  });

  it("says why a folder is refused, and changes nothing", async () => {
    const onChange = vi.fn();
    apiClient.post.mockRejectedValue(
      Object.assign(new Error("x"), {
        status: 422,
        data: { error: { type: "FOLDER_REFUSED", detail: { reason: "system" } } },
      })
    );
    render(<Page onChange={onChange} />);
    await openMenu();
    await act(async () => fireEvent.click(screen.getByTestId("folder-choose")));
    expect(screen.getByTestId("folder-refused").textContent).toContain("appartient au système");
    expect(onChange).not.toHaveBeenCalled();
  });

  it("changes nothing when the dialog is closed, and closes on Escape", async () => {
    window.electron.openDirectory.mockResolvedValue(undefined);
    const onChange = vi.fn();
    render(<Page onChange={onChange} />);
    await openMenu();
    await act(async () => fireEvent.click(screen.getByTestId("folder-choose")));
    expect(apiClient.post).not.toHaveBeenCalled();
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.keyDown(document, { key: "Escape" });
    await waitFor(() => expect(screen.queryByTestId("folder-menu")).toBeNull());
  });
});
