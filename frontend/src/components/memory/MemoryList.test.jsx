// @vitest-environment jsdom
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import "../../i18n";
import MemorySettingsCard from "./MemorySettingsCard";
import MemoryWindow from "./MemoryWindow";
import ConversationMemory from "./ConversationMemory";
import { keepDraft } from "../../utils/memoryDrafts";

// The memories as the backend holds them (`/memory`): pages of five, an edit
// refused when the file is not the version it started from.
const api = vi.hoisted(() => ({
  get: vi.fn(),
  put: vi.fn(),
  delete: vi.fn(),
}));
vi.mock("../../services/api/client", () => ({ default: api }));

const refusal = (status, reason) =>
  Object.assign(new Error("refused"), { status, reason, detail: "An English sentence." });

let files;
let settings;
const at = (path) => new URL(path, "http://x");
const scopeOf = (url) => url.searchParams.get("conversation_id") ?? "global";
const idOf = (url) => decodeURIComponent(url.pathname.split("/")[2]);

const fill = (scope, count) => {
  files[scope] = Array.from({ length: count }, (_, i) => ({
    id: `m${i}`,
    title: `Memory ${i}`,
    detail: `detail ${i}`,
    revision: `r${i}`,
    editable: true,
    updated_at: "2026-12-27T10:00:00Z",
  }));
};

beforeEach(() => {
  files = { global: [], 7: [] };
  settings = { agent_memory_enabled: true };
  api.get.mockImplementation(async (path) => {
    if (path === "/user_settings/") return settings;
    const url = at(path);
    const all = files[scopeOf(url)];
    const id = idOf(url);
    if (id) {
      const found = all.find((m) => m.id === id);
      if (!found) throw refusal(404);
      return { ...found };
    }
    const search = url.searchParams.get("search") ?? "";
    const found = all.filter((m) => m.title.includes(search));
    const page = Number(url.searchParams.get("page") ?? 1);
    return {
      items: found.slice((page - 1) * 5, page * 5),
      total: found.length,
      everything: all.length,
      page,
      page_size: 5,
    };
  });
  api.put.mockImplementation(async (path, body) => {
    const url = at(path);
    const found = files[scopeOf(url)].find((m) => m.id === idOf(url));
    if (found.revision !== body.revision) throw refusal(409, "changed");
    Object.assign(found, body, { revision: `${body.revision}+` });
    return { ...found };
  });
  api.delete.mockImplementation(async (path) => {
    const url = at(path);
    const scope = scopeOf(url);
    const gone = files[scope].length;
    files[scope] = idOf(url) ? files[scope].filter((m) => m.id !== idOf(url)) : [];
    return { forgotten: gone, left: 0 };
  });
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  delete window.memoryAPI;
  keepDraft(null, null);
  keepDraft(7, null);
});

const rows = () => screen.queryAllByTestId("memory-row");
const openRow = async (title) => {
  fireEvent.click(await screen.findByText(title));
  return screen.findByTestId("memory-title");
};
const type = (testId, value) => fireEvent.change(screen.getByTestId(testId), { target: { value } });
const showCard = (props = {}) =>
  render(<MemorySettingsCard settings={settings} updateSettings={vi.fn()} {...props} />);

describe("the Memory card", () => {
  it("lists a page at a time and searches", async () => {
    fill("global", 7);
    showCard();
    await waitFor(() => expect(rows()).toHaveLength(5));
    expect(screen.getByTestId("memory-total").textContent).toBe("7 memories");
    expect(screen.getByTestId("memory-previous").disabled).toBe(true);
    fireEvent.click(screen.getByTestId("memory-next"));
    await waitFor(() => expect(rows()).toHaveLength(2));
    type("memory-search", "Memory 3");
    await waitFor(() => expect(rows()).toHaveLength(1));
  });

  it("opens a memory under its row and saves the edit of the version read", async () => {
    fill("global", 2);
    showCard();
    expect((await openRow("Memory 1")).value).toBe("Memory 1");
    expect(screen.getByTestId("memory-save").disabled).toBe(true);
    type("memory-title", "Corrected");
    fireEvent.click(screen.getByTestId("memory-save"));
    await screen.findByText("Corrected");
    expect(screen.queryByTestId("memory-editor")).toBeNull();
    expect(api.put).toHaveBeenCalledWith("/memory/m1", {
      title: "Corrected",
      detail: "detail 1",
      revision: "r1",
    });
  });

  it("keeps both versions on screen when the file changed meanwhile", async () => {
    fill("global", 1);
    showCard();
    await openRow("Memory 0");
    type("memory-detail", "mine");
    Object.assign(files.global[0], { detail: "from my editor", revision: "other" });

    fireEvent.click(screen.getByTestId("memory-save"));
    expect((await screen.findByTestId("memory-changed")).textContent).toContain("from my editor");
    expect(screen.getByTestId("memory-detail").value).toBe("mine");
    expect(files.global[0].detail).toBe("from my editor");

    fireEvent.click(screen.getByTestId("memory-keep-mine"));
    await waitFor(() => expect(files.global[0].detail).toBe("mine"));
  });

  it("takes the file's version when the user prefers it", async () => {
    fill("global", 1);
    showCard();
    await openRow("Memory 0");
    type("memory-detail", "mine");
    Object.assign(files.global[0], { detail: "from my editor", revision: "other" });
    fireEvent.click(screen.getByTestId("memory-save"));
    fireEvent.click(await screen.findByTestId("memory-take-theirs"));
    expect(screen.getByTestId("memory-detail").value).toBe("from my editor");
    expect(screen.queryByTestId("memory-changed")).toBeNull();
  });

  it("drops no unsaved edit for another gesture, and says why", async () => {
    fill("global", 7);
    showCard();
    await openRow("Memory 0");
    type("memory-title", "Half typed");
    const reads = api.get.mock.calls.length;
    fireEvent.click(screen.getByText("Memory 1"));
    fireEvent.click(screen.getByTestId("memory-next"));
    type("memory-search", "x");
    act(() => {
      window.dispatchEvent(new Event("focus"));
    });
    expect(screen.getByTestId("memory-title").value).toBe("Half typed");
    expect(screen.getByText("Save or cancel this change first.")).toBeTruthy();
    expect(api.get.mock.calls.length).toBe(reads);
    fireEvent.click(screen.getByTestId("memory-cancel"));
    expect((await openRow("Memory 1")).value).toBe("Memory 1");
  });

  it("reads the files again when the window comes back", async () => {
    showCard();
    await screen.findByTestId("memory-empty");
    fill("global", 1);
    act(() => {
      window.dispatchEvent(new Event("focus"));
    });
    await waitFor(() => expect(rows()).toHaveLength(1));
  });

  it("forgets one memory, and says when the Trash refuses it", async () => {
    fill("global", 2);
    showCard();
    await openRow("Memory 0");
    api.delete.mockRejectedValueOnce(refusal(409, "no_trash"));
    fireEvent.click(screen.getByTestId("memory-forget"));
    await screen.findByText(/The Trash of this disk is turned off/);
    fireEvent.click(screen.getByTestId("memory-forget"));
    await waitFor(() => expect(rows()).toHaveLength(1));
  });

  it("forgets everything only once confirmed, saying where it goes", async () => {
    fill("global", 3);
    showCard();
    await waitFor(() => expect(rows()).toHaveLength(3));
    fireEvent.click(screen.getByTestId("memory-forget-all"));
    expect(screen.getByText(/All 3 memories go to the Trash/)).toBeTruthy();
    expect(api.delete).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("memory-forget-all-dialog-confirm"));
    await screen.findByTestId("memory-empty");
    expect(api.delete).toHaveBeenCalledWith("/memory/");
    expect(screen.getByTestId("memory-forget-all").disabled).toBe(true);
  });

  it("turns the memory off and opens its folder", async () => {
    const updateSettings = vi.fn().mockResolvedValue({});
    window.memoryAPI = { openFolder: vi.fn().mockResolvedValue(false) };
    showCard({ updateSettings });
    const [general, cloud] = screen.getAllByRole("switch");
    fireEvent.click(general);
    expect(updateSettings).toHaveBeenCalledWith({ agent_memory_enabled: false });
    // Cloud models do without the global memory unless the user says so (#901).
    expect(cloud.getAttribute("aria-checked")).toBe("false");
    fireEvent.click(cloud);
    expect(updateSettings).toHaveBeenCalledWith({ cloud_memory_enabled: true });
    fireEvent.click(await screen.findByTestId("memory-open-folder"));
    await screen.findByText("The folder could not be opened.");
  });

  it("forgets everything whatever the search, and says how many", async () => {
    fill("global", 9);
    showCard();
    await waitFor(() => expect(rows()).toHaveLength(5));
    type("memory-search", "Memory 3");
    await waitFor(() => expect(rows()).toHaveLength(1));
    fireEvent.click(screen.getByTestId("memory-forget-all"));
    expect(screen.getByText(/All 9 memories .* not only the ones the list shows/)).toBeTruthy();
    fireEvent.click(screen.getByTestId("memory-forget-all-dialog-cancel"));
    type("memory-search", "nothing like it");
    await screen.findByTestId("memory-empty");
    expect(screen.getByTestId("memory-forget-all").disabled).toBe(false);
  });

  it("does not forget everything over an unsaved edit", async () => {
    fill("global", 2);
    showCard();
    await openRow("Memory 0");
    type("memory-title", "Half typed");
    fireEvent.click(screen.getByTestId("memory-forget-all"));
    expect(screen.queryByTestId("memory-forget-all-dialog-confirm")).toBeNull();
    expect(screen.getByTestId("memory-title").value).toBe("Half typed");
    expect(screen.getByText("Save or cancel this change first.")).toBeTruthy();
  });

  it("finds an unsaved edit again after leaving the page, wherever its row is", async () => {
    fill("global", 7);
    showCard();
    fireEvent.click(await screen.findByTestId("memory-next"));
    await openRow("Memory 6");
    type("memory-detail", "half typed");
    cleanup();

    showCard();
    await waitFor(() => expect(rows()).toHaveLength(5));
    expect(screen.getByTestId("memory-detail").value).toBe("half typed");
    expect(screen.getByText("This change is not saved yet.")).toBeTruthy();
    fireEvent.click(screen.getByTestId("memory-save"));
    await waitFor(() => expect(files.global[6].detail).toBe("half typed"));
    cleanup();
    showCard();
    await waitFor(() => expect(rows()).toHaveLength(5));
    expect(screen.queryByTestId("memory-editor")).toBeNull();
  });

  it("only shows a file the app could not write back as it is", async () => {
    fill("global", 1);
    Object.assign(files.global[0], { editable: false, detail: "caf\ufffd" });
    window.memoryAPI = { openFolder: vi.fn().mockResolvedValue(true) };
    showCard();
    fireEvent.click(await screen.findByText("Memory 0"));
    await screen.findByText(/cannot be edited here/);
    expect(screen.getByText("caf\ufffd")).toBeTruthy();
    expect(screen.queryByTestId("memory-save")).toBeNull();
    expect(screen.queryByTestId("memory-title")).toBeNull();
    fireEvent.click(screen.getByTestId("memory-read-only-folder"));
    expect(window.memoryAPI.openFolder).toHaveBeenCalledWith(null);
  });

  it("says a title or a content is too long before it is sent", async () => {
    fill("global", 1);
    showCard();
    await openRow("Memory 0");
    type("memory-title", "👪".repeat(200));
    expect(screen.getByTestId("memory-save").disabled).toBe(false);
    type("memory-title", "t".repeat(201));
    expect(screen.getByText("The title is limited to 200 characters.")).toBeTruthy();
    expect(screen.getByTestId("memory-save").disabled).toBe(true);
    type("memory-title", "Short");
    type("memory-detail", "é".repeat(140 * 1024));
    expect(screen.getByText("The content is limited to 250 KB.")).toBeTruthy();
    expect(screen.getByTestId("memory-save").disabled).toBe(true);
    expect(api.put).not.toHaveBeenCalled();
  });

  it("lets a long title the user wrote stay when only the content changes", async () => {
    fill("global", 1);
    files.global[0].title = "long ".repeat(60).trim();
    showCard();
    await openRow(files.global[0].title);
    type("memory-detail", "changed");
    expect(screen.getByTestId("memory-save").disabled).toBe(false);
  });

  it("takes a memory already gone for forgotten", async () => {
    fill("global", 2);
    showCard();
    await openRow("Memory 0");
    files.global.shift();
    api.delete.mockRejectedValueOnce(refusal(404));
    fireEvent.click(screen.getByTestId("memory-forget"));
    await waitFor(() => expect(rows()).toHaveLength(1));
    expect(screen.queryByTestId("memory-editor")).toBeNull();
  });

  it("is a private part for the interaction log", async () => {
    fill("global", 1);
    showCard();
    await openRow("Memory 0");
    for (const id of ["memory-row", "memory-title", "memory-detail", "memory-search"]) {
      expect(screen.getByTestId(id).closest("[data-private]"), id).toBeTruthy();
    }
  });
});

describe("the memory window", () => {
  const show = (props = {}) => {
    const onClose = vi.fn();
    render(<MemoryWindow isOpen onClose={onClose} conversationId={7} {...props} />);
    return onClose;
  };

  it("shows this conversation's notes, then the global memory", async () => {
    fill("7", 1);
    fill("global", 3);
    show();
    await waitFor(() => expect(rows()).toHaveLength(1));
    await openRow("Memory 0");
    expect(api.get).toHaveBeenCalledWith("/memory/m0?conversation_id=7");
    fireEvent.click(screen.getByTestId("memory-tab-global"));
    await waitFor(() => expect(rows()).toHaveLength(3));
  });

  it("does not close nor change tab on an unsaved edit", async () => {
    fill("7", 1);
    const onClose = show();
    await openRow("Memory 0");
    type("memory-title", "Half typed");
    fireEvent.click(screen.getByTestId("memory-tab-global"));
    fireEvent.keyDown(document, { key: "Escape" });
    expect(onClose).not.toHaveBeenCalled();
    expect(screen.getByTestId("memory-title").value).toBe("Half typed");
    expect(screen.getByText("Save or cancel this change first.")).toBeTruthy();
    fireEvent.click(screen.getByTestId("memory-cancel"));
    fireEvent.keyDown(document, { key: "Escape" });
    expect(onClose).toHaveBeenCalledOnce();
  });

  it("says an ephemeral conversation has none", () => {
    show({ ephemeral: true });
    expect(screen.getByText(/An ephemeral conversation has no memory/)).toBeTruthy();
    expect(api.get).not.toHaveBeenCalled();
  });
});

describe("the Memory section of a conversation's settings", () => {
  const show = (props = {}) =>
    render(
      <ConversationMemory
        conversationId={7}
        enabled
        onChange={vi.fn()}
        onSeeNotes={vi.fn()}
        {...props}
      />
    );

  it("counts the notes, opens them, and switches the global memory here", async () => {
    fill("7", 4);
    const onChange = vi.fn();
    const onSeeNotes = vi.fn();
    show({ onChange, onSeeNotes });
    await screen.findByText("4 notes");
    fireEvent.click(screen.getByTestId("conversation-memory-see"));
    expect(onSeeNotes).toHaveBeenCalledOnce();
    fireEvent.click(screen.getByRole("switch"));
    expect(onChange).toHaveBeenCalledWith(false);
  });

  it("waits on the general switch when it is off", async () => {
    settings.agent_memory_enabled = false;
    show();
    await screen.findByText("Memory is off in the Settings.");
    expect(screen.getByRole("switch").disabled).toBe(true);
    expect(screen.getByRole("switch").getAttribute("aria-checked")).toBe("false");
  });

  it("waits for the Settings' switch on a cloud model", async () => {
    settings.cloud_memory_enabled = false;
    render(
      <ConversationMemory
        conversationId={7}
        enabled
        cloud
        onChange={vi.fn()}
        onSeeNotes={vi.fn()}
      />
    );
    await screen.findByText("not used with cloud models (Settings)");
    expect(screen.getByRole("switch").disabled).toBe(true);
  });

  it("has no notes on a draft", () => {
    show({ conversationId: null });
    expect(screen.queryByTestId("conversation-memory-see")).toBeNull();
  });
});
