// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";

const mockDownloadModal = { isDownloading: false };
vi.mock("../contexts/DownloadModalContext", () => ({
  useDownloadModal: () => mockDownloadModal,
}));

// The badge is a rendering concern of Sidebar; what feeds its number
// (polling, the predicate, freshness) is unit-tested on its own in
// shared/hooks/useBugCounter.test.js and utils/bugCounter.test.js.
const mockBugCounter = { count: 0, label: "" };
vi.mock("../shared/hooks/useBugCounter", () => ({
  default: () => mockBugCounter,
}));

// The Arena entry's badge reads the Arena store's status; what sets it is
// tested in shared/turns/arenaStore.test.js.
const mockArenaStatus = { value: "idle" };
vi.mock("../shared/turns/useArena", () => ({
  useArenaStatus: () => mockArenaStatus.value,
}));

// The pill polls the backend's health; it is tested in ConnectionStatus.test.jsx.
vi.mock("./ConnectionStatus", () => ({
  default: ({ compact }) => <div data-testid="connection-status" data-compact={String(compact)} />,
}));

const { getMock, tracedFetchMock } = vi.hoisted(() => ({
  getMock: vi.fn(),
  tracedFetchMock: vi.fn(),
}));
vi.mock("../services/api/client", () => ({
  default: { get: getMock },
  apiClient: { get: getMock },
  tracedFetch: tracedFetchMock,
}));

import Sidebar, { COLLAPSED_STORAGE_KEY } from "./Sidebar";
import { resetConversationList } from "../shared/conversationList";

const CONVERSATIONS = [
  { id: 7, name: "Older", last_message_time: "2026-12-01T10:00:00" },
  { id: 9, name: "Newer", last_message_time: "2026-12-20T10:00:00" },
];

function Where() {
  const location = useLocation();
  return <p data-testid="where">{location.pathname}</p>;
}

function renderAt(path, props = {}) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Sidebar onOpenSearch={() => {}} {...props} />
      <Routes>
        <Route path="*" element={<Where />} />
      </Routes>
    </MemoryRouter>
  );
}

const link = (name) => screen.getByRole("link", { name });

beforeEach(() => {
  resetConversationList();
  window.localStorage.clear();
  getMock.mockReset();
  getMock.mockImplementation(async (path) => (path === "/conversations/" ? CONVERSATIONS : []));
  tracedFetchMock.mockReset();
});

afterEach(() => {
  cleanup();
  mockDownloadModal.isDownloading = false;
  mockBugCounter.count = 0;
  mockBugCounter.label = "";
  mockArenaStatus.value = "idle";
  vi.restoreAllMocks();
});

describe("Sidebar", () => {
  it("leads to every page, the conversations and the search", () => {
    const onOpenSearch = vi.fn();
    renderAt("/erudi/models", { onOpenSearch });
    expect(link("New conversation").getAttribute("href")).toBe("/erudi/chat");
    expect(link("Models").getAttribute("href")).toBe("/erudi/models");
    expect(link("Knowledge bases").getAttribute("href")).toBe("/erudi/attach_knowledge_base");
    expect(link("Arena").getAttribute("href")).toBe("/erudi/arena");
    expect(link("Settings").getAttribute("href")).toBe("/erudi/settings");
    expect(link("Erudi home").getAttribute("href")).toBe("/erudi/chat");
    fireEvent.click(screen.getByTestId("sidebar-search"));
    expect(onOpenSearch).toHaveBeenCalledTimes(1);
  });

  it("flags only the entry of the current page with aria-current=page", () => {
    renderAt("/erudi/arena");
    expect(link("Arena").getAttribute("aria-current")).toBe("page");
    for (const name of ["Models", "Knowledge bases", "Settings", "New conversation"]) {
      expect(link(name).getAttribute("aria-current")).toBeNull();
    }
  });

  it("marks New conversation on the home page", () => {
    renderAt("/erudi/chat");
    expect(link("New conversation").getAttribute("aria-current")).toBe("page");
  });

  it("lists the conversations under Recents, newest activity first, and marks the open one", async () => {
    renderAt("/erudi/conversations/7");
    await waitFor(() => expect(screen.getAllByTestId("conversation-row")).toHaveLength(2));
    const rows = screen.getAllByTestId("conversation-row");
    expect(rows.map((row) => row.dataset.conversationId)).toEqual(["9", "7"]);
    expect(rows[1].getAttribute("aria-current")).toBe("page");
    expect(getMock).toHaveBeenCalledWith("/conversations/");
  });

  it("reads the list again when the page changes", async () => {
    renderAt("/erudi/models");
    await waitFor(() => expect(getMock).toHaveBeenCalledTimes(1));
    fireEvent.click(link("Arena"));
    await waitFor(() => expect(getMock).toHaveBeenCalledTimes(2));
  });

  it("says under Recents that the list could not be read", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    getMock.mockRejectedValue(new Error("backend down"));
    renderAt("/erudi/models");
    expect((await screen.findByRole("alert")).textContent).toContain("backend down");
  });

  describe("deleting a conversation from Recents (#228)", () => {
    const confirmDelete = async (id) => {
      const row = (await screen.findAllByTestId("conversation-row")).find(
        (r) => r.dataset.conversationId === String(id)
      );
      fireEvent.click(row.querySelector('[aria-label="Delete conversation"]'));
      fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    };

    beforeEach(() => {
      // The backend's list loses the deleted conversation.
      let listed = [...CONVERSATIONS];
      getMock.mockImplementation(async () => listed);
      tracedFetchMock.mockImplementation(async (url) => {
        listed = listed.filter((c) => !url.endsWith(`/conversations/${c.id}`));
        return { ok: true, json: async () => ({}) };
      });
    });

    const deletes = () => tracedFetchMock.mock.calls.filter(([, o]) => o?.method === "DELETE");

    it("sends one DELETE, drops the row and leaves the open conversation for the home page", async () => {
      renderAt("/erudi/conversations/7");
      await confirmDelete(7);
      await waitFor(() => expect(screen.getByTestId("where").textContent).toBe("/erudi/chat"));
      expect(deletes()).toHaveLength(1);
      expect(deletes()[0][0]).toMatch(/\/conversations\/7$/);
      expect(
        screen.getAllByTestId("conversation-row").map((r) => r.dataset.conversationId)
      ).toEqual(["9"]);
    });

    it("stays on the page when another conversation is deleted", async () => {
      renderAt("/erudi/conversations/7");
      await confirmDelete(9);
      await waitFor(() => expect(screen.getAllByTestId("conversation-row")).toHaveLength(1));
      expect(screen.getByTestId("where").textContent).toBe("/erudi/conversations/7");
    });
  });

  it("renames a row in place", async () => {
    tracedFetchMock.mockResolvedValue({ ok: true, json: async () => ({}) });
    renderAt("/erudi/models");
    const [row] = await screen.findAllByTestId("conversation-row");
    fireEvent.click(row.querySelector('[aria-label="Rename conversation"]'));
    const input = screen.getByDisplayValue("Newer");
    fireEvent.change(input, { target: { value: "Renamed" } });
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" });
    });
    await waitFor(() => expect(screen.getByText("Renamed")).toBeTruthy());
  });

  it("folds to its icons, hides Recents, and remembers it", async () => {
    renderAt("/erudi/models");
    await screen.findAllByTestId("conversation-row");
    fireEvent.click(screen.getByRole("button", { name: "Collapse the sidebar" }));
    expect(screen.getByTestId("sidebar").dataset.collapsed).toBe("true");
    expect(screen.queryAllByTestId("conversation-row")).toHaveLength(0);
    // The entries keep their names (for screen readers, and as tooltips).
    expect(link("Models").getAttribute("title")).toBe("Models");
    expect(screen.getByTestId("connection-status").dataset.compact).toBe("true");
    expect(window.localStorage.getItem(COLLAPSED_STORAGE_KEY)).toBe("true");

    cleanup();
    renderAt("/erudi/models");
    expect(screen.getByTestId("sidebar").dataset.collapsed).toBe("true");
    fireEvent.click(screen.getByRole("button", { name: "Expand the sidebar" }));
    expect(screen.getByTestId("sidebar").dataset.collapsed).toBe("false");
  });

  it("marks the Arena entry when a comparison ended out of sight", () => {
    mockArenaStatus.value = "done-unseen";
    renderAt("/erudi/models");
    const badge = screen.getByRole("status", { name: "Answer ready" });
    expect(badge.className).toContain("bg-emerald-400");
    expect(link(/Arena/).contains(badge)).toBe(true);
  });

  it("marks the Arena entry as failed when a comparison failed out of sight", () => {
    mockArenaStatus.value = "error-unseen";
    renderAt("/erudi/models");
    expect(screen.getByRole("status", { name: "Answer failed" }).className).toContain("bg-red-400");
  });

  it("shows no Arena badge when nothing is unseen", () => {
    renderAt("/erudi/models");
    expect(screen.queryByRole("status", { name: /Answer/ })).toBeNull();
  });

  it("sends the bug report entry to the Diagnostics page, not straight to a web page", () => {
    const open = vi.spyOn(window, "open").mockImplementation(() => {});
    renderAt("/erudi/models");
    const entry = screen.getByLabelText("Report a bug");
    // In-app first: the page shows the user what to send before any link out.
    expect(entry.getAttribute("href")).toBe("/erudi/diagnostics");
    fireEvent.click(entry);
    expect(open).not.toHaveBeenCalled();
  });

  it("marks the bug entry on the diagnostics route, like any other destination", () => {
    renderAt("/erudi/diagnostics");
    expect(screen.getByLabelText("Report a bug").getAttribute("aria-current")).toBe("page");
    expect(link("Settings").getAttribute("aria-current")).toBeNull();
  });

  it("hides the bug report entry during a download, and only that entry", () => {
    mockDownloadModal.isDownloading = true;
    renderAt("/erudi/models");
    expect(screen.queryByLabelText("Report a bug")).toBeNull();
    expect(link("Settings")).toBeTruthy();
  });

  describe("bug counter badge (#485)", () => {
    it("shows no badge and the plain label when the count is 0", () => {
      renderAt("/erudi/models");
      const entry = screen.getByLabelText("Report a bug");
      expect(entry.querySelector('[data-testid="bug-badge"]')).toBeNull();
    });

    it("shows the exact count on the badge", () => {
      mockBugCounter.count = 3;
      mockBugCounter.label = "3";
      renderAt("/erudi/models");
      const badge = screen
        .getByLabelText("Report a bug (3 new errors)")
        .querySelector('[data-testid="bug-badge"]');
      expect(badge).not.toBeNull();
      expect(badge.textContent).toBe("3");
    });

    it("uses the singular aria-label for exactly one new error", () => {
      mockBugCounter.count = 1;
      mockBugCounter.label = "1";
      renderAt("/erudi/models");
      expect(screen.getByLabelText("Report a bug (1 new error)")).toBeTruthy();
    });
  });
});
