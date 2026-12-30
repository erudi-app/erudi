// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, act } from "@testing-library/react";

// The search palette (⌘K / Ctrl+K, the sidebar's Search): the most recent
// conversations while nothing is typed, the matches of the backend's search
// (title and message text) once something is, each with its excerpt and the
// words highlighted; the arrows move, Enter opens, Escape closes.

const { getMock, navigateMock } = vi.hoisted(() => ({
  getMock: vi.fn(),
  navigateMock: vi.fn(),
}));
vi.mock("../services/api/client", () => ({ default: { get: getMock } }));
vi.mock("react-router-dom", () => ({ useNavigate: () => navigateMock }));

import SearchPalette, { RECENT_COUNT, SEARCH_DEBOUNCE_MS } from "./SearchPalette";
import { refreshConversations, resetConversationList } from "../shared/conversationList";

const day = (n) => new Date(Date.now() - n * 86_400_000).toISOString();
const recent = Array.from({ length: 10 }, (_, i) => ({
  id: i + 1,
  name: `Conversation ${i + 1}`,
  last_message_time: day(i + 2),
}));
const HITS = [
  {
    id: 4,
    name: "Garantie du lave-linge",
    last_message_time: day(1),
    excerpt: "La garantie légale dure deux ans…",
    folder: { path: "/Users/u/Maison", name: "Maison" },
  },
  { id: 5, name: "New Conversation", last_message_time: day(3), excerpt: null },
];

const search = (text) =>
  fireEvent.change(screen.getByTestId("search-palette-input"), {
    target: { value: text },
  });
const typeAndWait = async (text) => {
  search(text);
  await act(async () => {
    vi.advanceTimersByTime(SEARCH_DEBOUNCE_MS);
  });
};
const results = () => screen.queryAllByTestId("search-result");

/** The sidebar's list, as read from the backend. */
const listConversations = async (rows) => {
  getMock.mockResolvedValueOnce(rows);
  await refreshConversations();
};

beforeEach(async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  resetConversationList();
  getMock.mockReset();
  await listConversations(recent);
  getMock.mockReset();
  getMock.mockResolvedValue(HITS);
  navigateMock.mockReset();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("SearchPalette", () => {
  it("renders nothing while closed", () => {
    render(<SearchPalette isOpen={false} onClose={() => {}} />);
    expect(screen.queryByTestId("search-palette")).toBeNull();
  });

  it("draws the field as the app's search fields: no box of its own, the row's line in emerald", () => {
    render(<SearchPalette isOpen onClose={() => {}} />);
    const input = screen.getByTestId("search-palette-input");
    // @tailwindcss/forms gives every text input a border and a focus ring.
    expect(input.classList).toContain("border-0");
    expect(input.classList).toContain("focus:ring-0");
    // The focus stays visible on the row that holds the field.
    expect(input.parentElement.classList).toContain("focus-within:border-emerald-400");
  });

  it("lists the most recent conversations while nothing is typed, the field focused", () => {
    render(<SearchPalette isOpen onClose={() => {}} />);
    expect(document.activeElement).toBe(screen.getByTestId("search-palette-input"));
    expect(results()).toHaveLength(RECENT_COUNT);
    expect(results()[0].dataset.conversationId).toBe("1");
    expect(screen.queryAllByTestId("search-result-excerpt")).toHaveLength(0);
    expect(getMock).not.toHaveBeenCalled();
  });

  it("asks the backend once the typing pauses, and shows titles, excerpts and dates", async () => {
    render(<SearchPalette isOpen onClose={() => {}} />);
    search("gar");
    search("garantie");
    await act(async () => {
      vi.advanceTimersByTime(SEARCH_DEBOUNCE_MS);
    });
    expect(getMock).toHaveBeenCalledTimes(1);
    expect(getMock).toHaveBeenCalledWith("/conversations/search?q=garantie&limit=20");

    expect(results().map((r) => r.dataset.conversationId)).toEqual(["4", "5"]);
    const [first, second] = results();
    expect(first.querySelector('[data-testid="search-result-title"]').textContent).toBe(
      "Garantie du lave-linge · Maison"
    );
    // The typed words are highlighted, in the title and in the excerpt.
    const marks = [...first.querySelectorAll("mark")].map((m) => m.textContent);
    expect(marks).toEqual(["Garantie", "garantie"]);
    expect(first.querySelector('[data-testid="search-result-date"]').textContent).toBe("yesterday");
    // A title-only match has no excerpt; an untitled conversation is named.
    expect(second.querySelector('[data-testid="search-result-excerpt"]')).toBeNull();
    expect(second.textContent).toContain("New Conversation");
    expect(second.querySelector('[data-testid="search-result-date"]').textContent).toBe("3 d");
  });

  it("moves with the arrows and opens the active result with Enter", async () => {
    const onClose = vi.fn();
    render(<SearchPalette isOpen onClose={onClose} />);
    await typeAndWait("garantie");
    const input = screen.getByTestId("search-palette-input");
    expect(results()[0].getAttribute("aria-selected")).toBe("true");
    fireEvent.keyDown(input, { key: "ArrowDown" });
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(results()[1].getAttribute("aria-selected")).toBe("true");
    expect(input.getAttribute("aria-activedescendant")).toBe(results()[1].id);
    fireEvent.keyDown(input, { key: "ArrowUp" });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(navigateMock).toHaveBeenCalledWith("/erudi/conversations/4");
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("opens a clicked result", () => {
    const onClose = vi.fn();
    render(<SearchPalette isOpen onClose={onClose} />);
    fireEvent.click(results()[2]);
    expect(navigateMock).toHaveBeenCalledWith("/erudi/conversations/3");
    expect(onClose).toHaveBeenCalled();
  });

  it("closes on Escape and on a click outside, not on a click inside", () => {
    const onClose = vi.fn();
    render(<SearchPalette isOpen onClose={onClose} />);
    fireEvent.mouseDown(screen.getByTestId("search-palette"));
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.mouseDown(screen.getByTestId("search-palette").parentElement);
    expect(onClose).toHaveBeenCalledTimes(1);
    const event = new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true });
    document.dispatchEvent(event);
    expect(onClose).toHaveBeenCalledTimes(2);
    expect(event.defaultPrevented).toBe(true);
  });

  it("says when nothing matches, and when the search failed", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    getMock.mockResolvedValue([]);
    render(<SearchPalette isOpen onClose={() => {}} />);
    await typeAndWait("zzz");
    expect(screen.getByRole("status").textContent).toBe("No conversation matches.");

    getMock.mockRejectedValue(new Error("down"));
    await typeAndWait("zzzz");
    expect(screen.getByRole("alert").textContent).toBe("The search failed. Try again.");
  });

  it("ignores the answer of a query the user has typed over", async () => {
    let answerOld;
    getMock.mockImplementation((path) =>
      path.includes("q=old") ? new Promise((resolve) => (answerOld = resolve)) : HITS.slice(1)
    );
    render(<SearchPalette isOpen onClose={() => {}} />);
    await typeAndWait("old");
    await typeAndWait("new");
    await act(async () => answerOld(HITS));
    expect(results().map((r) => r.dataset.conversationId)).toEqual(["5"]);
  });

  it("brings the recent conversations back when the field is emptied", async () => {
    render(<SearchPalette isOpen onClose={() => {}} />);
    await typeAndWait("garantie");
    expect(results()).toHaveLength(2);
    search("");
    expect(results()).toHaveLength(RECENT_COUNT);
  });

  it("says the list is being read before its first read, then that there is none yet", async () => {
    resetConversationList();
    render(<SearchPalette isOpen onClose={() => {}} />);
    expect(screen.getByRole("status").textContent).toBe("Reading your conversations…");
    await act(() => listConversations([]));
    expect(screen.getByRole("status").textContent).toBe("No conversation yet.");
  });

  it("keeps the focus in its field on Tab and Shift+Tab", () => {
    render(<SearchPalette isOpen onClose={() => {}} />);
    const input = screen.getByTestId("search-palette-input");
    for (const shiftKey of [false, true]) {
      const allowed = fireEvent.keyDown(input, { key: "Tab", shiftKey });
      expect(allowed).toBe(false);
      expect(document.activeElement).toBe(input);
    }
  });
});
