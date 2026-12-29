// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from "vitest";

const { getMock } = vi.hoisted(() => ({ getMock: vi.fn() }));
vi.mock("../services/api/client", () => ({ default: { get: getMock } }));

import { renderHook, act } from "@testing-library/react";
import {
  publishConversations,
  refreshConversations,
  removeFromList,
  renameInList,
  resetConversationList,
  useConversationList,
} from "./conversationList";
import { conversationName, resetConversationTitles } from "./conversationTitles";

const rows = [
  { id: 1, name: "Old", last_message_time: "2026-12-01T10:00:00" },
  { id: 2, name: "New", last_message_time: "2026-12-20T10:00:00" },
];

beforeEach(() => {
  resetConversationList();
  resetConversationTitles();
  getMock.mockReset();
});

describe("the conversation list", () => {
  it("is empty and not loaded until a list is published", () => {
    const { result } = renderHook(() => useConversationList());
    expect(result.current).toEqual({ items: [], loaded: false });
    act(() => publishConversations(rows));
    expect(result.current.loaded).toBe(true);
    expect(result.current.items.map((c) => c.id)).toEqual([2, 1]);
  });

  it("records the names it holds, for the system notifications", () => {
    publishConversations(rows);
    expect(conversationName(1)).toBe("Old");
    renameInList(1, "Renamed");
    expect(conversationName(1)).toBe("Renamed");
  });

  it("renames and removes a row in place, whatever the type of the id", () => {
    const { result } = renderHook(() => useConversationList());
    act(() => publishConversations(rows));
    act(() => renameInList("2", "Fresh"));
    expect(result.current.items[0].name).toBe("Fresh");
    act(() => removeFromList("1"));
    expect(result.current.items.map((c) => c.id)).toEqual([2]);
  });

  it("ignores an answer that is not a list", () => {
    const { result } = renderHook(() => useConversationList());
    act(() => publishConversations({ detail: "error" }));
    expect(result.current.loaded).toBe(false);
  });

  it("reads the list from the backend, and rejects when the read fails", async () => {
    const { result } = renderHook(() => useConversationList());
    getMock.mockResolvedValue(rows);
    await act(() => refreshConversations());
    expect(getMock).toHaveBeenCalledWith("/conversations/");
    expect(result.current.items).toHaveLength(2);

    getMock.mockRejectedValue(new Error("down"));
    await expect(refreshConversations()).rejects.toThrow("down");
    expect(result.current.items).toHaveLength(2);
  });

  it("drops a read overtaken by a change, so a deleted row never comes back", async () => {
    const { result } = renderHook(() => useConversationList());
    act(() => publishConversations(rows));
    let answer;
    getMock.mockReturnValue(new Promise((resolve) => (answer = resolve)));
    const reading = refreshConversations();
    act(() => removeFromList(1));
    answer(rows);
    await act(() => reading);
    expect(result.current.items.map((c) => c.id)).toEqual([2]);
  });
});
