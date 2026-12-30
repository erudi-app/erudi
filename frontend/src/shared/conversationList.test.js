// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderHook, act } from "@testing-library/react";

const { getMock } = vi.hoisted(() => ({ getMock: vi.fn() }));
vi.mock("../services/api/client", () => ({ default: { get: getMock } }));

import {
  refreshConversations,
  removeFromList,
  renameInList,
  resetConversationList,
  useConversationList,
} from "./conversationList";
import { conversationName, resetConversationTitles } from "./conversationTitles";
import { getSnapshot, resetTurnStore, setPendingApproval } from "./turns/turnStore";

const rows = [
  { id: 1, name: "Old", last_message_time: "2026-12-01T10:00:00" },
  { id: 2, name: "New", last_message_time: "2026-12-20T10:00:00" },
];

/** A read whose answer the test gives when it wants. */
const heldRead = () => {
  let answer;
  getMock.mockImplementationOnce(() => new Promise((resolve) => (answer = resolve)));
  return (value) => answer(value);
};

const ids = (result) => result.current.items.map((c) => c.id);

beforeEach(() => {
  resetConversationList();
  resetConversationTitles();
  getMock.mockReset();
  getMock.mockResolvedValue(rows);
});

describe("the conversation list", () => {
  it("drops a waiting card the backend no longer holds", async () => {
    resetTurnStore();
    setPendingApproval("1", { approval_id: "ap", assistant_message_id: 2, calls: [] });
    getMock.mockResolvedValue([{ ...rows[0], approval_pending: false }]);
    await refreshConversations();
    expect(getSnapshot("1").pendingApproval).toBeNull();
  });

  it("is empty and not loaded until a read answers, then newest activity first", async () => {
    const { result } = renderHook(() => useConversationList());
    expect(result.current).toEqual({ items: [], loaded: false });
    await act(() => refreshConversations());
    expect(getMock).toHaveBeenCalledWith("/conversations/");
    expect(result.current.loaded).toBe(true);
    expect(ids(result)).toEqual([2, 1]);
  });

  it("records the names it holds, for the system notifications", async () => {
    await refreshConversations();
    expect(conversationName(1)).toBe("Old");
    renameInList(1, "Renamed");
    expect(conversationName(1)).toBe("Renamed");
  });

  it("renames and removes a row in place, whatever the type of the id", async () => {
    const { result } = renderHook(() => useConversationList());
    await act(() => refreshConversations());
    act(() => renameInList("2", "Fresh"));
    expect(result.current.items[0].name).toBe("Fresh");
    act(() => removeFromList("1"));
    expect(ids(result)).toEqual([2]);
  });

  it("keeps the list on screen when a read fails, and ignores an answer that is not a list", async () => {
    const { result } = renderHook(() => useConversationList());
    await act(() => refreshConversations());
    getMock.mockRejectedValueOnce(new Error("down"));
    await expect(refreshConversations()).rejects.toThrow("down");
    getMock.mockResolvedValueOnce({ detail: "error" });
    await act(() => refreshConversations());
    expect(ids(result)).toEqual([2, 1]);
  });

  it("never brings back a conversation deleted while a read was on its way", async () => {
    const { result } = renderHook(() => useConversationList());
    await act(() => refreshConversations());
    // The read started before the DELETE succeeded: its answer still lists 1.
    const answer = heldRead();
    const reading = refreshConversations();
    act(() => removeFromList(1));
    // The read after the change lists what the backend holds now.
    getMock.mockResolvedValueOnce(rows.slice(1));
    answer(rows);
    await act(() => reading);
    expect(ids(result)).toEqual([2]);
    expect(getMock).toHaveBeenCalledTimes(3);
  });

  it("never brings back an old title over a rename made while a read was on its way", async () => {
    const { result } = renderHook(() => useConversationList());
    await act(() => refreshConversations());
    const answer = heldRead();
    const reading = refreshConversations();
    act(() => renameInList(1, "Renamed"));
    getMock.mockResolvedValueOnce([{ ...rows[0], name: "Renamed" }, rows[1]]);
    answer(rows);
    await act(() => reading);
    expect(result.current.items.find((c) => c.id === 1).name).toBe("Renamed");
  });

  it("drops a read overtaken by a newer one", async () => {
    const { result } = renderHook(() => useConversationList());
    const older = heldRead();
    const first = refreshConversations();
    getMock.mockResolvedValueOnce(rows.slice(1));
    await act(() => refreshConversations());
    older(rows);
    await act(() => first);
    expect(ids(result)).toEqual([2]);
  });
});
