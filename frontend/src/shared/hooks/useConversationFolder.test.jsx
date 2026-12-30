// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, renderHook } from "@testing-library/react";
import apiClient from "../../services/api/client";
import useConversationFolder, { MISSING_POLL_MS, PRESENT_POLL_MS } from "./useConversationFolder";

const FOLDER = { path: "/Users/u/Rapport-Q4", name: "Rapport-Q4", parent: "~" };
const pass = (ms) => act(async () => vi.advanceTimersByTimeAsync(ms));

describe("useConversationFolder", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("asks nothing for a free conversation", async () => {
    const get = vi.spyOn(apiClient, "get");
    const { result } = renderHook(() => useConversationFolder("7", null));
    await pass(PRESENT_POLL_MS * 2);
    expect(get).not.toHaveBeenCalled();
    expect(result.current.missing).toBe(false);
  });

  it("says a folder is missing, and finds it again by itself", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValue({ exists: false, chosen: true });
    const { result } = renderHook(() => useConversationFolder("7", FOLDER));
    await pass(1);
    expect(result.current.missing).toBe(true);
    get.mockResolvedValue({ exists: true, chosen: true });
    await pass(MISSING_POLL_MS);
    expect(result.current.missing).toBe(false);
  });

  it("looks again when the window comes back, and keeps its answer when a read fails", async () => {
    const get = vi.spyOn(apiClient, "get").mockResolvedValue({ exists: true });
    const { result } = renderHook(() => useConversationFolder("7", FOLDER));
    await pass(1);
    get.mockResolvedValue({ exists: false });
    await act(async () => window.dispatchEvent(new Event("focus")));
    expect(result.current.missing).toBe(true);
    get.mockRejectedValue(new Error("down"));
    await pass(MISSING_POLL_MS);
    expect(result.current.missing).toBe(true);
  });

  it("never shows another conversation's answer", async () => {
    vi.spyOn(apiClient, "get").mockResolvedValue({ exists: false });
    const { result, rerender } = renderHook(({ id }) => useConversationFolder(id, FOLDER), {
      initialProps: { id: "7" },
    });
    await pass(1);
    expect(result.current.missing).toBe(true);
    rerender({ id: "8" });
    expect(result.current.missing).toBe(false);
  });
});
