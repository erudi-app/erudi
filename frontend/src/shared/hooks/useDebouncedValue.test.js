// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook, act } from "@testing-library/react";
import useDebouncedValue from "./useDebouncedValue";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

describe("useDebouncedValue", () => {
  it("restarts the timer on every change so only the last value lands", () => {
    const { result, rerender } = renderHook(({ v }) => useDebouncedValue(v, 150), {
      initialProps: { v: "" },
    });
    rerender({ v: "q" });
    act(() => vi.advanceTimersByTime(100));
    rerender({ v: "qwen" });
    act(() => vi.advanceTimersByTime(100));
    expect(result.current).toBe("");
    act(() => vi.advanceTimersByTime(50));
    expect(result.current).toBe("qwen");
  });
});
