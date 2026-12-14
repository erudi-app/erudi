// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, act } from "@testing-library/react";
import QueueNotice, { QUEUE_NOTICE_MS } from "./QueueNotice";
import i18n from "../i18n";

const notice = (kind, seq, at = Date.now()) => ({ kind, seq, at });

beforeEach(() => {
  vi.useFakeTimers();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe("QueueNotice", () => {
  it("says, politely, a different sentence for each place a message waits", () => {
    const kinds = ["queuedHere", "queuedBehind", "queuedBehindArena", "gone"];
    const texts = kinds.map((kind, i) => {
      const { unmount } = render(<QueueNotice notice={notice(kind, i + 1)} />);
      const status = screen.getByRole("status");
      expect(status.getAttribute("aria-live")).toBe("polite");
      const text = status.textContent;
      expect(text).toBe(i18n.t(`chat:queue.notice.${kind}`));
      unmount();
      return text;
    });
    expect(new Set(texts).size).toBe(kinds.length);
  });

  it("names its kind for the end-to-end suite", () => {
    render(<QueueNotice notice={notice("queuedHere", 1)} />);
    expect(screen.getByTestId("queue-notice").getAttribute("data-kind")).toBe("queuedHere");
  });

  it("fades after a few seconds", () => {
    render(<QueueNotice notice={notice("queuedHere", 1)} />);
    expect(screen.getByRole("status")).toBeTruthy();
    act(() => {
      vi.advanceTimersByTime(QUEUE_NOTICE_MS);
    });
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("shows nothing for a notice already old (said before the page came back)", () => {
    render(<QueueNotice notice={notice("queuedBehind", 1, Date.now() - QUEUE_NOTICE_MS - 1)} />);
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("shows a newer notice again after the first one faded", () => {
    const { rerender } = render(<QueueNotice notice={notice("queuedHere", 1)} />);
    act(() => {
      vi.advanceTimersByTime(QUEUE_NOTICE_MS);
    });
    rerender(<QueueNotice notice={notice("queuedHere", 2)} />);
    expect(screen.getByRole("status")).toBeTruthy();
  });
});
