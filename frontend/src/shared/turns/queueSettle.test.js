// The settle of the queued messages a previous page left behind: once per
// page load, before the turn store sends anything.
import { describe, it, expect, vi, beforeEach } from "vitest";

const { logMock, tracedFetchMock } = vi.hoisted(() => ({
  logMock: { log: vi.fn(), info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() },
  tracedFetchMock: vi.fn(),
}));
vi.mock("../../utils/logger", () => ({ createLogger: () => logMock, log: logMock }));
vi.mock("../../services/api/client", () => ({ tracedFetch: tracedFetchMock }));

import { resetQueueSettle, settleQueuedMessages, whenQueueSettled } from "./queueSettle";

beforeEach(() => {
  resetQueueSettle();
  vi.clearAllMocks();
});

describe("settleQueuedMessages", () => {
  it("posts the settle once per page load, however often it is asked", async () => {
    tracedFetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({ dumped: { 7: 2 }, failed: [] }),
    });
    const first = settleQueuedMessages();
    const second = settleQueuedMessages();
    await first;
    await second;
    await settleQueuedMessages();
    expect(tracedFetchMock).toHaveBeenCalledTimes(1);
    const [url, options] = tracedFetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/conversations\/queue\/settle$/);
    expect(options.method).toBe("POST");
    expect(logMock.warn).not.toHaveBeenCalled();
  });

  it("is what the store waits on while it runs, and nothing once done", async () => {
    let answer;
    tracedFetchMock.mockReturnValue(
      new Promise((resolve) => {
        answer = resolve;
      })
    );
    expect(whenQueueSettled()).toBe(null);
    const settling = settleQueuedMessages();
    const gate = whenQueueSettled();
    expect(gate).toBeInstanceOf(Promise);
    answer({ ok: true, json: async () => ({ dumped: {}, failed: [] }) });
    await settling;
    await gate;
    expect(whenQueueSettled()).toBe(null);
  });

  it("names the conversations it could not settle in one WARNING", async () => {
    tracedFetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({ dumped: { 7: 1 }, failed: [9, 12] }),
    });
    await settleQueuedMessages();
    expect(logMock.warn).toHaveBeenCalledTimes(1);
    expect(logMock.warn.mock.calls[0][0]).toMatch(/9, 12/);
  });

  it("opens the gate with one WARNING when the backend refuses or is unreachable", async () => {
    tracedFetchMock.mockResolvedValue({ ok: false, status: 503, json: async () => ({}) });
    await settleQueuedMessages();
    expect(logMock.warn).toHaveBeenCalledTimes(1);
    expect(whenQueueSettled()).toBe(null);

    resetQueueSettle();
    logMock.warn.mockClear();
    tracedFetchMock.mockRejectedValue(new TypeError("Failed to fetch"));
    await settleQueuedMessages();
    expect(logMock.warn).toHaveBeenCalledTimes(1);
    expect(whenQueueSettled()).toBe(null);
  });
});
