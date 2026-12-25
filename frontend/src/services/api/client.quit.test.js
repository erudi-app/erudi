// @vitest-environment jsdom
/**
 * A request that gets no answer because main is stopping the backend for good
 * (a quit, Clear All Data) is expected: no ERROR or WARN record, from the
 * client or from a caller that logs the error it caught. While the app runs,
 * the same failure is an ERROR.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { apiClient, tracedFetch } from "./client";
import { createLogger } from "../../utils/logger";
import { failureForLog } from "../../utils/apiErrors";
import { markBackendStopping, resetBackendStopping } from "../../utils/backendStopping";

let sendSpy;
let fetchMock;

beforeEach(() => {
  resetBackendStopping();
  sendSpy = vi.fn();
  window.logAPI = { send: sendSpy };
  fetchMock = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
  vi.stubGlobal("fetch", fetchMock);
  vi.spyOn(console, "warn").mockImplementation(() => {});
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.spyOn(apiClient, "sleep").mockResolvedValue();
});

afterEach(() => {
  resetBackendStopping();
  delete window.logAPI;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const entries = () => sendSpy.mock.calls.map(([entry]) => entry);
const levelled = () => entries().filter((e) => e.level === "error" || e.level === "warn");
const failures = () => entries().filter((e) => e.msg === "api.failure");
const page = createLogger("Page");

/** What a page does: log the error it caught. */
const asAPageDoes = async (request) => {
  try {
    await request();
  } catch (error) {
    page.error("Failed to read", error);
    page.warn("Could not read", failureForLog(error));
    return error;
  }
  throw new Error("the request did not fail");
};

describe("while main stops the backend for good", () => {
  beforeEach(() => markBackendStopping());

  it("records a traced request's network failure at info, the caller's records too", async () => {
    const error = await asAPageDoes(() => tracedFetch("http://127.0.0.1:27182/erudi/llms/local"));

    expect(error.message).toBe("Failed to fetch");
    expect(levelled()).toEqual([]);
    expect(failures().map((e) => e.level)).toEqual(["info"]);
    expect(
      entries()
        .filter((e) => e.ns === "Page")
        .map((e) => e.level)
    ).toEqual(["info", "info"]);
  });

  it("neither retries nor warns on a client request", async () => {
    await asAPageDoes(() => apiClient.get("/conversations/"));

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(levelled()).toEqual([]);
    expect(failures().map((e) => e.level)).toEqual(["info"]);
  });

  it("records a client request that timed out at info", async () => {
    vi.useFakeTimers();
    fetchMock.mockImplementation(
      (_url, { signal }) =>
        new Promise((_resolve, reject) => {
          signal.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
        })
    );
    const done = asAPageDoes(() => apiClient.get("/conversations/"));
    await vi.advanceTimersByTimeAsync(apiClient.timeout);
    const error = await done;

    expect(error.code).toBe("TIMEOUT");
    expect(levelled()).toEqual([]);
    expect(failures().map((e) => e.level)).toEqual(["info"]);
  });

  it("keeps an answered 500 an error: the backend said so itself", async () => {
    fetchMock.mockResolvedValue({ ok: false, status: 500, json: async () => ({}) });

    await asAPageDoes(() => apiClient.get("/conversations/"));

    expect(failures().map((e) => e.level)).toEqual(["error"]);
    expect(entries().find((e) => e.ns === "Page").level).toBe("error");
  });
});

describe("while the app runs", () => {
  it("writes a network failure at error, the caller's record too", async () => {
    await asAPageDoes(() => tracedFetch("http://127.0.0.1:27182/erudi/llms/local"));

    expect(failures().map((e) => e.level)).toEqual(["error"]);
    expect(
      entries()
        .filter((e) => e.ns === "Page")
        .map((e) => e.level)
    ).toEqual(["error", "warn"]);
  });
});
