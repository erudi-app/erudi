import { afterEach, describe, it, expect, vi } from "vitest";
import {
  API_BASE_URL,
  SESSION_HEADER,
  cachedSessionHeaders,
  getApiBaseUrl,
  resetSessionTokenForTests,
  sessionHeaders,
  setBackendPort,
} from "./api.js";

// The renderer follows the backend's actually-resolved port: setBackendPort
// swaps the live binding, and bogus/no-op ports are ignored.

describe("config/api setBackendPort", () => {
  it("defaults to the canonical 27182 port", () => {
    expect(API_BASE_URL).toBe("http://127.0.0.1:27182/erudi");
    expect(getApiBaseUrl()).toBe(API_BASE_URL);
  });

  it("ignores a non-numeric port", () => {
    setBackendPort("not-a-port");
    expect(getApiBaseUrl()).toContain(":27182/");
  });

  it("adopts a resolved port and stays put on a same-port repeat", () => {
    setBackendPort(27185);
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:27185/erudi");

    setBackendPort("27185"); // same port again, as a string -> no change path
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:27185/erudi");

    setBackendPort(27186);
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:27186/erudi");
  });
});

// The local API's session token (#89): read once from the preload bridge, sent
// as X-Erudi-Session on every request.
describe("config/api session headers", () => {
  const TOKEN = "s".repeat(43);

  afterEach(() => {
    delete globalThis.window;
    resetSessionTokenForTests();
  });

  it("names the header the backend checks", () => {
    expect(SESSION_HEADER).toBe("X-Erudi-Session");
  });

  it("sends nothing, at once, where there is no bridge (unit tests, a plain browser)", () => {
    expect(cachedSessionHeaders()).toEqual({});
  });

  it("asks the bridge once and keeps the answer", async () => {
    const getSessionToken = vi.fn(async () => TOKEN);
    globalThis.window = { backendAPI: { getSessionToken } };
    expect(cachedSessionHeaders()).toBeNull(); // a read is needed first
    expect(await sessionHeaders()).toEqual({ [SESSION_HEADER]: TOKEN });
    expect(cachedSessionHeaders()).toEqual({ [SESSION_HEADER]: TOKEN });
    expect(await sessionHeaders()).toEqual({ [SESSION_HEADER]: TOKEN });
    expect(getSessionToken).toHaveBeenCalledTimes(1);
  });

  it("shares one read between concurrent requests", async () => {
    const getSessionToken = vi.fn(async () => TOKEN);
    globalThis.window = { backendAPI: { getSessionToken } };
    await Promise.all([sessionHeaders(), sessionHeaders(), sessionHeaders()]);
    expect(getSessionToken).toHaveBeenCalledTimes(1);
  });

  it("asks again after a failed or empty read instead of keeping nothing", async () => {
    const getSessionToken = vi
      .fn()
      .mockRejectedValueOnce(new Error("ipc down"))
      .mockResolvedValueOnce(null)
      .mockResolvedValueOnce(TOKEN);
    globalThis.window = { backendAPI: { getSessionToken } };
    expect(await sessionHeaders()).toEqual({});
    expect(await sessionHeaders()).toEqual({});
    expect(await sessionHeaders()).toEqual({ [SESSION_HEADER]: TOKEN });
    expect(getSessionToken).toHaveBeenCalledTimes(3);
  });
});
