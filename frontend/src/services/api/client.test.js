// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { apiClient, tracedFetch } from "./client";
import { SESSION_HEADER, resetSessionTokenForTests } from "../../config/api";
import i18n from "../../i18n";
import frErrors from "../../locales/fr/errors.json";

const okResponse = (body = { ok: true }) => ({
  ok: true,
  status: 200,
  json: async () => body,
});

let sendSpy;
let fetchMock;

beforeEach(() => {
  sendSpy = vi.fn();
  window.logAPI = { send: sendSpy };
  fetchMock = vi.fn().mockResolvedValue(okResponse());
  vi.stubGlobal("fetch", fetchMock);
  vi.spyOn(console, "warn").mockImplementation(() => {});
  vi.spyOn(console, "error").mockImplementation(() => {});
});

afterEach(() => {
  delete window.logAPI;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const clientEntries = () =>
  sendSpy.mock.calls.map(([entry]) => entry).filter((e) => e.ns === "APIClient");
const entryData = (msg) => {
  const entry = clientEntries().find((e) => e.msg === msg);
  return entry ? JSON.parse(entry.data) : null;
};

describe("APIClient request tracing", () => {
  it("generates a fresh request id per call", async () => {
    await apiClient.get("/a");
    await apiClient.get("/b");
    const rids = fetchMock.mock.calls.map(([, init]) => init.headers["X-Request-ID"]);
    expect(new Set(rids).size).toBe(2);
  });

  it("logs request start and completion with the same rid", async () => {
    await apiClient.post("/conversations/", { name: "hello" });

    const start = entryData("api.request");
    const done = entryData("api.response");
    expect(start).toBeTruthy();
    expect(done).toBeTruthy();
    expect(start.rid).toBe(done.rid);
    expect(start.method).toBe("POST");
    expect(start.path).toBe("/conversations/");
    expect(start.body).toContain("hello");
    expect(done.status).toBe(200);
    expect(typeof done.duration_ms).toBe("number");

    // The rid in the logs is the one that went over the wire.
    const [, init] = fetchMock.mock.calls[0];
    expect(init.headers["X-Request-ID"]).toBe(start.rid);
  });

  it("truncates the logged body preview at 500 chars", async () => {
    await apiClient.post("/conversations/", { blob: "z".repeat(600) });
    const start = entryData("api.request");
    expect(start.body.length).toBeLessThan(600);
    expect(start.body).toMatch(/… \[\+\d+\]$/);
  });

  it("logs no word of a memory: neither its id, its text nor a search", async () => {
    await apiClient.put("/memory/Private%20name?conversation_id=7", { title: "Private title" });
    await apiClient.get("/memory/?search=Private");
    fetchMock.mockResolvedValue({
      ok: false,
      status: 409,
      statusText: "no",
      json: async () => ({ error: { detail: { reason: "in_use" } } }),
    });
    await expect(apiClient.delete("/memory/Private%20name")).rejects.toThrow();

    const logged = JSON.stringify(sendSpy.mock.calls);
    expect(logged).toContain("/memory/<id>");
    expect(logged).toContain("409");
    expect(logged).not.toContain("Private");
    // The request itself is whole.
    expect(fetchMock.mock.calls[0][0]).toContain("/memory/Private%20name?conversation_id=7");
    expect(fetchMock.mock.calls[0][1].body).toContain("Private title");
  });

  it.each(["/mcp/servers", "/providers/"])("logs no key sent to %s", async (route) => {
    await apiClient.post(route, { name: "X", key: "sk-secret", env: { TOKEN: "sk-secret" } });
    await apiClient.patch(`${route}/1`, { url: "https://x.test/mcp?token=sk-secret" });
    expect(JSON.stringify(sendSpy.mock.calls)).not.toContain("sk-secret");
    expect(fetchMock.mock.calls[0][1].body).toContain("sk-secret");
  });

  it.each(["/mcp/servers", "/providers/"])("logs no refusal of %s", async (route) => {
    fetchMock.mockResolvedValueOnce({
      ok: false,
      status: 422,
      statusText: "no",
      json: async () => ({ detail: [{ loc: ["body", "key"], msg: "too long: sk-secret" }] }),
    });
    const error = await apiClient.post(route, { key: "sk-secret" }).catch((e) => e);
    expect(error.detail).toContain("too long");
    expect(entryData("api.failure").status).toBe(422);
    expect(JSON.stringify(sendSpy.mock.calls)).not.toContain("sk-secret");
  });

  it("logs a failure entry with rid, error, and duration on HTTP errors", async () => {
    fetchMock.mockResolvedValueOnce({
      ok: false,
      status: 500,
      statusText: "boom",
      json: async () => ({ detail: "kaput" }),
    });

    await expect(apiClient.get("/llms/")).rejects.toThrow("API Error: 500");

    const fail = entryData("api.failure");
    expect(fail).toBeTruthy();
    expect(fail.error).toBe("API Error: 500");
    // The backend's own sentence stays in the log, never on screen (#780).
    expect(fail.detail).toBe("kaput");
    expect(fail.status).toBe(500);
    expect(typeof fail.duration_ms).toBe("number");
    expect(fail.rid).toBe(entryData("api.request").rid);
  });

  it("logs a 5xx at error, naming the request", async () => {
    fetchMock.mockResolvedValueOnce({
      ok: false,
      status: 500,
      statusText: "boom",
      json: async () => ({ detail: "kaput" }),
    });
    await expect(apiClient.post("/llms/7/download", {})).rejects.toThrow("API Error: 500");
    const entry = clientEntries().find((e) => e.msg === "api.failure");
    expect(entry.level).toBe("error");
    const fail = JSON.parse(entry.data);
    expect(fail.method).toBe("POST");
    expect(fail.path).toBe("/llms/7/download");
  });

  it("logs a 4xx at info: the backend refused something legitimately absent", async () => {
    fetchMock.mockResolvedValueOnce({
      ok: false,
      status: 404,
      statusText: "Not Found",
      json: async () => ({ detail: "Model 'ghost' not found" }),
    });
    await expect(apiClient.get("/llms/ghost")).rejects.toThrow("API Error: 404");
    const entry = clientEntries().find((e) => e.msg === "api.failure");
    expect(entry.level).toBe("info");
    expect(JSON.parse(entry.data).status).toBe(404);
    expect(clientEntries().some((e) => e.level === "error")).toBe(false);
  });
});

describe("APIClient error text in the interface language (#780)", () => {
  const appError = (status, type, message) => ({
    ok: false,
    status,
    statusText: "x",
    json: async () => ({ success: false, error: { type, message } }),
  });

  beforeEach(async () => {
    await i18n.changeLanguage("fr");
  });
  afterEach(async () => {
    await i18n.changeLanguage("en");
  });

  it("says a code it knows in the interface language, never the backend's sentence", async () => {
    const english =
      "Every database connection was in use for 30 s, so this request was not served.";
    fetchMock.mockResolvedValueOnce(appError(503, "DATABASE_BUSY", english));

    const error = await apiClient.get("/conversations/").catch((e) => e);

    expect(error.message).toBe(frErrors.api.codes.databaseBusy);
    expect(error.status).toBe(503);
    expect(error.data.error.type).toBe("DATABASE_BUSY");
    // The English sentence is in the renderer log, for Diagnostics.
    expect(entryData("api.failure").detail).toBe(english);
  });

  it("carries the reason a refusal gives beside its sentence", async () => {
    const refused = appError(409, "STATE_CONFLICT", "The memory changed since it was read.");
    const body = await refused.json();
    body.error.detail = { reason: "changed" };
    fetchMock.mockResolvedValueOnce({ ...refused, json: async () => body });
    const error = await apiClient.put("/memory/a", {}).catch((e) => e);
    expect(error.reason).toBe("changed");
    expect(error.detail).toBe("The memory changed since it was read.");

    fetchMock.mockResolvedValueOnce(appError(409, "STATE_CONFLICT", "no reason"));
    expect((await apiClient.get("/llms/local").catch((e) => e)).reason).toBeNull();
  });

  it("falls back to the HTTP status for a code it has no sentence for", async () => {
    fetchMock.mockResolvedValueOnce(appError(409, "SOME_OTHER_CODE", "an English sentence"));

    const error = await apiClient.get("/llms/local").catch((e) => e);

    expect(error.message).toBe(i18n.t("errors:api.httpStatus", { status: 409 }));
    expect(error.message).not.toContain("English");
  });

  it("falls back to the HTTP status for FastAPI's own detail, a string or a list", async () => {
    fetchMock.mockResolvedValueOnce({
      ok: false,
      status: 500,
      json: async () => ({ detail: "CUDA driver version is insufficient" }),
    });
    await expect(apiClient.get("/hardware/")).rejects.toThrow(
      i18n.t("errors:api.httpStatus", { status: 500 })
    );

    fetchMock.mockResolvedValueOnce({
      ok: false,
      status: 422,
      json: async () => ({ detail: [{ loc: ["body"], msg: "Field required" }] }),
    });
    await expect(apiClient.post("/conversations/", {})).rejects.toThrow(
      i18n.t("errors:api.httpStatus", { status: 422 })
    );
  });
});

describe("tracedFetch", () => {
  it("sets an X-Request-ID header and merges caller headers", async () => {
    await tracedFetch("http://127.0.0.1:8765/erudi/conversations/", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: "hello" }),
    });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("http://127.0.0.1:8765/erudi/conversations/");
    expect(init.method).toBe("POST");
    expect(init.headers["Content-Type"]).toBe("application/json");
    expect(init.headers["X-Request-ID"]).toMatch(/^fe-[0-9a-z]+-\d+$/);
  });

  it("returns the exact Response object without touching the body", async () => {
    const body = new ReadableStream({ start() {} });
    const jsonSpy = vi.fn();
    const response = { ok: true, status: 200, body, json: jsonSpy };
    fetchMock.mockResolvedValueOnce(response);

    const result = await tracedFetch("http://127.0.0.1:8765/erudi/conversations/1/query");

    expect(result).toBe(response);
    expect(result.body).toBe(body);
    expect(result.body.locked).toBe(false); // stream untouched, still readable
    expect(jsonSpy).not.toHaveBeenCalled();
  });

  it("logs api.request and api.response with the rid that went over the wire", async () => {
    await tracedFetch("http://127.0.0.1:8765/erudi/llms/local");

    const start = entryData("api.request");
    const done = entryData("api.response");
    expect(start.method).toBe("GET");
    expect(start.path).toBe("/erudi/llms/local");
    expect(done.status).toBe(200);
    expect(typeof done.duration_ms).toBe("number");
    expect(start.rid).toBe(done.rid);

    const [, init] = fetchMock.mock.calls[0];
    expect(init.headers["X-Request-ID"]).toBe(start.rid);
  });

  it("rethrows the raw error, logs api.failure, and never retries", async () => {
    const netError = new TypeError("Failed to fetch");
    fetchMock.mockRejectedValueOnce(netError);

    await expect(tracedFetch("http://127.0.0.1:8765/erudi/llms/local")).rejects.toBe(netError);

    expect(fetchMock).toHaveBeenCalledTimes(1); // no retry, unlike apiClient
    const fail = entryData("api.failure");
    expect(fail.error).toBe("Failed to fetch");
    expect(fail.path).toBe("/erudi/llms/local");
    expect(typeof fail.duration_ms).toBe("number");
    expect(fail.rid).toBe(entryData("api.request").rid);
  });

  it("logs a caller's own abort at info, not as a failure", async () => {
    const abort = new Error("The user aborted a request.");
    abort.name = "AbortError";
    fetchMock.mockRejectedValueOnce(abort);

    await expect(tracedFetch("http://127.0.0.1:8765/erudi/arena/1/query")).rejects.toBe(abort);
    const entry = clientEntries().find((e) => e.msg === "api.failure");
    expect(entry.level).toBe("info");
  });

  it("logs a FormData body as kind and size, not a preview", async () => {
    const form = new FormData();
    form.append("file", "a");
    form.append("name", "b");

    await tracedFetch("http://127.0.0.1:8765/erudi/knowledge_base/create", {
      method: "POST",
      body: form,
    });

    const start = entryData("api.request");
    expect(start.body).toBeUndefined();
    expect(start.body_kind).toBe("FormData");
    expect(start.body_size).toBe(2);

    // The body itself is passed through untouched.
    const [, init] = fetchMock.mock.calls[0];
    expect(init.body).toBe(form);
  });

  it("truncates the logged string body preview at 500 chars", async () => {
    await tracedFetch("http://127.0.0.1:8765/erudi/conversations/", {
      method: "POST",
      body: JSON.stringify({ blob: "z".repeat(600) }),
    });

    const start = entryData("api.request");
    expect(start.body.length).toBeLessThan(600);
    expect(start.body).toMatch(/… \[\+\d+\]$/);
  });
});

describe("tracedFetch silentFailure", () => {
  it.each([
    [true, "info"],
    [false, "error"],
  ])(
    "%s: an unanswered request is logged at %s, and still thrown",
    async (silentFailure, level) => {
      fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch"));
      await expect(tracedFetch("http://127.0.0.1:1/erudi/x", { silentFailure })).rejects.toThrow();
      expect(clientEntries().find((e) => e.msg === "api.failure").level).toBe(level);
      expect(fetchMock.mock.calls[0][1]).not.toHaveProperty("silentFailure");
    }
  );
});

describe("APIClient silentFailure (#485 self-feeding-badge fix)", () => {
  // The bug-icon counter polls apiClient.get("/diagnostics/") on its own to
  // decide the badge's count. Without an opt-out, a down backend makes that
  // very poll log an ERROR-level api.failure, which the counter itself then
  // reads back through the app log on its next tick -- the observer creating
  // the signal it observes. `silentFailure` breaks that loop by logging the
  // request's own failure at `info` instead, while everything else about the
  // request (retries, thrown error, network-status tracking) is unchanged.
  let savedRetryDelay;
  beforeEach(() => {
    // The retries still run; only their backoff wait is collapsed.
    savedRetryDelay = apiClient.retryDelay;
    apiClient.retryDelay = 0;
  });
  afterEach(() => {
    apiClient.retryDelay = savedRetryDelay;
  });

  it("logs a 5xx api.failure at info instead of error when silentFailure is set", async () => {
    fetchMock.mockResolvedValueOnce({
      ok: false,
      status: 500,
      statusText: "boom",
      json: async () => ({ detail: "backend unreachable" }),
    });
    await expect(apiClient.get("/diagnostics/", { silentFailure: true })).rejects.toThrow(
      "API Error: 500"
    );
    const entry = clientEntries().find((e) => e.msg === "api.failure");
    expect(entry.level).toBe("info");
    expect(clientEntries().some((e) => e.msg === "api.failure" && e.level === "error")).toBe(false);
  });

  it("logs a network-level failure (no status: a dead backend) at info when silentFailure is set", async () => {
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(apiClient.get("/diagnostics/", { silentFailure: true })).rejects.toThrow(
      "Failed to fetch"
    );
    const failures = clientEntries().filter((e) => e.msg === "api.failure");
    expect(failures.length).toBeGreaterThan(0);
    expect(failures.every((e) => e.level === "info")).toBe(true);
  });

  it("logs a client-side timeout at info when silentFailure is set", async () => {
    fetchMock.mockImplementationOnce(
      () =>
        new Promise((_, reject) => {
          const abort = new Error("The operation was aborted.");
          abort.name = "AbortError";
          reject(abort);
        })
    );
    await expect(apiClient.get("/diagnostics/", { silentFailure: true })).rejects.toThrow();
    const entry = clientEntries().find((e) => e.msg === "api.failure");
    expect(entry.level).toBe("info");
  });

  it("still logs at error without silentFailure (regression: default behavior unchanged)", async () => {
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(apiClient.get("/diagnostics/")).rejects.toThrow("Failed to fetch");
    const failures = clientEntries().filter((e) => e.msg === "api.failure");
    expect(failures.length).toBeGreaterThan(0);
    expect(failures.every((e) => e.level === "error")).toBe(true);
  });

  it("still retries a transient failure when silentFailure is set", async () => {
    fetchMock
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({ ok: true }) });
    const result = await apiClient.get("/diagnostics/", { silentFailure: true });
    expect(result).toEqual({ ok: true });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    // The retry succeeded: no failure entry at all, silent or otherwise.
    expect(clientEntries().some((e) => e.msg === "api.failure")).toBe(false);
  });
});

// The local API refuses every request without the launch's session token
// (#89): both request paths of the window carry it.
describe("session token", () => {
  const TOKEN = "s".repeat(43);

  afterEach(() => {
    delete window.backendAPI;
    resetSessionTokenForTests();
  });

  it("apiClient sends the token the bridge gives", async () => {
    window.backendAPI = { getSessionToken: vi.fn(async () => TOKEN) };
    await apiClient.get("/llms/local");
    const [, init] = fetchMock.mock.calls[0];
    expect(init.headers[SESSION_HEADER]).toBe(TOKEN);
    expect(init.headers["X-Request-ID"]).toMatch(/^fe-/);
  });

  it("tracedFetch sends it beside the caller's headers", async () => {
    window.backendAPI = { getSessionToken: vi.fn(async () => TOKEN) };
    await tracedFetch("http://127.0.0.1:27182/erudi/x", {
      method: "POST",
      headers: new Headers({ "Content-Type": "application/json" }),
    });
    const [, init] = fetchMock.mock.calls[0];
    expect(init.headers).toMatchObject({
      "content-type": "application/json",
      [SESSION_HEADER]: TOKEN,
    });
  });

  it("a caller cannot replace the token", async () => {
    window.backendAPI = { getSessionToken: vi.fn(async () => TOKEN) };
    await tracedFetch("http://127.0.0.1:27182/erudi/x", {
      headers: { [SESSION_HEADER]: "forged" },
    });
    expect(fetchMock.mock.calls[0][1].headers[SESSION_HEADER]).toBe(TOKEN);
  });

  it("a caller cannot replace it in another letter case, nor through a Headers object", async () => {
    window.backendAPI = { getSessionToken: vi.fn(async () => TOKEN) };
    await tracedFetch("http://127.0.0.1:27182/erudi/a", {
      headers: { "x-erudi-session": "forged", "X-ERUDI-SESSION": "forged" },
    });
    await tracedFetch("http://127.0.0.1:27182/erudi/b", {
      headers: new Headers({ "X-Erudi-Session": "forged", Accept: "text/plain" }),
    });
    await apiClient.get("/c", { headers: { "x-erudi-session": "forged" } });
    await apiClient.get("/d", { headers: new Headers({ "x-erudi-session": "forged" }) });
    for (const [, init] of fetchMock.mock.calls) {
      const names = Object.keys(init.headers).filter((n) => n.toLowerCase() === "x-erudi-session");
      expect(names).toEqual([SESSION_HEADER]);
      expect(init.headers[SESSION_HEADER]).toBe(TOKEN);
    }
    // The caller's other headers are kept.
    expect(fetchMock.mock.calls[1][1].headers.accept).toBe("text/plain");
  });

  it("sends no token header where there is no bridge", async () => {
    await apiClient.get("/a");
    await tracedFetch("http://127.0.0.1:27182/erudi/b");
    for (const [, init] of fetchMock.mock.calls) {
      expect(init.headers).not.toHaveProperty(SESSION_HEADER);
    }
  });

  it("never writes the token into a log entry", async () => {
    window.backendAPI = { getSessionToken: vi.fn(async () => TOKEN) };
    await apiClient.get("/a");
    await tracedFetch("http://127.0.0.1:27182/erudi/b");
    expect(JSON.stringify(sendSpy.mock.calls)).not.toContain(TOKEN);
  });
});

describe("APIClient request bound", () => {
  afterEach(() => vi.useRealTimers());

  const hanging = () =>
    fetchMock.mockImplementation(
      (url, { signal }) =>
        new Promise((resolve, reject) => {
          signal.addEventListener("abort", () =>
            reject(Object.assign(new Error("aborted"), { name: "AbortError" }))
          );
        })
    );

  it("lets one request wait longer than the client's default", async () => {
    vi.useFakeTimers();
    hanging();
    const outcome = vi.fn();
    apiClient.delete("/slow", { timeoutMs: 120000 }).catch(outcome);

    await vi.advanceTimersByTimeAsync(119000);
    expect(outcome).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1000);

    expect(outcome).toHaveBeenCalled();
    expect(fetchMock.mock.calls[0][1]).not.toHaveProperty("timeoutMs");
  });
});
