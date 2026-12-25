// @vitest-environment jsdom
/**
 * A quit during a comparison: the backend stops before a panel's stream ends
 * and the read of its body fails. That is the quit the user asked for, not an
 * error; while the app runs the same failure is one. The real client, service,
 * stream reader and logger run here; only `fetch` is replaced.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { getArenaStatus, initArena, resetArenaStore, sendArena } from "./arenaStore";
import { resetTurnStore } from "./turnStore";
import { markBackendStopping, resetBackendStopping } from "../../utils/backendStopping";

const MODELS = [{ id: 1, name: "m1", supports_vision: false }];

let sendSpy;
let cutStream;

const settle = async () => {
  for (let i = 0; i < 10; i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
};

beforeEach(() => {
  resetTurnStore();
  resetArenaStore();
  resetBackendStopping();
  sendSpy = vi.fn();
  window.logAPI = { send: sendSpy };
  vi.spyOn(console, "warn").mockImplementation(() => {});
  vi.spyOn(console, "error").mockImplementation(() => {});
  const cut = new Promise((_resolve, reject) => {
    cutStream = () => reject(new TypeError("network error"));
  });
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url) =>
      String(url).includes("/arena/")
        ? { ok: true, status: 200, body: { getReader: () => ({ read: () => cut }) } }
        : { ok: true, status: 200, json: async () => MODELS }
    )
  );
});

afterEach(() => {
  resetArenaStore();
  resetBackendStopping();
  delete window.logAPI;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const entries = () => sendSpy.mock.calls.map(([entry]) => entry);
const panelFailure = () => entries().find((e) => e.msg.startsWith("Arena query failed"));

const cutComparison = async (announce) => {
  initArena(MODELS);
  sendArena({ question: "hi" });
  await settle();
  announce();
  cutStream();
  await settle();
  expect(getArenaStatus()).not.toBe("running");
};

describe("a comparison cut by the backend stopping", () => {
  it("leaves no ERROR or WARN record when the app is quitting", async () => {
    await cutComparison(markBackendStopping);

    expect(panelFailure().level).toBe("info");
    expect(entries().filter((e) => e.level === "error" || e.level === "warn")).toEqual([]);
  });

  it("writes the cut at error while the app is running", async () => {
    await cutComparison(() => {});

    expect(panelFailure().level).toBe("error");
  });
});
