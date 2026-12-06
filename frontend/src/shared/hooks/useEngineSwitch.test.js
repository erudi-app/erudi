// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook, act } from "@testing-library/react";
import { useEngineSwitch } from "./useEngineSwitch";
import { isQueueHeldForBackendRestart, resumeAfterBackendRestart } from "../turns/turnStore";

vi.mock("../../services/api/client", () => ({
  apiClient: { get: vi.fn(), put: vi.fn() },
  tracedFetch: vi.fn(),
}));

let order;

beforeEach(() => {
  order = [];
  window.backendAPI = {
    restartBackend: vi.fn(async () => {
      order.push("restart");
    }),
  };
});

afterEach(() => {
  delete window.backendAPI;
});

describe("useEngineSwitch — waiting for a download being installed", () => {
  it("says so while the refused cancel waits for the download to complete", async () => {
    const { DownloadModalContext } = await import("../../contexts/DownloadModalContext");
    const React = await import("react");
    const wrapper = ({ children }) =>
      React.createElement(
        DownloadModalContext.Provider,
        { value: { isDownloading: true, isCompleting: true, cancelDownload: vi.fn() } },
        children
      );
    const { result } = renderHook(() => useEngineSwitch({ persist: vi.fn() }), { wrapper });
    expect(result.current.waitingForDownload).toBe(true);
  });
});

describe("useEngineSwitch — one switch at a time", () => {
  it("joins a second request made while a switch is running instead of starting another", async () => {
    let release;
    const persist = vi.fn(
      () =>
        new Promise((resolve) => {
          order.push("put");
          release = resolve;
        })
    );
    const { result } = renderHook(() => useEngineSwitch({ persist }));

    let first;
    let second;
    act(() => {
      first = result.current.requestSwitch("cpu");
      second = result.current.requestSwitch("cpu");
    });
    await act(async () => {
      release();
      await first;
    });

    expect(persist).toHaveBeenCalledTimes(1);
    expect(window.backendAPI.restartBackend).toHaveBeenCalledTimes(1);
    expect(order).toEqual(["put", "restart"]);
    await expect(second).resolves.toBe("restarted");
  });

  it("ignores a confirmation that no question is waiting for", async () => {
    const persist = vi.fn(async () => {});
    const { result } = renderHook(() => useEngineSwitch({ persist }));

    await act(async () => {
      await result.current.confirm();
    });

    expect(persist).not.toHaveBeenCalled();
    expect(window.backendAPI.restartBackend).not.toHaveBeenCalled();
  });
});

describe("useEngineSwitch — the conversations' queue across the restart", () => {
  afterEach(() => {
    resumeAfterBackendRestart();
  });

  it("holds the queue before the backend goes, and lets it go when the restart fails", async () => {
    window.backendAPI.restartBackend = vi.fn(async () => {
      order.push(isQueueHeldForBackendRestart() ? "restart (held)" : "restart");
    });
    const { result } = renderHook(() => useEngineSwitch({ persist: vi.fn(async () => {}) }));
    await act(async () => {
      await result.current.requestSwitch("cpu");
    });
    // Held until the new backend is ready (App.jsx releases it then).
    expect(order).toEqual(["restart (held)"]);
    expect(isQueueHeldForBackendRestart()).toBe(true);

    window.backendAPI.restartBackend = vi.fn(async () => {
      throw new Error("refused");
    });
    await act(async () => {
      await result.current.requestSwitch("auto");
    });
    expect(isQueueHeldForBackendRestart()).toBe(false);
  });
});
