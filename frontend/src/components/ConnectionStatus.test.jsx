// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor, act } from "@testing-library/react";
import ConnectionStatus from "./ConnectionStatus.jsx";
import { resetSessionTokenForTests } from "../config/api";
import { reportNetworkFailure, reportNetworkSuccess } from "../utils/networkStatus";
import { isQueueHeldForBackendRestart, resetTurnStore } from "../shared/turns/turnStore";

// The pill reads one local signal and one free one:
//   GET /health/ -> {status, db: "ok"|"recovering"|"failed"}
//   connectivity -> navigator.onLine + online/offline, corrected by failed
//                   requests (utils/networkStatus). No request leaves the
//                   machine to answer it.
// These tests assert the priority table, poll-failure handling, recovery, and
// the Restart -> backend:restart IPC wiring.

// Mutable per-test responder; returns a fetch-like Response or throws.
let respondHealth;

const okJson = (payload) => ({ ok: true, json: async () => payload });

const originalFetch = global.fetch;

/** Set navigator.onLine and fire the matching window event, as a browser does. */
function setLink(up) {
  Object.defineProperty(window.navigator, "onLine", { value: up, configurable: true });
  window.dispatchEvent(new window.Event(up ? "online" : "offline"));
}

beforeEach(() => {
  // Default: everything healthy and online.
  respondHealth = () => okJson({ status: "ok", message: "Backend is running", db: "ok" });
  setLink(true);
  reportNetworkSuccess();

  global.fetch = vi.fn(async (url) => {
    const u = String(url);
    if (u.includes("/health/")) return respondHealth();
    return okJson({});
  });
});

afterEach(() => {
  cleanup();
  resetTurnStore();
  resetSessionTokenForTests();
  global.fetch = originalFetch;
  delete window.backendAPI;
  setLink(true);
  reportNetworkSuccess();
  vi.restoreAllMocks();
});

describe("ConnectionStatus pill (#166)", () => {
  it("marks the pill checked only once a health poll has answered (the end-to-end suite waits for it)", async () => {
    let answer;
    respondHealth = () =>
      new Promise((resolve) => {
        answer = () => resolve(okJson({ status: "ok", db: "ok" }));
      });
    const { container } = render(<ConnectionStatus />);
    const pill = container.querySelector('[data-testid="connection-status"]');
    // Before any answer the pill shows its optimistic default: not a reading.
    expect(pill.getAttribute("data-state")).toBe("connected");
    expect(pill.hasAttribute("data-checked")).toBe(false);
    await waitFor(() => expect(answer).toBeTypeOf("function"));
    await act(async () => answer());
    await waitFor(() => expect(pill.getAttribute("data-checked")).toBe("true"));
    expect(pill.getAttribute("data-state")).toBe("connected");
  });

  it("marks a failed poll checked too, and shows red 'Backend unreachable' with Restart", async () => {
    respondHealth = () => {
      throw new Error("refused");
    };
    const { container } = render(<ConnectionStatus />);
    const pill = container.querySelector('[data-testid="connection-status"]');
    await waitFor(() => expect(pill.getAttribute("data-checked")).toBe("true"));
    expect(pill.getAttribute("data-state")).toBe("unreachable");
    expect(screen.getByText("Backend unreachable")).toBeTruthy();
    expect(screen.getByText("Restart")).toBeTruthy();
  });

  it("carries the session token on its health poll (#89)", async () => {
    const token = "s".repeat(43);
    window.backendAPI = { getSessionToken: vi.fn(async () => token) };
    const { container } = render(<ConnectionStatus />);
    const pill = container.querySelector('[data-testid="connection-status"]');
    await waitFor(() => expect(pill.getAttribute("data-checked")).toBe("true"));
    const [, init] = global.fetch.mock.calls[0];
    expect(init.headers["X-Erudi-Session"]).toBe(token);
  });

  it("asks nobody about connectivity: the only request it makes is the local health check", async () => {
    const { container } = render(<ConnectionStatus />);
    const pill = container.querySelector('[data-testid="connection-status"]');
    // "Connected" is the optimistic default: wait for an answered poll, so
    // the request list below is not empty.
    await waitFor(() => expect(pill.getAttribute("data-checked")).toBe("true"));
    expect(screen.getByText("Connected")).toBeTruthy();

    const urls = global.fetch.mock.calls.map(([url]) => String(url));
    expect(urls.length).toBeGreaterThan(0);
    expect(urls.every((u) => u.includes("/health/"))).toBe(true);
  });

  it("shows amber 'Restoring the database...' while db is recovering", async () => {
    respondHealth = () => okJson({ status: "ok", db: "recovering" });
    render(<ConnectionStatus />);

    expect(await screen.findByText("Restoring the database...")).toBeTruthy();
    // Not an error state: no Restart action for a transient recovery.
    expect(screen.queryByText("Restart")).toBeNull();
  });

  it("shows neutral 'Offline' when the machine has no network but backend+db are ok", async () => {
    setLink(false);
    render(<ConnectionStatus />);

    expect(await screen.findByText("Offline")).toBeTruthy();
    // Offline is informative, never an error: no Restart action.
    expect(screen.queryByText("Restart")).toBeNull();
  });

  it("shows red 'Database error' with a Restart action when db has failed, even offline", async () => {
    respondHealth = () => okJson({ status: "ok", db: "failed" });
    setLink(false);
    render(<ConnectionStatus />);

    expect(await screen.findByText("Database error")).toBeTruthy();
    expect(screen.getByText("Restart")).toBeTruthy();
    expect(screen.queryByText("Offline")).toBeNull();
  });

  it("recovers: db recovering -> ok flips the pill back to green Connected", async () => {
    respondHealth = () => okJson({ status: "ok", db: "recovering" });
    // Short cadence so the follow-up poll fires within the test.
    render(<ConnectionStatus healthPollMs={20} />);

    expect(await screen.findByText("Restoring the database...")).toBeTruthy();

    // Database heals; the next poll should return to the green state.
    respondHealth = () => okJson({ status: "ok", db: "ok" });
    expect(await screen.findByText("Connected")).toBeTruthy();
  });

  it("Restart calls the backend:restart IPC bridge, holding the conversations' queue until it fails", async () => {
    respondHealth = () => {
      throw new Error("network down");
    };
    let refuse;
    window.backendAPI = {
      restartBackend: vi.fn(
        () =>
          new Promise((_, reject) => {
            refuse = reject;
          })
      ),
    };
    render(<ConnectionStatus />);
    fireEvent.click(await screen.findByText("Restart"));
    expect(window.backendAPI.restartBackend).toHaveBeenCalledTimes(1);
    // Held until the new backend is ready (App.jsx resumes it on `ready`).
    expect(isQueueHeldForBackendRestart()).toBe(true);
    await act(async () => {
      refuse(new Error("refused"));
    });
    expect(isQueueHeldForBackendRestart()).toBe(false);
  });
});

describe("ConnectionStatus folded with the sidebar", () => {
  it("shows the dot alone, its label kept for screen readers and the Restart as an icon", async () => {
    respondHealth = () => {
      throw new Error("refused");
    };
    const { container } = render(<ConnectionStatus compact />);
    const pill = container.querySelector('[data-testid="connection-status"]');
    await waitFor(() => expect(pill.getAttribute("data-state")).toBe("unreachable"));
    expect(screen.getByText("Backend unreachable").className).toBe("sr-only");
    const restart = screen.getByRole("button", { name: "Restart" });
    expect(restart.textContent).toBe("");
  });
});

describe("ConnectionStatus connectivity signal", () => {
  it("flips to Offline the moment the link drops, with no poll to wait for", async () => {
    render(<ConnectionStatus />);
    await screen.findByText("Connected");

    await act(async () => {
      setLink(false);
    });

    expect(await screen.findByText("Offline")).toBeTruthy();
  });

  it("comes back to Connected when the link returns", async () => {
    setLink(false);
    render(<ConnectionStatus />);
    await screen.findByText("Offline");

    await act(async () => {
      setLink(true);
    });

    expect(await screen.findByText("Connected")).toBeTruthy();
  });

  it("believes a failed request even while the machine still claims a link", async () => {
    render(<ConnectionStatus />);
    await screen.findByText("Connected");

    await act(async () => {
      reportNetworkFailure();
    });

    expect(await screen.findByText("Offline")).toBeTruthy();
  });
});
