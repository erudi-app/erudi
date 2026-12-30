// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act, cleanup, waitFor } from "@testing-library/react";

// Stub the heavy pages/contexts so App's readiness logic renders in isolation.
vi.mock("./pages/LandingPage", () => ({ default: () => <div>MODELS_PAGE</div> }));
vi.mock("./pages/ChatPage", () => ({ default: () => <div>HOME_PAGE</div> }));
vi.mock("./pages/ConversationPage", () => ({ default: () => <div>CONV</div> }));
vi.mock("./pages/ArenaPage", () => ({ default: () => <div>ARENA</div> }));
vi.mock("./pages/KnowledgeBasePage", () => ({ default: () => <div>KB</div> }));
vi.mock("./pages/SettingsPage", () => ({ default: () => <div>SETTINGS</div> }));
vi.mock("./components/UpdateBanner", () => ({ default: () => null }));
// The sidebar of every page has its own tests (components/Sidebar.test.jsx).
vi.mock("./components/Sidebar", () => ({ default: () => <nav data-testid="sidebar" /> }));
vi.mock("./contexts/DownloadModalContext", () => ({
  DownloadModalProvider: ({ children }) => <>{children}</>,
  // Read by the engine dialog's switch (no download in these tests).
  useDownloadModal: () => ({ isDownloading: false, cancelDownload: async () => {} }),
}));
vi.mock("./contexts/KnowledgeBaseContext", () => ({
  KnowledgeBaseProvider: ({ children }) => <>{children}</>,
}));
const { syncLanguageMock, settleMock } = vi.hoisted(() => ({
  syncLanguageMock: vi.fn(),
  settleMock: vi.fn(),
}));
vi.mock("./i18n/sync", () => ({ syncLanguageWithBackend: syncLanguageMock }));
const { syncNotificationsMock } = vi.hoisted(() => ({ syncNotificationsMock: vi.fn() }));
vi.mock("./utils/systemNotifications", () => ({
  syncSystemNotificationsWithMain: syncNotificationsMock,
}));
vi.mock("./shared/turns/queueSettle", () => ({ settleQueuedMessages: settleMock }));

import App from "./App.jsx";
import { getApiBaseUrl } from "./config/api.js";
import { apiClient } from "./services/api/client";
import { isQueueHeldForBackendRestart } from "./shared/turns/turnStore";
import { isBackendStopping, resetBackendStopping } from "./utils/backendStopping";

let emit;
beforeEach(() => {
  emit = null;
  resetBackendStopping();
  settleMock.mockReset();
  settleMock.mockResolvedValue(undefined);
  window.backendAPI = {
    onBackendEvent: (cb) => {
      emit = cb;
      return () => {
        emit = null;
      };
    },
    getInfo: vi.fn().mockResolvedValue({ port: null, ready: false }),
    restartBackend: vi.fn().mockResolvedValue({ ok: true }),
    getLogPath: vi.fn().mockResolvedValue("/tmp/erudi-backend.log"),
  };
});
afterEach(() => {
  cleanup();
  delete window.backendAPI;
  syncLanguageMock.mockReset();
});

describe("App routes", () => {
  afterEach(() => {
    window.location.hash = "";
  });

  // The app opens on the home page (a new conversation), and every route it
  // does not know leads there too.
  it.each([["#/"], ["#/erudi"], ["#/erudi/nowhere"], ["#/erudi/models"]])(
    "%s shows the page its route names, else the home page",
    async (hash) => {
      window.location.hash = hash;
      render(<App />);
      await act(async () => {
        emit({ event: "ready", port: 8766 });
      });
      const expected = hash === "#/erudi/models" ? "MODELS_PAGE" : "HOME_PAGE";
      expect(await screen.findByText(expected)).toBeTruthy();
      if (expected === "HOME_PAGE") expect(window.location.hash).toBe("#/erudi/chat");
    }
  );
});

describe("App readiness", () => {
  it("reconciles the language (#385) and hands the System notifications switch to main once ready", async () => {
    render(<App />);
    expect(syncLanguageMock).not.toHaveBeenCalled();
    expect(syncNotificationsMock).not.toHaveBeenCalled();
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    await waitFor(() => expect(syncLanguageMock).toHaveBeenCalledWith(apiClient));
    await waitFor(() => expect(syncNotificationsMock).toHaveBeenCalledWith(apiClient));
  });

  it("adopts the backend's resolved port from the starting event", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "starting", port: 8791, first_run: true });
    });
    expect(getApiBaseUrl()).toContain("8791");
  });

  it("leaves the error screen once the backend comes up after all", async () => {
    // A respawn the main process made on its own (a transient code, the
    // wait for the previous session) succeeded: the app must not stay on
    // an error screen until Retry.
    render(<App />);
    await act(async () => {
      emit({ event: "startup_error", code: "NO_PORT_AVAILABLE" });
    });
    // The error screen names what failed, in the code's own words.
    await screen.findByText("No free port");
    await act(async () => {
      emit({ event: "backend_ready", port: 8766 });
    });
    await waitFor(() => expect(screen.getByText("HOME_PAGE")).toBeTruthy());
  });

  it("says the previous session is closing while main waits, and drops it once the new backend starts", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "phase", phase: "waiting_previous_session" });
    });
    expect(screen.getByText("The previous session is still closing…")).toBeTruthy();
    await act(async () => {
      emit({ event: "starting", port: 8791, first_run: false });
    });
    expect(screen.queryByText("The previous session is still closing…")).toBeNull();
    expect(screen.getByText("Starting Erudi…")).toBeTruthy();
  });

  it("re-spawns the backend when Retry is clicked", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "startup_error", code: "CRASH_BEFORE_READY" });
    });
    const retry = await screen.findByText("Retry");
    await act(async () => {
      retry.click();
    });
    expect(window.backendAPI.restartBackend).toHaveBeenCalled();
    // The conversations' queue waits for the new backend: its start is not
    // enough, only its readiness lets the queue go on.
    expect(isQueueHeldForBackendRestart()).toBe(true);
    await act(async () => {
      emit({ event: "starting", port: 8766 });
    });
    expect(isQueueHeldForBackendRestart()).toBe(true);
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    expect(isQueueHeldForBackendRestart()).toBe(false);
  });
});

describe("App queue settle", () => {
  it("puts the previous page's queued messages back before any page shows", async () => {
    let answer;
    settleMock.mockReturnValue(
      new Promise((resolve) => {
        answer = resolve;
      })
    );
    render(<App />);
    expect(settleMock).not.toHaveBeenCalled();
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    expect(settleMock).toHaveBeenCalledTimes(1);
    // The loader stays until the settle answers.
    expect(screen.queryByText("HOME_PAGE")).toBeNull();
    expect(screen.getByText(/AI with you, for you/i)).toBeTruthy();
    await act(async () => {
      answer();
    });
    await waitFor(() => expect(screen.getByText("HOME_PAGE")).toBeTruthy());
  });

  it("holds the queue as soon as main says it stops the backend (quit, Clear All Data)", async () => {
    // #817: nothing more is sent to a backend that is going, and the answer
    // it ends is no answer that ended unseen.
    render(<App />);
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    expect(isQueueHeldForBackendRestart()).toBe(false);
    await act(async () => {
      emit({ event: "backend_stopping" });
    });
    expect(isQueueHeldForBackendRestart()).toBe(true);
    expect(screen.getByText("HOME_PAGE")).toBeTruthy();
  });

  it("records that stop, so the requests it fails are no errors", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    expect(isBackendStopping()).toBe(false);
    await act(async () => {
      emit({ event: "backend_stopping" });
    });
    expect(isBackendStopping()).toBe(true);
  });

  it("forgets that stop once a backend is ready again", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "backend_stopping" });
    });
    await act(async () => {
      emit({ event: "backend_ready", port: 8766 });
    });
    expect(isBackendStopping()).toBe(false);
  });

  it("does not hold the app back again when the backend comes back", async () => {
    // Only the first settle answers: a second wait would never end.
    settleMock.mockResolvedValueOnce(undefined).mockReturnValue(new Promise(() => {}));
    render(<App />);
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    await screen.findByText("HOME_PAGE");
    await act(async () => {
      emit({ event: "startup_error", code: "CRASH_BEFORE_READY" });
    });
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    // The queue this page holds is its own: the app shows at once (and the
    // module never posts a second settle, queueSettle.test.js).
    await screen.findByText("HOME_PAGE");
  });
});

describe("App engine notice", () => {
  const NOTICE = {
    event: "engine_notice",
    code: "CUDA_DRIVER_TOO_OLD",
    gpu_name: "NVIDIA GeForce GTX 1080",
    compute_capability: "6.1",
    driver_cuda_version: "12.1",
    required_cuda_version: "12.8",
    raw: "driver reports CUDA 12.1",
  };

  it("holds the notice until the app is ready, then shows the decision dialog", async () => {
    render(<App />);
    await act(async () => {
      emit(NOTICE);
    });
    // Still on the loader: the notice is not a startup failure and must not
    // replace the boot screen or the error screen.
    expect(screen.queryByText(/driver is too old/i)).toBeNull();
    expect(screen.queryByText(/Backend failed/i)).toBeNull();
    // A notice carries no port and never makes the app think it is ready.
    expect(screen.queryByText("HOME_PAGE")).toBeNull();

    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    await waitFor(() => expect(screen.getByText(/driver is too old/i)).toBeTruthy());
    // Over the real UI, not instead of it.
    expect(screen.getByText("HOME_PAGE")).toBeTruthy();
  });

  it("closes on Not now without persisting anything", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "ready", port: 8766 });
      emit(NOTICE);
    });
    const notNow = await screen.findByText("Not now");
    await act(async () => {
      notNow.click();
    });
    await waitFor(() => expect(screen.queryByText(/driver is too old/i)).toBeNull());
  });
});

describe("App update notice (#572)", () => {
  let getSpy;

  beforeEach(() => {
    window.updaterAPI = {
      setPreferences: vi.fn(),
      getLaunchState: vi.fn().mockResolvedValue({
        running_version: "1.1.4",
        last_seen_version: null,
        notes: null,
      }),
      markVersionSeen: vi.fn().mockResolvedValue({ ok: true }),
    };
    getSpy = vi.spyOn(apiClient, "get").mockImplementation(async (url) => {
      if (url === "/startup/install_state") return { has_user_data: true };
      return {};
    });
  });

  afterEach(() => {
    getSpy.mockRestore();
    delete window.updaterAPI;
  });

  it("shows the dialog over the app once ready, and records the version when dismissed", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });

    expect(await screen.findByRole("dialog", { name: "Updated to 1.1.4" })).toBeTruthy();
    expect(screen.getByText("HOME_PAGE")).toBeTruthy();
    expect(window.updaterAPI.markVersionSeen).not.toHaveBeenCalled();

    await act(async () => {
      screen.getByRole("button", { name: "Close" }).click();
    });

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(window.updaterAPI.markVersionSeen).toHaveBeenCalledTimes(1);
  });
});
