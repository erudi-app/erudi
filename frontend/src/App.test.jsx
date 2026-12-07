// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act, cleanup, waitFor } from "@testing-library/react";

// Stub the heavy pages/contexts so App's readiness logic renders in isolation.
vi.mock("./pages/LandingPage", () => ({ default: () => <div>MODELS_PAGE</div> }));
vi.mock("./pages/ChatPage", () => ({ default: () => <div>CHAT</div> }));
vi.mock("./pages/ConversationPage", () => ({ default: () => <div>CONV</div> }));
vi.mock("./pages/ArenaPage", () => ({ default: () => <div>ARENA</div> }));
vi.mock("./pages/KnowledgeBasePage", () => ({ default: () => <div>KB</div> }));
vi.mock("./pages/SettingsPage", () => ({ default: () => <div>SETTINGS</div> }));
vi.mock("./components/UpdateBanner", () => ({ default: () => null }));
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
import { holdForBackendRestart, isQueueHeldForBackendRestart } from "./shared/turns/turnStore";

let emit;
beforeEach(() => {
  emit = null;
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

describe("App readiness", () => {
  it("reconciles the interface language with the backend once ready (#385)", async () => {
    render(<App />);
    expect(syncLanguageMock).not.toHaveBeenCalled();
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    await waitFor(() => expect(syncLanguageMock).toHaveBeenCalledWith(apiClient));
  });

  it("hands the System notifications switch to main once ready", async () => {
    render(<App />);
    expect(syncNotificationsMock).not.toHaveBeenCalled();
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    await waitFor(() => expect(syncNotificationsMock).toHaveBeenCalledWith(apiClient));
  });

  it("shows the loader until a ready event, then the models page", async () => {
    render(<App />);
    expect(screen.getByText(/AI with you, for you/i)).toBeTruthy(); // loading screen
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    await waitFor(() => expect(screen.getByText("MODELS_PAGE")).toBeTruthy());
  });

  it("adopts the backend's resolved port from the starting event", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "starting", port: 8791, first_run: true });
    });
    expect(getApiBaseUrl()).toContain("8791");
  });

  it("shows the error screen on a startup_error event", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "startup_error", code: "IMPORT_ERROR" });
    });
    await waitFor(() => expect(screen.getByText(/Backend failed to load/i)).toBeTruthy());
  });

  it("leaves the error screen once the backend comes up after all", async () => {
    // A respawn the main process made on its own (a transient code, the
    // wait for the previous session) succeeded: the app must not stay on
    // an error screen until Retry.
    render(<App />);
    await act(async () => {
      emit({ event: "startup_error", code: "NO_PORT_AVAILABLE" });
    });
    await screen.findByText("Retry");
    await act(async () => {
      emit({ event: "backend_ready", port: 8766 });
    });
    await waitFor(() => expect(screen.getByText("MODELS_PAGE")).toBeTruthy());
  });

  it("says the previous session is closing while main waits for it", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "phase", phase: "waiting_previous_session" });
    });
    expect(screen.getByText("The previous session is still closing…")).toBeTruthy();
  });

  it("drops the waiting line as soon as the new backend starts", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "phase", phase: "waiting_previous_session" });
    });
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
    // The conversations' queue waits for the new backend.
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
    expect(screen.queryByText("MODELS_PAGE")).toBeNull();
    expect(screen.getByText(/AI with you, for you/i)).toBeTruthy();
    await act(async () => {
      answer();
    });
    await waitFor(() => expect(screen.getByText("MODELS_PAGE")).toBeTruthy());
  });

  it("lets the conversations' queue go on once a restarted backend is ready", async () => {
    render(<App />);
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    holdForBackendRestart();
    await act(async () => {
      emit({ event: "starting", port: 8766 });
    });
    expect(isQueueHeldForBackendRestart()).toBe(true);
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    expect(isQueueHeldForBackendRestart()).toBe(false);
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
    expect(screen.getByText("MODELS_PAGE")).toBeTruthy();
  });

  it("does not hold the app back again when the backend comes back", async () => {
    // Only the first settle answers: a second wait would never end.
    settleMock.mockResolvedValueOnce(undefined).mockReturnValue(new Promise(() => {}));
    render(<App />);
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    await screen.findByText("MODELS_PAGE");
    await act(async () => {
      emit({ event: "startup_error", code: "CRASH_BEFORE_READY" });
    });
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    // The queue this page holds is its own: the app shows at once (and the
    // module never posts a second settle, queueSettle.test.js).
    await screen.findByText("MODELS_PAGE");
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

    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });
    await waitFor(() => expect(screen.getByText(/driver is too old/i)).toBeTruthy());
    // Over the real UI, not instead of it.
    expect(screen.getByText("MODELS_PAGE")).toBeTruthy();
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

  it("does not treat the notice as a port or readiness event", async () => {
    render(<App />);
    await act(async () => {
      emit(NOTICE);
    });
    // A notice carries no port and never makes the app think it is ready.
    expect(screen.queryByText("MODELS_PAGE")).toBeNull();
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
    expect(screen.getByText("MODELS_PAGE")).toBeTruthy();
    expect(window.updaterAPI.markVersionSeen).not.toHaveBeenCalled();

    await act(async () => {
      screen.getByRole("button", { name: "Close" }).click();
    });

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(window.updaterAPI.markVersionSeen).toHaveBeenCalledTimes(1);
  });

  it("shows nothing on a fresh install and records the version at once", async () => {
    getSpy.mockImplementation(async (url) => {
      if (url === "/startup/install_state") return { has_user_data: false };
      return {};
    });
    render(<App />);
    await act(async () => {
      emit({ event: "ready", port: 8766 });
    });

    await waitFor(() => expect(window.updaterAPI.markVersionSeen).toHaveBeenCalledTimes(1));
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});
