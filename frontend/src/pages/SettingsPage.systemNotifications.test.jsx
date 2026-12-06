// @vitest-environment jsdom
import React from "react";
import { describe, it, expect, vi, afterEach, beforeEach } from "vitest";
import { render, screen, cleanup, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

// The Settings page's "System notifications" switch
// (`system_notifications_enabled` on `GET/PUT /user_settings/`): on by
// default, handed to the Electron main process at once when it changes; the
// badges do not depend on it.

const { getMock, putMock } = vi.hoisted(() => ({
  getMock: vi.fn(),
  putMock: vi.fn(),
}));

vi.mock("../services/api/client", () => ({
  default: { get: getMock, put: putMock },
  apiClient: { get: getMock, put: putMock },
}));

vi.mock("../components/Sidebar", () => ({
  default: () => <div data-testid="sidebar" />,
}));

import SettingsPage from "./SettingsPage";
import { resources } from "../i18n/resources";
import { SUPPORTED_LANGUAGES } from "../i18n/languages";

const SETTINGS = {
  web_search_enabled: false,
  language: "en",
  auto_update_enabled: true,
  auto_download_updates: false,
  auto_install_updates: false,
  inference_backend: "auto",
  default_reasoning_effort: "medium",
  default_compaction_threshold: 80,
  idle_unload_minutes: 5,
  system_notifications_enabled: true,
};

function mockSettings(userSettings) {
  getMock.mockImplementation((url) =>
    Promise.resolve(url === "/hardware/app_startup" ? { backend_type: "mlx" } : userSettings)
  );
}

function renderPage() {
  return render(
    <MemoryRouter initialEntries={["/erudi/settings"]}>
      <SettingsPage />
    </MemoryRouter>
  );
}

let setNotificationsEnabled;
beforeEach(() => {
  setNotificationsEnabled = vi.fn();
  window.attentionAPI = { setNotificationsEnabled };
  mockSettings(SETTINGS);
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  delete window.attentionAPI;
});

describe("SettingsPage — System notifications", () => {
  it("shows the switch on, with what it announces and that the badges stay", async () => {
    renderPage();
    const toggle = await screen.findByRole("switch", { name: "System notifications" });
    await waitFor(() => expect(toggle.getAttribute("aria-checked")).toBe("true"));
    expect(screen.getByText(/conversation you are not looking at/)).toBeTruthy();
    expect(screen.getByText(/beginning of the answer/)).toBeTruthy();
    expect(screen.getByText(/badges/)).toBeTruthy();
  });

  it("is on when the setting was never read (a backend that predates it)", async () => {
    const older = { ...SETTINGS };
    delete older.system_notifications_enabled;
    mockSettings(older);
    renderPage();
    const toggle = await screen.findByRole("switch", { name: "System notifications" });
    expect(toggle.getAttribute("aria-checked")).toBe("true");
  });

  it("turns them off, persists it and tells main at once", async () => {
    putMock.mockResolvedValue({ ...SETTINGS, system_notifications_enabled: false });
    renderPage();
    const toggle = await screen.findByRole("switch", { name: "System notifications" });
    await waitFor(() => expect(toggle.disabled).toBe(false));
    fireEvent.click(toggle);
    await waitFor(() =>
      expect(putMock).toHaveBeenCalledWith("/user_settings/", {
        system_notifications_enabled: false,
      })
    );
    await waitFor(() => expect(setNotificationsEnabled).toHaveBeenCalledWith(false));
    await waitFor(() => expect(toggle.getAttribute("aria-checked")).toBe("false"));
  });

  it("tells main nothing when the change was not saved", async () => {
    putMock.mockRejectedValue(new Error("500"));
    renderPage();
    const toggle = await screen.findByRole("switch", { name: "System notifications" });
    await waitFor(() => expect(toggle.disabled).toBe(false));
    fireEvent.click(toggle);
    await waitFor(() => expect(putMock).toHaveBeenCalled());
    expect(setNotificationsEnabled).not.toHaveBeenCalled();
    expect(toggle.getAttribute("aria-checked")).toBe("true");
  });

  it("is translated in every language", () => {
    for (const lang of SUPPORTED_LANGUAGES) {
      const card = resources[lang].settings.systemNotifications;
      for (const key of ["title", "description", "note", "toggleLabel"]) {
        expect(card[key], `${lang}.${key}`).toBeTruthy();
      }
    }
  });
});
