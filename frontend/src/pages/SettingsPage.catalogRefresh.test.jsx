// @vitest-environment jsdom
import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

// The "Refresh the model catalog" switch of the Updates card (#403,
// `catalog_refresh_enabled` on `GET/PUT /user_settings/`): on by default, the
// backend's alone, and independent of the app's own update check.

const { getMock, putMock } = vi.hoisted(() => ({ getMock: vi.fn(), putMock: vi.fn() }));

// The Providers card has its own tests (components/providers).
vi.mock("../components/providers/ProvidersCard", () => ({ default: () => null }));
vi.mock("../services/api/client", () => ({
  default: { get: getMock, put: putMock },
  apiClient: { get: getMock, put: putMock },
}));

import SettingsPage from "./SettingsPage";

const NAME = "Refresh the model catalog";
let stored;
let setUpdatePreferences;

beforeEach(() => {
  stored = { language: "en", auto_update_enabled: true, catalog_refresh_enabled: true };
  setUpdatePreferences = vi.fn();
  window.updaterAPI = { setPreferences: setUpdatePreferences };
  getMock.mockImplementation(async (url) =>
    url === "/hardware/app_startup" ? { backend_type: "mlx" } : stored
  );
  putMock.mockImplementation(async (_url, change) => ({ ...stored, ...change }));
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  delete window.updaterAPI;
});

async function theSwitch() {
  render(
    <MemoryRouter>
      <SettingsPage />
    </MemoryRouter>
  );
  const toggle = await screen.findByRole("switch", { name: NAME });
  await waitFor(() => expect(toggle.disabled).toBe(false));
  return toggle;
}

describe("SettingsPage — the catalog refresh", () => {
  it("shows the stored state and says what is asked, of whom and when", async () => {
    stored.catalog_refresh_enabled = false;
    const toggle = await theSwitch();
    await waitFor(() => expect(toggle.getAttribute("aria-checked")).toBe("false"));
    expect(screen.getByText(/newer model catalog at launch, then once a day/)).toBeTruthy();
  });

  it("is saved, and is no business of the app's updater", async () => {
    const toggle = await theSwitch();
    expect(toggle.getAttribute("aria-checked")).toBe("true");
    fireEvent.click(toggle);
    await waitFor(() => expect(toggle.getAttribute("aria-checked")).toBe("false"));
    expect(putMock).toHaveBeenCalledWith("/user_settings/", { catalog_refresh_enabled: false });
    expect(setUpdatePreferences).not.toHaveBeenCalled();
  });

  it("stays usable while the app's update check is off", async () => {
    stored.auto_update_enabled = false;
    const toggle = await theSwitch();
    expect(screen.getByText(/to use the two switches above/)).toBeTruthy();
    expect(toggle.disabled).toBe(false);
  });
});
